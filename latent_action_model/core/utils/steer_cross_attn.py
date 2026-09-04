"""SteerViT-style language injection modules.

Ported from SteerViT (Ruthardt et al.) and adapted to be framework-agnostic
(no timm dependency). These modules turn a frozen ViT into a *steerable*,
prompt-aware visual encoder by injecting text into the visual backbone through
lightweight, tanh-gated cross-attention.

Design notes:
- ``GatedCrossAttention`` uses zero-initialised gates (``tanh(0) == 0``) so that
  at initialisation the module is an exact identity: the pretrained backbone
  behaviour is preserved and training starts smoothly.
- ``MaskedCrossAttention`` uses image patch tokens as queries and text tokens as
  keys/values, honouring a boolean padding mask over the text sequence.
- ``Connector`` projects text-encoder features into the visual embedding space.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _atanh_gate(gate_init: float, gate_max: float = 1.0) -> float:
    """Return the raw pre-tanh value whose effective gate equals ``gate_init``.

    The effective gate is ``gate_max * tanh(raw)``. Clamped just inside (-1, 1)
    to keep ``atanh`` finite for edge inputs.
    """
    g = float(gate_init) / max(float(gate_max), 1e-6)
    if g == 0.0:
        return 0.0
    g = max(min(g, 0.999), -0.999)
    return math.atanh(g)


def feed_forward(dim: int, mult: float) -> nn.Sequential:
    inner_dim = int(dim * mult)
    return nn.Sequential(
        nn.LayerNorm(dim),
        nn.Linear(dim, inner_dim, bias=False),
        nn.GELU(),
        nn.Linear(inner_dim, dim, bias=False),
    )


class MaskedCrossAttention(nn.Module):
    """Image tokens attend to text tokens (text as key/value)."""

    def __init__(
        self,
        dim: int,
        head_dim: int,
        num_heads: int,
        kv_dim: Optional[int] = None,
        normalize_kv: bool = False,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.num_heads = int(num_heads)
        self.inner_dim = self.head_dim * self.num_heads
        kv_dim = int(kv_dim) if kv_dim is not None else int(dim)

        self.norm = nn.LayerNorm(dim)
        # The query side is normalised but the key/value side is not, so an
        # unnormalised text projection leaks its magnitude straight into the
        # attention output.
        self.kv_norm = nn.LayerNorm(kv_dim) if normalize_kv else None
        self.to_q = nn.Linear(dim, self.inner_dim, bias=False)
        self.to_kv = nn.Linear(kv_dim, self.inner_dim * 2, bias=False)
        self.to_out = nn.Linear(self.inner_dim, dim, bias=False)

    def forward(
        self,
        image_feats: torch.Tensor,
        text_feats: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        text_feats = text_feats.to(dtype=image_feats.dtype)
        if self.kv_norm is not None:
            text_feats = self.kv_norm(text_feats)
        image_feats = self.norm(image_feats)

        # ``attn_mask`` is a boolean text-token mask of shape (B, T_k), True = keep.
        sdpa_mask = None
        if attn_mask is not None:
            sdpa_mask = attn_mask[:, None, None, :].to(torch.bool)  # (B, 1, 1, T_k)

        B, T_q, _ = image_feats.shape
        q = self.to_q(image_feats).reshape(B, T_q, self.num_heads, self.head_dim).permute(0, 2, 1, 3)

        T_k = text_feats.size(1)
        kv = self.to_kv(text_feats).reshape(B, T_k, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=sdpa_mask, dropout_p=0.0)
        out = out.transpose(1, 2).reshape(B, T_q, self.inner_dim)
        return self.to_out(out)


class GatedCrossAttention(nn.Module):
    """Flamingo-style tanh-gated cross-attention with identity initialisation."""

    def __init__(
        self,
        dim: int,
        ff_mult: float = 2.0,
        use_ffn: bool = False,
        head_dim: int = 64,
        num_heads: int = 12,
        kv_dim: Optional[int] = None,
        gate_init: float = 0.0,
        scale_match: bool = False,
        gate_max: float = 1.0,
    ) -> None:
        super().__init__()
        # Upper bound on the effective gate. Language injection is meant to nudge
        # a frozen backbone, but nothing in the training objective penalises a
        # gate that grows until it overwrites the visual features, so bound it
        # explicitly and keep SteerViT a perturbation rather than a takeover.
        self.gate_max = float(gate_max)
        # ``scale_match`` makes ``tanh(gate)`` an actual mixing fraction; see
        # ``_match_residual_scale``.
        self.scale_match = bool(scale_match)
        self.cross_attn = MaskedCrossAttention(
            dim, head_dim, num_heads, kv_dim=kv_dim, normalize_kv=self.scale_match
        )
        self.out_norm = nn.LayerNorm(dim) if self.scale_match else None
        # ``gate_init`` is the *target* effective gate at initialisation. We store
        # the raw pre-tanh parameter so that ``gate_max * tanh(raw)`` starts at
        # ``gate_init``. ``gate_init == 0`` recovers the original identity
        # initialisation; a small positive value (e.g. 0.1) forces the language
        # pathway to be exercised from step 0 so its gate can learn to open
        # instead of getting stuck near zero.
        self.attn_gate = nn.Parameter(torch.tensor([_atanh_gate(gate_init, self.gate_max)]))

        self.use_ffn = bool(use_ffn)
        if self.use_ffn:
            self.ff = feed_forward(dim, mult=ff_mult)
            self.ff_gate = nn.Parameter(torch.tensor([_atanh_gate(gate_init, self.gate_max)]))

    def effective_gates(self) -> tuple:
        attn = self.gate_max * self.attn_gate.tanh()
        ff = self.gate_max * self.ff_gate.tanh() if self.use_ffn else None
        return attn, ff

    def _match_residual_scale(self, delta: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Rescale ``delta`` to the per-token RMS of the residual stream ``x``.

        The host backbone's residual stream grows by orders of magnitude with
        depth while the text-derived value vectors do not, so without this the
        same ``tanh(gate)`` injects a wildly different relative amount at every
        injection site, and even a gate of 0.02 can overwrite the features.
        """
        delta = self.out_norm(delta)
        rms = x.detach().float().pow(2).mean(dim=-1, keepdim=True).sqrt()
        return delta * rms.to(delta.dtype)

    def forward(
        self,
        x: torch.Tensor,
        text_feats: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        attn_gate, ff_gate = self.effective_gates()
        delta = self.cross_attn(x, text_feats, attn_mask=attn_mask)
        if self.scale_match:
            delta = self._match_residual_scale(delta, x)
        x = x + attn_gate * delta
        if self.use_ffn:
            x = x + ff_gate * self.ff(x)
        return x


class Connector(nn.Module):
    """Project text-encoder features into the visual embedding space."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim, bias=True),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for m in self.mlp:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.mlp(x)
