"""A horizon-conditioned latent dynamics predictor with SteerViT-style
language steering.

The backbone is the same small Transformer as ``pred_target_attention`` (so the
prediction-target comparison is apples-to-apples), but after every block we
insert a **gated cross-attention** to the frozen text tokens of the task
instruction -- exactly the SteerViT mechanism: a zero-initialised ``tanh`` gate
means the model starts as the *unconditioned* predictor and only gradually lets
language steer where it looks.

We cache, per forward pass:
  * block self-attention        -> attention rollout (where the predictor looks),
  * gated cross-attention output norm per patch -> the *steering map* (how much
    the instruction re-writes each patch, the world-model analogue of SteerViT's
    prompt-conditioned attention heatmap).
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C


# ---------------------------------------------------------------------------
# self-attention (same as pred_target_attention, caches attention)
# ---------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.attn: Optional[torch.Tensor] = None
        self.need_attn = False   # only materialise/cache the map when reading attention

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, Dm = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if self.need_attn:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            self.attn = attn.detach()
            out = attn @ v
        else:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(B, N, Dm)
        return self.drop(self.proj(out))


# ---------------------------------------------------------------------------
# SteerViT-style gated cross-attention (image patches attend to text tokens)
# ---------------------------------------------------------------------------
class GatedCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, head_dim: int, mlp_ratio: float = 4.0,
                 gate_init: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner = num_heads * head_dim
        self.norm = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, self.inner, bias=False)
        self.to_kv = nn.Linear(dim, self.inner * 2, bias=False)
        self.to_out = nn.Linear(self.inner, dim, bias=False)
        self.attn_gate = nn.Parameter(torch.tensor([float(gate_init)]))   # tanh gate

        hidden = int(dim * mlp_ratio)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim), nn.Linear(dim, hidden, bias=False),
            nn.GELU(), nn.Linear(hidden, dim, bias=False),
        )
        self.ff_gate = nn.Parameter(torch.tensor([float(gate_init)]))

        self.gate_factor = 1.0                 # inference-time scaling (set_gate_factor)
        self.need_attn = False                 # cache attn_map only when reading it
        self.steer_norm: Optional[torch.Tensor] = None   # [B,N] per-patch update magnitude
        self.attn_map: Optional[torch.Tensor] = None     # [B,heads,N,L]

    def forward(self, x: torch.Tensor, text_feats: torch.Tensor,
                text_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, N, _ = x.shape
        h = self.norm(x)
        q = self.to_q(h).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        L = text_feats.size(1)
        kv = self.to_kv(text_feats).reshape(B, L, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]
        keep = text_mask[:, None, None, :] if text_mask is not None else None  # [B,1,1,L]

        if self.need_attn:
            scale = 1.0 / math.sqrt(self.head_dim)
            attn = (q * scale) @ k.transpose(-2, -1)          # [B,heads,N,L]
            if keep is not None:
                attn = attn.masked_fill(~keep, torch.finfo(attn.dtype).min)
            attn = attn.softmax(dim=-1)
            self.attn_map = attn.detach()
            out = attn @ v
        else:
            out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=keep)
        out = out.transpose(1, 2).reshape(B, N, self.inner)
        upd = self.to_out(out)                                # cross-attn update

        gate = self.attn_gate.tanh() * self.gate_factor
        self.steer_norm = (gate * upd).detach().norm(dim=-1)  # [B,N]
        x = x + gate * upd

        ff_gate = self.ff_gate.tanh() * self.gate_factor
        x = x + ff_gate * self.ff(x)
        return x


class Block(nn.Module):
    def __init__(self, cfg: C.ExpConfig):
        super().__init__()
        d = cfg.d_model
        self.norm1 = nn.LayerNorm(d)
        self.attn = MultiHeadSelfAttention(d, cfg.n_heads, cfg.dropout)
        self.norm2 = nn.LayerNorm(d)
        hidden = int(d * cfg.mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(hidden, d), nn.Dropout(cfg.dropout),
        )
        self.gated_cross_attn = GatedCrossAttention(
            d, cfg.xattn_heads, cfg.xattn_head_dim, cfg.mlp_ratio,
            gate_init=getattr(cfg, "gate_init", 0.0))

    def forward(self, x, text_feats, text_mask):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        if text_feats is not None:
            x = self.gated_cross_attn(x, text_feats, text_mask)
        return x


class SteerableLatentDynamicsPredictor(nn.Module):
    def __init__(self, cfg: C.ExpConfig, feature_dim: int = C.FEATURE_DIM,
                 num_tokens: int = C.NUM_PATCH_TOKENS, text_dim: int = C.TEXT_DIM):
        super().__init__()
        self.cfg = cfg
        self.num_tokens = num_tokens
        d = cfg.d_model
        self.in_proj = nn.Linear(feature_dim, d)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.horizon_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        # SteerViT-style text->model connector (frozen text dim -> d_model)
        self.text_connector = nn.Sequential(
            nn.Linear(text_dim, text_dim), nn.ReLU(), nn.Linear(text_dim, d),
        )
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, feature_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, tokens: torch.Tensor, horizon: torch.Tensor,
                text_feats: Optional[torch.Tensor] = None,
                text_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.in_proj(tokens) + self.pos_embed
        h_norm = horizon.float().view(-1, 1) / float(self.cfg.max_horizon)
        x = x + self.horizon_mlp(h_norm).unsqueeze(1)
        tf = self.text_connector(text_feats) if text_feats is not None else None
        for blk in self.blocks:
            x = blk(x, tf, text_mask)
        x = self.norm(x)
        return self.out_proj(x)

    # ------------------------------------------------------------------
    def set_gate_factor(self, factor: float) -> None:
        for blk in self.blocks:
            blk.gated_cross_attn.gate_factor = float(factor)

    def collect_self_attentions(self) -> List[torch.Tensor]:
        return [blk.attn.attn for blk in self.blocks]

    def collect_steer_maps(self) -> List[torch.Tensor]:
        return [blk.gated_cross_attn.steer_norm for blk in self.blocks]

    def set_need_attn(self, flag: bool) -> None:
        for blk in self.blocks:
            blk.attn.need_attn = flag
            blk.gated_cross_attn.need_attn = flag

    @torch.no_grad()
    def attention_rollout(self, tokens, horizon, text_feats=None, text_mask=None) -> torch.Tensor:
        """Per-token importance [B,N] via self-attention rollout (Abnar & Zuidema)."""
        self.eval()
        self.set_need_attn(True)
        _ = self.forward(tokens, horizon, text_feats, text_mask)
        attns = self.collect_self_attentions()
        B, _, N, _ = attns[0].shape
        eye = torch.eye(N, device=attns[0].device).unsqueeze(0)
        roll = eye.clone()
        for a in attns:
            a = a.mean(dim=1) + eye
            a = a / a.sum(dim=-1, keepdim=True)
            roll = a @ roll
        self.set_need_attn(False)
        return roll.mean(dim=1)

    @torch.no_grad()
    def steering_map(self, tokens, horizon, text_feats, text_mask) -> torch.Tensor:
        """Per-patch text-steering magnitude [B,N]: how strongly the instruction
        re-writes each patch, summed over layers (SteerViT-style prompt heatmap)."""
        self.eval()
        _ = self.forward(tokens, horizon, text_feats, text_mask)
        maps = self.collect_steer_maps()
        return torch.stack(maps, 0).sum(0)      # [B,N]
