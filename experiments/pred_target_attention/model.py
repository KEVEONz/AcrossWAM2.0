"""A small horizon-conditioned latent dynamics predictor.

It plays the role of ``model(current, horizon)`` in the paper's loss functions:
given the DINOv3 patch-token latent of the current frame and a prediction
horizon, it outputs a per-token tensor of the same shape.  Depending on the
training variant this output is interpreted either as the absolute next latent
(``direct``) or as a residual/delta that is added to the input (``flow`` and
``residual``).

The self-attention weights of every block are cached on each forward pass so we
can visualise where the model attends when it predicts the future.
"""

from __future__ import annotations

import math
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F

import common as C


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
        self.attn: torch.Tensor | None = None  # cached [B, heads, N, N]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, Dm = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.n_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]        # [B, heads, N, hd]
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        self.attn = attn.detach()
        out = attn @ v                          # [B, heads, N, hd]
        out = out.transpose(1, 2).reshape(B, N, Dm)
        return self.drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, dim: int, n_heads: int, mlp_ratio: float, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, n_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class LatentDynamicsPredictor(nn.Module):
    def __init__(self, cfg: C.ExpConfig, feature_dim: int = C.FEATURE_DIM,
                 num_tokens: int = C.NUM_PATCH_TOKENS):
        super().__init__()
        self.cfg = cfg
        self.num_tokens = num_tokens
        d = cfg.d_model
        self.in_proj = nn.Linear(feature_dim, d)
        self.pos_embed = nn.Parameter(torch.zeros(1, num_tokens, d))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.horizon_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList(
            [Block(d, cfg.n_heads, cfg.mlp_ratio, cfg.dropout) for _ in range(cfg.n_layers)]
        )
        self.norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, feature_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, tokens: torch.Tensor, horizon: torch.Tensor) -> torch.Tensor:
        # tokens: [B, K, feature_dim]; horizon: [B] (integer step count)
        x = self.in_proj(tokens) + self.pos_embed
        h_norm = horizon.float().view(-1, 1) / float(self.cfg.max_horizon)
        h = self.horizon_mlp(h_norm).unsqueeze(1)
        x = x + h
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.out_proj(x)

    # ------------------------------------------------------------------
    # attention read-out
    # ------------------------------------------------------------------
    def collect_attentions(self) -> List[torch.Tensor]:
        return [blk.attn.attn for blk in self.blocks]

    @torch.no_grad()
    def attention_rollout(self, tokens: torch.Tensor, horizon: torch.Tensor) -> torch.Tensor:
        """Return a per-token importance map [B, K] via attention rollout.

        Rollout (Abnar & Zuidema, 2020): recursively multiply the per-layer
        head-averaged attention (with a residual identity term) and read off how
        much attention each key token receives, averaged over query tokens.
        """
        self.eval()
        _ = self.forward(tokens, horizon)
        attns = self.collect_attentions()          # list of [B, heads, N, N]
        B, _, N, _ = attns[0].shape
        eye = torch.eye(N, device=attns[0].device).unsqueeze(0)
        roll = eye.clone()
        for a in attns:
            a = a.mean(dim=1)                        # [B, N, N] head-average
            a = a + eye
            a = a / a.sum(dim=-1, keepdim=True)
            roll = a @ roll
        # attention received per key token, averaged over query tokens
        received = roll.mean(dim=1)                  # [B, N]
        return received
