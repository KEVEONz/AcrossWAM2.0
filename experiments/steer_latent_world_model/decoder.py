"""A small latent -> RGB decoder so we can *see* predicted latents.

DINOv3 is frozen and non-invertible, so to visualise a latent rollout we train a
lightweight decoder that maps the 14x14x768 patch grid back to a 224x224 image.
It is only a visual aid (coarse but faithful to object layout / motion); the world
model never sees pixels.
"""

from __future__ import annotations

import torch
import torch.nn as nn

import common as C


class _Up(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(cin, cout, 3, padding=1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1),
            nn.GroupNorm(8, cout),
            nn.GELU(),
        )

    def forward(self, x):
        return self.body(x)


class LatentDecoder(nn.Module):
    """[B,196,768] patch tokens -> [B,3,224,224] RGB in [0,1]."""

    def __init__(self, feature_dim: int = C.FEATURE_DIM, grid: int = 14):
        super().__init__()
        self.grid = grid
        self.proj = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, 512),
        )
        self.ups = nn.ModuleList([
            _Up(512, 256),   # 14 -> 28
            _Up(256, 128),   # 28 -> 56
            _Up(128, 64),    # 56 -> 112
            _Up(64, 32),     # 112 -> 224
        ])
        self.head = nn.Conv2d(32, 3, 3, padding=1)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, N, D = tokens.shape
        x = self.proj(tokens)
        x = x.transpose(1, 2).reshape(B, -1, self.grid, self.grid)
        for up in self.ups:
            x = up(x)
        return torch.sigmoid(self.head(x))
