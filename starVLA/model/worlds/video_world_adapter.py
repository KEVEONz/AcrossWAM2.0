"""Map provider-independent video-world tokens into the WAM action interface."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .contracts import WorldPrediction


class VideoWorldTokenAdapter(nn.Module):
    """Aggregate future samples and produce fixed ``[B,Nw,Dw]`` tokens.

    This is the only representation-level dependency the future WAM2 action
    core needs. VAM1-DiT and VAM2 may use different VAEs/DiTs as long as their
    canonical token dimension matches the configured ``input_dim``.
    """

    def __init__(self, input_dim: int, world_dim: int = 512, num_world_tokens: int = 64) -> None:
        super().__init__()
        if min(input_dim, world_dim, num_world_tokens) < 1:
            raise ValueError("adapter dimensions must be positive")
        self.input_dim = int(input_dim)
        self.world_dim = int(world_dim)
        self.num_world_tokens = int(num_world_tokens)
        self.projector = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, world_dim),
            nn.GELU(),
            nn.Linear(world_dim, world_dim),
        )

    def forward(self, prediction: WorldPrediction) -> tuple[torch.Tensor, torch.Tensor]:
        prediction.validate()
        tokens = prediction.canonical_video_tokens
        if tokens.shape[-1] != self.input_dim:
            raise ValueError(
                f"canonical dim mismatch: configured {self.input_dim}, got {tokens.shape[-1]}"
            )
        # Mean aggregation is the non-oracle default. Risk-aware aggregation
        # can be added later using inference-available calibrated weights.
        tokens = tokens.mean(dim=1)
        tokens = self.projector(tokens)
        tokens = F.adaptive_avg_pool1d(
            tokens.transpose(1, 2), self.num_world_tokens
        ).transpose(1, 2)
        mask = torch.ones(
            tokens.shape[:2], dtype=torch.bool, device=tokens.device
        )
        return tokens, mask

