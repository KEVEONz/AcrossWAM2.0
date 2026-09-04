"""AcrossWAM-side canonical video-world contracts.

Keep this module independent from AcrossVAM and large model dependencies. The
same serialized envelope can be produced by VAM1-DiT and the future VAM2.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping, Optional

import torch


SCHEMA_VERSION = "across-world/2.0"


class GenerationTaskProfile(str, Enum):
    TEXT_TO_VIDEO = "text_to_video"
    IMAGE_TO_VIDEO = "image_to_video"
    REFERENCE_CONTINUATION = "reference_continuation"
    ROBOT_VIDEO_PREDICTION = "robot_video_prediction"


@dataclass(frozen=True)
class WorldRequest:
    task_profile: GenerationTaskProfile = GenerationTaskProfile.ROBOT_VIDEO_PREDICTION
    num_samples: int = 1
    return_video_latents: bool = False
    return_rgb: bool = False
    return_motion_structure: bool = False
    seed: Optional[int] = None

    def validate(self) -> None:
        if self.num_samples < 1:
            raise ValueError("num_samples must be positive")


@dataclass(frozen=True)
class WorldProviderCapabilities:
    provider_name: str
    schema_versions: tuple[str, ...] = (SCHEMA_VERSION,)
    task_profiles: tuple[GenerationTaskProfile, ...] = (
        GenerationTaskProfile.ROBOT_VIDEO_PREDICTION,
    )
    supports_multisample: bool = True
    supports_video_latents: bool = True
    supports_rgb: bool = False
    supports_motion_structure: bool = False
    supports_action_condition: bool = False
    supports_state_condition: bool = False


@dataclass
class WorldPrediction:
    canonical_video_tokens: torch.Tensor
    provider_name: str
    schema_version: str = SCHEMA_VERSION
    video_latents: Optional[torch.Tensor] = None
    rendered_frames: Optional[torch.Tensor] = None
    motion_structure: Mapping[str, torch.Tensor] = field(default_factory=dict)
    context_timestamps: Optional[torch.Tensor] = None
    target_timestamps: Optional[torch.Tensor] = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def validate(self) -> None:
        tokens = self.canonical_video_tokens
        if self.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported schema version: {self.schema_version}")
        if tokens.ndim != 4 or min(tokens.shape) < 1:
            raise ValueError("canonical_video_tokens must be non-empty [B,S,N,D]")
        if not tokens.is_floating_point() or not torch.isfinite(tokens).all():
            raise ValueError("canonical_video_tokens must be finite floating point")
        if self.video_latents is not None:
            if self.video_latents.ndim != 6 or self.video_latents.shape[:2] != tokens.shape[:2]:
                raise ValueError("video_latents must be [B,S,T,C,H,W] with matching B,S")

