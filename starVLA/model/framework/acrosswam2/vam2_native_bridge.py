"""WAM-owned v0.1 fixture bridge for the reported VAM2 native schema.

This module does not import VAM2 code or run its model. The mapping names are
provisional until the colleague's real schema/serialization fixture is supplied.
Robot state/action/value never enter the outgoing VAM context payload.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch
from torch import Tensor


WAM_SCHEMA = "across-wam/2.0-native-v0.1"
FIXTURE_SCHEMA = "vam2-reported-fixture/0.1"


def _shape(name: str, tensor: Tensor, rank: int) -> None:
    if not isinstance(tensor, Tensor) or tensor.ndim != rank:
        raise ValueError(f"{name} must be a rank-{rank} tensor")


@dataclass(frozen=True)
class WAMInput:
    episode_id: str
    segment_id: str
    observation_time_s: float
    context_video: Tensor  # [B,V,T,3,H,W], never includes a GT future frame
    context_valid_mask: Tensor  # [B,V,T]
    context_times_s: Tensor  # [B,V,T], absolute episode time
    camera_ids: tuple[int, ...]
    instructions: tuple[str, ...]
    target_times_s: Tensor  # [B,T_future], absolute episode time
    attention_mode: str = "causal"
    task_profile: str = "robot_prediction"
    state: Tensor | None = None  # WAM-only; excluded from VAM payload
    actions: Tensor | None = None  # WAM-only; excluded from VAM payload
    schema_version: str = WAM_SCHEMA

    def validate(self) -> None:
        if self.schema_version != WAM_SCHEMA:
            raise ValueError("unsupported WAMInput schema")
        if not self.episode_id or not self.segment_id:
            raise ValueError("episode/segment identity required")
        if not isinstance(self.observation_time_s, (int, float)) or not torch.isfinite(torch.tensor(self.observation_time_s)):
            raise ValueError("observation time must be finite")
        _shape("context_video", self.context_video, 6)
        batch, views, frames, channels, height, width = self.context_video.shape
        if min(batch, views, frames, height, width) <= 0 or channels != 3:
            raise ValueError("context_video must have non-empty [B,V,T,3,H,W] shape")
        if self.context_video.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            raise TypeError("context_video must be floating point")
        if not torch.isfinite(self.context_video).all():
            raise ValueError("context_video contains nonfinite values")
        _shape("context_valid_mask", self.context_valid_mask, 3)
        _shape("context_times_s", self.context_times_s, 3)
        if self.context_valid_mask.shape != (batch, views, frames) or self.context_times_s.shape != (batch, views, frames):
            raise ValueError("context mask/time must match video [B,V,T]")
        if self.context_valid_mask.dtype != torch.bool:
            raise TypeError("context_valid_mask must be bool")
        if len(self.camera_ids) != views or len(set(self.camera_ids)) != views:
            raise ValueError("camera IDs must uniquely identify every view")
        if len(self.instructions) != batch or any(not text for text in self.instructions):
            raise ValueError("one non-empty instruction per batch item is required")
        if not torch.isfinite(self.context_times_s).all():
            raise ValueError("context times must be finite")
        if torch.any(self.context_valid_mask & (self.context_times_s > self.observation_time_s)):
            raise ValueError("GT future leaked into context")
        if frames > 1 and torch.any(self.context_valid_mask[:, :, 1:] & self.context_valid_mask[:, :, :-1]
                                     & (self.context_times_s[:, :, 1:] < self.context_times_s[:, :, :-1])):
            raise ValueError("context times must be non-decreasing within each view")
        _shape("target_times_s", self.target_times_s, 2)
        if self.target_times_s.shape[0] != batch or self.target_times_s.shape[1] == 0:
            raise ValueError("target times must be non-empty [B,T_future]")
        if not torch.isfinite(self.target_times_s).all() or torch.any(self.target_times_s <= self.observation_time_s):
            raise ValueError("target times must be finite and strictly future")
        if self.target_times_s.shape[1] > 1 and torch.any(self.target_times_s[:, 1:] <= self.target_times_s[:, :-1]):
            raise ValueError("target times must strictly increase")
        if self.attention_mode not in {"causal", "block_causal"}:
            raise ValueError("unsupported fixture attention mode")


@dataclass(frozen=True)
class AMSTOutput:
    tokens: Tensor  # [B,T,N,D]
    valid_mask: Tensor  # [B,T,N]
    confidence: Tensor  # [B,T,N]
    type_ids: Tensor  # [B,T,N]

    def validate(self, batch: int, times: int) -> None:
        _shape("AMST tokens", self.tokens, 4)
        if self.tokens.shape[:2] != (batch, times) or min(self.tokens.shape[2:]) <= 0:
            raise ValueError("AMST batch/time/token/width mismatch")
        expected = self.tokens.shape[:3]
        for name, tensor in (("AMST mask", self.valid_mask), ("AMST confidence", self.confidence),
                             ("AMST type IDs", self.type_ids)):
            _shape(name, tensor, 3)
            if tensor.shape != expected:
                raise ValueError(f"{name} shape mismatch")
        if self.valid_mask.dtype != torch.bool or self.type_ids.dtype != torch.long:
            raise TypeError("AMST mask/type IDs must be bool/int64")
        if not torch.isfinite(self.tokens).all() or not torch.isfinite(self.confidence).all():
            raise ValueError("AMST tokens/confidence must be finite")
        if torch.any((self.confidence < 0) | (self.confidence > 1)):
            raise ValueError("AMST confidence must be in [0,1]")
        if torch.any(self.confidence[~self.valid_mask] != 0):
            raise ValueError("invalid AMST tokens must have zero confidence")


@dataclass(frozen=True)
class WAMOutput:
    episode_id: str
    segment_id: str
    target_times_s: Tensor  # [B,T]
    video_valid_mask: Tensor  # [B,T]
    video_latents: Tensor | None = None  # [B,48,T,H,W], VAM2 reported layout
    rgb_video: Tensor | None = None  # [B,T,3,H,W]
    feature_taps: Mapping[str, Tensor] = field(default_factory=dict)
    predicted_amst: AMSTOutput | None = None
    streaming_state: Any = None  # opaque; never reused across episodes without reset
    metadata: Mapping[str, Any] = field(default_factory=dict)
    schema_version: str = WAM_SCHEMA

    def validate_for(self, request: WAMInput) -> None:
        request.validate()
        if self.schema_version != WAM_SCHEMA or (self.episode_id, self.segment_id) != (request.episode_id, request.segment_id):
            raise ValueError("stale or incompatible WAMOutput identity")
        if not isinstance(self.target_times_s, Tensor) or not torch.equal(self.target_times_s, request.target_times_s):
            raise ValueError("output target times differ from request")
        batch, times = request.target_times_s.shape
        _shape("video_valid_mask", self.video_valid_mask, 2)
        if self.video_valid_mask.shape != (batch, times) or self.video_valid_mask.dtype != torch.bool:
            raise ValueError("video_valid_mask must be bool [B,T]")
        if not (self.video_latents is not None or self.rgb_video is not None or self.feature_taps or self.predicted_amst):
            raise ValueError("empty VAM output")
        if self.video_latents is not None:
            _shape("video_latents", self.video_latents, 5)
            if self.video_latents.shape[:3] != (batch, 48, times) or min(self.video_latents.shape[3:]) <= 0:
                raise ValueError("video_latents must be [B,48,T,H,W]")
            if not torch.isfinite(self.video_latents).all():
                raise ValueError("video_latents contain nonfinite values")
        if self.rgb_video is not None:
            _shape("rgb_video", self.rgb_video, 5)
            if self.rgb_video.shape[:3] != (batch, times, 3):
                raise ValueError("rgb_video must be [B,T,3,H,W]")
            if not torch.isfinite(self.rgb_video).all():
                raise ValueError("rgb_video contains nonfinite values")
        for name, tensor in self.feature_taps.items():
            if not name or not isinstance(tensor, Tensor) or tensor.shape[0] != batch or not torch.isfinite(tensor).all():
                raise ValueError("feature tap name/batch/finite contract failed")
        if self.predicted_amst is not None:
            self.predicted_amst.validate(batch, times)


def to_vam_fixture(request: WAMInput) -> dict[str, Any]:
    """Export only VAM-facing context fields; excludes WAM robot state/actions."""
    request.validate()
    return {
        "schema_version": FIXTURE_SCHEMA,
        "episode_id": request.episode_id,
        "segment_id": request.segment_id,
        "observation_time_s": request.observation_time_s,
        "context_video": request.context_video,
        "context_valid_mask": request.context_valid_mask,
        "context_times_s": request.context_times_s,
        "camera_ids": request.camera_ids,
        "text": request.instructions,
        "target_times_s": request.target_times_s,
        "attention_mode": request.attention_mode,
        "task_profile": request.task_profile,
    }


def from_vam_fixture(payload: Mapping[str, Any], request: WAMInput) -> WAMOutput:
    """Parse a provisional fixture, not a claim of native VAM2 runtime support."""
    if payload.get("schema_version") != FIXTURE_SCHEMA:
        raise ValueError("unsupported VAM fixture schema")
    amst_payload = payload.get("predicted_amst")
    if amst_payload is not None and not isinstance(amst_payload, Mapping):
        raise ValueError("predicted_amst must be a mapping")
    amst = AMSTOutput(**amst_payload) if amst_payload is not None else None
    output = WAMOutput(
        episode_id=payload["episode_id"],
        segment_id=payload["segment_id"],
        target_times_s=payload["target_times_s"],
        video_valid_mask=payload["video_valid_mask"],
        video_latents=payload.get("video_latents"),
        rgb_video=payload.get("rgb_video"),
        feature_taps=payload.get("feature_taps", {}),
        predicted_amst=amst,
        streaming_state=payload.get("streaming_state"),
        metadata=payload.get("metadata", {}),
    )
    output.validate_for(request)
    return output


__all__ = ["AMSTOutput", "FIXTURE_SCHEMA", "WAMInput", "WAMOutput", "WAM_SCHEMA", "from_vam_fixture", "to_vam_fixture"]
