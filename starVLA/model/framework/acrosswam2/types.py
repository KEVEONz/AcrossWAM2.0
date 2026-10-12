from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal, Sequence, TypedDict
from typing_extensions import NotRequired, Required

import numpy as np
import torch
from torch import Tensor


CONTEXT_DIM = 512


def _require_shape(name: str, tensor: Tensor, expected: tuple[int | None, ...]) -> None:
    if tensor.ndim != len(expected):
        raise ValueError(f"{name} must have rank {len(expected)}, got {tuple(tensor.shape)}")
    for axis, (actual, wanted) in enumerate(zip(tensor.shape, expected)):
        if wanted is not None and actual != wanted:
            raise ValueError(f"{name} axis {axis} must be {wanted}, got {actual}")


def _move_tensor(tensor: Tensor, device: torch.device | str, dtype: torch.dtype | None) -> Tensor:
    if tensor.is_floating_point() and dtype is not None:
        return tensor.to(device=device, dtype=dtype)
    return tensor.to(device=device)


@dataclass(frozen=True)
class NativeTokenBatch:
    tokens: Tensor
    valid_mask: Tensor
    token_type_ids: Tensor
    camera_ids: Tensor
    token_times_s: Tensor

    def validate(self) -> None:
        _require_shape("tokens", self.tokens, (None, None, None))
        batch, length, _ = self.tokens.shape
        for name, value in (
            ("valid_mask", self.valid_mask),
            ("token_type_ids", self.token_type_ids),
            ("camera_ids", self.camera_ids),
            ("token_times_s", self.token_times_s),
        ):
            _require_shape(name, value, (batch, length))
        if self.valid_mask.dtype is not torch.bool:
            raise TypeError("valid_mask must be bool")
        if self.token_type_ids.dtype != torch.long or self.camera_ids.dtype != torch.long:
            raise TypeError("token_type_ids and camera_ids must be int64")
        if not torch.isfinite(self.tokens).all() or not torch.isfinite(self.token_times_s).all():
            raise ValueError("native tokens and times must be finite")


@dataclass(frozen=True)
class PolicyContext:
    tokens: Tensor
    valid_mask: Tensor
    language_mask: Tensor
    camera_ids: Tensor
    token_times_s: Tensor
    family: str
    adapter_version: str

    def validate(self) -> None:
        _require_shape("tokens", self.tokens, (None, None, CONTEXT_DIM))
        batch, length, _ = self.tokens.shape
        for name, value in (
            ("valid_mask", self.valid_mask),
            ("language_mask", self.language_mask),
            ("camera_ids", self.camera_ids),
            ("token_times_s", self.token_times_s),
        ):
            _require_shape(name, value, (batch, length))
        if self.valid_mask.dtype is not torch.bool or self.language_mask.dtype is not torch.bool:
            raise TypeError("valid_mask and language_mask must be bool")
        if self.camera_ids.dtype != torch.long:
            raise TypeError("camera_ids must be int64")
        if torch.any(self.language_mask & ~self.valid_mask):
            raise ValueError("language_mask must be a subset of valid_mask")
        if not self.family or not self.adapter_version:
            raise ValueError("family and adapter_version must be non-empty")
        if not torch.isfinite(self.tokens).all() or not torch.isfinite(self.token_times_s).all():
            raise ValueError("PolicyContext contains non-finite values")

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "PolicyContext":
        return replace(
            self,
            tokens=_move_tensor(self.tokens, device, dtype),
            valid_mask=self.valid_mask.to(device=device),
            language_mask=self.language_mask.to(device=device),
            camera_ids=self.camera_ids.to(device=device),
            token_times_s=_move_tensor(self.token_times_s, device, dtype),
        )


@dataclass(frozen=True)
class FutureTarget:
    tokens: Tensor
    valid_mask: Tensor
    target_times_s: Tensor
    current_anchor: Tensor

    def validate(self) -> None:
        _require_shape("tokens", self.tokens, (None, None, None, CONTEXT_DIM))
        batch, targets, slots, _ = self.tokens.shape
        _require_shape("valid_mask", self.valid_mask, (batch, targets, slots))
        _require_shape("target_times_s", self.target_times_s, (batch, targets))
        _require_shape("current_anchor", self.current_anchor, (batch, targets, slots, CONTEXT_DIM))
        if self.valid_mask.dtype is not torch.bool:
            raise TypeError("valid_mask must be bool")
        if torch.any(self.target_times_s <= 0):
            raise ValueError("target_times_s must be strictly positive")
        if targets > 1 and torch.any(self.target_times_s[:, 1:] <= self.target_times_s[:, :-1]):
            raise ValueError("target_times_s must be strictly increasing")
        if not torch.isfinite(self.tokens).all() or not torch.isfinite(self.current_anchor).all():
            raise ValueError("FutureTarget contains non-finite values")

    def to(
        self,
        device: torch.device | str,
        dtype: torch.dtype | None = None,
    ) -> "FutureTarget":
        return replace(
            self,
            tokens=_move_tensor(self.tokens, device, dtype),
            valid_mask=self.valid_mask.to(device=device),
            target_times_s=_move_tensor(self.target_times_s, device, dtype),
            current_anchor=_move_tensor(self.current_anchor, device, dtype),
        )


@dataclass(frozen=True)
class WorldPrediction:
    future_tokens: Tensor | None
    residual_tokens: Tensor | None
    predicted_anchor: Tensor | None
    valid_mask: Tensor
    target_times_s: Tensor
    mode: Literal["none", "direct", "residual"]

    def validate(self) -> None:
        if self.mode == "none":
            if self.future_tokens is not None or self.residual_tokens is not None or self.predicted_anchor is not None:
                raise ValueError("none mode must not fabricate future, residual, or anchor tokens")
            return
        if self.future_tokens is None:
            raise ValueError(f"{self.mode} mode requires future_tokens")
        _require_shape("future_tokens", self.future_tokens, (None, None, None, CONTEXT_DIM))
        batch, targets, slots, _ = self.future_tokens.shape
        _require_shape("valid_mask", self.valid_mask, (batch, targets, slots))
        _require_shape("target_times_s", self.target_times_s, (batch, targets))
        if self.predicted_anchor is None:
            raise ValueError(f"{self.mode} mode requires predicted_anchor")
        _require_shape("predicted_anchor", self.predicted_anchor, (batch, targets, slots, CONTEXT_DIM))
        if self.mode == "residual":
            if self.residual_tokens is None:
                raise ValueError("residual mode requires residual_tokens")
            _require_shape("residual_tokens", self.residual_tokens, self.future_tokens.shape)


@dataclass(frozen=True)
class ActionCondition:
    tokens: Tensor
    valid_mask: Tensor
    language_mask: Tensor
    world_gate: Tensor

    def validate(self) -> None:
        _require_shape("tokens", self.tokens, (None, None, CONTEXT_DIM))
        batch, length, _ = self.tokens.shape
        _require_shape("valid_mask", self.valid_mask, (batch, length))
        _require_shape("language_mask", self.language_mask, (batch, length))
        if self.valid_mask.dtype is not torch.bool or self.language_mask.dtype is not torch.bool:
            raise TypeError("valid_mask and language_mask must be bool")
        if torch.any(self.language_mask & ~self.valid_mask):
            raise ValueError("language_mask must be a subset of valid_mask")
        if self.world_gate.numel() not in {1, batch}:
            raise ValueError("world_gate must be scalar or batch-sized")


class AcrossWAM2InferExample(TypedDict, total=False):
    primary_image: Required[Sequence[np.ndarray]]
    lang: Required[str]
    embodiment_id: Required[int]
    action_hz: Required[float]
    state: NotRequired[np.ndarray | Tensor | Sequence[float]]
    state_mask: NotRequired[np.ndarray | Tensor | Sequence[float]]
    wrist_image: NotRequired[Sequence[np.ndarray]]


class AcrossWAM2TrainBatch(TypedDict, total=False):
    pixel_values: Required[Tensor]
    input_ids: Required[Tensor]
    attention_mask: Required[Tensor]
    primary_video: Required[Tensor]
    video_valid_mask: Required[Tensor]
    video_times_s: Required[Tensor]
    instructions: Required[list[str]]
    camera_ids: Required[Tensor]
    state: Required[Tensor]
    state_mask: Required[Tensor]
    embodiment_id: Required[Tensor]
    action_hz: Required[Tensor]
    actions: Required[Tensor]
    actions_mask: Required[Tensor]
    image_grid_thw: NotRequired[Tensor | None]
    target_sizes: NotRequired[Tensor | None]
    token_type_ids: NotRequired[Tensor]
    negative_input_ids: NotRequired[Tensor]
    negative_attention_mask: NotRequired[Tensor]
    negative_instructions: NotRequired[list[str]]
    language_rank_mask: NotRequired[Tensor]


def validate_train_batch(batch: AcrossWAM2TrainBatch) -> None:
    primary_video = batch["primary_video"]
    _require_shape("primary_video", primary_video, (None, None, 3, None, None))
    batch_size, frames = primary_video.shape[:2]
    _require_shape("video_valid_mask", batch["video_valid_mask"], (batch_size, frames))
    _require_shape("video_times_s", batch["video_times_s"], (batch_size, frames))
    _require_shape("actions", batch["actions"], (batch_size, None, None))
    _require_shape("actions_mask", batch["actions_mask"], batch["actions"].shape)
    if len(batch["instructions"]) != batch_size:
        raise ValueError("instructions length must match batch size")
    if batch["video_valid_mask"].dtype is not torch.bool or batch["actions_mask"].dtype is not torch.bool:
        raise TypeError("video_valid_mask and actions_mask must be bool")
    if torch.any(batch["video_times_s"][:, 1:] < batch["video_times_s"][:, :-1]):
        raise ValueError("video_times_s must be non-decreasing")
    negative_keys = {
        "negative_input_ids",
        "negative_attention_mask",
        "negative_instructions",
        "language_rank_mask",
    }
    present = negative_keys.intersection(batch)
    if present and present != negative_keys:
        raise ValueError(f"hard-negative batch is incomplete; present keys={sorted(present)}")
    if present:
        negative_ids = batch["negative_input_ids"]
        negative_attention = batch["negative_attention_mask"]
        _require_shape("negative_input_ids", negative_ids, (batch_size, None))
        _require_shape("negative_attention_mask", negative_attention, negative_ids.shape)
        _require_shape("language_rank_mask", batch["language_rank_mask"], (batch_size,))
        if batch["language_rank_mask"].dtype is not torch.bool:
            raise TypeError("language_rank_mask must be bool")
        if len(batch["negative_instructions"]) != batch_size:
            raise ValueError("negative_instructions length must match batch size")


__all__ = [
    "CONTEXT_DIM",
    "ActionCondition",
    "AcrossWAM2InferExample",
    "AcrossWAM2TrainBatch",
    "FutureTarget",
    "NativeTokenBatch",
    "PolicyContext",
    "WorldPrediction",
    "validate_train_batch",
]
