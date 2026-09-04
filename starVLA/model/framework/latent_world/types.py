from __future__ import annotations

from typing import Optional, Sequence, Union

import numpy as np
import torch
from typing_extensions import NotRequired, Required, TypedDict

TensorLike2D = Union[torch.Tensor, np.ndarray, Sequence[float], Sequence[Sequence[float]]]
FrameArray = np.ndarray
ImageViews = Sequence[FrameArray]
VideoViews = Sequence[Sequence[FrameArray]]


class LatentWorldPolicyTrainRawSample(TypedDict):
    primary_videos: torch.Tensor
    wrist_images: torch.Tensor
    lang: str
    state: torch.Tensor
    action: torch.Tensor
    embodiment_id: int
    action_hz: float


class LatentWorldPolicyInferExample(TypedDict, total=False):
    primary_image: Required[ImageViews]
    lang: Required[str]
    embodiment_id: Required[int]
    action_hz: Required[float]
    state: NotRequired[TensorLike2D]
    state_mask: NotRequired[TensorLike2D]
    wrist_image: NotRequired[ImageViews]


class LatentWorldPolicyInferBatch(TypedDict, total=False):
    pixel_values: Required[torch.Tensor]
    input_ids: Required[torch.Tensor]
    attention_mask: Required[torch.Tensor]
    act_placeholder_mask: Required[torch.Tensor]
    flow_placeholder_mask: Required[torch.Tensor]
    primary_image: Required[torch.Tensor]
    state: Required[torch.Tensor]
    state_mask: Required[torch.Tensor]
    embodiment_id: Required[torch.Tensor]
    action_hz: Required[torch.Tensor]
    # Vision metadata that goes with `pixel_values`. Exactly which key is populated
    # depends on the VLM family, so both are optional and may be None.
    image_grid_thw: NotRequired[Optional[torch.Tensor]]
    target_sizes: NotRequired[Optional[torch.Tensor]]
    # Parallel prompt set built from `uncond_instruction`, present only when
    # language classifier-free guidance is active. Tokenized separately from the
    # conditional prompts, so its sequence length is independent.
    uncond_pixel_values: NotRequired[torch.Tensor]
    uncond_input_ids: NotRequired[torch.Tensor]
    uncond_attention_mask: NotRequired[torch.Tensor]
    uncond_act_placeholder_mask: NotRequired[torch.Tensor]
    uncond_flow_placeholder_mask: NotRequired[torch.Tensor]
    uncond_image_grid_thw: NotRequired[Optional[torch.Tensor]]
    uncond_target_sizes: NotRequired[Optional[torch.Tensor]]


class LatentWorldPolicyTrainBatch(TypedDict):
    pixel_values: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    act_placeholder_mask: torch.Tensor
    flow_placeholder_mask: torch.Tensor
    primary_video: torch.Tensor
    state: torch.Tensor
    state_mask: torch.Tensor
    embodiment_id: torch.Tensor
    action_hz: torch.Tensor
    image_grid_thw: NotRequired[Optional[torch.Tensor]]
    target_sizes: NotRequired[Optional[torch.Tensor]]
    actions: torch.Tensor
    actions_mask: torch.Tensor
