from __future__ import annotations

import random
import re
from typing import Any, Sequence

import torch
from torch import Tensor

from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config
from starVLA.model.framework.acrosswam2.types import AcrossWAM2TrainBatch
from starVLA.model.framework.latent_world.batch_utils import (
    align_feature_dim_with_mask,
    apply_shared_color_jitter_uint8,
    apply_shared_random_resized_crop_uint8,
    sample_or_pad_sequence_with_mask,
    vision_metadata_from_processor,
)


class AcrossWAM2TrainCollator:
    def __init__(
        self,
        *,
        policy_cfg: AcrossWAM2Config,
        model_path: str,
        video_window_sec: float,
        lang_dropout_prob: float = 0.0,
        uncond_instruction: str = "Perform the default behavior.",
        lang_hard_negative: bool = False,
        enable_primary_video_aug: bool = False,
        enable_primary_random_resized_crop: bool = False,
        processor: Any | None = None,
    ) -> None:
        if video_window_sec < 0:
            raise ValueError("video_window_sec must be non-negative")
        if not 0 <= lang_dropout_prob <= 1:
            raise ValueError("lang_dropout_prob must lie in [0,1]")
        self.policy_cfg = policy_cfg
        self.model_path = str(model_path)
        self.video_window_sec = float(video_window_sec)
        self.lang_dropout_prob = float(lang_dropout_prob)
        self.uncond_instruction = str(uncond_instruction)
        self.lang_hard_negative = bool(lang_hard_negative)
        self.enable_primary_video_aug = bool(enable_primary_video_aug)
        self.enable_primary_random_resized_crop = bool(enable_primary_random_resized_crop)
        self.training = True
        self._processor = processor

    def train(self) -> "AcrossWAM2TrainCollator":
        self.training = True
        return self

    def eval(self) -> "AcrossWAM2TrainCollator":
        self.training = False
        return self

    def _ensure_processor(self) -> Any:
        if self._processor is None:
            from transformers import AutoProcessor

            self._processor = AutoProcessor.from_pretrained(self.model_path)
            if hasattr(self._processor, "tokenizer"):
                self._processor.tokenizer.padding_side = "left"
        return self._processor

    def _augment(self, primary_videos: Tensor, wrist_images: Tensor) -> tuple[Tensor, Tensor]:
        view_count, frame_count = primary_videos.shape[:2]
        primary_flat = primary_videos.reshape(view_count * frame_count, *primary_videos.shape[-3:])
        groups = [primary_flat]
        if wrist_images.numel():
            groups.append(wrist_images)
        images = torch.cat(groups)
        if self.enable_primary_random_resized_crop:
            images = apply_shared_random_resized_crop_uint8(images)
        if self.enable_primary_video_aug:
            images = apply_shared_color_jitter_uint8(images)
        primary_count = primary_flat.shape[0]
        return (
            images[:primary_count].reshape_as(primary_videos).contiguous(),
            images[primary_count:].contiguous(),
        )

    def _video_times(self, sample: dict[str, Any], frame_count: int) -> Tensor:
        explicit = sample.get("video_times_s")
        if explicit is None and frame_count == 1:
            return torch.zeros(1, dtype=torch.float32)
        if explicit is None:
            raise ValueError("multi-frame samples require actual video_times_s from the dataset")
        times = torch.as_tensor(explicit, dtype=torch.float32)
        if times.shape != (frame_count,):
            raise ValueError("explicit video_times_s length does not match frame count")
        if not torch.isfinite(times).all() or torch.any(times[1:] < times[:-1]):
            raise ValueError("video_times_s must be finite and non-decreasing")
        return times

    @staticmethod
    def _video_mask(sample: dict[str, Any], frame_count: int) -> Tensor:
        explicit = sample.get("video_valid_mask")
        if explicit is None:
            raise ValueError("samples require video_valid_mask from the dataset")
        mask = torch.as_tensor(explicit)
        if mask.dtype != torch.bool:
            raise TypeError("video_valid_mask must be bool")
        if mask.shape != (frame_count,):
            raise ValueError("video_valid_mask length does not match frame count")
        return mask

    @staticmethod
    def _normalize_instruction(text: str) -> str:
        return " ".join(re.sub(r"[^\w]+", " ", str(text).casefold()).split())

    def _negative_instructions(
        self,
        raw_instructions: Sequence[str],
        dropped: Sequence[bool],
    ) -> tuple[list[str], Tensor]:
        """Build deterministic in-batch negatives without accepting exact task matches."""
        normalized = [self._normalize_instruction(text) for text in raw_instructions]
        negatives: list[str] = []
        valid: list[bool] = []
        size = len(raw_instructions)
        for target in range(size):
            source = next(
                (
                    (target + offset) % size
                    for offset in range(1, size)
                    if normalized[(target + offset) % size] != normalized[target]
                ),
                None,
            )
            is_valid = source is not None and not bool(dropped[target])
            negatives.append(raw_instructions[source] if source is not None else raw_instructions[target])
            valid.append(is_valid)
        return negatives, torch.tensor(valid, dtype=torch.bool)

    @staticmethod
    def _messages(image_rows: Sequence[Sequence[Tensor]], instructions: Sequence[str]) -> list[list[dict[str, Any]]]:
        messages: list[list[dict[str, Any]]] = []
        for images, instruction in zip(image_rows, instructions):
            content = [{"type": "image", "image": image} for image in images]
            content.append({"type": "text", "text": str(instruction)})
            messages.append([{"role": "user", "content": content}])
        return messages

    def __call__(self, features: Sequence[dict[str, Any]]) -> AcrossWAM2TrainBatch:
        if not features:
            raise ValueError("AcrossWAM2TrainCollator received an empty feature list")
        processor = self._ensure_processor()
        messages: list[list[dict[str, Any]]] = []
        videos: list[Tensor] = []
        video_masks: list[Tensor] = []
        video_times: list[Tensor] = []
        instructions: list[str] = []
        raw_instructions: list[str] = []
        instruction_dropped: list[bool] = []
        image_rows: list[list[Tensor]] = []
        camera_rows: list[Tensor] = []
        states: list[Tensor] = []
        state_masks: list[Tensor] = []
        actions: list[Tensor] = []
        action_masks: list[Tensor] = []
        embodiments: list[int] = []
        frequencies: list[float] = []

        for sample in features:
            primary = torch.as_tensor(sample["primary_videos"]).contiguous()
            wrist = torch.as_tensor(sample["wrist_images"]).contiguous()
            if primary.ndim != 5 or primary.shape[2] != 3 or primary.shape[1] < 1:
                raise ValueError("primary_videos must have shape [V,T,3,H,W] with T>=1")
            if wrist.ndim != 4 or (wrist.shape[0] and wrist.shape[1] != 3):
                raise ValueError("wrist_images must have shape [Vw,3,H,W]")
            if self.training and (self.enable_primary_video_aug or self.enable_primary_random_resized_crop):
                primary, wrist = self._augment(primary, wrist)

            raw_instruction = str(sample["lang"])
            instruction = raw_instruction
            dropped = bool(
                self.training and self.lang_dropout_prob and random.random() < self.lang_dropout_prob
            )
            if dropped:
                instruction = self.uncond_instruction
            current_images = [view[0].contiguous() for view in primary]
            current_images.extend(image.contiguous() for image in wrist)
            messages.extend(self._messages([current_images], [instruction]))
            instructions.append(instruction)
            raw_instructions.append(raw_instruction)
            instruction_dropped.append(dropped)
            image_rows.append(current_images)
            camera_rows.append(torch.arange(len(current_images), dtype=torch.long))

            temporal = primary[0]
            videos.append(temporal.float().div(255.0) if temporal.dtype == torch.uint8 else temporal.float())
            video_masks.append(self._video_mask(sample, temporal.shape[0]))
            video_times.append(self._video_times(sample, temporal.shape[0]))

            state = torch.as_tensor(sample["state"], dtype=torch.float32)
            state, state_dim_mask = align_feature_dim_with_mask(state, self.policy_cfg.action.state_dim)
            states.append(state[-1].contiguous())
            state_masks.append(state_dim_mask)
            action = torch.as_tensor(sample["action"], dtype=torch.float32)
            action, action_dim_mask = align_feature_dim_with_mask(action, self.policy_cfg.action.action_dim)
            action, action_time_mask = sample_or_pad_sequence_with_mask(action, self.policy_cfg.action.horizon)
            actions.append(action)
            action_masks.append(action_time_mask[:, None] & action_dim_mask[None, :])
            embodiments.append(int(sample["embodiment_id"]))
            frequencies.append(float(sample["action_hz"]))

        frame_counts = {tensor.shape[0] for tensor in videos}
        if len(frame_counts) != 1:
            raise ValueError("all temporal videos in a batch must have the same sampled frame count")
        encoded = processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        max_cameras = max(row.numel() for row in camera_rows)
        camera_ids = torch.full((len(camera_rows), max_cameras), -1, dtype=torch.long)
        for index, row in enumerate(camera_rows):
            camera_ids[index, : row.numel()] = row
        batch: AcrossWAM2TrainBatch = {
            "pixel_values": encoded["pixel_values"],
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "primary_video": torch.stack(videos),
            "video_valid_mask": torch.stack(video_masks),
            "video_times_s": torch.stack(video_times),
            "instructions": instructions,
            "camera_ids": camera_ids,
            "state": torch.stack(states),
            "state_mask": torch.stack(state_masks),
            "embodiment_id": torch.tensor(embodiments, dtype=torch.long),
            "action_hz": torch.tensor(frequencies, dtype=torch.float32),
            "actions": torch.stack(actions),
            "actions_mask": torch.stack(action_masks),
        }
        batch.update(vision_metadata_from_processor(encoded))
        if self.training and self.lang_hard_negative:
            negative_instructions, rank_mask = self._negative_instructions(
                raw_instructions, instruction_dropped
            )
            negative_encoded = processor.apply_chat_template(
                self._messages(image_rows, negative_instructions),
                tokenize=True,
                padding=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            if negative_encoded["pixel_values"].shape != encoded["pixel_values"].shape:
                raise ValueError("hard-negative text encoding changed the visual tensor shape")
            batch["negative_input_ids"] = negative_encoded["input_ids"]
            batch["negative_attention_mask"] = negative_encoded["attention_mask"]
            batch["negative_instructions"] = negative_instructions
            batch["language_rank_mask"] = rank_mask
        return batch


__all__ = ["AcrossWAM2TrainCollator"]
