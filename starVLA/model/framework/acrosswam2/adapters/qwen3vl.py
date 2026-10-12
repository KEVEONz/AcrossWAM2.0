from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from ..config import ContextConfig
from ..policy_context import LANGUAGE_TOKEN_TYPE, LearnedQueryResampler
from ..types import AcrossWAM2InferExample, AcrossWAM2TrainBatch, NativeTokenBatch, PolicyContext
from .base import VLMFamilyAdapter


class Qwen3VLPolicyAdapter(VLMFamilyAdapter):
    """Translate Qwen3-VL native tokens into the fixed AcrossWAM2 context.

    Qwen3-VL-specific processor metadata and special-token semantics terminate at
    this class.  The world/action core only observes ``PolicyContext``.
    """

    ADAPTER_VERSION = "qwen3vl-policy-context-v1"
    EXPLICIT_LANGUAGE_ADAPTER_VERSION = "qwen3vl-policy-context-v2-language-slots"

    def __init__(
        self,
        model_path: str,
        context_cfg: ContextConfig,
        freeze_vision: bool = False,
        freeze_text: bool = False,
        gradient_checkpointing: bool = True,
        *,
        model: nn.Module | None = None,
        processor: Any | None = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        self.model_path = str(model_path)
        if model is None or processor is None:
            if not Path(model_path).exists():
                raise FileNotFoundError(model_path)
            from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

            model = Qwen3VLForConditionalGeneration.from_pretrained(
                model_path,
                dtype=dtype,
                attn_implementation="sdpa",
                low_cpu_mem_usage=True,
                local_files_only=True,
            )
            processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
        self.model = model
        self.processor = processor
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"

        config = getattr(self.model, "config", None)
        text_config = getattr(config, "text_config", None)
        hidden_size = getattr(text_config, "hidden_size", None) or getattr(config, "hidden_size", None)
        if hidden_size is None:
            raise AttributeError("cannot resolve Qwen3-VL native hidden size")
        self._native_hidden_size = int(hidden_size)
        self.image_token_id = int(getattr(config, "image_token_id", 151655))
        self.adapter_version = (
            self.EXPLICIT_LANGUAGE_ADAPTER_VERSION
            if context_cfg.num_language_tokens > 0
            else self.ADAPTER_VERSION
        )
        self.resampler = LearnedQueryResampler(
            input_dim=self._native_hidden_size,
            output_dim=context_cfg.dim,
            num_queries=context_cfg.num_tokens,
            num_layers=context_cfg.num_layers,
            num_heads=context_cfg.num_heads,
            dropout=context_cfg.dropout,
            num_language_tokens=context_cfg.num_language_tokens,
        )
        self._set_backbone_freeze(freeze_vision=freeze_vision, freeze_text=freeze_text)
        if gradient_checkpointing and hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()

    def _set_backbone_freeze(self, *, freeze_vision: bool, freeze_text: bool) -> None:
        backbone = getattr(self.model, "model", None)
        visual = getattr(backbone, "visual", None) or getattr(self.model, "visual", None)
        if visual is not None and freeze_vision:
            visual.requires_grad_(False)
        if freeze_text:
            for name, parameter in self.model.named_parameters():
                if visual is None or not name.startswith("model.visual"):
                    parameter.requires_grad = False

    def native_hidden_size(self) -> int:
        return self._native_hidden_size

    def family_metadata(self) -> dict[str, str]:
        return {
            "family": "qwen3vl",
            "model_path": self.model_path,
            "adapter_version": self.adapter_version,
            "native_hidden_size": str(self._native_hidden_size),
        }

    def set_trainable_policy(self, mode: str) -> None:
        if mode not in {"frozen", "adapter-only", "full"} and not mode.startswith("last-"):
            raise ValueError("mode must be frozen, adapter-only, full, or last-K")
        self.requires_grad_(mode == "full")
        if mode in {"adapter-only", "full"} or mode.startswith("last-"):
            self.resampler.requires_grad_(True)
        if mode.startswith("last-"):
            count = int(mode.split("-", 1)[1])
            if count <= 0:
                raise ValueError("last-K requires K>0")
            backbone = getattr(self.model, "model", self.model)
            language_model = getattr(backbone, "language_model", None)
            layers = getattr(language_model, "layers", None)
            if layers is None:
                raise AttributeError("cannot locate Qwen3-VL text layers for last-K policy")
            for layer in list(layers)[-count:]:
                layer.requires_grad_(True)

    def _run_backbone(self, batch: AcrossWAM2TrainBatch) -> Tensor:
        backbone = getattr(self.model, "model", None)
        if backbone is None:
            raise AttributeError("Qwen3-VL conditional generation model has no .model backbone")
        kwargs: dict[str, Any] = {
            "input_ids": batch["input_ids"],
            "attention_mask": batch["attention_mask"],
            "pixel_values": batch["pixel_values"],
            "use_cache": False,
            "return_dict": True,
        }
        if batch.get("image_grid_thw") is not None:
            kwargs["image_grid_thw"] = batch["image_grid_thw"]
        try:
            accepted = set(inspect.signature(backbone.forward).parameters)
        except (TypeError, ValueError):
            accepted = set(kwargs)
        kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        output = backbone(**kwargs)
        hidden = getattr(output, "last_hidden_state", None)
        if hidden is None:
            try:
                hidden = output[0]
            except (KeyError, IndexError, TypeError):
                hidden = None
        if hidden is None:
            raise RuntimeError("Qwen3-VL backbone output does not expose last_hidden_state")
        return hidden

    def _native_camera_ids(
        self,
        input_ids: Tensor,
        camera_rows: Tensor | None,
    ) -> Tensor:
        """Assign each contiguous image-placeholder run to one canonical camera."""

        result = torch.full_like(input_ids, -1)
        is_image = input_ids == self.image_token_id
        for batch_index in range(input_ids.shape[0]):
            positions = torch.nonzero(is_image[batch_index], as_tuple=False).flatten()
            runs: list[Tensor] = []
            if positions.numel():
                split_after = torch.nonzero(positions[1:] != positions[:-1] + 1, as_tuple=False).flatten() + 1
                runs = list(torch.tensor_split(positions, split_after.tolist()))
            if camera_rows is None:
                cameras = torch.arange(len(runs), device=input_ids.device, dtype=torch.long)
            else:
                if camera_rows.ndim != 2 or camera_rows.shape[0] != input_ids.shape[0]:
                    raise ValueError("camera_ids must have shape [batch, num_images]")
                cameras = camera_rows[batch_index].to(device=input_ids.device)
                cameras = cameras[cameras >= 0]
            if len(runs) != int(cameras.numel()):
                raise ValueError(
                    "Qwen3-VL image-placeholder run count does not match canonical camera count: "
                    f"sample={batch_index} runs={len(runs)} cameras={int(cameras.numel())}"
                )
            for run, camera_id in zip(runs, cameras):
                result[batch_index, run] = camera_id
        return result

    def _extract_native_tokens(
        self,
        hidden: Tensor,
        input_ids: Tensor,
        attention_mask: Tensor,
        camera_rows: Tensor | None,
    ) -> NativeTokenBatch:
        if hidden.shape[:2] != input_ids.shape or attention_mask.shape != input_ids.shape:
            raise ValueError("Qwen3-VL hidden/input/attention sequence shapes differ")
        valid = attention_mask.to(dtype=torch.bool)
        token_types = torch.full_like(input_ids, LANGUAGE_TOKEN_TYPE)
        token_types[input_ids == self.image_token_id] = 0
        camera_ids = self._native_camera_ids(input_ids, camera_rows)
        native = NativeTokenBatch(
            tokens=hidden,
            valid_mask=valid,
            token_type_ids=token_types,
            camera_ids=camera_ids,
            token_times_s=torch.zeros_like(attention_mask, dtype=hidden.dtype),
        )
        native.validate()
        return native

    def encode_train(self, batch: AcrossWAM2TrainBatch) -> PolicyContext:
        hidden = self._run_backbone(batch)
        native = self._extract_native_tokens(
            hidden,
            batch["input_ids"],
            batch["attention_mask"],
            batch.get("camera_ids"),
        )
        return self.resampler(
            native.tokens,
            native.valid_mask,
            native.token_type_ids,
            native.camera_ids,
            native.token_times_s,
            family="qwen3vl",
            adapter_version=self.adapter_version,
        )

    def encode_inference(self, examples: Sequence[AcrossWAM2InferExample]) -> PolicyContext:
        messages = []
        camera_rows: list[list[int]] = []
        for example in examples:
            primary = list(example["primary_image"])
            wrist = list(example.get("wrist_image", []))
            images = primary + wrist
            if not images:
                raise ValueError("Qwen3-VL inference requires at least one image")
            content = [{"type": "image", "image": image} for image in images]
            content.append({"type": "text", "text": str(example["lang"])})
            messages.append([{"role": "user", "content": content}])
            camera_rows.append(list(range(len(images))))
        encoded = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            padding=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        batch = {key: value.to(device) if isinstance(value, Tensor) else value for key, value in encoded.items()}
        max_cameras = max(len(row) for row in camera_rows)
        canonical_cameras = torch.full(
            (len(camera_rows), max_cameras), -1, dtype=torch.long, device=device
        )
        for index, row in enumerate(camera_rows):
            canonical_cameras[index, : len(row)] = torch.tensor(row, dtype=torch.long, device=device)
        batch["camera_ids"] = canonical_cameras
        return self.encode_train(batch)  # type: ignore[arg-type]


__all__ = ["Qwen3VLPolicyAdapter"]
