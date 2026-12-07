from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import torch

from starVLA.model.framework.acrosswam2 import (
    AcrossWAM2Backend,
    AcrossWAM2Config,
    AcrossWAM2InferExample,
    AcrossWAM2Runner,
    AcrossWAM2TrainBatch,
    validate_experiment_contract,
)
from starVLA.model.framework.base_framework import baseframework
from starVLA.model.tools import FRAMEWORK_REGISTRY


FLOW_SAMPLE_SEED_ENV = "ACROSSWAM2_FLOW_SAMPLE_SEED"


@FRAMEWORK_REGISTRY.register("AcrossWAM2")
@FRAMEWORK_REGISTRY.register("acrosswam2")
class AcrossWAM2Framework(baseframework):
    def __init__(
        self,
        config: Any = None,
        *,
        inference_only: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        del kwargs
        self.config = config
        self.inference_only = bool(inference_only)
        self.policy_cfg = AcrossWAM2Config.from_omegaconf(config)
        validate_experiment_contract(self.policy_cfg)
        self.policy_backend = AcrossWAM2Backend(
            self.policy_cfg,
            materialize_target_encoder=not self.inference_only,
        )
        self.policy_runner = AcrossWAM2Runner(self.policy_backend)
        self.processor = getattr(self.policy_backend.adapter, "processor", None)
        raw_flow_seed = os.environ.get(FLOW_SAMPLE_SEED_ENV)
        self._flow_sampling_seed = None if raw_flow_seed is None else int(raw_flow_seed)
        self._flow_sampling_generator: torch.Generator | None = None
        self._flow_sampling_generator_device: torch.device | None = None

    @property
    def policy_action_head(self):
        """Compatibility accessor that does not register a duplicate module path."""
        return self.policy_backend.action_expert

    def forward(self, batch: AcrossWAM2TrainBatch, **kwargs: Any) -> dict[str, torch.Tensor]:
        del kwargs
        return self.policy_runner.train_step(batch)

    @torch.inference_mode()
    def predict_action(
        self,
        examples: Sequence[AcrossWAM2InferExample],
        **kwargs: Any,
    ) -> dict[str, Any]:
        request_seed = kwargs.pop("flow_sample_seed", None)
        if request_seed is not None:
            if self.policy_cfg.action.kind != "flow":
                raise ValueError("flow_sample_seed requires a flow action head")
            if kwargs.get("generator") is not None:
                raise ValueError("flow_sample_seed and generator cannot both be set")
            if type(request_seed) is not int or request_seed < 0 or request_seed >= 2**63:
                raise ValueError("flow_sample_seed must be an integer in [0, 2**63)")
            device = next(self.policy_backend.parameters()).device
            kwargs["generator"] = torch.Generator(device=device).manual_seed(request_seed)
        if (
            self.policy_cfg.action.kind == "flow"
            and self._flow_sampling_seed is not None
            and kwargs.get("generator") is None
        ):
            device = next(self.policy_backend.parameters()).device
            if self._flow_sampling_generator is None or self._flow_sampling_generator_device != device:
                generator = torch.Generator(device=device)
                generator.manual_seed(self._flow_sampling_seed)
                self._flow_sampling_generator = generator
                self._flow_sampling_generator_device = device
            kwargs["generator"] = self._flow_sampling_generator
        return self.policy_runner.predict_action(examples, **kwargs)

    def allowed_checkpoint_missing_prefixes(self) -> tuple[str, ...]:
        # The frozen target teacher is deliberately excluded from deploy checkpoints.
        return ("policy_backend.target_encoder.",)

    def state_dict(self, *args: Any, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Serialize trainable/deployable state without duplicating the external teacher."""
        state = super().state_dict(*args, **kwargs)
        teacher_prefix = self.allowed_checkpoint_missing_prefixes()[0]
        for key in tuple(state):
            if key.startswith(teacher_prefix):
                state.pop(key)
        return state

    def load_state_dict(
        self,
        state_dict: dict[str, torch.Tensor],
        strict: bool = True,
        assign: bool = False,
    ):
        """Strict-load compact state after rebuilding its immutable target teacher."""
        teacher = getattr(self.policy_backend, "target_encoder", None)
        if strict and teacher is not None:
            merged = dict(state_dict)
            prefix = self.allowed_checkpoint_missing_prefixes()[0]
            for key, value in teacher.state_dict().items():
                merged.setdefault(f"{prefix}{key}", value)
            state_dict = merged
        try:
            return super().load_state_dict(state_dict, strict=strict, assign=assign)
        except TypeError:  # PyTorch <2.0 compatibility
            return super().load_state_dict(state_dict, strict=strict)

    def apply_training_freeze_policy(self, freeze_cfg: Any = None) -> None:
        """Apply the family adapter policy without leaking VLM details into the trainer."""
        if freeze_cfg is None:
            return
        if hasattr(freeze_cfg, "get"):
            mode = freeze_cfg.get("vlm_mode", None)
            core_mode = freeze_cfg.get("core_mode", None)
        else:
            mode = getattr(freeze_cfg, "vlm_mode", None)
            core_mode = getattr(freeze_cfg, "core_mode", None)
        if mode is not None:
            self.policy_backend.adapter.set_trainable_policy(str(mode))
        if core_mode not in (None, "trainable", "frozen"):
            raise ValueError(f"unsupported freeze.core_mode: {core_mode}")
        if core_mode == "frozen":
            self.policy_backend.action_expert.requires_grad_(False)
            self.policy_backend.fusion.requires_grad_(False)

    def save_pretrained(self, save_directory: str, **kwargs: Any) -> None:
        del kwargs
        directory = Path(save_directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "pytorch_model.pt")


__all__ = ["AcrossWAM2Framework"]
