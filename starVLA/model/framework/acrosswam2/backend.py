from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import torch
from torch import Tensor, nn

from .action_head import ActionExpertAdapter, build_action_expert
from .adapters import VLMFamilyAdapter, build_vlm_family_adapter
from .config import AcrossWAM2Config
from .fusion import GatedWorldFusion
from .residual_world import PredictiveWorldStudent, compute_future_loss
from .targets import FrozenFutureTargetEncoder
from .types import (
    AcrossWAM2InferExample,
    AcrossWAM2TrainBatch,
    PolicyContext,
    validate_train_batch,
)


class AcrossWAM2Backend(nn.Module):
    def __init__(
        self,
        cfg: AcrossWAM2Config,
        *,
        adapter: VLMFamilyAdapter | None = None,
        target_encoder: FrozenFutureTargetEncoder | None = None,
        action_expert: ActionExpertAdapter | None = None,
        materialize_target_encoder: bool = True,
    ) -> None:
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        if adapter is None:
            adapter = build_vlm_family_adapter(
                cfg.vlm.family,
                model_path=cfg.vlm.model_path,
                context_cfg=cfg.context,
                freeze_vision=cfg.vlm.freeze_vision,
                freeze_text=cfg.vlm.freeze_text,
                gradient_checkpointing=cfg.vlm.gradient_checkpointing,
            )
        self.adapter = adapter
        self.world = (
            None
            if cfg.world.mode == "none"
            else PredictiveWorldStudent(
                dim=cfg.context.dim,
                depth=cfg.world.depth,
                num_heads=cfg.world.num_heads,
                ffn_ratio=cfg.world.ffn_ratio,
                num_world_tokens=cfg.world.num_tokens,
                max_targets=len(cfg.world.target_times_s),
                mode=cfg.world.mode,
            )
        )
        self.fusion = GatedWorldFusion(
            dim=cfg.context.dim,
            num_heads=cfg.world.num_heads,
            gate_init=cfg.world.gate_init,
            dropout=cfg.context.dropout,
        )
        if self.world is None:
            # The no-world baseline is an exact bypass. Freeze its dormant
            # fusion branch so DDP with find_unused_parameters=False remains valid.
            self.fusion.requires_grad_(False)
        self.action_expert = action_expert or build_action_expert(
            kind=cfg.action.kind,
            action_dim=cfg.action.action_dim,
            state_dim=cfg.action.state_dim,
            horizon=cfg.action.horizon,
            hidden_dim=cfg.action.hidden_dim,
            depth=cfg.action.depth,
            num_heads=cfg.action.num_heads,
            ffn_ratio=cfg.action.ffn_ratio,
            flow_steps=cfg.action.flow_steps,
            flow_train_time_alpha=cfg.action.flow_train_time_alpha,
            flow_train_time_beta=cfg.action.flow_train_time_beta,
            language_fusion=cfg.action.language_fusion,
        )
        self._action_parameter_count = sum(parameter.numel() for parameter in self.action_expert.parameters())
        target_parameters = cfg.action.capacity_match_target_params
        self._capacity_match_relative_error: float | None = None
        if target_parameters is not None:
            self._capacity_match_relative_error = abs(self._action_parameter_count - target_parameters) / target_parameters
            if self._capacity_match_relative_error > cfg.action.capacity_match_tolerance:
                raise ValueError(
                    "action capacity mismatch: "
                    f"actual={self._action_parameter_count} target={target_parameters} "
                    f"relative_error={self._capacity_match_relative_error:.6f} "
                    f"tolerance={cfg.action.capacity_match_tolerance:.6f}"
                )
        if self.world is not None and materialize_target_encoder:
            self.target_encoder = target_encoder or FrozenFutureTargetEncoder(
                encoder_name=cfg.target.encoder_name,
                checkpoint=cfg.target.checkpoint,
                output_dim=cfg.context.dim,
                num_slots=cfg.target.num_slots,
                freeze=True,
                max_time_error_s=cfg.target.max_time_error_s,
                encoder_dim=cfg.target.encoder_dim,
            )
        else:
            self.target_encoder = None
        self._inference_world_gate_override: float | None = None

    def set_inference_world_gate_override(self, value: float | None) -> None:
        if value is not None and not 0.0 <= float(value) <= 1.0:
            raise ValueError("inference world gate override must lie in [0,1]")
        self._inference_world_gate_override = None if value is None else float(value)

    def train(self, mode: bool = True) -> "AcrossWAM2Backend":
        super().train(mode)
        if self.target_encoder is not None:
            self.target_encoder.eval()
        return self

    def _target_times(self, batch_size: int, device: torch.device, dtype: torch.dtype) -> Tensor:
        return torch.tensor(self.cfg.world.target_times_s, device=device, dtype=dtype).unsqueeze(0).expand(
            batch_size, -1
        )

    def _condition_from_context(
        self,
        context: PolicyContext,
        *,
        gate_override: float | None = None,
    ):
        if self.world is None:
            return self.fusion(context, None), None
        target_times = self._target_times(context.tokens.shape[0], context.tokens.device, context.tokens.dtype)
        world_prediction = self.world(context, target_times)
        return self.fusion(context, world_prediction, gate_override=gate_override), world_prediction

    @staticmethod
    def _negative_text_batch(batch: AcrossWAM2TrainBatch) -> AcrossWAM2TrainBatch:
        required = ("negative_input_ids", "negative_attention_mask", "language_rank_mask")
        missing = [key for key in required if key not in batch]
        if missing:
            raise ValueError(f"language ranking is enabled but hard-negative batch keys are missing: {missing}")
        negative: AcrossWAM2TrainBatch = dict(batch)
        negative["input_ids"] = batch["negative_input_ids"]
        negative["attention_mask"] = batch["negative_attention_mask"]
        if "negative_instructions" in batch:
            negative["instructions"] = batch["negative_instructions"]
        return negative

    def _language_rank_metrics(
        self,
        batch: AcrossWAM2TrainBatch,
        correct_prediction: Tensor,
    ) -> dict[str, Tensor]:
        negative_batch = self._negative_text_batch(batch)
        negative_context = self.adapter.encode_train(negative_batch)
        negative_condition, _ = self._condition_from_context(negative_context)
        negative_prediction = self.action_expert.predict(
            negative_condition,
            batch["state"],
            batch["state_mask"],
            batch["embodiment_id"],
            batch["action_hz"],
        )
        float_mask = batch["actions_mask"].to(dtype=correct_prediction.dtype)
        reduce_dims = tuple(range(1, correct_prediction.ndim))
        counts = float_mask.sum(dim=reduce_dims)
        correct_mse = ((correct_prediction - batch["actions"]).square() * float_mask).sum(
            dim=reduce_dims
        ) / counts.clamp_min(1)
        negative_mse = ((negative_prediction - batch["actions"]).square() * float_mask).sum(
            dim=reduce_dims
        ) / counts.clamp_min(1)
        active = batch["language_rank_mask"] & (counts > 0)
        if torch.any(active):
            rank_loss = torch.relu(
                self.cfg.loss.language_rank_margin + correct_mse[active] - negative_mse[active]
            ).mean()
            active_negative_mse = negative_mse[active].mean()
            satisfaction = (
                negative_mse[active] >= correct_mse[active] + self.cfg.loss.language_rank_margin
            ).to(dtype=correct_prediction.dtype).mean()
        else:
            # Preserve a valid graph on rare same-task/dropout-only local batches.
            rank_loss = (correct_prediction.sum() + negative_prediction.sum()) * 0.0
            active_negative_mse = rank_loss.detach()
            satisfaction = rank_loss.detach()
        return {
            "language_rank_loss": rank_loss,
            "language_rank_active_fraction": active.to(dtype=correct_prediction.dtype).mean(),
            "language_rank_satisfaction": satisfaction,
            "negative_action_mse": active_negative_mse,
        }

    def forward(self, batch: AcrossWAM2TrainBatch) -> dict[str, Tensor]:
        validate_train_batch(batch)
        context = self.adapter.encode_train(batch)
        condition, world_prediction = self._condition_from_context(context)
        action_metrics = self.action_expert.compute_loss(
            condition,
            batch["state"],
            batch["state_mask"],
            batch["actions"],
            batch["actions_mask"],
            batch["embodiment_id"],
            batch["action_hz"],
        )
        output = dict(action_metrics)
        total_loss = action_metrics["action_loss"]
        if self.training and self.cfg.loss.language_rank_weight > 0:
            language_metrics = self._language_rank_metrics(
                batch, action_metrics["predicted_actions"]
            )
            output.update(language_metrics)
            total_loss = total_loss + self.cfg.loss.language_rank_weight * language_metrics["language_rank_loss"]
        if world_prediction is not None:
            if self.target_encoder is None:
                raise RuntimeError(
                    "AcrossWAM2 was built with inference_only=True; the training-only "
                    "future target encoder is unavailable for forward loss computation."
                )
            target_times = self._target_times(
                context.tokens.shape[0], batch["primary_video"].device, batch["primary_video"].dtype
            )
            target = self.target_encoder(
                batch["primary_video"],
                batch["video_times_s"],
                batch["video_valid_mask"],
                target_times,
            )
            target = target.to(context.tokens.device, dtype=context.tokens.dtype)
            world_metrics = compute_future_loss(world_prediction, target, self.cfg.loss.future_kind)
            output.update(world_metrics)
            total_loss = (
                total_loss
                + self.cfg.loss.future_weight * world_metrics["future_loss"]
                + self.cfg.loss.anchor_weight * world_metrics["anchor_loss"]
            )
        gate_reg = condition.world_gate.square().mean()
        output["gate_regularization"] = gate_reg
        total_loss = total_loss + self.cfg.loss.gate_weight * gate_reg
        output["total_loss"] = total_loss
        output["world_gate_mean"] = condition.world_gate.mean()
        return output

    def predict_actions_from_context(
        self,
        context: PolicyContext,
        state: Tensor,
        state_mask: Tensor,
        embodiment_id: Tensor,
        action_hz: Tensor,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        condition, _ = self._condition_from_context(
            context,
            gate_override=self._inference_world_gate_override,
        )
        return self.action_expert.predict(
            condition,
            state,
            state_mask,
            embodiment_id,
            action_hz,
            generator=generator,
        )

    def predict_from_train_batch(
        self,
        batch: AcrossWAM2TrainBatch,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        # Deliberately consumes no primary_video, actions, or action masks.
        context = self.adapter.encode_train(batch)
        return self.predict_actions_from_context(
            context,
            batch["state"],
            batch["state_mask"],
            batch["embodiment_id"],
            batch["action_hz"],
            generator,
        )

    def _pack_inference_metadata(
        self,
        examples: Sequence[AcrossWAM2InferExample],
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        states, masks, embodiment_ids, frequencies = [], [], [], []
        for example in examples:
            raw_state = torch.as_tensor(example.get("state", []), device=device, dtype=dtype)
            if raw_state.ndim > 1:
                raw_state = raw_state[-1]
            raw_state = raw_state.flatten()
            raw_mask = torch.as_tensor(example.get("state_mask", []), device=device, dtype=torch.bool).flatten()
            if raw_mask.numel() == 0:
                raw_mask = torch.ones_like(raw_state, dtype=torch.bool)
            aligned = torch.zeros(self.cfg.action.state_dim, device=device, dtype=dtype)
            aligned_mask = torch.zeros(self.cfg.action.state_dim, device=device, dtype=torch.bool)
            used = min(raw_state.numel(), self.cfg.action.state_dim)
            if used:
                aligned[:used] = raw_state[:used]
                aligned_mask[:used] = raw_mask[:used]
            states.append(aligned)
            masks.append(aligned_mask)
            embodiment_ids.append(int(example["embodiment_id"]))
            frequencies.append(float(example["action_hz"]))
        return (
            torch.stack(states),
            torch.stack(masks),
            torch.tensor(embodiment_ids, device=device, dtype=torch.long),
            torch.tensor(frequencies, device=device, dtype=dtype),
        )

    def predict_actions(
        self,
        examples: Sequence[AcrossWAM2InferExample],
        generator: torch.Generator | None = None,
    ) -> Tensor:
        context = self.adapter.encode_inference(examples)
        state, state_mask, embodiment_id, action_hz = self._pack_inference_metadata(
            examples, context.tokens.device, context.tokens.dtype
        )
        return self.predict_actions_from_context(
            context, state, state_mask, embodiment_id, action_hz, generator
        )

    def parameter_report(self) -> dict[str, Any]:
        module_counts: dict[str, int] = defaultdict(int)
        seen_storages: set[tuple[str, int]] = set()
        unique_total = 0
        total = 0
        trainable = 0
        training_only = 0
        for name, parameter in self.named_parameters():
            count = parameter.numel()
            total += count
            if parameter.requires_grad:
                trainable += count
            top = name.split(".", 1)[0]
            module_counts[top] += count
            if top == "target_encoder":
                training_only += count
            storage = parameter.untyped_storage()
            key = (str(parameter.device), storage.data_ptr())
            if key not in seen_storages:
                seen_storages.add(key)
                unique_total += storage.nbytes() // max(parameter.element_size(), 1)
        return {
            "total_parameters": total,
            "trainable_parameters": trainable,
            "unique_storage_parameters": unique_total,
            "training_only_target_parameters": training_only,
            "deployable_parameters": total - training_only,
            "by_module": dict(module_counts),
            "deployment_budget": self.cfg.deployment_parameter_budget,
            "within_budget": total - training_only <= self.cfg.deployment_parameter_budget,
            "action_parameters": self._action_parameter_count,
            "capacity_match_target_parameters": self.cfg.action.capacity_match_target_params,
            "capacity_match_relative_error": self._capacity_match_relative_error,
        }


__all__ = ["AcrossWAM2Backend"]
