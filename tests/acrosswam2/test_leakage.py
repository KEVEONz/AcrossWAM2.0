from __future__ import annotations

import copy
from typing import Sequence

import pytest
import torch
from torch import nn

from starVLA.model.framework.acrosswam2.adapters.base import VLMFamilyAdapter
from starVLA.model.framework.acrosswam2.backend import AcrossWAM2Backend
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config
from starVLA.model.framework.acrosswam2.types import (
    AcrossWAM2InferExample,
    AcrossWAM2TrainBatch,
    PolicyContext,
)


class SyntheticAdapter(VLMFamilyAdapter):
    def __init__(self, tokens: int = 4) -> None:
        super().__init__()
        self.tokens = tokens
        self.embedding = nn.Embedding(32, 512)

    def encode_train(self, batch: AcrossWAM2TrainBatch) -> PolicyContext:
        ids = batch["input_ids"][:, : self.tokens].clamp(0, 31)
        tokens = self.embedding(ids)
        valid = batch["attention_mask"][:, : self.tokens].bool()
        context = PolicyContext(
            tokens=tokens,
            valid_mask=valid,
            language_mask=valid.clone(),
            camera_ids=torch.full_like(ids, -1),
            token_times_s=torch.zeros_like(tokens[..., 0]),
            family="synthetic",
            adapter_version="test-v1",
        )
        context.validate()
        return context

    def encode_inference(self, examples: Sequence[AcrossWAM2InferExample]) -> PolicyContext:
        raise NotImplementedError

    def native_hidden_size(self) -> int:
        return 512

    def family_metadata(self) -> dict[str, str]:
        return {"family": "synthetic", "adapter_version": "test-v1"}


def _config(mode: str) -> AcrossWAM2Config:
    return AcrossWAM2Config.from_omegaconf(
        {
            "framework": {
                "acrosswam2": {
                    "experiment_id": "E1" if mode == "none" else ("E2D" if mode == "direct" else "E2R"),
                    "context": {"num_tokens": 4, "num_layers": 1},
                    "world": {
                        "mode": mode,
                        "depth": 1,
                        "num_tokens": 3,
                        "target_times_s": [0.1, 0.2],
                    },
                    "target": {"num_slots": 3, "max_time_error_s": 0.051},
                    "action": {
                        "kind": "l1",
                        "action_dim": 4,
                        "state_dim": 5,
                        "horizon": 3,
                        "depth": 1,
                    },
                    "loss": {
                        "future_weight": 0.1 if mode != "none" else 0.0,
                        "anchor_weight": 0.1 if mode != "none" else 0.0,
                    },
                }
            }
        }
    )


def _batch() -> AcrossWAM2TrainBatch:
    return {
        "pixel_values": torch.zeros(2, 3, 2, 2),
        "input_ids": torch.tensor([[1, 2, 3, 4], [4, 3, 2, 1]]),
        "attention_mask": torch.ones(2, 4, dtype=torch.long),
        "primary_video": torch.rand(2, 5, 3, 32, 32),
        "video_valid_mask": torch.ones(2, 5, dtype=torch.bool),
        "video_times_s": torch.arange(5).float().unsqueeze(0).expand(2, -1) / 20.0,
        "instructions": ["a", "b"],
        "camera_ids": torch.zeros(2, 1, dtype=torch.long),
        "state": torch.randn(2, 5),
        "state_mask": torch.ones(2, 5, dtype=torch.bool),
        "embodiment_id": torch.zeros(2, dtype=torch.long),
        "action_hz": torch.full((2,), 20.0),
        "actions": torch.rand(2, 3, 4) * 2 - 1,
        "actions_mask": torch.ones(2, 3, 4, dtype=torch.bool),
    }


def test_train_forward_for_all_world_modes() -> None:
    for mode in ("none", "direct", "residual"):
        model = AcrossWAM2Backend(_config(mode), adapter=SyntheticAdapter())
        output = model(_batch())
        assert torch.isfinite(output["total_loss"])
        assert "future_loss" in output if mode != "none" else "future_loss" not in output
        output["total_loss"].backward()


def test_no_world_has_no_trainable_unused_fusion_parameters() -> None:
    model = AcrossWAM2Backend(_config("none"), adapter=SyntheticAdapter())
    output = model(_batch())
    output["total_loss"].backward()
    assert all(not parameter.requires_grad for parameter in model.fusion.parameters())
    missing_grad = [name for name, parameter in model.named_parameters() if parameter.requires_grad and parameter.grad is None]
    assert missing_grad == []


@torch.no_grad()
def test_inference_is_independent_of_future_and_action_labels() -> None:
    torch.manual_seed(23)
    model = AcrossWAM2Backend(_config("residual"), adapter=SyntheticAdapter()).eval()
    original = _batch()
    changed = copy.deepcopy(original)
    changed["primary_video"] = torch.randn_like(changed["primary_video"]) * 100
    changed["video_times_s"] = torch.tensor([[0.0, 0.05, 0.1, 0.15, 0.2]]).expand(2, -1)
    changed["actions"] = torch.randn_like(changed["actions"]) * 100
    changed["actions_mask"] = ~changed["actions_mask"]
    first = model.predict_from_train_batch(original)
    second = model.predict_from_train_batch(changed)
    torch.testing.assert_close(first, second, atol=0, rtol=0)


def test_parameter_report_excludes_training_only_target_from_deployable_total() -> None:
    model = AcrossWAM2Backend(_config("residual"), adapter=SyntheticAdapter())
    report = model.parameter_report()
    assert report["training_only_target_parameters"] > 0
    assert report["deployable_parameters"] < report["total_parameters"]
    assert report["within_budget"] is True


def test_action_expert_has_only_one_registered_state_dict_path() -> None:
    model = AcrossWAM2Backend(_config("none"), adapter=SyntheticAdapter())
    keys = set(model.state_dict())
    assert any(key.startswith("action_expert.") for key in keys)


def test_backend_rejects_capacity_mismatch() -> None:
    cfg = AcrossWAM2Config.from_omegaconf(
        {
            "framework": {
                "acrosswam2": {
                    "experiment_id": "E2W",
                    "context": {"num_tokens": 4, "num_layers": 1},
                    "world": {"mode": "none", "num_tokens": 3},
                    "target": {"num_slots": 3},
                    "action": {
                        "kind": "l1",
                        "action_dim": 4,
                        "state_dim": 5,
                        "horizon": 3,
                        "depth": 1,
                        "capacity_match_target_params": 1,
                        "capacity_match_tolerance": 0.01,
                    },
                }
            }
        }
    )
    with pytest.raises(ValueError, match="action capacity mismatch"):
        AcrossWAM2Backend(cfg, adapter=SyntheticAdapter())


def test_framework_checkpoint_excludes_external_target_teacher() -> None:
    from starVLA.model.framework.acrosswam2_framework import AcrossWAM2Framework

    model = AcrossWAM2Framework.__new__(AcrossWAM2Framework)
    torch.nn.Module.__init__(model)
    backend = torch.nn.Module()
    backend.adapter = torch.nn.Linear(2, 2)
    backend.fusion = torch.nn.Linear(2, 2)
    backend.action_expert = torch.nn.Linear(2, 2)
    backend.target_encoder = torch.nn.Linear(2, 2)
    model.policy_backend = backend

    compact = model.state_dict()
    assert compact
    assert not any(key.startswith("policy_backend.target_encoder.") for key in compact)
    result = model.load_state_dict(compact, strict=True)
    assert not result.missing_keys
    assert not result.unexpected_keys


def test_inference_only_world_backend_does_not_materialize_target_teacher() -> None:
    cfg = _config("residual")
    model = AcrossWAM2Backend(
        cfg,
        adapter=SyntheticAdapter(),
        materialize_target_encoder=False,
    ).eval()
    assert model.world is not None
    assert model.target_encoder is None
    context = model.adapter.encode_train(_batch())
    actions = model.predict_actions_from_context(
        context,
        _batch()["state"],
        _batch()["state_mask"],
        _batch()["embodiment_id"],
        _batch()["action_hz"],
    )
    assert actions.shape == (2, 3, 4)
    assert torch.isfinite(actions).all()
    with pytest.raises(RuntimeError, match="inference_only=True"):
        model.train()(_batch())


def test_runner_accepts_shared_websocket_intermediates_flag() -> None:
    from starVLA.model.framework.acrosswam2.runner import AcrossWAM2Runner

    class PredictBackend:
        def predict_actions(self, examples, generator=None):
            del examples, generator
            return torch.zeros(1, 3, 4)

    result = AcrossWAM2Runner(PredictBackend()).predict_action(
        [{"primary_image": [], "lang": "x", "embodiment_id": 0, "action_hz": 20.0}],
        return_intermediates=False,
    )
    assert result["normalized_actions"].shape == (1, 3, 4)


@torch.no_grad()
def test_inference_world_gate_zero_is_exact_fusion_bypass() -> None:
    model = AcrossWAM2Backend(_config("residual"), adapter=SyntheticAdapter()).eval()
    batch = _batch()
    context = model.adapter.encode_train(batch)
    bypass_condition = model.fusion(context, None)
    expected = model.action_expert.predict(
        bypass_condition,
        batch["state"],
        batch["state_mask"],
        batch["embodiment_id"],
        batch["action_hz"],
    )
    model.set_inference_world_gate_override(0.0)
    actual = model.predict_actions_from_context(
        context,
        batch["state"],
        batch["state_mask"],
        batch["embodiment_id"],
        batch["action_hz"],
    )
    torch.testing.assert_close(actual, expected, rtol=0.0, atol=0.0)


def test_language_hard_negative_ranking_is_masked_and_backpropagates() -> None:
    cfg = AcrossWAM2Config.from_omegaconf(
        {
            "framework": {
                "acrosswam2": {
                    "experiment_id": "E1-LANG-HARDNEG",
                    "context": {"num_tokens": 4, "num_layers": 1, "num_language_tokens": 1},
                    "world": {"mode": "none", "num_tokens": 3},
                    "target": {"num_slots": 3},
                    "action": {
                        "kind": "l1",
                        "action_dim": 4,
                        "state_dim": 5,
                        "horizon": 3,
                        "depth": 1,
                        "language_fusion": "film",
                    },
                    "loss": {"language_rank_weight": 0.1, "language_rank_margin": 0.005},
                }
            }
        }
    )
    batch = _batch()
    batch["negative_input_ids"] = batch["input_ids"].flip(0)
    batch["negative_attention_mask"] = batch["attention_mask"].clone()
    batch["negative_instructions"] = ["b", "a"]
    batch["language_rank_mask"] = torch.tensor([True, False])
    model = AcrossWAM2Backend(cfg, adapter=SyntheticAdapter())
    output = model(batch)
    assert output["language_rank_active_fraction"].item() == 0.5
    assert torch.isfinite(output["language_rank_loss"])
    output["total_loss"].backward()
    assert model.adapter.embedding.weight.grad is not None

    eval_batch = _batch()
    eval_output = model.eval()(eval_batch)
    assert "language_rank_loss" not in eval_output
    assert torch.isfinite(eval_output["total_loss"])
