from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch

from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config, validate_experiment_contract
from starVLA.model.framework.acrosswam2.types import FutureTarget, PolicyContext, validate_train_batch


def test_policy_context_rejects_language_outside_valid_mask() -> None:
    context = PolicyContext(
        tokens=torch.zeros(1, 2, 512),
        valid_mask=torch.tensor([[True, False]]),
        language_mask=torch.tensor([[False, True]]),
        camera_ids=torch.full((1, 2), -1, dtype=torch.long),
        token_times_s=torch.zeros(1, 2),
        family="synthetic",
        adapter_version="test",
    )
    with pytest.raises(ValueError, match="subset"):
        context.validate()


def test_future_target_rejects_non_increasing_times() -> None:
    target = FutureTarget(
        tokens=torch.zeros(1, 2, 4, 512),
        valid_mask=torch.ones(1, 2, 4, dtype=torch.bool),
        target_times_s=torch.tensor([[0.4, 0.2]]),
        current_anchor=torch.zeros(1, 2, 4, 512),
    )
    with pytest.raises(ValueError, match="increasing"):
        target.validate()


def test_train_batch_rejects_non_monotonic_video_time() -> None:
    batch = {
        "pixel_values": torch.zeros(1, 3, 2, 2),
        "input_ids": torch.ones(1, 2, dtype=torch.long),
        "attention_mask": torch.ones(1, 2, dtype=torch.long),
        "primary_video": torch.zeros(1, 2, 3, 8, 8),
        "video_valid_mask": torch.ones(1, 2, dtype=torch.bool),
        "video_times_s": torch.tensor([[0.1, 0.0]]),
        "instructions": ["move"],
        "camera_ids": torch.zeros(1, 2, dtype=torch.long),
        "state": torch.zeros(1, 2),
        "state_mask": torch.ones(1, 2, dtype=torch.bool),
        "embodiment_id": torch.zeros(1, dtype=torch.long),
        "action_hz": torch.full((1,), 20.0),
        "actions": torch.zeros(1, 3, 2),
        "actions_mask": torch.ones(1, 3, 2, dtype=torch.bool),
    }
    with pytest.raises(ValueError, match="non-decreasing"):
        validate_train_batch(batch)


def test_config_namespace_parse_and_fingerprint_are_stable() -> None:
    cfg = SimpleNamespace(
        framework=SimpleNamespace(
            acrosswam2=SimpleNamespace(
                experiment_id="E2R",
                comparison_group="fair_pair",
                world={"mode": "residual", "target_times_s": [0.2, 0.4]},
                loss={"future_weight": 0.1},
            )
        )
    )
    parsed = AcrossWAM2Config.from_omegaconf(cfg)
    validate_experiment_contract(parsed)
    assert parsed.context.dim == 512
    assert parsed.config_fingerprint() == parsed.config_fingerprint()


def test_no_world_forbids_future_loss() -> None:
    cfg = SimpleNamespace(
        framework=SimpleNamespace(
            acrosswam2=SimpleNamespace(world={"mode": "none"}, loss={"future_weight": 0.1})
        )
    )
    with pytest.raises(ValueError, match="future_weight=0"):
        AcrossWAM2Config.from_omegaconf(cfg)


def test_e2w_requires_explicit_capacity_target() -> None:
    cfg = AcrossWAM2Config.from_omegaconf(
        {"framework": {"acrosswam2": {"experiment_id": "E2W", "world": {"mode": "none"}}}}
    )
    with pytest.raises(ValueError, match="capacity_match_target_params"):
        validate_experiment_contract(cfg)


def test_formal_run_requires_valid_self_hashed_dataset_manifest(tmp_path) -> None:
    with pytest.raises(ValueError, match="dataset_manifest"):
        AcrossWAM2Config(formal_run=True).validate()
    payload = {
        "schema_version": "acrosswam2-dataset-manifest/1.0",
        "dataset_name": "fixture",
        "files": [],
        "episodes": [],
    }
    payload["manifest_sha256"] = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    AcrossWAM2Config(formal_run=True, dataset_manifest=str(manifest)).validate()
    payload["dataset_name"] = "tampered"
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="self-hash"):
        AcrossWAM2Config(formal_run=True, dataset_manifest=str(manifest)).validate()
