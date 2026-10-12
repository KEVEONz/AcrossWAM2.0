from __future__ import annotations

import hashlib
import json

import pytest
import torch
from safetensors.torch import save_file

from tools.acrosswam2 import audit_s0_deploy_params as audit
from tools.acrosswam2.audit_s0_deploy_params import group_name


def test_module_groups_are_deployment_only():
    assert group_name("policy_backend.adapter.model.layer.weight") == "vlm_backbone"
    assert group_name("policy_backend.adapter.resampler.query") == "vlm_adapter"
    assert group_name("policy_backend.world.block.weight") == "world"
    with pytest.raises(ValueError, match="outside deployment"):
        group_name("policy_backend.target_encoder.weight")


def _assert_parameter_budget(report):
    arms = report["arms"]
    assert report["status"] == "PASS"
    assert arms["e2d"]["unique_stored_parameters"] == arms["e2r"]["unique_stored_parameters"]
    assert abs(arms["e2w"]["unique_stored_parameters"] - arms["e2r"]["unique_stored_parameters"]) < 2000
    assert all(row["under_1p2b_budget"] for row in arms.values())
    assert all(row["reduction_vs_wam1_slim_unique_parameters"] > 0.35 for row in arms.values())


def test_frozen_seed0_parameter_budget_and_capacity_match():
    # This checks the recorded evidence without claiming to re-read absent weights.
    report_path = audit.ROOT / "docs/reports/frozen_indices/mature_gpu567_s0_parameter_audit.json"
    _assert_parameter_budget(json.loads(report_path.read_text()))


def test_parameter_audit_reads_tensor_shapes_from_checkpoints(tmp_path, monkeypatch):
    reference = tmp_path / "docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json"
    reference.parent.mkdir(parents=True)
    reference.write_text(json.dumps({"status": "PASS", "unique_parameters": 100}))
    for arm, extra in (("e1", 0), ("e2d", 4), ("e2r", 4), ("e2w", 5)):
        run = tmp_path / f"results/acrosswam2/{arm}_mature_gpu567_s0+acrosswam2_libero_{arm}_mature_gpu567_s0"
        checkpoint = run / "checkpoints/best_step_1"
        checkpoint.mkdir(parents=True)
        source = checkpoint / "model.safetensors"
        state = {
            "policy_backend.adapter.model.weight": torch.zeros(4, 4),
            "policy_backend.action_expert.weight": torch.zeros(4),
        }
        if extra:
            state["policy_backend.world.weight"] = torch.zeros(extra)
        save_file(state, str(source))
        (checkpoint / "checkpoint_complete.json").write_text("{}")
        (run / "checkpoints/best_checkpoint.json").write_text(json.dumps({
            "checkpoint_path": str(checkpoint), "step": 1, "metric": 0.1,
        }))
        deploy = tmp_path / f"results/deploy/{arm}_mature_gpu567_s0_best"
        deploy.mkdir(parents=True)
        (deploy / "export_manifest.json").write_text(json.dumps({
            "status": "PASS", "source_checkpoint": str(source), "output_checkpoint": str(source),
            "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        }))
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    report = audit.build_report()
    _assert_parameter_budget(report)
    assert {arm: row["unique_stored_parameters"] for arm, row in report["arms"].items()} == {
        "e1": 20, "e2d": 24, "e2r": 24, "e2w": 25,
    }


def test_available_historical_checkpoints_match_frozen_parameter_counts():
    pointers = [
        audit.ROOT / f"results/acrosswam2/{arm}_mature_gpu567_s0+acrosswam2_libero_{arm}_mature_gpu567_s0/checkpoints/best_checkpoint.json"
        for arm in audit.ARMS
    ]
    missing = [str(path.relative_to(audit.ROOT)) for path in pointers if not path.is_file()]
    if missing:
        pytest.skip("Historical checkpoint artifacts are not restored: " + ", ".join(missing))
    report = audit.build_report()
    _assert_parameter_budget(report)
    recorded = json.loads((audit.ROOT / "docs/reports/frozen_indices/mature_gpu567_s0_parameter_audit.json").read_text())
    for arm in audit.ARMS:
        assert report["arms"][arm]["unique_stored_parameters"] == recorded["arms"][arm]["unique_stored_parameters"]
