from __future__ import annotations

import pytest

from tools.acrosswam2.audit_s0_deploy_params import build_report, group_name


def test_module_groups_are_deployment_only():
    assert group_name("policy_backend.adapter.model.layer.weight") == "vlm_backbone"
    assert group_name("policy_backend.adapter.resampler.query") == "vlm_adapter"
    assert group_name("policy_backend.world.block.weight") == "world"
    with pytest.raises(ValueError, match="outside deployment"):
        group_name("policy_backend.target_encoder.weight")


def test_frozen_seed0_parameter_budget_and_capacity_match():
    report = build_report()
    arms = report["arms"]
    assert report["status"] == "PASS"
    assert arms["e2d"]["unique_stored_parameters"] == arms["e2r"]["unique_stored_parameters"]
    assert abs(arms["e2w"]["unique_stored_parameters"] - arms["e2r"]["unique_stored_parameters"]) < 2000
    assert all(row["under_1p2b_budget"] for row in arms.values())
    assert all(row["reduction_vs_wam1_slim_unique_parameters"] > 0.35 for row in arms.values())
