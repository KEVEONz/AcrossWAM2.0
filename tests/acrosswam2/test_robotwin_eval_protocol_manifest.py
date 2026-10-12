from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MANIFEST_PATH = ROOT / "manifests/robotwin_randomized_full50_seed0_protocol_v1.json"


def _load_verified_manifest() -> dict:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    recorded = manifest.pop("manifest_sha256")
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    assert hashlib.sha256(canonical.encode("utf-8")).hexdigest() == recorded
    manifest["manifest_sha256"] = recorded
    return manifest


def test_randomized_protocol_is_full_50_task_paired_suite() -> None:
    manifest = _load_verified_manifest()
    benchmark = manifest["benchmark"]
    assert manifest["status"] == "FROZEN_PROTOCOL_NOT_RUN"
    assert benchmark["task_config"] == "demo_randomized"
    assert benchmark["task_count"] == 50
    assert len(benchmark["tasks"]) == 50 == len(set(benchmark["tasks"]))
    assert benchmark["episodes_per_task"] == 50
    assert benchmark["planned_episodes_per_method"] == 2500


def test_seed_pairing_and_matched_control_contract_are_explicit() -> None:
    manifest = _load_verified_manifest()
    seed = manifest["seed_contract"]
    control = manifest["control_contract"]
    execution = manifest["execution_contract"]
    assert seed["base_seed"] == 0
    assert seed["runner_candidate_seed_start"] == 100000
    assert seed["pairing_key"] == "(task_name, accepted_environment_seed), not just local episode_idx"
    assert "blocks paired aggregate" in seed["paired_gate"]
    assert control["dataset_control_rate_hz"] == 30
    assert control["wam2_action_horizon_steps"] == control["replan_steps"] == 12
    assert control["action_ensemble"] is False
    assert execution["physical_gpu_ids"] == [4, 5, 6, 7]
    assert execution["bf16"] is True
    assert execution["run_methods_sequentially"] is True


def test_wam1_wam2_eval_harness_snapshots_match_and_robo_wam2_models_are_pending() -> None:
    manifest = _load_verified_manifest()
    sources = manifest["source_sha256"]
    for rel in (
        "examples/Robotwin/eval_files/robotwin_eval_common.py",
        "examples/Robotwin/eval_files/batched_eval_runner.py",
        "examples/Robotwin/eval_files/robotwin_batch_bridge.py",
        "examples/Robotwin/eval_files/model2robotwin_interface.py",
        "examples/Robotwin/eval_files/deploy_policy.yml",
    ):
        assert sources[f"wam1/{rel}"]["sha256"] == sources[f"wam2/{rel}"]["sha256"]
    methods = {item["method"]: item for item in manifest["execution_contract"]["model_methods"]}
    assert methods["AcrossWAM2-E1-RoboTwin"]["checkpoint_status"] == "not_yet_trained_on_RoboTwin"
    assert methods["AcrossWAM2-E2D-RoboTwin"]["checkpoint_status"] == "not_yet_trained_on_RoboTwin"
    assert len([key for key in sources if key.startswith("robotwin/envs/") and key.endswith(".py")]) >= 51

