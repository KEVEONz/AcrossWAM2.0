from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = Path(__file__).resolve().parents[2] / "tools/acrosswam2/aggregate_robotwin_paired_eval.py"
SPEC = importlib.util.spec_from_file_location("aggregate_robotwin_paired_eval", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
aggregator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(aggregator)


METHODS = ["WAM1-Qwen3.5-0.8B-RoboTwin", "AcrossWAM2-E1-RoboTwin", "AcrossWAM2-E2D-RoboTwin"]
TASKS = ["task_a", "task_b"]
SEEDS = [100000, 100001]


def _protocol() -> dict:
    return {
        "manifest_sha256": "fixture-protocol-hash",
        "protocol_id": "fixture",
        "benchmark": {"tasks": TASKS, "task_config": "demo_randomized", "episodes_per_task": 2},
        "seed_contract": {"base_seed": 0, "runner_candidate_seed_start": 100000, "pairing_key": "(task_name, accepted_environment_seed)"},
        "control_contract": {"replan_steps": 12, "action_ensemble": False, "skip_get_obs_within_replan": True},
        "execution_contract": {
            "physical_gpu_ids": [4, 5, 6, 7],
            "one_policy_server_worker_per_gpu": 4,
            "robotwin_slots_per_worker": 4,
            "save_video": False,
            "model_methods": [{"method": method} for method in METHODS],
        },
        "statistics_contract": {"bootstrap_seed": 7},
    }


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _make_run(tmp_path: Path, method: str, outcomes: dict[str, list[bool]], *, seed_shift: int = 0) -> Path:
    run_dir = tmp_path / method
    checkpoint = tmp_path / "checkpoints" / method / "final_model" / "pytorch_model.pt"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    checkpoint.write_bytes(b"fixture")
    config = {
        "datasets": {"vla_data": {"data_mix": "robotwin_merged"}},
        "framework": {
            "name": "LaWAM" if method.startswith("WAM1") else "AcrossWAM2",
            "acrosswam2": {"action": {"horizon": 12, "action_dim": 16, "state_dim": 16}},
        },
    }
    _write_json(checkpoint.parent.parent / "config.json", config)
    _write_json(
        run_dir / "run_meta.json",
        {
            "task_config": "demo_randomized",
            "requested_tasks": TASKS,
            "expected_test_num": 2,
            "num_workers": 4,
            "gpu_ids": ["4", "5", "6", "7"],
            "robotwin_num_slots": 4,
            "save_video": False,
            "task_assignment_strategy": "dynamic_shared_queue",
            "checkpoint_path": str(checkpoint),
        },
    )
    for worker_index in range(4):
        server_log = run_dir / "workers" / f"worker_{worker_index}" / "server.log"
        server_log.parent.mkdir(parents=True, exist_ok=True)
        server_log.write_text(
            "INFO Casting policy to bfloat16\nINFO Policy cast to bfloat16 in 1.0s\n",
            encoding="utf-8",
        )
    for task_name in TASKS:
        episodes = [
            {"episode_id": i, "seed": seed + seed_shift, "success": success}
            for i, (seed, success) in enumerate(zip(SEEDS, outcomes[task_name]))
        ]
        rate = sum(int(item["success"]) for item in episodes) / len(episodes)
        _write_json(
            run_dir / "tasks" / task_name / "meta.json",
            {
                "task_name": task_name,
                "task_config": "demo_randomized",
                "seed": 0,
                "test_num": 2,
                "num_slots": 4,
                "instruction_override": None,
                "instruction_pool_json": None,
                "usr_args": {
                    "policy_ckpt_path": str(checkpoint),
                    "resolved_replan_steps": 12,
                    "resolved_action_ensemble": False,
                    "skip_get_obs_within_replan": True,
                },
            },
        )
        _write_json(
            run_dir / "tasks" / task_name / "summary.json",
            {
                "task_name": task_name,
                "task_config": "demo_randomized",
                "n_episodes": 2,
                "episodes": episodes,
                "successes": sum(int(item["success"]) for item in episodes),
                "success_rate": rate,
                "num_slots": 4,
                "skip_get_obs_within_replan": True,
            },
        )
        result_path = run_dir / "tasks" / task_name / "_result.txt"
        result_path.write_text(f"{rate}\n", encoding="utf-8")
    return run_dir


def test_aggregate_paired_runs_reports_macro_success_and_pairing(tmp_path: Path) -> None:
    runs = {
        METHODS[0]: _make_run(tmp_path, METHODS[0], {"task_a": [False, False], "task_b": [False, True]}),
        METHODS[1]: _make_run(tmp_path, METHODS[1], {"task_a": [True, False], "task_b": [False, True]}),
        METHODS[2]: _make_run(tmp_path, METHODS[2], {"task_a": [False, True], "task_b": [False, True]}),
    }
    result = aggregator.aggregate_runs(protocol=_protocol(), method_run_dirs=runs)

    assert result["status"] == "PASS"
    assert result["task_count"] == 2
    assert result["methods"][METHODS[0]]["macro_task_success_rate"] == pytest.approx(0.25)
    assert result["methods"][METHODS[1]]["macro_task_success_rate"] == pytest.approx(0.5)
    assert result["pairwise"][f"{METHODS[1]}_minus_{METHODS[0]}"]["difference"] == pytest.approx(0.25)
    assert result["pairwise"][f"{METHODS[1]}_minus_{METHODS[0]}"]["paired_key_sha256"]


def test_aggregate_fails_closed_on_accepted_seed_set_mismatch(tmp_path: Path) -> None:
    runs = {
        METHODS[0]: _make_run(tmp_path, METHODS[0], {"task_a": [False, False], "task_b": [False, True]}),
        METHODS[1]: _make_run(tmp_path, METHODS[1], {"task_a": [True, False], "task_b": [False, True]}, seed_shift=1),
        METHODS[2]: _make_run(tmp_path, METHODS[2], {"task_a": [False, True], "task_b": [False, True]}),
    }

    with pytest.raises(ValueError, match="paired accepted-seed set mismatch"):
        aggregator.aggregate_runs(protocol=_protocol(), method_run_dirs=runs)


def test_aggregate_fails_closed_without_bf16_server_evidence(tmp_path: Path) -> None:
    runs = {
        METHODS[0]: _make_run(tmp_path, METHODS[0], {"task_a": [False, False], "task_b": [False, True]}),
        METHODS[1]: _make_run(tmp_path, METHODS[1], {"task_a": [True, False], "task_b": [False, True]}),
        METHODS[2]: _make_run(tmp_path, METHODS[2], {"task_a": [False, True], "task_b": [False, True]}),
    }
    (runs[METHODS[1]] / "workers/worker_0/server.log").write_text("server started in float32\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not prove BF16 policy casting"):
        aggregator.aggregate_runs(protocol=_protocol(), method_run_dirs=runs)
