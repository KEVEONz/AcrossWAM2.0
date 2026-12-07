from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.acrosswam2.audit_robotwin_control_frequency import audit, percentile


def _write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _fixture(tmp_path: Path) -> tuple[Path, Path]:
    run = tmp_path / "probe"
    task = "grab_roller"
    _write(run / ".task_scheduler.json", {
        "completed": {task: {"status": "ok", "exit_code": 0}},
        "in_progress": {}, "pending": {}, "failed": {},
    })
    episodes = [
        {"episode_id": i, "seed": 100000 + i, "steps": 3, "success": True}
        for i in range(2)
    ]
    _write(run / "tasks" / task / "summary.json", {
        "task_name": task, "task_config": "demo_randomized", "num_slots": 1,
        "skip_get_obs_within_replan": True, "n_episodes": 2,
        "successes": 2, "episodes": episodes,
        "recovery": {"preserved_episodes": 0, "legacy_perf_incomplete": False},
    })
    trace = tmp_path / "trace.jsonl"
    with trace.open("w", encoding="utf-8") as handle:
        for episode_id in range(2):
            for step in range(3):
                received = (episode_id * 1000 + step * 100) * 1_000_000
                row = {
                    "schema": "robotwin-control-step-trace/1", "task": task,
                    "slot_id": 0, "episode_id": episode_id, "seed": 100000 + episode_id,
                    "step_before": step, "step_after": step + 1,
                    "action_received_ns": received, "action_completed_ns": received + 20_000_000,
                    "status": "ok",
                }
                handle.write(json.dumps(row) + "\n")
    return run, trace


def test_cadence_excludes_warmup_and_checks_raw_steps(tmp_path: Path) -> None:
    run, trace = _fixture(tmp_path)
    result = audit(run, trace, warmup_episodes=1, warmup_steps_per_episode=0)
    assert result["status"] == "PASS_SIMULATOR_CADENCE_ONLY"
    assert result["intervals_measured"] == 2
    assert result["effective_simulator_action_hz"] == pytest.approx(10.0)
    assert result["environment_action_step_ms"]["p95"] == pytest.approx(20.0)
    assert result["configured_period_miss_fraction"] == 1.0

    rows = [json.loads(line) for line in trace.read_text().splitlines()]
    rows[-1]["step_after"] = 99
    trace.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="identity or timestamps invalid"):
        audit(run, trace, warmup_episodes=1, warmup_steps_per_episode=0)


def test_percentile_exact_sample_and_missing_trace(tmp_path: Path) -> None:
    assert percentile([10.0, 20.0, 30.0], 0.5) == 20.0
    assert percentile([10.0, 20.0, 30.0, 40.0], 0.5) == 25.0
    run, trace = _fixture(tmp_path)
    trace.write_text("\n".join(trace.read_text().splitlines()[:-1]) + "\n")
    with pytest.raises(ValueError, match="trace action count"):
        audit(run, trace, warmup_episodes=1, warmup_steps_per_episode=0)
