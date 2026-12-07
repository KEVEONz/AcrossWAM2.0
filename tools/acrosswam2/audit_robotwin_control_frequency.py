#!/usr/bin/env python3
"""Audit an isolated RoboTwin probe's action timestamps against raw episodes.

The result is simulator closed-loop action cadence on the named host. It is
not a physical-robot servo frequency or a policy-only latency benchmark.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of no intervals")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - position) + ordered[upper] * (position - lower)


def audit(
    run_dir: Path,
    trace: Path,
    *,
    warmup_episodes: int = 1,
    warmup_steps_per_episode: int = 12,
    configured_action_hz: float = 30.0,
) -> dict:
    if warmup_episodes < 0 or warmup_steps_per_episode < 0 or configured_action_hz <= 0:
        raise ValueError("warmup counts must be nonnegative and configured Hz positive")
    scheduler_path = run_dir / ".task_scheduler.json"
    scheduler = read_json(scheduler_path)
    if (len(scheduler.get("completed", {})) != 1 or scheduler.get("in_progress")
            or scheduler.get("pending") or scheduler.get("failed")):
        raise ValueError("probe must have exactly one fully completed task and no failures")
    task = next(iter(scheduler["completed"]))
    completed = scheduler["completed"][task]
    if completed.get("status") != "ok" or completed.get("exit_code") != 0:
        raise ValueError("scheduler task did not exit successfully")
    summary_path = run_dir / "tasks" / task / "summary.json"
    summary = read_json(summary_path)
    episodes = summary["episodes"]
    if (summary.get("task_name") != task or summary.get("task_config") != "demo_randomized"
            or int(summary.get("num_slots", -1)) != 1
            or not summary.get("skip_get_obs_within_replan")
            or int(summary.get("n_episodes", -1)) != len(episodes)
            or {int(row["episode_id"]) for row in episodes} != set(range(len(episodes)))
            or summary["successes"] != sum(bool(row["success"]) for row in episodes)
            or summary["recovery"]["preserved_episodes"]
            or summary["recovery"]["legacy_perf_incomplete"]):
        raise ValueError("probe task violates the one-slot, complete-current-attempt contract")
    if warmup_episodes >= len(episodes):
        raise ValueError("warmup leaves no measured episodes")

    rows = [json.loads(line) for line in trace.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != sum(int(row["steps"]) for row in episodes):
        raise ValueError("trace action count differs from raw episode step count")
    by_episode: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        if (row.get("schema") != "robotwin-control-step-trace/1"
                or row.get("task") != task or int(row.get("slot_id", -1)) != 0
                or row.get("status") != "ok"):
            raise ValueError("trace contains a foreign, failed or unsupported action row")
        by_episode[int(row["episode_id"])].append(row)

    interval_ms: list[float] = []
    step_ms: list[float] = []
    measured_steps = 0
    for episode in episodes:
        episode_id = int(episode["episode_id"])
        chunk = by_episode.get(episode_id, [])
        if len(chunk) != int(episode["steps"]):
            raise ValueError(f"episode {episode_id} trace count differs from summary")
        previous_received = None
        previous_completed = None
        for step, row in enumerate(chunk):
            received = int(row["action_received_ns"])
            completed_ns = int(row["action_completed_ns"])
            if (row["seed"] != episode["seed"] or int(row["step_before"]) != step
                    or int(row["step_after"]) != step + 1 or completed_ns <= received
                    or (previous_completed is not None and received <= previous_completed)):
                raise ValueError(f"episode {episode_id} step {step} identity or timestamps invalid")
            if episode_id >= warmup_episodes and step >= warmup_steps_per_episode:
                measured_steps += 1
                step_ms.append((completed_ns - received) / 1e6)
                if previous_received is not None:
                    interval_ms.append((received - previous_received) / 1e6)
            previous_received, previous_completed = received, completed_ns
    if not interval_ms or not step_ms:
        raise ValueError("probe produced no post-warmup action intervals")
    mean_interval_ms = sum(interval_ms) / len(interval_ms)
    deadline_ms = 1000.0 / configured_action_hz
    return {
        "schema": "robotwin-control-frequency-audit/1",
        "status": "PASS_SIMULATOR_CADENCE_ONLY",
        "snapshot_time": datetime.now().astimezone().isoformat(),
        "scope": "RoboTwin one-slot action-receive intervals include policy, observation, bridge, physics and rendering; no real robot was connected.",
        "task": task,
        "configured_action_hz": configured_action_hz,
        "configured_action_period_ms": deadline_ms,
        "warmup_episodes_excluded": warmup_episodes,
        "warmup_steps_per_measured_episode_excluded": warmup_steps_per_episode,
        "episodes_total": len(episodes),
        "episodes_measured": len(episodes) - warmup_episodes,
        "actions_measured": measured_steps,
        "intervals_measured": len(interval_ms),
        "effective_simulator_action_hz": 1000.0 / mean_interval_ms,
        "action_receive_interval_ms": {
            "p50": percentile(interval_ms, 0.50),
            "p95": percentile(interval_ms, 0.95),
            "mean": mean_interval_ms,
            "max": max(interval_ms),
        },
        "environment_action_step_ms": {
            "p50": percentile(step_ms, 0.50),
            "p95": percentile(step_ms, 0.95),
            "mean": sum(step_ms) / len(step_ms),
        },
        "configured_period_miss_fraction": sum(x > deadline_ms for x in interval_ms) / len(interval_ms),
        "run_dir": str(run_dir),
        "scheduler_sha256": digest(scheduler_path),
        "summary_path": str(summary_path),
        "summary_sha256": digest(summary_path),
        "trace_path": str(trace),
        "trace_sha256": digest(trace),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup-episodes", type=int, default=1)
    parser.add_argument("--warmup-steps-per-episode", type=int, default=12)
    parser.add_argument("--configured-action-hz", type=float, default=30.0)
    args = parser.parse_args()
    result = audit(args.run_dir, args.trace,
                   warmup_episodes=args.warmup_episodes,
                   warmup_steps_per_episode=args.warmup_steps_per_episode,
                   configured_action_hz=args.configured_action_hz)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("status", "task", "episodes_measured",
                                               "effective_simulator_action_hz",
                                               "configured_period_miss_fraction")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
