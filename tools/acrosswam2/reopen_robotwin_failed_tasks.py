#!/usr/bin/env python3
"""Open a new, auditable infrastructure-retry epoch for failed RoboTwin tasks.

This does not edit completed summaries or delete old renderer failures.  It
only moves selected terminal tasks back to the scheduler's pending queue after
the renderer fix has been installed.  Workers then use the existing recovery
journal to retry the interrupted accepted seed before continuing.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from examples.Robotwin.eval_files.batched_eval_runner import locked_task_scheduler_state  # noqa: E402
from examples.Robotwin.eval_files.robotwin_recovery import atomic_json  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def task_names(value: str | None, failed: dict[str, Any]) -> list[str]:
    if value is None or not value.strip():
        return sorted(failed)
    selected = list(dict.fromkeys(item for item in value.replace(",", " ").split() if item))
    unknown = sorted(set(selected) - set(failed))
    if unknown:
        raise ValueError(f"tasks are not terminal failures: {unknown}")
    return selected


def build_plan(run_dir: Path, selected: list[str], old_epoch: int) -> dict[str, Any]:
    summaries = {}
    for path in sorted((run_dir / "tasks").glob("*/summary.json")):
        summaries[path.parent.name] = sha256(path)
    task_details = {}
    for task in selected:
        task_dir = run_dir / "tasks" / task
        if (task_dir / "summary.json").exists():
            raise ValueError(f"refusing to reopen completed task: {task}")
        if not (task_dir / "partial_episodes.json").exists():
            raise ValueError(f"missing partial episodes for failed task: {task}")
        if not (task_dir / "recovery_state.json").exists() and not (task_dir / "recovery_seed_hint.json").exists():
            raise ValueError(f"missing recovery journal/hint for failed task: {task}")
        task_details[task] = {
            "partial_sha256": sha256(task_dir / "partial_episodes.json"),
            "recovery_state_sha256": sha256(task_dir / "recovery_state.json") if (task_dir / "recovery_state.json").exists() else None,
            "recovery_seed_hint_sha256": sha256(task_dir / "recovery_seed_hint.json") if (task_dir / "recovery_seed_hint.json").exists() else None,
        }
    return {
        "schema": "robotwin-infrastructure-retry-epoch/1",
        "run_dir": str(run_dir),
        "created_at": datetime.now().astimezone().isoformat(),
        "from_epoch": int(old_epoch),
        "to_epoch": int(old_epoch) + 1,
        "tasks": task_details,
        "completed_summary_sha256": summaries,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--tasks", help="comma/space-separated failed tasks; default: every failed task")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    audit_dir = args.audit_dir.expanduser().resolve()
    audit_dir.mkdir(parents=True, exist_ok=True)
    if not run_dir.is_dir():
        raise FileNotFoundError(run_dir)

    with locked_task_scheduler_state(run_dir) as state:
        if state["in_progress"]:
            raise RuntimeError(f"cannot reopen while claims are active: {sorted(state['in_progress'])}")
        if state["pending"]:
            raise RuntimeError(f"cannot reopen a scheduler with pending tasks: {sorted(state['pending'])}")
        selected = task_names(args.tasks, state["failed"])
        if not selected:
            raise RuntimeError("no failed tasks to reopen")
        old_epoch = int(state.get("infrastructure_retry_epoch", 0))
        plan = build_plan(run_dir, selected, old_epoch)
        plan_path = audit_dir / f"retry_epoch_{old_epoch + 1}_plan.json"
        if plan_path.exists() and not args.apply:
            print(plan_path.read_text(encoding="utf-8"), end="")
            return 0
        atomic_json(plan_path, plan, durable=True)
        if not args.apply:
            print(json.dumps({"status": "DRY_RUN", "plan": str(plan_path), "tasks": selected}, sort_keys=True))
            return 0
        state["infrastructure_retry_epoch"] = old_epoch + 1
        state["pending"] = list(dict.fromkeys([*state["pending"], *selected]))
        for task in selected:
            prior = state["failed"].pop(task)
            state["pending"] = [item for item in state["pending"] if item != task]
            state["pending"].append(task)
            prior["reopened_from_epoch"] = old_epoch
            prior["reopened_at"] = datetime.now().astimezone().isoformat()
            state.setdefault("completed", {})
        atomic_json(audit_dir / "reopened.json", {
            "status": "APPLIED",
            "epoch": old_epoch + 1,
            "tasks": selected,
            "plan": str(plan_path),
            "updated_at": datetime.now().astimezone().isoformat(),
        }, durable=True)
    print(json.dumps({"status": "APPLIED", "epoch": old_epoch + 1, "tasks": selected}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
