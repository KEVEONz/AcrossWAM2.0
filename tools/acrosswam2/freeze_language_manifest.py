#!/usr/bin/env python3
"""Freeze a deterministic task-level instruction derangement from evaluator metadata.

Only task IDs/descriptions are read; success labels and videos are ignored.
The resulting mapping is checked against the live LIBERO suite at evaluation.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from examples.LIBERO.eval_files.counterfactual_language import build_manifest


def extract_tasks(episode_file: Path, max_tasks: int | None = None) -> list[tuple[int, str]]:
    tasks: dict[int, str] = {}
    with episode_file.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            task_id, description = int(row["task_id"]), str(row["task_description"])
            if task_id in tasks and tasks[task_id] != description:
                raise ValueError(f"task {task_id} has inconsistent descriptions")
            tasks[task_id] = description
    if max_tasks is not None:
        tasks = {task_id: text for task_id, text in tasks.items() if task_id < max_tasks}
    if sorted(tasks) != list(range(len(tasks))):
        raise ValueError("task IDs must be contiguous from zero")
    return sorted(tasks.items())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--suite", required=True)
    parser.add_argument("--max-tasks", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(args.suite, extract_tasks(args.episodes, args.max_tasks))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "suite": args.suite, "tasks": len(manifest["tasks"])}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
