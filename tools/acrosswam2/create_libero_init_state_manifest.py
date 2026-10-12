#!/usr/bin/env python3
"""Freeze the deterministic LIBERO task/episode -> initial-state schedule.

This is a CPU-only preflight helper. It does not construct environments, start
rollouts, inspect GPUs, or change LIBERO's installed assets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_episode_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON at {path}:{line_number}: {error}") from error
            if not isinstance(row, dict):
                raise ValueError(f"episode row must be an object at {path}:{line_number}")
            rows.append(row)
    return rows


def make_schedule(tasks: list[dict[str, Any]], episodes_per_task: int) -> list[dict[str, Any]]:
    if episodes_per_task <= 0:
        raise ValueError("episodes_per_task must be positive")
    schedule = []
    for task in tasks:
        count = int(task["init_state_count"])
        if count <= 0:
            raise ValueError(f"task {task['task_id']} has no initial states")
        for episode_idx in range(episodes_per_task):
            schedule.append(
                {
                    "task_id": int(task["task_id"]),
                    "task_name": str(task["task_name"]),
                    "task_description": str(task["task_description"]),
                    "episode_idx": episode_idx,
                    "init_state_idx": episode_idx % count,
                }
            )
    return schedule


def validate_reference_rows(
    rows: list[dict[str, Any]],
    tasks: list[dict[str, Any]],
    episodes_per_task: int,
) -> None:
    expected = make_schedule(tasks, episodes_per_task)
    if len(rows) != len(expected):
        raise ValueError(f"reference has {len(rows)} rows, expected {len(expected)}")
    seen: set[tuple[int, int]] = set()
    for index, (row, planned) in enumerate(zip(rows, expected)):
        try:
            key = (int(row["task_id"]), int(row["episode_idx"]))
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"reference row {index} lacks integer task_id/episode_idx") from error
        if key in seen:
            raise ValueError(f"duplicate reference episode key {key}")
        seen.add(key)
        expected_key = (planned["task_id"], planned["episode_idx"])
        if key != expected_key:
            raise ValueError(f"reference episode key {key} != expected ordered key {expected_key}")
        if row.get("task_name") != planned["task_name"]:
            raise ValueError(
                f"task name mismatch at episode {key}: {row.get('task_name')!r} "
                f"!= {planned['task_name']!r}"
            )
        if row.get("task_description") != planned["task_description"]:
            raise ValueError(f"task description mismatch at episode {key}")


def build_manifest(
    *,
    libero_root: Path,
    suite_name: str,
    episodes_per_task: int,
    reference_episodes: Path,
) -> dict[str, Any]:
    libero_root = libero_root.resolve()
    config_dir = libero_root / "libero"
    config_file = config_dir / "config.yaml"
    if not config_file.is_file():
        raise FileNotFoundError(f"LIBERO config not found: {config_file}")
    os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
    os.environ.setdefault("LIBERO_HOME", str(libero_root))
    sys.path.insert(0, str(libero_root))

    from libero.libero import get_libero_path  # type: ignore[import-not-found]
    from libero.libero.benchmark import get_benchmark  # type: ignore[import-not-found]

    suite = get_benchmark(suite_name)()
    init_root = Path(get_libero_path("init_states")).resolve()
    tasks: list[dict[str, Any]] = []
    for task_id in range(suite.get_num_tasks()):
        task = suite.get_task(task_id)
        state_path = init_root / task.problem_folder / task.init_states_file
        bddl_path = Path(suite.get_task_bddl_file_path(task_id)).resolve()
        initial_states = suite.get_task_init_states(task_id)
        task_description = str(task.language)
        tasks.append(
            {
                "task_id": task_id,
                "task_name": str(task.name),
                "task_description": task_description,
                "init_state_count": int(len(initial_states)),
                "init_state_file": str(state_path),
                "init_state_file_sha256": sha256_file(state_path),
                "bddl_file": str(bddl_path),
                "bddl_file_sha256": sha256_file(bddl_path),
            }
        )

    reference_rows = read_episode_rows(reference_episodes)
    validate_reference_rows(reference_rows, tasks, episodes_per_task)
    schedule = make_schedule(tasks, episodes_per_task)
    return {
        "schema_version": "acrosswam2-libero-init-state-schedule/1.0",
        "suite": suite_name,
        "episodes_per_task": episodes_per_task,
        "total_episodes": len(schedule),
        "schedule_rule": "init_state_idx = episode_idx % init_state_count",
        "reference_episodes_path": str(reference_episodes.resolve()),
        "reference_episodes_sha256": sha256_file(reference_episodes),
        "libero_root": str(libero_root),
        "libero_config_path": str(config_file),
        "libero_config_sha256": sha256_file(config_file),
        "benchmark_module": str(Path(sys.modules["libero.libero.benchmark"].__file__).resolve()),
        "benchmark_module_sha256": sha256_file(Path(sys.modules["libero.libero.benchmark"].__file__).resolve()),
        "task_map_module": str(Path(sys.modules["libero.libero.benchmark.libero_suite_task_map"].__file__).resolve()),
        "task_map_module_sha256": sha256_file(Path(sys.modules["libero.libero.benchmark.libero_suite_task_map"].__file__).resolve()),
        "tasks": tasks,
        "episodes": schedule,
        "retrospective_note": (
            "The historical reference episodes.jsonl does not contain init_state_idx. "
            "This manifest freezes the current local assets and deterministic modulo schedule; "
            "it cannot cryptographically prove which historical init-state file bytes were used."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--libero-root", type=Path, required=True)
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--reference-episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = build_manifest(
        libero_root=args.libero_root,
        suite_name=args.suite,
        episodes_per_task=args.episodes_per_task,
        reference_episodes=args.reference_episodes,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(
        f"PASS: froze {manifest['total_episodes']} deterministic episode/init-state assignments "
        f"to {args.output}"
    )


if __name__ == "__main__":
    main()
