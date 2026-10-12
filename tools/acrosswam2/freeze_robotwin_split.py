#!/usr/bin/env python3
"""Freeze or verify the deterministic AcrossWAM2 RoboTwin episode split.

Only small LeRobot metadata/index files are hashed; the 74GB data/video payload
is read-only and is not copied or hashed by this tool.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader.gr00t_lerobot.datasets import select_validation_episode_ids
from starVLA.dataloader.gr00t_lerobot.split_manifest import (
    SPLIT_MANIFEST_SCHEMA,
    canonical_sha256,
    metadata_file_hashes,
    resolve_validation_episode_ids,
)

DEFAULT_DATASET = Path("/9950backfile/zhangyafei/AcrossWAM/dataset/robotwin_merged")
DEFAULT_OUTPUT = ROOT / "manifests/robotwin_merged_task_stratified_seed2026.json"


def _normalize_task(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return " ".join(str(value or "").casefold().split()) or "<missing-task>"


def build_manifest(dataset_root: Path, *, ratio: float, seed: int) -> dict[str, Any]:
    root = dataset_root.expanduser().resolve()
    info_path = root / "meta/info.json"
    if not info_path.is_file():
        raise FileNotFoundError(f"missing LeRobot info.json: {info_path}")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"no episode metadata parquet under {root / 'meta/episodes'}")

    episode_rows: list[dict[str, Any]] = []
    for path in episode_files:
        table = pq.read_table(
            path,
            columns=["episode_index", "length", "tasks", "dataset_from_index", "dataset_to_index"],
        )
        episode_rows.extend(table.to_pylist())
    episode_rows.sort(key=lambda row: int(row["episode_index"]))
    episode_ids = [int(row["episode_index"]) for row in episode_rows]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("episode metadata contains duplicate episode_index values")
    if episode_ids != list(range(int(info["total_episodes"]))):
        raise ValueError("episode_index must be the contiguous range [0,total_episodes)")
    tasks = [_normalize_task(row.get("tasks", [])) for row in episode_rows]
    validation_ids = select_validation_episode_ids(
        episode_ids, tasks, ratio=ratio, strategy="task_stratified", seed=seed
    )
    validation_id_set = set(validation_ids)

    task_counts = Counter(tasks)
    train_task_counts: Counter[str] = Counter()
    validation_task_counts: Counter[str] = Counter()
    train_steps = 0
    validation_steps = 0
    records: list[dict[str, Any]] = []
    for row, episode_id, task in zip(episode_rows, episode_ids, tasks):
        length = int(row["length"])
        is_validation = episode_id in validation_id_set
        split = "validation" if is_validation else "train"
        if is_validation:
            validation_steps += length
            validation_task_counts[task] += 1
        else:
            train_steps += length
            train_task_counts[task] += 1
        records.append(
            {
                "episode_id": episode_id,
                "task": task,
                "length": length,
                "dataset_from_index": int(row["dataset_from_index"]),
                "dataset_to_index": int(row["dataset_to_index"]),
                "split": split,
            }
        )

    metadata_hashes = metadata_file_hashes(root)
    payload: dict[str, Any] = {
        "schema_version": SPLIT_MANIFEST_SCHEMA,
        "manifest_type": "episode_split",
        "dataset_name": root.name,
        "dataset_root": str(root),
        "dataset_identity": {
            "codebase_version": info.get("codebase_version"),
            "robot_type": info.get("robot_type"),
            "fps": info.get("fps"),
            "total_episodes": int(info["total_episodes"]),
            "total_frames": int(info["total_frames"]),
            "action_shape": info.get("features", {}).get("action", {}).get("shape"),
            "state_shape": info.get("features", {}).get("observation.state", {}).get("shape"),
        },
        "split": {
            "algorithm": "task_stratified_sha256_v1",
            "strategy": "task_stratified",
            "ratio": float(ratio),
            "seed": int(seed),
            "train_episodes": len(episode_ids) - len(validation_id_set),
            "validation_episodes": len(validation_id_set),
            "actual_validation_fraction": len(validation_id_set) / len(episode_ids),
            "train_steps": train_steps,
            "validation_steps": validation_steps,
            "unique_instruction_groups": len(task_counts),
            "singleton_instruction_groups": sum(count == 1 for count in task_counts.values()),
            "repeated_instruction_groups": sum(count >= 2 for count in task_counts.values()),
            "episodes_in_repeated_instruction_groups": sum(count for count in task_counts.values() if count >= 2),
            "validation_instruction_groups": len(validation_task_counts),
            "singleton_groups_in_validation": sum(
                1 for task, count in task_counts.items() if count == 1 and task in validation_task_counts
            ),
            "all_episodes_partitioned_once": True,
            "episode_overlap": 0,
        },
        "metadata_sha256": metadata_hashes,
        "files": [
            {"path": relative_path, "sha256": digest}
            for relative_path, digest in sorted(metadata_hashes.items())
        ],
        "payload_hashing": "LeRobot metadata/index only; data parquet and video payload contents are not hashed",
        "episodes": records,
    }
    payload["manifest_sha256"] = canonical_sha256(payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--verify",
        action="store_true",
        help="verify an existing manifest without rewriting it",
    )
    args = parser.parse_args()

    if args.verify:
        manifest = json.loads(args.output.read_text(encoding="utf-8"))
        episodes = manifest.get("episodes", [])
        ids = [int(record["episode_id"]) for record in episodes]
        tasks = [_normalize_task(record.get("task", "")) for record in episodes]
        validation_ids = resolve_validation_episode_ids(
            args.output,
            dataset_root=args.dataset,
            episode_ids=ids,
            episode_tasks=tasks,
            ratio=args.ratio,
            strategy="task_stratified",
            seed=args.seed,
        )
        status = "PASS"
    else:
        manifest = build_manifest(args.dataset, ratio=args.ratio, seed=args.seed)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        validation_ids = {
            int(row["episode_id"])
            for row in manifest["episodes"]
            if row["split"] == "validation"
        }
        status = "FROZEN"

    split = manifest["split"]
    print(
        json.dumps(
            {
                "status": status,
                "manifest": str(args.output.resolve()),
                "manifest_sha256": manifest["manifest_sha256"],
                "train_episodes": split["train_episodes"],
                "validation_episodes": split["validation_episodes"],
                "actual_validation_fraction": split["actual_validation_fraction"],
                "validation_task_groups": split["validation_instruction_groups"],
                "validation_id_count": len(validation_ids),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

