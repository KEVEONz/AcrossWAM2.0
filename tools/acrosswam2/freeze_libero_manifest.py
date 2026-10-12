#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader.gr00t_lerobot.datasets import select_validation_episode_ids


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalize_task(value) -> str:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    return " ".join(str(value).casefold().split())


def main() -> None:
    parser = argparse.ArgumentParser(description="Freeze the formal AcrossWAM2 LIBERO dataset manifest.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("/9950backfile/zhangyafei/AcrossWAM/dataset/libero_merged_no_noops_20hz"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "manifests/libero_task_stratified_seed2026.json",
    )
    parser.add_argument("--ratio", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    episode_files = sorted((dataset / "meta/episodes").glob("*/*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No episode metadata parquet found under {dataset}")
    episodes_df = pd.concat([pd.read_parquet(path) for path in episode_files], ignore_index=True)
    episode_ids = [int(value) for value in episodes_df["episode_index"]]
    tasks = [normalize_task(value) for value in episodes_df["tasks"]]
    validation_ids = select_validation_episode_ids(
        episode_ids, tasks, ratio=args.ratio, strategy="task_stratified", seed=args.seed
    )

    episodes = []
    train_steps = validation_steps = 0
    for (_, row), episode_id, task in zip(episodes_df.iterrows(), episode_ids, tasks):
        length = int(row["length"])
        split = "validation" if episode_id in validation_ids else "train"
        if split == "validation":
            validation_steps += length
        else:
            train_steps += length
        episodes.append(
            {
                "episode_id": episode_id,
                "task": task,
                "length": length,
                "dataset_from_index": int(row["dataset_from_index"]),
                "dataset_to_index": int(row["dataset_to_index"]),
                "split": split,
            }
        )

    files = []
    for top in ("meta", "data", "videos"):
        for path in sorted((dataset / top).rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": path.relative_to(dataset).as_posix(),
                        "bytes": path.stat().st_size,
                        "sha256": sha256(path),
                    }
                )

    payload = {
        "schema_version": "acrosswam2-dataset-manifest/1.0",
        "dataset_name": dataset.name,
        "dataset_root": str(dataset),
        "split": {
            "algorithm": "task_stratified_sha256_v1",
            "ratio": args.ratio,
            "seed": args.seed,
            "train_episodes": len(episodes) - len(validation_ids),
            "validation_episodes": len(validation_ids),
            "train_steps": train_steps,
            "validation_steps": validation_steps,
            "unique_tasks": len(set(tasks)),
            "episode_overlap": 0,
        },
        "files": files,
        "episodes": episodes,
    }
    payload["manifest_sha256"] = canonical_hash(payload)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": "pass",
                "output": str(args.output.resolve()),
                "manifest_sha256": payload["manifest_sha256"],
                **payload["split"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
