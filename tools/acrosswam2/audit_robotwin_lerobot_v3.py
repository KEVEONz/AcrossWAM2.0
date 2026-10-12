#!/usr/bin/env python3
"""Read-only structural audit for the merged RoboTwin LeRobot v3 dataset.

The audit intentionally hashes only the small index/metadata artifacts; it does
not read or hash the large video payloads. It verifies episode/frame accounting,
camera shard references, and optionally decodes one frame from each camera.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


DEFAULT_ROOT = Path("/9950backfile/zhangyafei/AcrossWAM/dataset/robotwin_merged")
DEFAULT_OUTPUT = Path(
    "/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/robotwin_dataset_audit_20261004.json"
)
CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def audit_dataset(root: Path, *, decode_sample_videos: bool = False) -> dict[str, Any]:
    import pyarrow.parquet as pq

    root = root.resolve()
    info_path = root / "meta/info.json"
    modality_path = root / "meta/modality.json"
    tasks_path = root / "meta/tasks.parquet"
    if not all(path.is_file() for path in (info_path, modality_path, tasks_path)):
        missing = [str(p) for p in (info_path, modality_path, tasks_path) if not p.is_file()]
        raise FileNotFoundError(f"required LeRobot metadata missing: {missing}")

    info = json.loads(info_path.read_text())
    modality = json.loads(modality_path.read_text())
    episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    data_files = sorted((root / "data").rglob("*.parquet"))
    if not episode_files or not data_files:
        raise FileNotFoundError("no episode metadata or data parquet files found")

    episode_columns = ["episode_index", "length", "tasks"]
    for camera in CAMERAS:
        episode_columns += [
            f"videos/observation.images.{camera}/chunk_index",
            f"videos/observation.images.{camera}/file_index",
        ]
    episode_tables = [pq.read_table(path, columns=episode_columns) for path in episode_files]
    episodes = episode_tables[0] if len(episode_tables) == 1 else __import__("pyarrow").concat_tables(episode_tables)
    episode_ids = np.asarray(episodes["episode_index"].combine_chunks().to_numpy(), dtype=np.int64)
    lengths = np.asarray(episodes["length"].combine_chunks().to_numpy(), dtype=np.int64)
    declared_episodes = int(info["total_episodes"])
    errors: list[str] = []

    task_rows = episodes["tasks"].combine_chunks().to_pylist()
    normalized_tasks: list[str] = []
    for task_value in task_rows:
        task = task_value[0] if isinstance(task_value, (list, tuple)) and task_value else task_value
        normalized_tasks.append(" ".join(re.sub(r"\s+", " ", str(task or "").casefold()).split()) or "<missing-task>")
    task_frequency = Counter(normalized_tasks)
    repeated_tasks = [count for count in task_frequency.values() if count >= 2]
    task_stratified_validation_count_1pct = sum(
        min(max(1, int(count * 0.01)), count - 1) for count in repeated_tasks
    )

    if len(episode_ids) != declared_episodes:
        errors.append(f"episode metadata rows {len(episode_ids)} != declared {declared_episodes}")
    if not np.array_equal(np.sort(episode_ids), np.arange(declared_episodes, dtype=np.int64)):
        errors.append("episode_index is not a unique contiguous range [0,total_episodes)")
    if np.any(lengths <= 0):
        errors.append("one or more episode lengths are non-positive")

    row_counts = {str(path.relative_to(root)): int(pq.read_metadata(path).num_rows) for path in data_files}
    data_rows = int(sum(row_counts.values()))
    declared_frames = int(info["total_frames"])
    if data_rows != declared_frames:
        errors.append(f"data parquet rows {data_rows} != declared total_frames {declared_frames}")

    all_episode_index: list[np.ndarray] = []
    all_frame_index: list[np.ndarray] = []
    for path in data_files:
        table = pq.read_table(path, columns=["episode_index", "frame_index"])
        all_episode_index.append(
            np.asarray(table["episode_index"].combine_chunks().to_numpy(), dtype=np.int64)
        )
        all_frame_index.append(np.asarray(table["frame_index"].combine_chunks().to_numpy(), dtype=np.int64))
    data_episode_ids = np.concatenate(all_episode_index)
    frame_ids = np.concatenate(all_frame_index)
    if data_episode_ids.size and (
        int(data_episode_ids.min()) < 0 or int(data_episode_ids.max()) >= declared_episodes
    ):
        errors.append("data contains an episode_index outside the declared episode range")
    frame_counts = np.bincount(data_episode_ids, minlength=declared_episodes)
    frame_min = np.full(declared_episodes, np.iinfo(np.int64).max, dtype=np.int64)
    frame_max = np.full(declared_episodes, -1, dtype=np.int64)
    np.minimum.at(frame_min, data_episode_ids, frame_ids)
    np.maximum.at(frame_max, data_episode_ids, frame_ids)
    if not np.array_equal(frame_counts, lengths):
        errors.append("per-episode frame counts disagree with meta/episodes length")
    if not (np.all(frame_min == 0) and np.array_equal(frame_max, lengths - 1)):
        errors.append("per-episode frame indices do not span [0,length-1]")
    unique_pairs = int(np.unique(np.stack((data_episode_ids, frame_ids), axis=1), axis=0).shape[0])
    if unique_pairs != data_rows:
        errors.append(f"duplicate (episode_index,frame_index) rows detected: {data_rows - unique_pairs}")

    camera_reports: dict[str, Any] = {}
    for camera in CAMERAS:
        chunk_col = f"videos/observation.images.{camera}/chunk_index"
        file_col = f"videos/observation.images.{camera}/file_index"
        chunks = np.asarray(episodes[chunk_col].combine_chunks().to_numpy(), dtype=np.int64)
        files = np.asarray(episodes[file_col].combine_chunks().to_numpy(), dtype=np.int64)
        refs = sorted(set(zip(chunks.tolist(), files.tolist())))
        video_root = root / "videos" / f"observation.images.{camera}"
        missing: list[str] = []
        for chunk_index, file_index in refs:
            rel = Path(f"chunk-{chunk_index:03d}") / f"file-{file_index:03d}.mp4"
            if not (video_root / rel).is_file():
                missing.append(str(Path("videos") / video_root.name / rel))
        actual = sorted(video_root.rglob("*.mp4"))
        orphan_count = len(actual) - len(refs)
        if missing:
            errors.append(f"{camera} has {len(missing)} missing referenced video shards")
        if orphan_count:
            errors.append(f"{camera} has {orphan_count} unreferenced mp4 shards")
        report: dict[str, Any] = {
            "episode_count": int(len(chunks)),
            "unique_referenced_shards": len(refs),
            "physical_mp4_shards": len(actual),
            "missing_references": missing,
            "orphan_shard_count": orphan_count,
        }
        if decode_sample_videos and len(episodes):
            try:
                import av

                first_chunk, first_file = int(chunks[0]), int(files[0])
                sample_path = video_root / f"chunk-{first_chunk:03d}" / f"file-{first_file:03d}.mp4"
                container = av.open(str(sample_path))
                stream = container.streams.video[0]
                decoded = next(container.decode(video=0))
                report["decoded_sample"] = {
                    "path": str(sample_path),
                    "codec": stream.codec_context.name,
                    "width": int(stream.width),
                    "height": int(stream.height),
                    "fps": float(stream.average_rate),
                    "first_frame_shape_rgb": list(decoded.to_ndarray(format="rgb24").shape),
                }
                container.close()
            except Exception as exc:  # keep failure explicit in the audit
                errors.append(f"{camera} sample video decode failed: {type(exc).__name__}: {exc}")
                report["decoded_sample"] = {"status": "failed", "error": f"{type(exc).__name__}: {exc}"}
        camera_reports[camera] = report

    tasks_meta = pq.read_metadata(tasks_path)
    if int(tasks_meta.num_rows) != int(info["total_tasks"]):
        errors.append(f"tasks.parquet rows {tasks_meta.num_rows} != declared total_tasks {info['total_tasks']}")
    for camera in CAMERAS:
        key = f"observation.images.{camera}"
        feature = info.get("features", {}).get(key, {})
        if feature.get("dtype") != "video":
            errors.append(f"{key} is not declared as a video feature")
        if camera not in modality.get("video", {}):
            errors.append(f"{camera} missing from modality.json video mapping")

    hashed_metadata = [info_path, modality_path, tasks_path, *episode_files]
    metadata_hashes = {
        str(path.relative_to(root)): _sha256(path) for path in hashed_metadata
    }
    output = {
        "schema_version": "acrosswam2-robotwin-dataset-audit/1.0",
        "status": "PASS" if not errors else "FAIL",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(root),
        "dataset_identity": {
            "codebase_version": info.get("codebase_version"),
            "robot_type": info.get("robot_type"),
            "fps": info.get("fps"),
            "declared_episodes": declared_episodes,
            "episode_metadata_rows": int(len(episode_ids)),
            "declared_frames": declared_frames,
            "data_parquet_rows": data_rows,
            "declared_tasks": int(info.get("total_tasks", -1)),
            "task_table_rows": int(tasks_meta.num_rows),
            "normalized_episode_instruction_count": len(task_frequency),
            "singleton_episode_instruction_groups": sum(count == 1 for count in task_frequency.values()),
            "repeated_episode_instruction_groups": len(repeated_tasks),
            "episodes_in_repeated_instruction_groups": sum(repeated_tasks),
            "loader_task_stratified_val_count_if_ratio_0_01": task_stratified_validation_count_1pct,
            "loader_task_stratified_val_fraction_if_ratio_0_01": (
                task_stratified_validation_count_1pct / declared_episodes if declared_episodes else 0.0
            ),
            "train_split": info.get("splits", {}).get("train"),
            "evaluation_split_present": any(key != "train" for key in info.get("splits", {})),
            "action_shape": info.get("features", {}).get("action", {}).get("shape"),
            "state_shape": info.get("features", {}).get("observation.state", {}).get("shape"),
            "camera_features": [f"observation.images.{camera}" for camera in CAMERAS],
            "episode_length_min_median_max": [
                int(lengths.min()), float(np.median(lengths)), int(lengths.max())
            ],
        },
        "data_parquet_files": row_counts,
        "camera_shards": camera_reports,
        "metadata_sha256": metadata_hashes,
        "payload_hashing": "data parquet and video payload contents are not SHA-256 hashed by this audit",
        "errors": errors,
    }
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--decode-sample-videos", action="store_true")
    args = parser.parse_args()
    result = audit_dataset(args.root, decode_sample_videos=args.decode_sample_videos)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output), "errors": result["errors"]}, indent=2))
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
