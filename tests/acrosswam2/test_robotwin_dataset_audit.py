from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from tools.acrosswam2.audit_robotwin_lerobot_v3 import audit_dataset


def _fixture_root(tmp_path: Path) -> Path:
    root = tmp_path / "robotwin"
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "meta").mkdir(exist_ok=True)
    (root / "data/chunk-000").mkdir(parents=True)
    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist"):
        (root / "videos" / f"observation.images.{camera}" / "chunk-000").mkdir(parents=True)
        (root / "videos" / f"observation.images.{camera}" / "chunk-000/file-000.mp4").write_bytes(b"fixture")

    info = {
        "codebase_version": "v3.0",
        "robot_type": "aloha",
        "total_episodes": 2,
        "total_frames": 5,
        "total_tasks": 1,
        "fps": 30,
        "splits": {"train": "0:2"},
        "features": {
            "action": {"shape": [16]},
            "observation.state": {"shape": [16]},
            **{f"observation.images.{camera}": {"dtype": "video"} for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info))
    (root / "meta/modality.json").write_text(
        json.dumps({"video": {camera: {} for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")}})
    )
    pq.write_table(pa.table({"task_index": [0], "task": ["fixture"]}), root / "meta/tasks.parquet")
    pq.write_table(
        pa.table(
            {
                "episode_index": [0, 1],
                "length": [3, 2],
                "tasks": [["fixture task"], ["fixture task"]],
                **{
                    f"videos/observation.images.{camera}/{field}": [0, 0]
                    for camera in ("cam_high", "cam_left_wrist", "cam_right_wrist")
                    for field in ("chunk_index", "file_index")
                },
            }
        ),
        root / "meta/episodes/chunk-000/file-000.parquet",
    )
    pq.write_table(
        pa.table({"episode_index": [0, 0, 0, 1, 1], "frame_index": [0, 1, 2, 0, 1]}),
        root / "data/chunk-000/file-000.parquet",
    )
    return root


def test_robotwin_dataset_audit_passes_complete_fixture(tmp_path: Path) -> None:
    report = audit_dataset(_fixture_root(tmp_path))
    assert report["status"] == "PASS"
    assert report["dataset_identity"]["declared_frames"] == 5
    assert report["dataset_identity"]["episode_length_min_median_max"] == [2, 2.5, 3]
    assert all(camera["missing_references"] == [] for camera in report["camera_shards"].values())


def test_robotwin_dataset_audit_fails_on_missing_referenced_video(tmp_path: Path) -> None:
    root = _fixture_root(tmp_path)
    (root / "videos/observation.images.cam_left_wrist/chunk-000/file-000.mp4").unlink()
    report = audit_dataset(root)
    assert report["status"] == "FAIL"
    assert any("cam_left_wrist" in error and "missing" in error for error in report["errors"])
