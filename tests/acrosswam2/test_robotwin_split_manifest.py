from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import numpy as np
import pytest
from omegaconf import OmegaConf

from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config
from starVLA.dataloader.gr00t_lerobot.split_manifest import resolve_validation_episode_ids
from starVLA.dataloader.gr00t_lerobot.datasets import LeRobotSingleDataset
from tools.acrosswam2.freeze_robotwin_split import build_manifest

ROOT = Path(__file__).resolve().parents[2]


def test_robotwin_smoke_config_pins_16d_horizon_and_frozen_split() -> None:
    config_path = ROOT / "starVLA/config/training/acrosswam2_robotwin_e1_smoke.yaml"
    cfg = OmegaConf.load(config_path)
    policy_cfg = AcrossWAM2Config.from_omegaconf(cfg)
    data = cfg.datasets.vla_data
    assert policy_cfg.action.action_dim == 16
    assert policy_cfg.action.state_dim == 16
    assert policy_cfg.action.horizon == 12
    assert data.data_mix == "robotwin_merged"
    assert data.train_split_all is False
    assert data.val_split_strategy == "task_stratified"
    assert int(data.val_split_seed) == 2026
    assert data.episode_split_manifest == policy_cfg.dataset_manifest
    assert policy_cfg.formal_run is False


def _write_fixture(root: Path) -> list[int]:
    (root / "meta/episodes/chunk-000").mkdir(parents=True)
    (root / "meta/info.json").write_text(
        json.dumps(
            {
                "codebase_version": "v3.0",
                "robot_type": "aloha",
                "fps": 30,
                "total_episodes": 7,
                "total_frames": 70,
                "features": {"action": {"shape": [16]}, "observation.state": {"shape": [16]}},
            }
        ),
        encoding="utf-8",
    )
    (root / "meta/modality.json").write_text("{}", encoding="utf-8")
    pq.write_table(pa.table({"task_index": [0, 1, 2], "task": ["fold", "place", "singleton"]}), root / "meta/tasks.parquet")
    rows = [
        {"episode_index": idx, "length": 10, "tasks": [task], "dataset_from_index": idx * 10, "dataset_to_index": (idx + 1) * 10}
        for idx, task in enumerate(["Fold Towel", "fold towel", "fold towel", "Place Bowl", "place bowl", "place bowl", "one-off task"])
    ]
    pq.write_table(pa.Table.from_pylist(rows), root / "meta/episodes/chunk-000/file-000.parquet")
    return list(range(len(rows)))


def test_frozen_robotwin_split_is_exact_partition_and_loader_resolver_accepts_it(tmp_path: Path) -> None:
    dataset = tmp_path / "robotwin_merged"
    ids = _write_fixture(dataset)
    manifest = build_manifest(dataset, ratio=0.01, seed=2026)
    manifest_path = tmp_path / "robotwin_split.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    validation_ids = resolve_validation_episode_ids(
        manifest_path,
        dataset_root=dataset,
        episode_ids=ids,
        episode_tasks=[row["task"] for row in manifest["episodes"]],
        ratio=0.01,
        strategy="task_stratified",
        seed=2026,
    )
    training_ids = set(ids) - validation_ids
    assert len(validation_ids) == 2  # one from each repeated instruction group
    assert training_ids.isdisjoint(validation_ids)
    assert training_ids | validation_ids == set(ids)
    assert manifest["split"]["actual_validation_fraction"] == pytest.approx(2 / 7)
    assert manifest["split"]["singleton_groups_in_validation"] == 0

    # Exercise the same mode-split method used by the production LeRobot loader
    # without initializing video readers, transforms, or payload files.
    loader = object.__new__(LeRobotSingleDataset)
    task_by_id = {idx: row["task"] for idx, row in enumerate(manifest["episodes"])}
    loader._all_trajectory_ids = np.asarray(ids, dtype=np.int64)
    loader._all_trajectory_lengths = np.full(len(ids), 10, dtype=np.int64)
    loader._episode_task = lambda episode_id: task_by_id[int(episode_id)]
    loader._split_mode = "train"
    loader._val_tail_ratio = 0.01
    loader._val_split_strategy = "task_stratified"
    loader._val_split_seed = 2026
    loader._episode_split_manifest = manifest_path
    loader._dataset_path = dataset
    loader._build_mode_split_from_trajectories()
    assert set(loader._trajectory_ids.tolist()) == training_ids
    loader._split_mode = "val"
    loader._build_mode_split_from_trajectories()
    assert set(loader._trajectory_ids.tolist()) == validation_ids
    loader._split_mode = "all"
    with pytest.raises(ValueError, match="requires split mode 'train' or 'val'"):
        loader._build_mode_split_from_trajectories()


def test_frozen_split_fails_closed_on_config_or_source_drift(tmp_path: Path) -> None:
    dataset = tmp_path / "robotwin_merged"
    ids = _write_fixture(dataset)
    manifest = build_manifest(dataset, ratio=0.01, seed=2026)
    manifest_path = tmp_path / "robotwin_split.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    tasks = [row["task"] for row in manifest["episodes"]]

    with pytest.raises(ValueError, match="do not match frozen manifest"):
        resolve_validation_episode_ids(
            manifest_path,
            dataset_root=dataset,
            episode_ids=ids,
            episode_tasks=tasks,
            ratio=0.02,
            strategy="task_stratified",
            seed=2026,
        )

    (dataset / "meta/info.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata SHA-256 mismatch"):
        resolve_validation_episode_ids(
            manifest_path,
            dataset_root=dataset,
            episode_ids=ids,
            episode_tasks=tasks,
            ratio=0.01,
            strategy="task_stratified",
            seed=2026,
        )


def test_frozen_split_rejects_manifest_edit(tmp_path: Path) -> None:
    dataset = tmp_path / "robotwin_merged"
    ids = _write_fixture(dataset)
    manifest = build_manifest(dataset, ratio=0.01, seed=2026)
    manifest["episodes"][0]["split"] = "tampered"
    manifest_path = tmp_path / "robotwin_split.json"
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="self-hash mismatch"):
        resolve_validation_episode_ids(
            manifest_path,
            dataset_root=dataset,
            episode_ids=ids,
            episode_tasks=[row["task"] for row in manifest["episodes"]],
            ratio=0.01,
            strategy="task_stratified",
            seed=2026,
        )

