"""Content-addressed, episode-level split manifests for LeRobot datasets.

Video/data payloads are intentionally not hashed here. The manifest pins the
small LeRobot metadata/index files that define episode identity and task text.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

SPLIT_MANIFEST_SCHEMA = "acrosswam2-dataset-manifest/1.0"


def canonical_sha256(payload: dict) -> str:
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_file_hashes(dataset_root: Path | str) -> dict[str, str]:
    """Hash the small identity/split metadata, never video or data payloads."""
    root = Path(dataset_root).resolve()
    fixed = [root / "meta/info.json", root / "meta/modality.json", root / "meta/tasks.parquet"]
    episode_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    required = [*fixed, *episode_files]
    missing = [str(path) for path in required if not path.is_file()]
    if missing or not episode_files:
        raise FileNotFoundError(f"LeRobot split metadata missing: {missing or 'episode parquet'}")
    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in required
    }


def _normalize_task(value: object) -> str:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else ""
    elif hasattr(value, "tolist"):
        value = value.tolist()
        if isinstance(value, (list, tuple)):
            value = value[0] if value else ""
    return " ".join(str(value or "").casefold().split()) or "<missing-task>"


def resolve_validation_episode_ids(
    manifest_path: Path | str,
    *,
    dataset_root: Path | str,
    episode_ids: Sequence[int],
    episode_tasks: Sequence[str],
    ratio: float,
    strategy: str,
    seed: int,
) -> set[int]:
    """Validate a frozen split against current source metadata and loader rules.

    Fail closed on stale data, changed split settings, manifest edits, task/ID
    drift, or a selector implementation that would now produce different IDs.
    """
    from .datasets import select_validation_episode_ids

    path = Path(manifest_path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = raw.get("manifest_sha256")
    payload = {key: value for key, value in raw.items() if key != "manifest_sha256"}
    if raw.get("schema_version") != SPLIT_MANIFEST_SCHEMA:
        raise ValueError(f"unsupported episode split manifest schema: {raw.get('schema_version')!r}")
    if raw.get("manifest_type") != "episode_split":
        raise ValueError("dataset manifest is not an episode-split manifest")
    if not recorded_hash or canonical_sha256(payload) != recorded_hash:
        raise ValueError("episode split manifest self-hash mismatch")

    root = Path(dataset_root).resolve()
    if payload.get("dataset_name") != root.name:
        raise ValueError(
            f"split manifest dataset name {payload.get('dataset_name')!r} does not match {root.name!r}"
        )
    expected_hashes = payload.get("metadata_sha256")
    current_hashes = metadata_file_hashes(root)
    if expected_hashes != current_hashes:
        raise ValueError("episode split manifest source metadata SHA-256 mismatch")

    split_cfg = payload.get("split", {})
    requested = (float(ratio), str(strategy).strip().lower(), int(seed))
    frozen = (
        float(split_cfg.get("ratio", -1)),
        str(split_cfg.get("strategy", "")).strip().lower(),
        int(split_cfg.get("seed", -1)),
    )
    if requested != frozen:
        raise ValueError(f"loader split settings {requested} do not match frozen manifest {frozen}")
    if len(episode_ids) != len(episode_tasks):
        raise ValueError("loader episode IDs and tasks have different lengths")

    ids = [int(value) for value in episode_ids]
    tasks = [_normalize_task(value) for value in episode_tasks]
    current_by_id = dict(zip(ids, tasks))
    records = payload.get("episodes", [])
    record_ids = [int(record["episode_id"]) for record in records]
    if len(record_ids) != len(set(record_ids)) or set(record_ids) != set(ids):
        raise ValueError("frozen manifest episodes do not exactly cover current dataset episodes")
    manifest_tasks: dict[int, str] = {}
    validation_ids: set[int] = set()
    training_ids: set[int] = set()
    for record in records:
        episode_id = int(record["episode_id"])
        task = _normalize_task(record.get("task", ""))
        if task != current_by_id[episode_id]:
            raise ValueError(f"task text mismatch for episode {episode_id}")
        manifest_tasks[episode_id] = task
        split = record.get("split")
        if split == "validation":
            validation_ids.add(episode_id)
        elif split == "train":
            training_ids.add(episode_id)
        else:
            raise ValueError(f"invalid split assignment for episode {episode_id}: {split!r}")
    if training_ids & validation_ids or training_ids | validation_ids != set(ids):
        raise ValueError("frozen train/validation episode assignments are not a disjoint partition")

    selected_by_loader = select_validation_episode_ids(
        ids, tasks, ratio=ratio, strategy=strategy, seed=seed
    )
    if selected_by_loader != validation_ids:
        raise ValueError("frozen validation IDs differ from the current loader split algorithm")
    if int(split_cfg.get("train_episodes", -1)) != len(training_ids):
        raise ValueError("frozen manifest train episode count is inconsistent")
    if int(split_cfg.get("validation_episodes", -1)) != len(validation_ids):
        raise ValueError("frozen manifest validation episode count is inconsistent")
    return validation_ids

