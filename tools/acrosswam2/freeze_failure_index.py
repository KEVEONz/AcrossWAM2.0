#!/usr/bin/env python3
"""Freeze paired task/episode outcome differences and failure-video inventory.

This is an objective index, not a manually labelled failure taxonomy. It reads
the exact paired run paths from an existing closed-loop summary and never
changes evaluator artifacts.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.acrosswam2.summarize_closed_loop import load_episodes


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _video_record(row: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    value = row.get("rollout_video_path")
    if value is None:
        return {"status": "not_recorded", "path": None}
    if not isinstance(value, str) or not value:
        raise ValueError("rollout_video_path must be a non-empty string or null")
    path = Path(value)
    if not path.is_absolute():
        path = run_dir / path
    # Do not follow a path from evaluator JSON outside its run directory.
    resolved = path.resolve()
    if not resolved.is_relative_to(run_dir.resolve()):
        raise ValueError(f"rollout video path escapes run directory: {path}")
    if not resolved.is_file():
        return {"status": "missing", "path": str(resolved)}
    return {"status": "present", "path": str(resolved), "bytes": resolved.stat().st_size}


def build_index(summary_path: Path) -> dict[str, Any]:
    summary_path = summary_path.resolve()
    source = json.loads(summary_path.read_text(encoding="utf-8"))
    if source.get("schema_version") != "acrosswam2-paired-closed-loop/1.0":
        raise ValueError("unrecognized paired summary schema")
    if source.get("status") != "PASS" or source.get("episode_pairing") != "exact":
        raise ValueError("paired summary has not passed exact-pairing gate")
    suite = str(source["suite"])
    runs = {str(label): Path(path).resolve() for label, path in source["runs"].items()}
    if "e1" not in runs or len(runs) < 2:
        raise ValueError("at least e1 and one comparison arm are required")
    loaded = {label: load_episodes(run_dir, suite) for label, run_dir in runs.items()}
    keys = set(loaded["e1"])
    if any(set(rows) != keys for rows in loaded.values()):
        raise ValueError("episode keys are not exactly paired")
    if any(len(rows) != source["methods"][label]["episodes"] for label, rows in loaded.items()):
        raise ValueError("episode count differs from frozen paired summary")
    if any(sum(bool(row["success"]) for row in rows.values()) != source["methods"][label]["successes"]
           for label, rows in loaded.items()):
        raise ValueError("success count differs from frozen paired summary")

    labels = list(runs)
    inputs = {}
    for label, run_dir in runs.items():
        episode_file = run_dir / "suites" / suite / "episodes.jsonl"
        inputs[label] = {"run_dir": str(run_dir), "episodes_sha256": _sha256(episode_file)}

    task_rows: list[dict[str, Any]] = []
    for task_id, task_name in sorted({(key.task_id, key.task_name) for key in keys}):
        task_keys = sorted(key for key in keys if (key.task_id, key.task_name) == (task_id, task_name))
        success = {label: sum(bool(loaded[label][key]["success"]) for key in task_keys) for label in labels}
        task_rows.append({
            "task_id": task_id,
            "task_name": task_name,
            "episodes": len(task_keys),
            "successes": success,
            "delta_successes_vs_e1": {label: success[label] - success["e1"] for label in labels if label != "e1"},
        })

    episodes = []
    videos = {label: {"present": 0, "missing": 0, "not_recorded": 0} for label in labels}
    for key in sorted(keys):
        outcomes = {label: bool(loaded[label][key]["success"]) for label in labels}
        video_records = {}
        for label in labels:
            record = _video_record(loaded[label][key], runs[label])
            videos[label][record["status"]] += 1
            video_records[label] = record
        episodes.append({
            "task_id": key.task_id,
            "task_name": key.task_name,
            "episode_idx": key.episode_idx,
            "success": outcomes,
            "discordant_vs_e1": {label: outcomes[label] != outcomes["e1"] for label in labels if label != "e1"},
            "failure_videos": {label: video_records[label] for label in labels if not outcomes[label]},
        })
    return {
        "schema_version": "acrosswam2-failure-video-index/1.0",
        "source_paired_summary": str(summary_path),
        "source_paired_summary_sha256": _sha256(summary_path),
        "suite": suite,
        "status": "PASS" if all(counts["missing"] == 0 for counts in videos.values()) else "VIDEO_MISSING",
        "evidence_scope": "Objective success/failure and video-path inventory only; no manual failure categories or video-content claims.",
        "inputs": inputs,
        "task_differences": task_rows,
        "video_inventory": videos,
        "episodes": episodes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build_index(args.paired_summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "tasks": len(result["task_differences"]), "episodes": len(result["episodes"]),
                      "video_inventory": result["video_inventory"]}, ensure_ascii=False))
    return 0 if result["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
