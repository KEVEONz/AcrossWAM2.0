from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.acrosswam2.freeze_failure_index import build_index


def _fixture(tmp_path: Path) -> Path:
    runs = {}
    for label, successes in {"e1": [True, False], "e2r": [False, True]}.items():
        run = tmp_path / label
        suite_dir = run / "suites" / "libero_10"
        suite_dir.mkdir(parents=True)
        rows = []
        for idx, success in enumerate(successes):
            video = suite_dir / f"failure_{idx}.mp4"
            if not success:
                video.write_bytes(b"video")
            rows.append({"task_id": 0, "task_name": "task", "episode_idx": idx,
                         "success": success, "rollout_video_path": str(video) if not success else None})
        (suite_dir / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        runs[label] = str(run)
    summary = tmp_path / "paired_summary.json"
    summary.write_text(json.dumps({"schema_version": "acrosswam2-paired-closed-loop/1.0",
                                   "status": "PASS", "episode_pairing": "exact", "suite": "libero_10",
                                   "runs": runs, "methods": {label: {"episodes": 2, "successes": 1}
                                                               for label in runs}}))
    return summary


def test_index_freezes_discordance_and_video_inventory(tmp_path: Path) -> None:
    result = build_index(_fixture(tmp_path))
    assert result["status"] == "PASS"
    assert len(result["episodes"]) == 2
    assert all(row["discordant_vs_e1"]["e2r"] for row in result["episodes"])
    assert result["video_inventory"]["e1"]["present"] == 1
    assert result["task_differences"][0]["delta_successes_vs_e1"]["e2r"] == 0


def test_index_rejects_mutated_outcomes(tmp_path: Path) -> None:
    summary = _fixture(tmp_path)
    run = tmp_path / "e2r" / "suites" / "libero_10" / "episodes.jsonl"
    rows = [json.loads(line) for line in run.read_text().splitlines()]
    rows[0]["success"] = True
    run.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="success count differs"):
        build_index(summary)


def test_index_rejects_escaped_video_path(tmp_path: Path) -> None:
    summary = _fixture(tmp_path)
    run = tmp_path / "e1" / "suites" / "libero_10" / "episodes.jsonl"
    rows = [json.loads(line) for line in run.read_text().splitlines()]
    rows[1]["rollout_video_path"] = str(tmp_path / "outside.mp4")
    run.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="escapes run directory"):
        build_index(summary)
