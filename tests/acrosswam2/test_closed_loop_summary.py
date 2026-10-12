from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.acrosswam2.summarize_closed_loop import (
    EpisodeKey,
    exact_mcnemar_p,
    load_episodes,
    pairwise,
    summarize_method,
    wilson_interval,
)


def _write_run(root: Path, suite: str, successes: list[bool]) -> Path:
    run = root / ("run_" + "".join("1" if value else "0" for value in successes))
    path = run / "suites" / suite / "episodes.jsonl"
    path.parent.mkdir(parents=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, success in enumerate(successes):
            row = {
                "task_id": index // 2,
                "task_name": f"task_{index // 2}",
                "episode_idx": index % 2,
                "success": success,
            }
            handle.write(json.dumps(row) + "\n")
    return run


def test_summary_reports_micro_macro_and_pairing(tmp_path: Path) -> None:
    suite = "libero_spatial"
    run_a = _write_run(tmp_path, suite, [True, False, True, False])
    run_b = _write_run(tmp_path, suite, [True, True, False, False])
    rows_a = load_episodes(run_a, suite)
    rows_b = load_episodes(run_b, suite)
    assert set(rows_a) == set(rows_b)
    summary = summarize_method(rows_a, bootstrap_draws=100, bootstrap_seed=7)
    assert summary["episodes"] == 4
    assert summary["successes"] == 2
    assert summary["micro_success_rate"] == 0.5
    assert summary["macro_success_rate"] == 0.5
    comparison = pairwise("a", "b", rows_a, rows_b)
    assert comparison["a_only"] == 1
    assert comparison["b_only"] == 1
    assert comparison["exact_mcnemar_p"] == 1.0


def test_wilson_and_exact_mcnemar_boundaries() -> None:
    low, high = wilson_interval(100, 100)
    assert 0.96 < low < high == 1.0
    assert exact_mcnemar_p(0, 0) == 1.0
    assert exact_mcnemar_p(0, 6) == pytest.approx(0.03125)


def test_loader_fails_on_duplicate_episode_keys(tmp_path: Path) -> None:
    run = _write_run(tmp_path, "suite", [True, False])
    path = run / "suites" / "suite" / "episodes.jsonl"
    first = path.read_text(encoding="utf-8").splitlines()[0]
    with path.open("a", encoding="utf-8") as handle:
        handle.write(first + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        load_episodes(run, "suite")
