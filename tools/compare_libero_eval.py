#!/usr/bin/env python3
"""Compare two LIBERO benchmark runs episode-by-episode.

The official launcher writes one ``episodes.jsonl`` file per suite.  Runs that
use the same seed and trial count can therefore be paired by suite, task, and
episode index.  A paired comparison is more informative than comparing two
aggregate success rates because McNemar's test uses only episodes on which the
two policies disagree.

Example:
    python tools/compare_libero_eval.py \
        --a results/eval_runs/libero/libero_sft_self/20260719_185241_official \
        --b results/eval_runs/libero/libero_qwen35_0p8b_sft/20260809_160827_official \
        --label-a qwen3_vl_2b --label-b qwen35_0p8b \
        --output-json docs/metrics/libero_qwen35_0p8b_paired.json
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from math import comb
from pathlib import Path
from typing import Iterable

DEFAULT_SUITES = ("libero_10", "libero_object", "libero_goal", "libero_spatial")


@dataclass(frozen=True)
class EpisodeKey:
    suite: str
    task_id: int
    task_name: str
    episode_idx: int


@dataclass
class Comparison:
    suite: str
    paired_episodes: int
    success_a: int
    success_b: int
    rate_a: float
    rate_b: float
    delta: float
    a_only: int
    b_only: int
    mcnemar_p: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="Reference LIBERO run directory.")
    parser.add_argument("--b", required=True, help="Variant LIBERO run directory.")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    parser.add_argument("--suites", nargs="+", default=list(DEFAULT_SUITES))
    parser.add_argument("--output-json", help="Optional path for a machine-readable report.")
    return parser.parse_args()


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    """Two-sided exact McNemar p-value for the discordant pairs."""
    n = a_only + b_only
    if n == 0:
        return 1.0
    k = min(a_only, b_only)
    lower_tail = sum(comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * lower_tail)


def _episodes_path(run_dir: Path, suite: str) -> Path:
    return run_dir / "suites" / suite / "episodes.jsonl"


def load_suite(run_dir: Path, suite: str) -> dict[EpisodeKey, bool]:
    path = _episodes_path(run_dir, suite)
    if not path.is_file():
        raise FileNotFoundError(f"missing suite record: {path}")

    episodes: dict[EpisodeKey, bool] = {}
    task_names: dict[int, str] = {}
    with path.open(encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
                task_id = int(record["task_id"])
                episode_idx = int(record["episode_idx"])
                success = bool(record["success"])
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid episode at {path}:{line_no}: {exc}") from exc

            task_name = str(record.get("task_name", ""))
            previous_name = task_names.setdefault(task_id, task_name)
            if previous_name != task_name:
                raise ValueError(
                    f"task_id={task_id} maps to both {previous_name!r} and {task_name!r} in {path}"
                )

            key = EpisodeKey(suite=suite, task_id=task_id, task_name=task_name, episode_idx=episode_idx)
            if key in episodes:
                raise ValueError(f"duplicate episode {key} in {path}")
            episodes[key] = success

    if not episodes:
        raise ValueError(f"no episodes found in {path}")
    return episodes


def compare_suite(
    suite: str,
    episodes_a: dict[EpisodeKey, bool],
    episodes_b: dict[EpisodeKey, bool],
) -> tuple[Comparison, int, int]:
    shared = sorted(set(episodes_a) & set(episodes_b), key=lambda k: (k.task_id, k.task_name, k.episode_idx))
    if not shared:
        raise ValueError(f"suite {suite!r} has no paired episodes")

    a_only = sum(episodes_a[key] and not episodes_b[key] for key in shared)
    b_only = sum(episodes_b[key] and not episodes_a[key] for key in shared)
    success_a = sum(episodes_a[key] for key in shared)
    success_b = sum(episodes_b[key] for key in shared)
    n = len(shared)
    comparison = Comparison(
        suite=suite,
        paired_episodes=n,
        success_a=success_a,
        success_b=success_b,
        rate_a=success_a / n,
        rate_b=success_b / n,
        delta=(success_b - success_a) / n,
        a_only=a_only,
        b_only=b_only,
        mcnemar_p=exact_mcnemar_p(a_only, b_only),
    )
    return comparison, len(episodes_a) - n, len(episodes_b) - n


def pooled_comparison(rows: Iterable[Comparison]) -> Comparison:
    rows = list(rows)
    n = sum(row.paired_episodes for row in rows)
    if n == 0:
        raise ValueError("cannot pool an empty comparison")
    success_a = sum(row.success_a for row in rows)
    success_b = sum(row.success_b for row in rows)
    a_only = sum(row.a_only for row in rows)
    b_only = sum(row.b_only for row in rows)
    return Comparison(
        suite="POOLED",
        paired_episodes=n,
        success_a=success_a,
        success_b=success_b,
        rate_a=success_a / n,
        rate_b=success_b / n,
        delta=(success_b - success_a) / n,
        a_only=a_only,
        b_only=b_only,
        mcnemar_p=exact_mcnemar_p(a_only, b_only),
    )


def _print_table(rows: list[Comparison], label_a: str, label_b: str) -> None:
    header = (
        f"{'suite':18} {'n':>5} {label_a:>16} {label_b:>16} {'delta':>9} "
        f"{f'{label_a}-only':>14} {f'{label_b}-only':>14} {'p':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row.suite:18} {row.paired_episodes:5d} "
            f"{row.success_a:4d}/{row.paired_episodes:<4d} ({row.rate_a:6.1%}) "
            f"{row.success_b:4d}/{row.paired_episodes:<4d} ({row.rate_b:6.1%}) "
            f"{row.delta:+8.1%} {row.a_only:14d} {row.b_only:14d} {row.mcnemar_p:10.4g}"
        )


def main() -> int:
    args = parse_args()
    run_a = Path(args.a)
    run_b = Path(args.b)

    rows: list[Comparison] = []
    unmatched: dict[str, dict[str, int]] = {}
    for suite in args.suites:
        episodes_a = load_suite(run_a, suite)
        episodes_b = load_suite(run_b, suite)
        row, only_a, only_b = compare_suite(suite, episodes_a, episodes_b)
        rows.append(row)
        unmatched[suite] = {args.label_a: only_a, args.label_b: only_b}
        if only_a or only_b:
            print(f"[warn] {suite}: unpaired episodes {args.label_a}={only_a}, {args.label_b}={only_b}")

    pooled = pooled_comparison(rows)
    _print_table([*rows, pooled], args.label_a, args.label_b)
    verdict = "significant" if pooled.mcnemar_p < 0.05 else "not significant"
    print(
        f"\npooled delta: {100 * pooled.delta:+.2f} percentage points; "
        f"exact McNemar p={pooled.mcnemar_p:.4g} ({verdict} at 0.05)."
    )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "run_a": str(run_a),
            "run_b": str(run_b),
            "label_a": args.label_a,
            "label_b": args.label_b,
            "suites": [asdict(row) for row in rows],
            "pooled": asdict(pooled),
            "unmatched": unmatched,
        }
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
