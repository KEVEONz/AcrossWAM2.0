#!/usr/bin/env python3
"""Aggregate exactly paired LIBERO runs with confidence intervals and paired tests."""
from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True, order=True)
class EpisodeKey:
    task_id: int
    task_name: str
    episode_idx: int


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        raise ValueError("Wilson interval requires total > 0")
    rate = successes / total
    denominator = 1.0 + z * z / total
    centre = (rate + z * z / (2.0 * total)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - radius), min(1.0, centre + radius)


def exact_mcnemar_p(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    lower = sum(math.comb(discordant, index) for index in range(min(a_only, b_only) + 1))
    return min(1.0, 2.0 * lower / (2**discordant))


def _episodes_path(run_dir: Path, suite: str) -> Path:
    return run_dir / "suites" / suite / "episodes.jsonl"


def load_episodes(run_dir: Path, suite: str) -> dict[EpisodeKey, dict[str, Any]]:
    path = _episodes_path(run_dir, suite)
    if not path.is_file():
        raise FileNotFoundError(f"missing episode file: {path}")
    rows: dict[EpisodeKey, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                key = EpisodeKey(
                    task_id=int(row["task_id"]),
                    task_name=str(row["task_name"]),
                    episode_idx=int(row["episode_idx"]),
                )
                success = row["success"]
            except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid episode at {path}:{line_number}: {exc}") from exc
            if not isinstance(success, bool):
                raise ValueError(f"non-boolean success at {path}:{line_number}")
            if key in rows:
                raise ValueError(f"duplicate episode key in {path}: {key}")
            rows[key] = row
    if not rows:
        raise ValueError(f"no episodes in {path}")
    return rows


def percentile(sorted_values: list[float], quantile: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = quantile * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return sorted_values[low]
    fraction = position - low
    return sorted_values[low] * (1.0 - fraction) + sorted_values[high] * fraction


def task_bootstrap_interval(
    task_rates: list[float], *, draws: int, seed: int
) -> tuple[float, float]:
    if draws <= 0 or not task_rates:
        raise ValueError("task bootstrap requires positive draws and at least one task")
    rng = random.Random(seed)
    count = len(task_rates)
    samples = [sum(rng.choice(task_rates) for _ in range(count)) / count for _ in range(draws)]
    samples.sort()
    return percentile(samples, 0.025), percentile(samples, 0.975)


def summarize_method(
    rows: dict[EpisodeKey, dict[str, Any]], *, bootstrap_draws: int, bootstrap_seed: int
) -> dict[str, Any]:
    keys = sorted(rows)
    successes = sum(bool(rows[key]["success"]) for key in keys)
    total = len(keys)
    by_task: dict[tuple[int, str], list[bool]] = {}
    for key in keys:
        by_task.setdefault((key.task_id, key.task_name), []).append(bool(rows[key]["success"]))
    task_rows = []
    for (task_id, task_name), values in sorted(by_task.items()):
        task_successes = sum(values)
        task_rows.append(
            {
                "task_id": task_id,
                "task_name": task_name,
                "episodes": len(values),
                "successes": task_successes,
                "success_rate": task_successes / len(values),
            }
        )
    task_rates = [row["success_rate"] for row in task_rows]
    wilson_low, wilson_high = wilson_interval(successes, total)
    macro_low, macro_high = task_bootstrap_interval(
        task_rates, draws=bootstrap_draws, seed=bootstrap_seed
    )
    return {
        "episodes": total,
        "successes": successes,
        "micro_success_rate": successes / total,
        "micro_wilson_95ci": [wilson_low, wilson_high],
        "tasks": len(task_rows),
        "macro_success_rate": sum(task_rates) / len(task_rates),
        "task_bootstrap_95ci": [macro_low, macro_high],
        "per_task": task_rows,
        "failure_category_status": "not_available",
    }


def pairwise(
    label_a: str,
    label_b: str,
    rows_a: dict[EpisodeKey, dict[str, Any]],
    rows_b: dict[EpisodeKey, dict[str, Any]],
) -> dict[str, Any]:
    keys = sorted(rows_a)
    a_only = sum(bool(rows_a[key]["success"]) and not bool(rows_b[key]["success"]) for key in keys)
    b_only = sum(bool(rows_b[key]["success"]) and not bool(rows_a[key]["success"]) for key in keys)
    success_a = sum(bool(rows_a[key]["success"]) for key in keys)
    success_b = sum(bool(rows_b[key]["success"]) for key in keys)
    total = len(keys)
    return {
        "label_a": label_a,
        "label_b": label_b,
        "paired_episodes": total,
        "success_a": success_a,
        "success_b": success_b,
        "rate_a": success_a / total,
        "rate_b": success_b / total,
        "delta_b_minus_a": (success_b - success_a) / total,
        "a_only": a_only,
        "b_only": b_only,
        "exact_mcnemar_p": exact_mcnemar_p(a_only, b_only),
    }


def parse_run(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--run must be LABEL=RUN_DIR")
    label, path = value.split("=", 1)
    if not label or not path:
        raise argparse.ArgumentTypeError("--run must have non-empty label and path")
    return label, Path(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", type=parse_run, required=True, help="LABEL=RUN_DIR")
    parser.add_argument("--suite", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=2026)
    args = parser.parse_args()
    if len(args.run) < 2:
        parser.error("at least two --run arguments are required")
    labels = [label for label, _ in args.run]
    if len(set(labels)) != len(labels):
        parser.error("run labels must be unique")

    loaded = {label: load_episodes(path.resolve(), args.suite) for label, path in args.run}
    reference_label = labels[0]
    reference_keys = set(loaded[reference_label])
    for label in labels[1:]:
        keys = set(loaded[label])
        if keys != reference_keys:
            missing = len(reference_keys - keys)
            extra = len(keys - reference_keys)
            raise ValueError(
                f"episode keys are not exactly paired: {label} missing={missing} extra={extra}"
            )

    methods = {
        label: summarize_method(
            loaded[label],
            bootstrap_draws=args.bootstrap_draws,
            bootstrap_seed=args.bootstrap_seed,
        )
        for label in labels
    }
    comparisons = []
    for left_index, label_a in enumerate(labels):
        for label_b in labels[left_index + 1 :]:
            comparisons.append(pairwise(label_a, label_b, loaded[label_a], loaded[label_b]))

    output = {
        "schema_version": "acrosswam2-paired-closed-loop/1.0",
        "status": "PASS",
        "suite": args.suite,
        "episode_pairing": "exact",
        "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_seed": args.bootstrap_seed,
        "runs": {label: str(path.resolve()) for label, path in args.run},
        "methods": methods,
        "pairwise": comparisons,
        "interpretation": (
            "Wilson intervals quantify micro uncertainty; task bootstrap resamples tasks. "
            "Seed-0 pairwise tests are descriptive and do not establish multi-seed stability."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "PASS", "output": str(args.output), "methods": methods}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
