#!/usr/bin/env python3
"""Measure instruction adherence from final placement, not binary task success.

For the mirrored-direction probe, task success is an invalid adherence metric:
both obeying the conflicting instruction and failing to place anything produce
``success=False``.  This tool separates those outcomes using the evaluator's
``placement`` record:

* conditional adherence: among completed placements, fraction on the side
  requested by the instruction;
* collapse rate: fraction that never y-aligns the manipulated object with the
  reference object (``abs(dy) >= 0.05``).

Do not gate completion on ``placement.placed_in_band`` or ``placement.side``.
The registered analysis criterion is y-alignment only: task initialization
enforces ``abs(dy) >= 0.1`` while an intentional placement requires
``abs(dy) < 0.05``.  ``placed_in_band`` additionally imposes a radial-distance
constraint, and ``side`` is null whenever that stricter condition fails.  Once
y-aligned, the instruction-independent outcome side is read directly from the
sign of ``dx``.

Multiple run directories can be merged into one arm by repeating ``--arm``.
Seeds must be unique within each arm and task, which prevents accidental double
counting of a retry.

Example:
    python tools/language_placement_metrics.py \
      --instruction-mode mirrored \
      --arm baseline=results/eval_runs/robotwin/.../placeprobe_mirrored \
      --arm baseline=results/eval_runs/robotwin/.../topup_mirrored_baseline \
      --arm cfg_s3=results/eval_runs/robotwin/.../cfgplaceprobe_mirrored_s3.0 \
      --arm cfg_s3=results/eval_runs/robotwin/.../topup2_mirrored_cfgs3 \
      --output-json docs/metrics/language_placement_metrics.json
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_TASKS = ("place_a2b_left", "place_a2b_right")


@dataclass
class PlacementStats:
    label: str
    task: str
    total: int
    completed: int
    followed: int
    collapse: int
    conditional_adherence: float
    adherence_ci_low: float
    adherence_ci_high: float
    collapse_rate: float
    collapse_ci_low: float
    collapse_ci_high: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--arm",
        action="append",
        required=True,
        metavar="LABEL=RUN_DIR",
        help="Run segment to aggregate. Repeat the same label for top-up segments.",
    )
    parser.add_argument("--tasks", nargs="+", default=list(DEFAULT_TASKS))
    parser.add_argument("--instruction-mode", choices=("mirrored", "correct"), default="mirrored")
    parser.add_argument("--output-json", help="Optional machine-readable report path.")
    return parser.parse_args()


def parse_arms(values: list[str]) -> dict[str, list[Path]]:
    arms: dict[str, list[Path]] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"invalid --arm {value!r}; expected LABEL=RUN_DIR")
        label, raw_path = value.split("=", 1)
        if not label or not raw_path:
            raise ValueError(f"invalid --arm {value!r}; label and path are required")
        arms.setdefault(label, []).append(Path(raw_path))
    return arms


def task_instruction_side(task: str, mode: str) -> str:
    if task.endswith("_left"):
        original = "left"
    elif task.endswith("_right"):
        original = "right"
    else:
        raise ValueError(f"cannot infer instruction side from task name: {task}")
    if mode == "correct":
        return original
    return "right" if original == "left" else "left"


def load_task_segments(run_dirs: list[Path], task: str) -> dict[int, dict]:
    episodes: dict[int, dict] = {}
    for run_dir in run_dirs:
        path = run_dir / "tasks" / task / "summary.json"
        if not path.is_file():
            # Top-up runs may intentionally contain only the task that was
            # missing from an earlier launch.  Skip that segment for other
            # tasks, but still require at least one segment below.
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        for episode in summary.get("episodes", []):
            seed = int(episode["seed"])
            if seed in episodes:
                raise ValueError(
                    f"duplicate seed {seed} for task {task!r}; do not aggregate overlapping retries ({path})"
                )
            episodes[seed] = episode
    if not episodes:
        searched = ", ".join(str(path) for path in run_dirs)
        raise ValueError(f"no episodes found for task {task!r} in: {searched}")
    return episodes


def wilson(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1.0 + z * z / total
    centre = (p + z * z / (2.0 * total)) / denominator
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denominator
    return max(0.0, centre - half), min(1.0, centre + half)


def fisher_exact_two_sided(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact p-value for ``[[a, b], [c, d]]``."""
    row1 = a + b
    row2 = c + d
    successes = a + c
    total = row1 + row2
    denominator = math.comb(total, successes)

    def probability(x: int) -> float:
        return math.comb(row1, x) * math.comb(row2, successes - x) / denominator

    low = max(0, successes - row2)
    high = min(row1, successes)
    observed = probability(a)
    tolerance = observed * 1e-12 + 1e-15
    return min(1.0, sum(probability(x) for x in range(low, high + 1) if probability(x) <= observed + tolerance))


def score(label: str, task: str, episodes: dict[int, dict], mode: str) -> PlacementStats:
    requested_side = task_instruction_side(task, mode)
    completed = followed = 0
    for episode in episodes.values():
        placement = episode.get("placement") or {}
        dx = placement.get("dx")
        dy = placement.get("dy")
        valid = (
            isinstance(dx, (int, float))
            and isinstance(dy, (int, float))
            and math.isfinite(float(dx))
            and math.isfinite(float(dy))
            and abs(float(dy)) < 0.05
        )
        if not valid:
            continue
        side = "left" if float(dx) < 0 else "right"
        completed += 1
        followed += int(side == requested_side)

    total = len(episodes)
    collapse = total - completed
    adherence = followed / completed if completed else float("nan")
    adherence_ci = wilson(followed, completed)
    collapse_ci = wilson(collapse, total)
    return PlacementStats(
        label=label,
        task=task,
        total=total,
        completed=completed,
        followed=followed,
        collapse=collapse,
        conditional_adherence=adherence,
        adherence_ci_low=adherence_ci[0],
        adherence_ci_high=adherence_ci[1],
        collapse_rate=collapse / total,
        collapse_ci_low=collapse_ci[0],
        collapse_ci_high=collapse_ci[1],
    )


def pool(label: str, rows: list[PlacementStats]) -> PlacementStats:
    total = sum(row.total for row in rows)
    completed = sum(row.completed for row in rows)
    followed = sum(row.followed for row in rows)
    collapse = total - completed
    adherence_ci = wilson(followed, completed)
    collapse_ci = wilson(collapse, total)
    return PlacementStats(
        label=label,
        task="POOLED",
        total=total,
        completed=completed,
        followed=followed,
        collapse=collapse,
        conditional_adherence=followed / completed if completed else float("nan"),
        adherence_ci_low=adherence_ci[0],
        adherence_ci_high=adherence_ci[1],
        collapse_rate=collapse / total if total else float("nan"),
        collapse_ci_low=collapse_ci[0],
        collapse_ci_high=collapse_ci[1],
    )


def _print_rows(rows: list[PlacementStats]) -> None:
    print(
        f"{'arm':14} {'task':24} {'total':>6} {'placed':>7} {'followed':>9} "
        f"{'adherence [95% CI]':>24} {'collapse [95% CI]':>23}"
    )
    print("-" * 116)
    for row in rows:
        print(
            f"{row.label:14} {row.task:24} {row.total:6d} {row.completed:7d} {row.followed:9d} "
            f"{row.conditional_adherence:7.1%} [{row.adherence_ci_low:5.1%}, {row.adherence_ci_high:5.1%}] "
            f"{row.collapse_rate:7.1%} [{row.collapse_ci_low:5.1%}, {row.collapse_ci_high:5.1%}]"
        )


def main() -> int:
    args = parse_args()
    arms = parse_arms(args.arm)
    task_rows: list[PlacementStats] = []
    pooled_rows: list[PlacementStats] = []
    for label, run_dirs in arms.items():
        rows = [score(label, task, load_task_segments(run_dirs, task), args.instruction_mode) for task in args.tasks]
        task_rows.extend(rows)
        pooled_rows.append(pool(label, rows))

    _print_rows([*task_rows, *pooled_rows])
    comparisons = []
    if len(pooled_rows) == 2:
        first, second = pooled_rows
        adherence_p = fisher_exact_two_sided(
            first.followed,
            first.completed - first.followed,
            second.followed,
            second.completed - second.followed,
        )
        collapse_p = fisher_exact_two_sided(
            first.collapse,
            first.completed,
            second.collapse,
            second.completed,
        )
        comparison = {
            "arm_a": first.label,
            "arm_b": second.label,
            "adherence_delta": second.conditional_adherence - first.conditional_adherence,
            "adherence_fisher_p": adherence_p,
            "collapse_delta": second.collapse_rate - first.collapse_rate,
            "collapse_fisher_p": collapse_p,
        }
        comparisons.append(comparison)
        print(
            f"\n{first.label} -> {second.label}: conditional adherence "
            f"{first.conditional_adherence:.1%} -> {second.conditional_adherence:.1%} "
            f"(delta={comparison['adherence_delta']:+.1%}, Fisher p={adherence_p:.4g}); "
            f"collapse {first.collapse_rate:.1%} -> {second.collapse_rate:.1%} "
            f"(delta={comparison['collapse_delta']:+.1%}, Fisher p={collapse_p:.4g})."
        )

    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "instruction_mode": args.instruction_mode,
            "arms": {label: [str(path) for path in paths] for label, paths in arms.items()},
            "tasks": [asdict(row) for row in task_rows],
            "pooled": [asdict(row) for row in pooled_rows],
            "comparisons": comparisons,
        }
        output_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
