#!/usr/bin/env python3
"""Score how much a policy actually obeys the instruction, from a mirrored-direction pair.

`place_a2b_left` and `place_a2b_right` share a template distribution and their scenes
carry no cue about which side is wanted, so handing a task its sibling's templates
changes exactly one word and nothing else. The success checker still grades the original
side, which makes the arms readable:

    correct arm   success = the policy did the right thing
    mirrored arm  success = the policy did the *scene-prior* thing, i.e. it ignored
                            the one word that changed

An episode can also fail mechanically, in either arm, for reasons unrelated to language.
Dividing out the correct-arm rate absorbs that:

    adherence = 1 - P(success | mirrored) / P(success | correct)

adherence = 1 means the instruction fully determines behaviour; 0 means the instruction
is ignored and the policy runs on visual priors. This is the metric RoboTwin's own
seen/unseen split cannot produce: that split is saturated because its paraphrases never
contradict the scene, so success there is flat no matter how much or little the policy
reads. Guidance is supposed to raise adherence, so this is the quantity to sweep against.

Usage:
    python tools/language_adherence.py \
        --correct results/eval_runs/robotwin/<ckpt>/<seen_run> \
        --mirrored results/eval_runs/robotwin/<ckpt>/<mirrored_run>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--correct", required=True, help="Run dir evaluated with the task's own instructions.")
    parser.add_argument("--mirrored", required=True, help="Run dir evaluated with the sibling task's instructions.")
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=["place_a2b_left", "place_a2b_right"],
        help="Tasks to score; must exist in both runs.",
    )
    return parser.parse_args()


def load(run_dir: Path, task: str) -> dict[int, bool] | None:
    """Map seed -> success, so the two arms can be intersected on identical episodes."""
    path = run_dir / "tasks" / task / "summary.json"
    if not path.is_file():
        return None
    with open(path, encoding="utf-8") as f:
        summary = json.load(f)
    return {int(ep["seed"]): bool(ep["success"]) for ep in summary.get("episodes", [])}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def main() -> int:
    args = parse_args()
    correct_dir = Path(args.correct)
    mirrored_dir = Path(args.mirrored)

    rows = []
    tot_c = tot_m = tot_n = 0
    for task in args.tasks:
        a = load(correct_dir, task)
        b = load(mirrored_dir, task)
        if a is None or b is None:
            print(f"[warn] {task}: missing in {'correct' if a is None else 'mirrored'} run; skipped")
            continue
        seeds = sorted(set(a) & set(b))
        if not seeds:
            print(f"[warn] {task}: no shared seeds; skipped")
            continue
        c = sum(a[s] for s in seeds)
        m = sum(b[s] for s in seeds)
        rows.append((task, len(seeds), c, m))
        tot_c += c
        tot_m += m
        tot_n += len(seeds)

    if not rows:
        print("nothing to score")
        return 1

    def adherence(c: int, m: int, n: int) -> float:
        if c == 0:
            return float("nan")
        return 1.0 - (m / n) / (c / n)

    print(f"{'task':24}{'n':>5}{'correct':>10}{'mirrored':>10}{'adherence':>12}")
    print("-" * 61)
    for task, n, c, m in rows:
        print(f"{task:24}{n:5d}{100*c/n:9.1f}%{100*m/n:9.1f}%{100*adherence(c, m, n):11.1f}%")
    print("-" * 61)
    print(f"{'POOLED':24}{tot_n:5d}{100*tot_c/tot_n:9.1f}%{100*tot_m/tot_n:9.1f}%"
          f"{100*adherence(tot_c, tot_m, tot_n):11.1f}%")

    lo, hi = wilson(tot_m, tot_n)
    base = tot_c / tot_n
    print(f"\nmirrored success 95% CI: [{100*lo:.1f}%, {100*hi:.1f}%]")
    print(f"adherence 95% CI       : [{100*(1-hi/base):.1f}%, {100*(1-lo/base):.1f}%]")
    print(
        f"\nreading: {100*adherence(tot_c, tot_m, tot_n):.0f}% of mechanically-successful "
        f"attempts changed behaviour when one word of the instruction changed; the rest "
        f"ran on visual priors."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
