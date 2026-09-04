#!/usr/bin/env python3
"""Compare two RoboTwin eval runs episode-by-episode with McNemar's test.

Runs launched with the same `--seed` replay the same environment seeds, so two runs
that differ in exactly one factor (instruction pool, guidance scale, checkpoint)
are paired at the episode level. Pairing matters a lot here: RoboTwin per-task
success rates swing by several points between seeds, so an unpaired comparison of
50-episode runs mostly measures which seeds happened to be easy.

McNemar's test looks only at the discordant pairs -- episodes one arm solved and
the other did not -- which is exactly the evidence about the factor under test.

Usage:
    python tools/compare_paired_eval.py \
        --a results/eval_runs/robotwin/<ckpt>/<run_a> \
        --b results/eval_runs/robotwin/<ckpt>/<run_b> \
        --label-a seen --label-b unseen
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--a", required=True, help="Run directory for arm A (the reference).")
    parser.add_argument("--b", required=True, help="Run directory for arm B (the variant).")
    parser.add_argument("--label-a", default="A")
    parser.add_argument("--label-b", default="B")
    return parser.parse_args()


def load_run(run_dir: Path) -> dict[str, dict[int, bool]]:
    """task -> {seed: success} for every task with a finished summary."""
    tasks: dict[str, dict[int, bool]] = {}
    for summary_path in sorted(run_dir.glob("tasks/*/summary.json")):
        summary = json.loads(summary_path.read_text())
        tasks[str(summary["task_name"])] = {
            int(ep["seed"]): bool(ep["success"]) for ep in summary["episodes"]
        }
    return tasks


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial on the discordant pairs)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def main() -> int:
    args = parse_args()
    runs_a = load_run(Path(args.a))
    runs_b = load_run(Path(args.b))

    shared = sorted(set(runs_a) & set(runs_b))
    only_a = sorted(set(runs_a) - set(runs_b))
    only_b = sorted(set(runs_b) - set(runs_a))
    if only_a or only_b:
        print(f"[warn] skipping tasks present in only one run: A-only={only_a} B-only={only_b}\n")
    if not shared:
        print("No task is finished in both runs yet; nothing to compare.")
        return 1

    la, lb = args.label_a, args.label_b
    header = (
        f"{'task':24} {'n':>4} {f'{la}':>8} {f'{lb}':>8} {'delta':>8} "
        f"{f'{la}>{lb}':>8} {f'{lb}>{la}':>8} {'p':>8}"
    )
    print(header)
    print("-" * len(header))

    tot_n = tot_a = tot_b = tot_ba = tot_ab = 0
    for task in shared:
        pa, pb = runs_a[task], runs_b[task]
        seeds = sorted(set(pa) & set(pb))
        if not seeds:
            print(f"{task:24} {'-':>4}  no shared seeds")
            continue
        a_only = sum(1 for s in seeds if pa[s] and not pb[s])
        b_only = sum(1 for s in seeds if pb[s] and not pa[s])
        sr_a = sum(pa[s] for s in seeds) / len(seeds)
        sr_b = sum(pb[s] for s in seeds) / len(seeds)
        p = exact_mcnemar_p(a_only, b_only)
        print(
            f"{task:24} {len(seeds):>4} {sr_a:>8.1%} {sr_b:>8.1%} "
            f"{sr_b - sr_a:>+8.1%} {a_only:>8} {b_only:>8} {p:>8.3f}"
        )
        tot_n += len(seeds)
        tot_a += sum(pa[s] for s in seeds)
        tot_b += sum(pb[s] for s in seeds)
        tot_ab += a_only
        tot_ba += b_only

    print("-" * len(header))
    sr_a = tot_a / max(1, tot_n)
    sr_b = tot_b / max(1, tot_n)
    p = exact_mcnemar_p(tot_ab, tot_ba)
    print(
        f"{'POOLED':24} {tot_n:>4} {sr_a:>8.1%} {sr_b:>8.1%} "
        f"{sr_b - sr_a:>+8.1%} {tot_ab:>8} {tot_ba:>8} {p:>8.4f}"
    )
    print(
        f"\npooled: {la}={tot_a}/{tot_n} ({sr_a:.1%}), {lb}={tot_b}/{tot_n} ({sr_b:.1%}), "
        f"delta={100 * (sr_b - sr_a):+.1f} points"
    )
    print(f"discordant pairs: {la}-only={tot_ab}, {lb}-only={tot_ba}; exact McNemar p={p:.4f}")
    verdict = "significant at 0.05" if p < 0.05 else "not significant at 0.05"
    print(f"verdict: {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
