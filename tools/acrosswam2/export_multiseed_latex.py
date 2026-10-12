#!/usr/bin/env python3
"""Render booktabs tables from the verified three-seed paired aggregation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_INPUT = Path(
    "/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"
)
DEFAULT_OUTPUT = Path(
    "/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/libero10_multiseed_main_tables.tex"
)
ARM_LABELS = {"e1": "E1 (no world)", "e2d": "E2D (direct)", "e2r": "E2R (residual)", "e2w": "E2W (capacity control)"}


def _ranked_cell(value: float, column: list[float], rendered: str) -> str:
    levels = sorted(set(column), reverse=True)
    if value == levels[0]:
        return r"\textbf{" + rendered + "}"
    if len(levels) > 1 and value == levels[1]:
        return r"\underline{" + rendered + "}"
    return rendered


def render_tables(data: dict[str, Any]) -> str:
    if data.get("status") != "PASS" or data.get("suite") != "libero_10":
        raise ValueError("renderer requires a PASS verified LIBERO-10 aggregation")
    seeds = data.get("training_seeds")
    if seeds != [0, 1, 2]:
        raise ValueError(f"expected exactly training seeds [0,1,2], got {seeds}")
    rates = data["equal_weighted_seed_summary"]
    summary: dict[str, dict[str, Any]] = {}
    for arm in ("e1", "e2d", "e2r", "e2w"):
        result = rates[arm]
        seed_rates = result["per_training_seed_success_rate"]
        if len(seed_rates) != 3:
            raise ValueError(f"{arm} does not have three training seeds")
        cells = [100.0 * float(rate) for rate in seed_rates]
        mean = 100.0 * float(result["mean_training_seed_success_rate"])
        sd = 100.0 * float(result["sample_sd_across_training_seeds"])
        summary[arm] = {"seed_rates": cells, "mean": mean, "sd": sd}

    seed_columns = [
        [summary[arm]["seed_rates"][seed] for arm in ("e1", "e2d", "e2r", "e2w")]
        for seed in range(3)
    ]
    mean_column = [summary[arm]["mean"] for arm in ("e1", "e2d", "e2r", "e2w")]
    rows = []
    for arm in ("e1", "e2d", "e2r", "e2w"):
        record = summary[arm]
        cells = [
            _ranked_cell(
                record["seed_rates"][seed],
                seed_columns[seed],
                f"{record['seed_rates'][seed]:.0f}",
            )
            for seed in range(3)
        ]
        mean_cell = _ranked_cell(
            record["mean"],
            mean_column,
            f"{record['mean']:.1f} $\\pm$ {record['sd']:.1f}",
        )
        rows.append(ARM_LABELS[arm] + " & " + " & ".join(cells) + " & " + mean_cell + r" \\")

    comparison_by_key = {
        (item["label_a"], item["label_b"]): item for item in data["hierarchical_bootstrap"]["comparisons"]
    }
    contrasts = []
    for arm in ("e2d", "e2r", "e2w"):
        item = comparison_by_key[("e1", arm)]
        deltas = [100.0 * float(value) for value in item["training_seed_deltas"]]
        lo, hi = (100.0 * float(value) for value in item["delta_b_minus_a_hierarchical_bootstrap_95ci"])
        mean_delta = sum(deltas) / len(deltas)
        contrasts.append(
            f"{ARM_LABELS[arm]} $-$ E1 & {deltas[0]:+.0f} & {deltas[1]:+.0f} & {deltas[2]:+.0f} & "
            f"{mean_delta:+.1f} & [{lo:+.1f}, {hi:+.1f}]"
            + r" \\"
        )

    return "\n".join(
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{LIBERO-10 paired closed-loop success rate by training seed. Each cell is the percentage of 100 episodes; all methods share exact episode keys within each training seed. The final column is the equal-weighted mean and sample standard deviation across three training seeds. Simulator seed is 0; policy checkpoint is validation-selected.}",
            r"\label{tab:libero10_multiseed}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Arm & Train seed 0 & Train seed 1 & Train seed 2 & Mean $\pm$ SD (\%) \\",
            r"\midrule",
            *rows,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Paired change in success rate relative to E1, in percentage points. Hierarchical bootstrap resamples training seeds, tasks, and episodes with shared paired draws (10,000 draws). The descriptive percentile interval is not a hypothesis-test $p$-value; three training seeds provide limited population-level information.}",
            r"\label{tab:libero10_paired_deltas}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Contrast & Seed 0 & Seed 1 & Seed 2 & Mean & Hierarchical 95\% interval \\",
            r"\midrule",
            *contrasts,
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    rendered = render_tables(data)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(f"wrote {args.output} from verified aggregation {args.input}")


if __name__ == "__main__":
    main()
