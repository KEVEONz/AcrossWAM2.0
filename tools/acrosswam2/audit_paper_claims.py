#!/usr/bin/env python3
"""Check that central manuscript numbers agree with frozen LIBERO-10 artifacts.

This is a narrow data-to-text consistency check. It does not judge whether prose
is scientifically sound, whether citations are correct, or whether TeX compiles.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "docs/reports/frozen_indices"
ARMS = ("e1", "e2d", "e2r", "e2w")
DISPLAY = {
    "e1": "E1 (no world)",
    "e2d": "E2D (direct)",
    "e2r": "E2R (residual)",
    "e2w": "E2W (capacity control)",
}


def _unformat_latex(text: str) -> str:
    return re.sub(r"\\(?:underline|textbf)\{([^{}]*)\}", r"\1", text)


def audit_claims(
    aggregation: dict[str, Any],
    aggregation_bytes: bytes,
    english: str,
    chinese: str,
    main_table: str,
    per_task: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    checks: list[str] = []
    if aggregation.get("status") != "PASS" or aggregation.get("suite") != "libero_10":
        errors.append("source aggregation is not a PASS LIBERO-10 artifact")
    if aggregation.get("training_seeds") != [0, 1, 2]:
        errors.append("source aggregation does not contain exactly training seeds [0,1,2]")
    if per_task.get("status") != "PASS":
        errors.append("per-task export is not PASS")
    expected_hash = hashlib.sha256(aggregation_bytes).hexdigest()
    if per_task.get("source_aggregation_sha256") != expected_hash:
        errors.append("per-task export source hash does not match the frozen aggregation")
    else:
        checks.append("per-task export is bound to the exact frozen aggregation bytes")

    summary = aggregation.get("equal_weighted_seed_summary", {})
    main_lines = [_unformat_latex(line).strip() for line in main_table.splitlines()]
    for arm in ARMS:
        if arm not in summary:
            errors.append(f"missing equal-weighted seed summary for {arm}")
            continue
        record = summary[arm]
        mean = float(record["mean_training_seed_success_rate"]) * 100.0
        sd = float(record["sample_sd_across_training_seeds"]) * 100.0
        expected_pair = f"{mean:.1f}±{sd:.1f}%"
        if expected_pair not in chinese:
            errors.append(f"Chinese manuscript missing source-derived mean±SD for {arm}: {expected_pair}")
        expected_mean_tex = f"{mean:.1f}\\%"
        if expected_mean_tex not in english:
            errors.append(f"English manuscript missing source-derived mean for {arm}: {expected_mean_tex}")

        matching_rows = [line for line in main_lines if line.startswith(DISPLAY[arm] + " &")]
        if len(matching_rows) != 1:
            errors.append(f"expected exactly one main-table row for {arm}, found {len(matching_rows)}")
            continue
        fields = [part.strip() for part in matching_rows[0].split("&")]
        per_seed = [int(round(float(rate) * 100)) for rate in record["per_training_seed_success_rate"]]
        if len(fields) < 5 or [str(value) for value in per_seed] != fields[1:4]:
            errors.append(f"main table per-seed successes disagree with aggregation for {arm}")
        expected_table_stats = f"{mean:.1f} $\\pm$ {sd:.1f}"
        if len(fields) < 5 or expected_table_stats not in fields[4]:
            errors.append(f"main table mean±SD disagrees with aggregation for {arm}")
    else:
        checks.append("four methods' seed means, sample SDs, and per-seed counts match the source")

    comparisons = {
        (row["label_a"], row["label_b"]): row
        for row in aggregation.get("hierarchical_bootstrap", {}).get("comparisons", [])
    }
    for label_a, arm in (("e1", "e2d"), ("e1", "e2r"), ("e2d", "e2r")):
        row = comparisons.get((label_a, arm))
        if row is None:
            errors.append(f"missing paired hierarchical interval for {label_a} vs {arm}")
            continue
        lo, hi = (100.0 * float(x) for x in row["delta_b_minus_a_hierarchical_bootstrap_95ci"])
        # Require true math-mode minus signs in prose. A TeX ``--`` in text
        # renders as an en dash, not a numeric minus; avoid a false pass from
        # the generated table's separate, correctly typeset interval.
        expected_latex = f"$[{lo:+.1f}, {hi:+.1f}]$"
        expected_occurrences = 2 if (label_a, arm) == ("e1", "e2d") else 1
        if english.count(expected_latex) < expected_occurrences:
            errors.append(
                f"English manuscript interval for {label_a} vs {arm} disagrees with source "
                f"or is missing from a required narrative location (found {english.count(expected_latex)})"
            )
        expected_zh = f"[{lo:+.1f},{hi:+.1f}]".replace("-", "−")
        if expected_zh not in chinese:
            errors.append(f"Chinese manuscript interval for {label_a} vs {arm} disagrees with source")
    if not errors:
        checks.append("E2D/E2R paired hierarchical intervals versus E1 and Direct match the source aggregation")

    return {
        "schema_version": "acrosswam2-paper-claim-audit/1.0",
        "scope": "numerical source-to-manuscript consistency only; not semantic or peer review",
        "aggregation_sha256": expected_hash,
        "status": "PASS" if not errors else "FAIL",
        "checks": checks,
        "errors": errors,
    }


def run_default(root: Path = ROOT) -> dict[str, Any]:
    frozen = root / "docs/reports/frozen_indices"
    aggregation_path = frozen / "mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"
    per_task_path = frozen / "libero10_per_task_multiseed.json"
    return audit_claims(
        json.loads(aggregation_path.read_text(encoding="utf-8")),
        aggregation_path.read_bytes(),
        (root / "iclr2027/acrosswam2_v1.tex").read_text(encoding="utf-8"),
        (root / "docs/manuscripts/acrosswam2_v1_zh.md").read_text(encoding="utf-8"),
        (frozen / "libero10_multiseed_main_tables.tex").read_text(encoding="utf-8"),
        json.loads(per_task_path.read_text(encoding="utf-8")),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    result = run_default()
    rendered = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    if result["status"] != "PASS":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
