#!/usr/bin/env python3
"""Export descriptive per-task results from the verified paired three-seed JSON."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any

ARMS = ("e1", "e2d", "e2r", "e2w")
DISPLAY = {"e1": "E1", "e2d": "E2D", "e2r": "E2R", "e2w": "E2W"}
DEFAULT_ROOT = Path("docs/reports/frozen_indices")
DEFAULT_INPUT = DEFAULT_ROOT / "mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"


def build_per_task(data: dict[str, Any], source_bytes: bytes = b"") -> dict[str, Any]:
    if data.get("status") != "PASS" or data.get("suite") != "libero_10":
        raise ValueError("requires a PASS verified LIBERO-10 aggregation")
    if data.get("training_seeds") != [0, 1, 2]:
        raise ValueError("requires exactly training seeds [0,1,2]")
    seeds = data.get("per_training_seed", [])
    if [row.get("training_seed") for row in seeds] != [0, 1, 2]:
        raise ValueError("per-training-seed records must be present and ordered [0,1,2]")

    canonical_tasks: dict[int, str] | None = None
    task_records: dict[int, dict[str, Any]] = {}
    for seed_row in seeds:
        methods = seed_row.get("methods", {})
        arm_tasks: dict[str, dict[int, dict[str, Any]]] = {}
        for arm in ARMS:
            entries = methods.get(arm, {}).get("per_task")
            if not isinstance(entries, list) or len(entries) != 10:
                raise ValueError(f"{arm} seed {seed_row['training_seed']} must contain 10 task rows")
            mapped = {int(item["task_id"]): item for item in entries}
            if len(mapped) != 10:
                raise ValueError(f"{arm} seed {seed_row['training_seed']} has duplicate task IDs")
            arm_tasks[arm] = mapped

        ids = sorted(arm_tasks["e1"])
        if ids != list(range(10)):
            raise ValueError(f"expected LIBERO-10 task IDs 0..9, got {ids}")
        this_names = {task_id: str(arm_tasks["e1"][task_id]["task_name"]) for task_id in ids}
        for arm in ARMS:
            for task_id in ids:
                item = arm_tasks[arm][task_id]
                if str(item["task_name"]) != this_names[task_id]:
                    raise ValueError("task name differs across paired methods")
                if int(item["episodes"]) != 10:
                    raise ValueError("each task must have 10 episodes per training seed")
                if not 0 <= int(item["successes"]) <= 10:
                    raise ValueError("task success count must lie in [0,10]")
        if canonical_tasks is None:
            canonical_tasks = this_names
        elif canonical_tasks != this_names:
            raise ValueError("task IDs/names differ across training seeds")

        for task_id in ids:
            record = task_records.setdefault(task_id, {
                "task_id": task_id,
                "task_name": this_names[task_id],
                "episodes_per_seed": 10,
                "training_seeds": {},
            })
            seed_values = {
                arm: int(arm_tasks[arm][task_id]["successes"])
                for arm in ARMS
            }
            record["training_seeds"][str(seed_row["training_seed"])] = seed_values

    output_tasks = []
    for task_id in sorted(task_records):
        record = task_records[task_id]
        per_arm: dict[str, Any] = {}
        for arm in ARMS:
            counts = [record["training_seeds"][str(seed)][arm] for seed in (0, 1, 2)]
            per_arm[arm] = {
                "successes_by_training_seed": counts,
                "successes_total": sum(counts),
                "episodes_total": 30,
                "descriptive_rate": sum(counts) / 30,
            }
        output_tasks.append({
            "task_id": task_id,
            "task_name": record["task_name"],
            "per_arm": per_arm,
        })
    return {
        "schema_version": "acrosswam2-libero10-per-task-multiseed/1.0",
        "status": "PASS",
        "source_aggregation_sha256": hashlib.sha256(source_bytes).hexdigest() if source_bytes else None,
        "suite": "libero_10",
        "training_seeds": [0, 1, 2],
        "episodes_per_task_per_seed": 10,
        "interpretation": (
            "Descriptive task breakdown only. Each total is 30 episodes from three training seeds; "
            "the primary inferential unit remains the training seed, not 30 pooled episodes."
        ),
        "tasks": output_tasks,
    }


def render_latex(result: dict[str, Any]) -> str:
    if result.get("status") != "PASS" or len(result.get("tasks", [])) != 10:
        raise ValueError("requires a PASS per-task result with 10 tasks")
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Descriptive LIBERO-10 success counts by task, summed over three training seeds (30 episodes per task and method). This table is a task-level breakdown only; the primary uncertainty analysis treats training seed as the replication unit. Exact task names and per-seed counts are in the accompanying JSON/CSV.}",
        r"\label{tab:per_task_multiseed}",
        r"\small",
        r"\begin{tabular}{rrrrr}",
        r"\toprule",
        r"Task ID & E1 & E2D & E2R & E2W \\",
        r"\midrule",
    ]
    for task in result["tasks"]:
        cells = [str(task["task_id"])]
        for arm in ARMS:
            info = task["per_arm"][arm]
            rate = 100.0 * info["descriptive_rate"]
            cells.append(f"{info['successes_total']}/30 ({rate:.1f}\%)")
        lines.append(" & ".join(cells) + r" \\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    return "\n".join(lines)


def render_csv(result: dict[str, Any]) -> str:
    from io import StringIO

    buffer = StringIO(newline="")
    fieldnames = ["task_id", "task_name"]
    for arm in ARMS:
        for seed in (0, 1, 2):
            fieldnames.append(f"{DISPLAY[arm]}_seed{seed}_successes")
        fieldnames.extend([f"{DISPLAY[arm]}_successes_total", f"{DISPLAY[arm]}_episodes_total", f"{DISPLAY[arm]}_rate"])
    writer = csv.DictWriter(buffer, fieldnames=fieldnames)
    writer.writeheader()
    for task in result["tasks"]:
        row: dict[str, Any] = {"task_id": task["task_id"], "task_name": task["task_name"]}
        for arm in ARMS:
            info = task["per_arm"][arm]
            for seed, count in zip((0, 1, 2), info["successes_by_training_seed"]):
                row[f"{DISPLAY[arm]}_seed{seed}_successes"] = count
            row[f"{DISPLAY[arm]}_successes_total"] = info["successes_total"]
            row[f"{DISPLAY[arm]}_episodes_total"] = info["episodes_total"]
            row[f"{DISPLAY[arm]}_rate"] = f"{info['descriptive_rate']:.6f}"
        writer.writerow(row)
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_ROOT)
    args = parser.parse_args()
    source_bytes = args.input.read_bytes()
    result = build_per_task(json.loads(source_bytes), source_bytes)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "libero10_per_task_multiseed.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (args.output_dir / "libero10_per_task_multiseed.csv").write_text(render_csv(result), encoding="utf-8")
    (args.output_dir / "libero10_per_task_multiseed.tex").write_text(render_latex(result), encoding="utf-8")
    print(json.dumps({"status": "PASS", "task_count": len(result["tasks"]),
                      "outputs": [str((args.output_dir / name).resolve()) for name in (
                          "libero10_per_task_multiseed.json", "libero10_per_task_multiseed.csv",
                          "libero10_per_task_multiseed.tex")],
                      "source_sha256": result["source_aggregation_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
