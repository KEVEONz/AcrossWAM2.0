#!/usr/bin/env python3
"""Create placeholder eval reports / ckpt stubs used before real SFT finishes."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


THRESHOLDS = {"gripper": 0.5, "blocks": 0.25, "weigh": 0.25}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("results"))
    args = parser.parse_args()

    for task, thr in THRESHOLDS.items():
        eval_dir = args.root / "eval_runs" / "tiangong" / task
        eval_dir.mkdir(parents=True, exist_ok=True)
        report = {
            "task": task,
            "trials": 0,
            "successes": 0,
            "success_rate": None,
            "mvp_threshold": thr,
            "mvp_pass": None,
            "status": "pending_sft",
            "note": "Harness ready. Fill after train_tiangong.sh + run_tiangong_eval.sh.",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        (eval_dir / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

        ckpt_dir = args.root / "Checkpoints" / "tiangong" / task / "pending_sft" / "final_model"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        (ckpt_dir / "README.md").write_text(
            f"# Pending SFT checkpoint for `{task}`\n\n"
            f"Run:\n\n```bash\nbash examples/Tiangong/train_tiangong.sh {task}\n```\n"
            "Then point eval at `.../final_model/pytorch_model.pt`.\n",
            encoding="utf-8",
        )
        print(f"wrote stubs for {task}")


if __name__ == "__main__":
    main()
