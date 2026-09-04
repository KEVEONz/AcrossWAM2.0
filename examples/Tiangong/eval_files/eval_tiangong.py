#!/usr/bin/env python3
"""Evaluate a LaWAM checkpoint on Tiangong MuJoCo MVP tasks."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.Tiangong.eval_files.model2tiangong_interface import TiangongModelClient
from examples.Tiangong.sim.tiangong_envs import make_env


def run_eval(
    *,
    ckpt: Path,
    task: str,
    host: str,
    port: int,
    trials: int,
    max_steps: int,
    seed: int,
    output: Path,
) -> dict:
    env = make_env(task)
    client = TiangongModelClient(ckpt, task=task, host=host, port=port)
    successes = 0
    details = []
    for i in range(trials):
        obs = env.reset(seed=seed + i)
        client.reset()
        env.max_steps = max_steps
        success = False
        last_info: dict = {}
        for _ in range(max_steps):
            action = client.step(
                primary_image=obs.primary_image,
                wrist_image=obs.wrist_image,
                state=obs.state,
                language=obs.language,
            )
            obs, _, done, info = env.step(action)
            last_info = info
            if done:
                success = bool(info.get("success", False))
                break
        successes += int(success)
        details.append({"trial": i, "success": success, "info": last_info})
        print(f"[{task}] trial={i} success={success} info={last_info}")
    env.close()
    client.close()
    report = {
        "task": task,
        "ckpt": str(ckpt),
        "trials": trials,
        "successes": successes,
        "success_rate": successes / max(trials, 1),
        "mvp_threshold": {"gripper": 0.5, "blocks": 0.25, "weigh": 0.25}.get(task, 0.0),
        "details": details,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    report["mvp_pass"] = report["success_rate"] >= report["mvp_threshold"]
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("task", "success_rate", "mvp_pass", "mvp_threshold")}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--task", choices=["gripper", "blocks", "weigh"], required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="JSON report path (default: results/eval_runs/tiangong/<task>/eval_report.json)",
    )
    args = parser.parse_args()
    output = args.output or Path(f"results/eval_runs/tiangong/{args.task}/eval_report.json")
    run_eval(
        ckpt=args.ckpt,
        task=args.task,
        host=args.host,
        port=args.port,
        trials=args.trials,
        max_steps=args.max_steps,
        seed=args.seed,
        output=output,
    )


if __name__ == "__main__":
    main()
