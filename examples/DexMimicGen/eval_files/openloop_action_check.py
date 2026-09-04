#!/usr/bin/env python3
"""Compare policy-predicted actions against demo ground truth, open loop.

Closed-loop success being 0% has two causes that look identical from the
outside: a broken serving path (wrong keys, wrong normalization, wrong image
convention) or a policy that simply cannot do the task. Feeding recorded demo
observations straight to the policy server separates them, because here the
correct answer is known.

Reported per action group:
  nrmse  -- prediction error over the group's own value range; ~0 is perfect,
            1.0 means the error is as large as the range itself.
  base   -- same error for a constant dataset-mean predictor, as a reference
            point. A policy scoring worse than `base` is not tracking the demo.

Run inside the `dexmimicgen` env against an already-running policy server.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.DexMimicGen.eval_files.model2dexmimicgen_interface import DexMimicGenModelClient

GROUPS = [
    ("right_eef_pos", slice(0, 3)),
    ("right_eef_rot", slice(3, 6)),
    ("right_hand", slice(6, 12)),
    ("left_eef_pos", slice(12, 15)),
    ("left_eef_rot", slice(15, 18)),
    ("left_hand", slice(18, 24)),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--env", default="TwoArmBoxCleanup")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--demos", type=int, default=4)
    ap.add_argument("--per-demo", type=int, default=12)
    args = ap.parse_args()

    client = DexMimicGenModelClient(args.ckpt, env_name=args.env, port=args.port)
    stats = client.norm_stats["dexmimicgen_pandadex"]["action"]
    a_min = np.asarray(stats["min"], dtype=np.float64)
    a_max = np.asarray(stats["max"], dtype=np.float64)
    a_mean = np.asarray(stats["mean"], dtype=np.float64)

    preds: list[np.ndarray] = []
    gts: list[np.ndarray] = []

    with h5py.File(args.hdf5, "r") as f:
        data = f["data"]
        demo_names = sorted(data.keys(), key=lambda x: int(x.split("_")[-1]))[: args.demos]
        for name in demo_names:
            demo = data[name]
            actions = np.asarray(demo["actions"], dtype=np.float64)
            obs = demo["obs"]
            idxs = np.linspace(0, len(actions) - 1, args.per_demo).astype(int)
            for t in idxs:
                # The stored obs are already in training orientation and are the
                # exact frames the converter ingested, so nothing is flipped here.
                client.reset()
                act = client.step(
                    primary_image=np.asarray(obs["agentview_image"][t]),
                    wrist_right=np.asarray(obs["robot0_eye_in_hand_image"][t]),
                    wrist_left=np.asarray(obs["robot1_eye_in_hand_image"][t]),
                    state=np.asarray(
                        np.concatenate(
                            [
                                obs["robot0_eef_pos"][t],
                                np.zeros(3),
                                obs["robot0_gripper_qpos"][t][:6],
                                obs["robot1_eef_pos"][t],
                                np.zeros(3),
                                obs["robot1_gripper_qpos"][t][:6],
                            ]
                        ),
                        dtype=np.float32,
                    ),
                )
                preds.append(np.asarray(act, dtype=np.float64))
                gts.append(actions[t])

    P = np.stack(preds)
    G = np.stack(gts)
    rng = np.maximum(a_max - a_min, 1e-6)

    print(f"\nsamples={len(P)}  ckpt={args.ckpt.parents[1].name}\n")
    print(f"{'group':<16}{'nrmse':>9}{'base':>9}{'verdict':>12}")
    for gname, sl in GROUPS:
        err = np.sqrt(np.mean(((P[:, sl] - G[:, sl]) / rng[sl]) ** 2))
        base = np.sqrt(np.mean(((a_mean[sl] - G[:, sl]) / rng[sl]) ** 2))
        verdict = "tracks" if err < 0.6 * base else ("weak" if err < base else "NO SIGNAL")
        print(f"{gname:<16}{err:>9.3f}{base:>9.3f}{verdict:>12}")
    err = np.sqrt(np.mean(((P - G) / rng) ** 2))
    base = np.sqrt(np.mean(((a_mean - G) / rng) ** 2))
    print(f"{'OVERALL':<16}{err:>9.3f}{base:>9.3f}")
    print(json.dumps({"nrmse": float(err), "baseline_nrmse": float(base)}))
    client.close()


if __name__ == "__main__":
    main()
