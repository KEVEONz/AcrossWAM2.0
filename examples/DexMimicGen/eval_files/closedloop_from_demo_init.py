#!/usr/bin/env python3
"""Run the policy closed loop from demo initial states instead of random resets.

Open-loop action prediction on demo frames is near perfect (nRMSE ~0.05) while
closed-loop success from `env.reset()` is 0%. Two explanations remain: error
compounding once the policy leaves the demo distribution, or eval resets that
produce scene layouts the demos never contained. Starting an episode from a
demo's exact recorded initial state removes the second possibility, so the two
can be told apart.

Run inside the `dexmimicgen` env against a running policy server.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.DexMimicGen.eval_files.model2dexmimicgen_interface import DexMimicGenModelClient
from examples.DexMimicGen.sim.env_wrapper import TASK_LANGUAGE, make_env, pack_obs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", type=Path, required=True)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--env", default="TwoArmBoxCleanup")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--demos", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=400)
    args = ap.parse_args()

    env = make_env(args.env, seed=0)
    client = DexMimicGenModelClient(args.ckpt, env_name=args.env, port=args.port)
    language = TASK_LANGUAGE[args.env]

    with h5py.File(args.hdf5, "r") as f:
        names = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))[: args.demos]
        inits = [
            (n, np.asarray(f["data"][n]["states"][0]), f["data"][n].attrs.get("model_file"))
            for n in names
        ]

    n_ok = 0
    for name, state0, xml in inits:
        env.reset()
        if xml is not None:
            env.reset_from_xml_string(xml if isinstance(xml, str) else xml.decode())
        env.sim.set_state_from_flattened(state0)
        env.sim.forward()
        obs = pack_obs(env._get_observations(), language)
        client.reset()

        success = False
        for _ in range(args.max_steps):
            action = client.step(
                primary_image=obs.primary_image,
                wrist_right=obs.wrist_right,
                wrist_left=obs.wrist_left,
                state=obs.state,
                language=obs.language,
            )
            raw, reward, done, info = env.step(action)[:4]
            obs = pack_obs(raw, language)
            if float(reward) >= 1.0 - 1e-6 or bool(info.get("success", False)):
                success = True
                break
        n_ok += int(success)
        print(f"{name}: success={success}")

    print(f"\nclosed loop from demo init: {n_ok}/{len(inits)}")
    env.close()
    client.close()


if __name__ == "__main__":
    main()
