#!/usr/bin/env python3
"""Replay ground-truth demo actions to separate harness bugs from policy quality.

A 0% closed-loop success rate has two very different explanations: the eval
harness misrepresents the environment (wrong controller, wrong action
convention, broken success check), or the policy genuinely cannot do the task.
Replaying the recorded actions settles it. If replay also fails, the harness is
at fault and no policy comparison run on it means anything.

Two env variants are compared:
  built-from-env_args : robosuite kwargs exactly as recorded in the HDF5
  make_env            : what the eval harness actually builds

Run inside the `dexmimicgen` env with MUJOCO_GL=egl.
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


def build_from_env_args(hdf5_path: Path):
    import robosuite

    import dexmimicgen  # noqa: F401

    with h5py.File(hdf5_path, "r") as f:
        env_args = json.loads(f["data"].attrs["env_args"])
    kwargs = dict(env_args["env_kwargs"])
    # dexmimicgen's generation script passes a few of its own kwargs that plain
    # robosuite.make does not accept.
    for extra in ("env_lang", "generative_textures", "randomize_cameras", "layout_ids", "style_ids"):
        kwargs.pop(extra, None)
    kwargs.update(has_renderer=False, has_offscreen_renderer=True, use_camera_obs=True)
    return robosuite.make(env_name=env_args["env_name"], **kwargs), env_args


def build_from_harness(env_name: str):
    from examples.DexMimicGen.sim.env_wrapper import make_env

    return make_env(env_name, seed=0)


def replay(env, hdf5_path: Path, demo: str, *, use_xml: bool) -> dict:
    with h5py.File(hdf5_path, "r") as f:
        d = f["data"][demo]
        actions = np.asarray(d["actions"], dtype=np.float64)
        states = np.asarray(d["states"])
        xml = d.attrs.get("model_file")

    env.reset()
    if use_xml and xml is not None:
        # reset_from_xml_string already rebuilds and resets the sim; calling
        # sim.reset() afterwards throws away the loaded model.
        env.reset_from_xml_string(xml if isinstance(xml, str) else xml.decode())
    # Put the sim in the demo's exact starting configuration so the recorded
    # action sequence is being applied to the state it was recorded from.
    env.sim.set_state_from_flattened(states[0])
    env.sim.forward()

    success = False
    for a in actions:
        obs, reward, done, info = env.step(a)[:4]
        if float(reward) >= 1.0 - 1e-6 or bool(info.get("success", False)):
            success = True
            break
    check = bool(env._check_success()) if hasattr(env, "_check_success") else None
    return {"success": success, "check_success": check, "steps": len(actions)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--hdf5", type=Path, required=True)
    ap.add_argument("--env", default="TwoArmBoxCleanup")
    ap.add_argument("--demos", type=int, default=3)
    args = ap.parse_args()

    with h5py.File(args.hdf5, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda x: int(x.split("_")[-1]))[: args.demos]

    for label, builder in [
        ("built-from-env_args", lambda: build_from_env_args(args.hdf5)[0]),
        ("make_env (harness)", lambda: build_from_harness(args.env)),
    ]:
        try:
            env = builder()
        except Exception as exc:  # noqa: BLE001
            print(f"[{label}] BUILD FAILED: {exc}")
            continue
        for use_xml in (True, False):
            oks = []
            for demo in demos:
                try:
                    r = replay(env, args.hdf5, demo, use_xml=use_xml)
                    oks.append(r["success"] or bool(r["check_success"]))
                except Exception as exc:  # noqa: BLE001
                    print(f"[{label}] xml={use_xml} {demo} ERROR: {exc}")
                    oks.append(False)
            print(f"[{label}] reset_from_xml={use_xml}: replay success {sum(oks)}/{len(oks)}")
        env.close()


if __name__ == "__main__":
    main()
