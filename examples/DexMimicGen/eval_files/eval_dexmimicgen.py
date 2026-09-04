#!/usr/bin/env python3
"""Evaluate a LaWAM checkpoint in DexMimicGen PandaDex environments.

Requires:
  - LaWAM policy server (lawam env)
  - DexMimicGen / robosuite installed (dexmimicgen env), run this script there
    OR with PYTHONPATH that can import robosuite+dexmimicgen while still
    importing LaWAM client modules.

Typical launch: examples/DexMimicGen/eval_files/auto_eval_scripts/run_dexmimicgen_eval.sh
"""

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

from examples.DexMimicGen.eval_files.model2dexmimicgen_interface import DexMimicGenModelClient
from examples.DexMimicGen.sim.env_wrapper import TASK_LANGUAGE, make_env, pack_obs, seed_episode


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = 20) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p")
        return
    except Exception:
        pass
    import av

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    h, w = frames[0].shape[:2]
    stream.width = w
    stream.height = h
    stream.pix_fmt = "yuv420p"
    for frame in frames:
        vf = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(vf):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def run_eval(
    *,
    ckpt: Path,
    env_name: str,
    host: str,
    port: int,
    trials: int,
    max_steps: int,
    seed: int,
    output: Path,
    save_video: bool,
) -> dict:
    env = make_env(env_name, render=False, seed=seed)
    client = DexMimicGenModelClient(ckpt, env_name=env_name, host=host, port=port)
    language = TASK_LANGUAGE[env_name]
    successes = 0
    details = []
    video_dir = output.parent / "videos"
    if save_video:
        video_dir.mkdir(parents=True, exist_ok=True)

    for i in range(trials):
        # Trial i always gets layout `seed + i`, so any two checkpoints evaluated
        # with the same --seed face the same scenes and can be compared pairwise.
        episode_seed = seed + i
        seed_episode(env, episode_seed)
        raw_obs = env.reset()
        # robosuite may return (obs, info) on newer versions
        if isinstance(raw_obs, tuple):
            raw_obs = raw_obs[0]
        obs = pack_obs(raw_obs, language)
        client.reset()
        frames: list[np.ndarray] = []
        success = False
        last_reward = 0.0
        for t in range(max_steps):
            action = client.step(
                primary_image=obs.primary_image,
                wrist_right=obs.wrist_right,
                wrist_left=obs.wrist_left,
                state=obs.state,
                language=obs.language,
            )
            step_out = env.step(action)
            if len(step_out) == 4:
                raw_obs, reward, done, info = step_out
            else:
                raw_obs, reward, terminated, truncated, info = step_out
                done = bool(terminated or truncated)
            last_reward = float(reward)
            obs = pack_obs(raw_obs, language)
            if save_video:
                frames.append(obs.primary_image.copy())
            # DexMimicGen success is typically reward >= 1 or info flag.
            if float(reward) >= 1.0 - 1e-6 or bool(info.get("success", False)):
                success = True
                break
            if done and not success:
                break
        successes += int(success)
        if save_video and frames:
            _write_mp4(video_dir / f"trial_{i:03d}_{'ok' if success else 'fail'}.mp4", frames)
        details.append(
            {
                "trial": i,
                "seed": episode_seed,
                "success": success,
                "steps": t + 1,
                "last_reward": last_reward,
            }
        )
        print(f"[{env_name}] trial={i} success={success} reward={last_reward:.3f}")

    env.close()
    client.close()
    report = {
        "env_name": env_name,
        "ckpt": str(ckpt),
        "trials": trials,
        "seed": seed,
        "successes": successes,
        "success_rate": successes / max(trials, 1),
        "details": details,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("env_name", "success_rate", "successes", "trials")}, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument(
        "--env",
        default="TwoArmBoxCleanup",
        choices=["TwoArmBoxCleanup", "TwoArmDrawerCleanup", "TwoArmLiftTray"],
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path(f"results/eval_runs/dexmimicgen/{args.env}/eval_report.json")
    run_eval(
        ckpt=args.ckpt,
        env_name=args.env,
        host=args.host,
        port=args.port,
        trials=args.trials,
        max_steps=args.max_steps,
        seed=args.seed,
        output=output,
        save_video=args.save_video,
    )


if __name__ == "__main__":
    main()
