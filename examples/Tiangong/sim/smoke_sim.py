"""Smoke-test Tiangong MuJoCo scenes without a trained policy."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from tiangong_envs import make_env


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=["gripper", "blocks", "weigh"], default="gripper")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--save-frame", type=Path, default=None)
    args = parser.parse_args()

    env = make_env(args.task)
    obs = env.reset(seed=0)
    print(f"task={args.task} state_dim={obs.state.shape} lang={obs.language!r}")
    for i in range(args.steps):
        if args.task == "gripper":
            action = np.array([0.4, 0.0, 0.2, 0.0, 1.57, 0.0, float(i % 20 < 10)], dtype=np.float32)
        else:
            action = np.zeros(12, dtype=np.float32)
            action[:3] = [0.4, 0.0, 0.2]
            action[5] = 0.2
            action[6:] = 0.5
        obs, reward, done, info = env.step(action)
        if done:
            print(f"done at step={i} info={info}")
            break
    if args.save_frame is not None:
        try:
            from PIL import Image

            Image.fromarray(obs.primary_image).save(args.save_frame)
            print(f"saved {args.save_frame}")
        except ImportError:
            np.save(str(args.save_frame) + ".npy", obs.primary_image)
            print(f"saved {args.save_frame}.npy")
    env.close()
    print("smoke ok")


if __name__ == "__main__":
    main()
