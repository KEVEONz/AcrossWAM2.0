#!/usr/bin/env python3
"""Generate scripted Tiangong LeRobot v3.0 datasets for month-1 MVP bootstrapping.

Creates synthetic pick-place / block-stack / weighing trajectories with RGB videos
and flat state/action vectors matching Tiangong data configs. Replace episodes with
real teleop demos when available; keep the same meta/modality.json layout.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from pathlib import Path
from typing import Any

import numpy as np

try:
    import av
except ImportError as exc:  # pragma: no cover
    raise SystemExit("PyAV is required: pip install av") from exc

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pandas is required: pip install pandas") from exc

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError as exc:  # pragma: no cover
    raise SystemExit("pyarrow is required: pip install pyarrow") from exc


FPS = 20
IMAGE_HW = (256, 256)
CHUNK_SIZE = 1000


TASK_SPECS: dict[str, dict[str, Any]] = {
    "gripper": {
        "dataset_name": "tiangong_gripper_v0",
        "robot_type": "tiangong_gripper",
        "default_episodes": 150,
        "state_dim": 8,
        "action_dim": 7,
        "tasks": [
            "pick up the red cube and place it in the bin",
            "pick up the blue bottle and place it in the bin",
            "pick up the yellow block and place it in the bin",
        ],
        "modality": {
            "state": {
                "eef_position": {"start": 0, "end": 3, "absolute": True},
                "eef_orientation": {"start": 3, "end": 6, "absolute": True},
                "gripper": {"start": 7, "end": 8, "absolute": True},
            },
            "action": {
                "eef_position": {"start": 0, "end": 3},
                "eef_orientation": {"start": 3, "end": 6},
                "gripper": {"start": 6, "end": 7},
            },
            "video": {
                "primary_view": {"original_key": "observation.images.image"},
                "wrist_view": {"original_key": "observation.images.wrist_image"},
            },
            "annotation": {
                "human.action.task_description": {"original_key": "task_index"},
            },
        },
    },
    "blocks": {
        "dataset_name": "tiangong_blocks_v0",
        "robot_type": "tiangong_dex",
        "default_episodes": 200,
        "state_dim": 12,
        "action_dim": 12,
        "tasks": [
            "stack the red block on the blue block",
            "stack two blocks into a stable tower",
        ],
        "modality": {
            "state": {
                "eef_position": {"start": 0, "end": 3, "absolute": True},
                "eef_orientation": {"start": 3, "end": 6, "absolute": True},
                "hand_joints": {"start": 6, "end": 12, "absolute": True},
            },
            "action": {
                "eef_position": {"start": 0, "end": 3},
                "eef_orientation": {"start": 3, "end": 6},
                "hand_joints": {"start": 6, "end": 12},
            },
            "video": {
                "primary_view": {"original_key": "observation.images.image"},
                "wrist_view": {"original_key": "observation.images.wrist_image"},
            },
            "annotation": {
                "human.action.task_description": {"original_key": "task_index"},
            },
        },
    },
    "weigh": {
        "dataset_name": "tiangong_weigh_v0",
        "robot_type": "tiangong_dex",
        "default_episodes": 200,
        "state_dim": 13,
        "action_dim": 12,
        "tasks": [
            "pour until the scale reads 50 grams",
            "add material until the scale reaches the target weight",
            "stop pouring when the scale is within ten percent of target",
        ],
        "modality": {
            "state": {
                "eef_position": {"start": 0, "end": 3, "absolute": True},
                "eef_orientation": {"start": 3, "end": 6, "absolute": True},
                "hand_joints": {"start": 6, "end": 12, "absolute": True},
                "scale_reading": {"start": 12, "end": 13, "absolute": True},
            },
            "action": {
                "eef_position": {"start": 0, "end": 3},
                "eef_orientation": {"start": 3, "end": 6},
                "hand_joints": {"start": 6, "end": 12},
            },
            "video": {
                "primary_view": {"original_key": "observation.images.image"},
                "wrist_view": {"original_key": "observation.images.wrist_image"},
            },
            "annotation": {
                "human.action.task_description": {"original_key": "task_index"},
            },
        },
    },
}


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = FPS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Prefer imageio (fast) when available; fall back to PyAV mpeg4.
    try:
        import imageio.v2 as imageio

        imageio.mimsave(str(path), frames, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p")
        return
    except Exception:
        pass

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = IMAGE_HW[1]
    stream.height = IMAGE_HW[0]
    stream.pix_fmt = "yuv420p"
    stream.bit_rate = 800_000
    for frame in frames:
        video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _make_frame(t: float, task_color: tuple[int, int, int], phase: str) -> np.ndarray:
    h, w = IMAGE_HW
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (32, 36, 42)
    # Table plane
    img[160:, :] = (90, 80, 70)
    # Moving end-effector blob
    cx = int(64 + 128 * (0.5 + 0.5 * math.sin(t * 2.0)))
    cy = int(80 + 40 * (0.5 + 0.5 * math.cos(t * 1.5)))
    rr = 14 if phase != "grasp" else 10
    y0, y1 = max(0, cy - rr), min(h, cy + rr)
    x0, x1 = max(0, cx - rr), min(w, cx + rr)
    img[y0:y1, x0:x1] = task_color
    # Object / scale marker
    img[180:200, 40:70] = task_color
    if phase == "pour":
        img[170:190, 180:210] = (200, 200, 200)
    return img


def _scripted_traj(
    *,
    task: str,
    n_frames: int,
    state_dim: int,
    action_dim: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[np.ndarray]]:
    states = np.zeros((n_frames, state_dim), dtype=np.float32)
    actions = np.zeros((n_frames, action_dim), dtype=np.float32)
    primary, wrist = [], []

    start = np.array([0.35, 0.0, 0.25], dtype=np.float32)
    pick = np.array([0.45 + rng.uniform(-0.05, 0.05), rng.uniform(-0.08, 0.08), 0.05], dtype=np.float32)
    place = np.array([0.30 + rng.uniform(-0.03, 0.03), 0.18 + rng.uniform(-0.03, 0.03), 0.08], dtype=np.float32)
    color = (
        int(rng.integers(120, 255)),
        int(rng.integers(40, 180)),
        int(rng.integers(40, 180)),
    )

    for i in range(n_frames):
        u = i / max(n_frames - 1, 1)
        if u < 0.35:
            phase = "approach"
            alpha = u / 0.35
            pos = (1 - alpha) * start + alpha * pick
            grip = 1.0
            hand = 0.1
        elif u < 0.5:
            phase = "grasp"
            pos = pick.copy()
            grip = 0.0
            hand = 0.8
        elif u < 0.85:
            phase = "place" if task != "weigh" else "pour"
            alpha = (u - 0.5) / 0.35
            pos = (1 - alpha) * pick + alpha * place
            grip = 0.0
            hand = 0.7 if task != "weigh" else 0.4 + 0.3 * alpha
        else:
            phase = "retract"
            alpha = (u - 0.85) / 0.15
            pos = (1 - alpha) * place + alpha * start
            grip = 1.0
            hand = 0.1

        ori = np.array([0.0, 1.57, 0.0], dtype=np.float32)
        if state_dim == 8:
            states[i, :3] = pos
            states[i, 3:6] = ori
            states[i, 7] = grip
            actions[i, :3] = pos
            actions[i, 3:6] = ori
            actions[i, 6] = grip
        else:
            hand_vec = np.full(6, hand, dtype=np.float32)
            states[i, :3] = pos
            states[i, 3:6] = ori
            states[i, 6:12] = hand_vec
            if state_dim >= 13:
                # Scale reading ramps during pour.
                target_g = 50.0
                states[i, 12] = float(target_g * min(1.0, max(0.0, (u - 0.5) / 0.35)))
            actions[i, :3] = pos
            actions[i, 3:6] = ori
            actions[i, 6:12] = hand_vec

        t = i / FPS
        primary.append(_make_frame(t, color, phase))
        wrist.append(_make_frame(t + 0.3, color, phase))

    return states, actions, primary, wrist


def _compute_stats(states: np.ndarray, actions: np.ndarray) -> dict[str, Any]:
    def _one(arr: np.ndarray) -> dict[str, list[float]]:
        return {
            "mean": np.mean(arr, axis=0).tolist(),
            "std": np.std(arr, axis=0).tolist(),
            "min": np.min(arr, axis=0).tolist(),
            "max": np.max(arr, axis=0).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).tolist(),
        }

    return {
        "observation.state": _one(states),
        "action": _one(actions),
    }


def generate_dataset(
    *,
    task: str,
    output_root: Path,
    num_episodes: int,
    frames_per_episode: int,
    seed: int,
    overwrite: bool,
) -> Path:
    if task not in TASK_SPECS:
        raise ValueError(f"Unknown task {task!r}; expected one of {sorted(TASK_SPECS)}")
    spec = TASK_SPECS[task]
    out_dir = output_root / spec["dataset_name"]
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace")
        shutil.rmtree(out_dir)

    meta = out_dir / "meta"
    data_dir = out_dir / "data" / "chunk-000"
    video_primary = out_dir / "videos" / "observation.images.image" / "chunk-000"
    video_wrist = out_dir / "videos" / "observation.images.wrist_image" / "chunk-000"
    ep_meta_dir = meta / "episodes" / "chunk-000"
    for d in (meta, data_dir, video_primary, video_wrist, ep_meta_dir):
        d.mkdir(parents=True, exist_ok=True)

    tasks = list(spec["tasks"])
    tasks_df = pd.DataFrame({"task_index": list(range(len(tasks))), "task": tasks})
    tasks_df.to_parquet(meta / "tasks.parquet", index=False)

    (meta / "modality.json").write_text(json.dumps(spec["modality"], indent=2), encoding="utf-8")

    info = {
        "codebase_version": "v3.0",
        "robot_type": spec["robot_type"],
        "total_episodes": num_episodes,
        "total_frames": num_episodes * frames_per_episode,
        "fps": FPS,
        "chunks_size": CHUNK_SIZE,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            "observation.images.image": {
                "dtype": "video",
                "shape": [IMAGE_HW[0], IMAGE_HW[1], 3],
                "names": ["height", "width", "rgb"],
                "info": {
                    "video.fps": FPS,
                    "video.channels": 3,
                    "video.height": IMAGE_HW[0],
                    "video.width": IMAGE_HW[1],
                },
            },
            "observation.images.wrist_image": {
                "dtype": "video",
                "shape": [IMAGE_HW[0], IMAGE_HW[1], 3],
                "names": ["height", "width", "rgb"],
                "info": {
                    "video.fps": FPS,
                    "video.channels": 3,
                    "video.height": IMAGE_HW[0],
                    "video.width": IMAGE_HW[1],
                },
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [spec["state_dim"]],
                "fps": FPS,
            },
            "action": {
                "dtype": "float32",
                "shape": [spec["action_dim"]],
                "fps": FPS,
            },
            "task_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    rng = np.random.default_rng(seed)
    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    global_index = 0

    for ep in range(num_episodes):
        task_index = int(ep % len(tasks))
        states, actions, primary, wrist = _scripted_traj(
            task=task,
            n_frames=frames_per_episode,
            state_dim=int(spec["state_dim"]),
            action_dim=int(spec["action_dim"]),
            rng=rng,
        )
        all_states.append(states)
        all_actions.append(actions)

        primary_path = video_primary / f"file-{ep:03d}.mp4"
        wrist_path = video_wrist / f"file-{ep:03d}.mp4"
        _write_mp4(primary_path, primary)
        _write_mp4(wrist_path, wrist)

        for i in range(frames_per_episode):
            frame_rows.append(
                {
                    "observation.state": states[i].tolist(),
                    "action": actions[i].tolist(),
                    "task_index": task_index,
                    "timestamp": float(i / FPS),
                    "episode_index": ep,
                    "frame_index": i,
                    "index": global_index,
                }
            )
            global_index += 1

        episode_rows.append(
            {
                "episode_index": ep,
                "tasks": [tasks[task_index]],
                "length": frames_per_episode,
                "dataset_from_index": ep * frames_per_episode,
                "dataset_to_index": (ep + 1) * frames_per_episode,
                "data/chunk_index": 0,
                "data/file_index": 0,
                "videos/observation.images.image/chunk_index": 0,
                "videos/observation.images.image/file_index": ep,
                "videos/observation.images.wrist_image/chunk_index": 0,
                "videos/observation.images.wrist_image/file_index": ep,
            }
        )
        if (ep + 1) % 10 == 0 or ep + 1 == num_episodes:
            print(f"[{task}] wrote {ep + 1}/{num_episodes} episodes -> {out_dir}", flush=True)

    # Single parquet file for v0 bootstrapping (small enough for month-1).
    frame_table = pa.Table.from_pylist(frame_rows)
    pq.write_table(frame_table, data_dir / "file-000.parquet")
    ep_table = pa.Table.from_pylist(episode_rows)
    pq.write_table(ep_table, ep_meta_dir / "file-000.parquet")

    stats = _compute_stats(np.concatenate(all_states, axis=0), np.concatenate(all_actions, axis=0))
    (meta / "stats_gr00t.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    manifest = {
        "task": task,
        "dataset_name": spec["dataset_name"],
        "num_episodes": num_episodes,
        "frames_per_episode": frames_per_episode,
        "fps": FPS,
        "seed": seed,
        "note": "Scripted synthetic demos for pipeline bootstrap; replace with teleop for production SFT.",
    }
    (out_dir / "GENERATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task",
        choices=["gripper", "blocks", "weigh", "all"],
        default="all",
        help="Which Tiangong task dataset(s) to generate",
    )
    parser.add_argument("--output-root", type=Path, default=Path("dataset"))
    parser.add_argument("--num-episodes", type=int, default=None, help="Override default episode count")
    parser.add_argument("--frames-per-episode", type=int, default=24)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = ["gripper", "blocks", "weigh"] if args.task == "all" else [args.task]
    for task in tasks:
        n = args.num_episodes or int(TASK_SPECS[task]["default_episodes"])
        out = generate_dataset(
            task=task,
            output_root=args.output_root,
            num_episodes=n,
            frames_per_episode=args.frames_per_episode,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(f"Generated {out}")


if __name__ == "__main__":
    main()
