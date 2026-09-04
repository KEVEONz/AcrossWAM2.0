#!/usr/bin/env python3
"""Convert DexMimicGen PandaDex HDF5 demos to LaWAM LeRobot v3.0 format.

Targets the three dual-PandaDex tasks (action_dim=24):
  - two_arm_box_cleanup
  - two_arm_drawer_cleanup
  - two_arm_lift_tray

Action layout (matches HDF5 ``actions`` / ``action_dict``):
  [right_rel_pos(3), right_rel_rot_aa(3), right_gripper(6),
   left_rel_pos(3),  left_rel_rot_aa(3),  left_gripper(6)]

Example (smoke):
  python examples/DexMimicGen/data_tools/convert_hdf5_to_lerobot.py \\
    --hdf5-dir /9950backfile/zhangyafei/dexmimicgen_datasets/generated \\
    --output-root dataset \\
    --max-episodes 4 --overwrite
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Iterable

import numpy as np

try:
    import h5py
except ImportError as exc:  # pragma: no cover
    raise SystemExit("h5py is required: pip install h5py") from exc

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
ROBOT_TYPE = "dexmimicgen_pandadex"
DATASET_NAME = "dexmimicgen_pandadex_v0"
STATE_DIM = 24
ACTION_DIM = 24

# Filename stem -> (env_name, language)
PANDADEX_TASKS: dict[str, tuple[str, str]] = {
    "two_arm_box_cleanup": (
        "TwoArmBoxCleanup",
        "put the lid on the box using both arms",
    ),
    "two_arm_drawer_cleanup": (
        "TwoArmDrawerCleanup",
        "put the objects into the drawer and close it",
    ),
    "two_arm_lift_tray": (
        "TwoArmLiftTray",
        "lift the tray with both dexterous hands",
    ),
}

MODALITY: dict[str, Any] = {
    "state": {
        "right_eef_position": {"start": 0, "end": 3, "absolute": True},
        "right_eef_orientation": {"start": 3, "end": 6, "absolute": True},
        "right_hand": {"start": 6, "end": 12, "absolute": True},
        "left_eef_position": {"start": 12, "end": 15, "absolute": True},
        "left_eef_orientation": {"start": 15, "end": 18, "absolute": True},
        "left_hand": {"start": 18, "end": 24, "absolute": True},
    },
    "action": {
        "right_eef_position": {"start": 0, "end": 3},
        "right_eef_orientation": {"start": 3, "end": 6},
        "right_hand": {"start": 6, "end": 12},
        "left_eef_position": {"start": 12, "end": 15},
        "left_eef_orientation": {"start": 15, "end": 18},
        "left_hand": {"start": 18, "end": 24},
    },
    "video": {
        "primary_view": {"original_key": "observation.images.image"},
        "wrist_right": {"original_key": "observation.images.wrist_right"},
        "wrist_left": {"original_key": "observation.images.wrist_left"},
    },
    "annotation": {
        "human.action.task_description": {"original_key": "task_index"},
    },
}


def _quat_xyzw_to_axis_angle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion (x,y,z,w) to axis-angle (3,)."""
    q = np.asarray(quat, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    q = q / np.maximum(norm, 1e-8)
    xyz = q[..., :3]
    w = np.clip(q[..., 3], -1.0, 1.0)
    angle = 2.0 * np.arccos(w)
    sin_half = np.sqrt(np.maximum(1.0 - w * w, 1e-8))
    axis = xyz / sin_half[..., None]
    return (axis * angle[..., None]).astype(np.float32)


def _resize_rgb(img: np.ndarray, hw: tuple[int, int] = IMAGE_HW) -> np.ndarray:
    h, w = hw
    if img.shape[0] == h and img.shape[1] == w:
        return img.astype(np.uint8)
    try:
        import cv2

        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)
    except ImportError:
        from PIL import Image

        return np.asarray(Image.fromarray(img).resize((w, h), Image.BILINEAR), dtype=np.uint8)


def _write_mp4(path: Path, frames: list[np.ndarray], fps: int = FPS) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        import imageio.v2 as imageio

        imageio.mimsave(
            str(path),
            frames,
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
        )
        return
    except Exception:
        pass

    try:
        import av
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("Need imageio or PyAV to write mp4: pip install imageio av") from exc

    container = av.open(str(path), mode="w")
    stream = container.add_stream("mpeg4", rate=fps)
    stream.width = IMAGE_HW[1]
    stream.height = IMAGE_HW[0]
    stream.pix_fmt = "yuv420p"
    stream.bit_rate = 1_200_000
    for frame in frames:
        video_frame = av.VideoFrame.from_ndarray(frame, format="rgb24")
        for packet in stream.encode(video_frame):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    container.close()


def _build_state(obs: h5py.Group) -> np.ndarray:
    """Build (T, 24) state: right(pos,aa,hand6) + left(pos,aa,hand6)."""
    r_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32)
    r_aa = _quat_xyzw_to_axis_angle(np.asarray(obs["robot0_eef_quat"], dtype=np.float32))
    r_hand = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32)[:, :6]
    l_pos = np.asarray(obs["robot1_eef_pos"], dtype=np.float32)
    l_aa = _quat_xyzw_to_axis_angle(np.asarray(obs["robot1_eef_quat"], dtype=np.float32))
    l_hand = np.asarray(obs["robot1_gripper_qpos"], dtype=np.float32)[:, :6]
    return np.concatenate([r_pos, r_aa, r_hand, l_pos, l_aa, l_hand], axis=-1)


def _camera_frames(obs: h5py.Group, key: str) -> list[np.ndarray]:
    arr = np.asarray(obs[key])
    # robosuite often stores images as (T,H,W,C); some dumps are channel-first.
    if arr.ndim == 4 and arr.shape[1] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (0, 2, 3, 1))
    return [_resize_rgb(frame) for frame in arr]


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

    return {"observation.state": _one(states), "action": _one(actions)}


def _iter_task_files(hdf5_dir: Path, tasks: Iterable[str]) -> list[tuple[str, Path, str]]:
    out: list[tuple[str, Path, str]] = []
    for stem in tasks:
        path = hdf5_dir / f"{stem}.hdf5"
        if not path.is_file():
            raise FileNotFoundError(f"Missing HDF5 for task {stem}: {path}")
        lang = PANDADEX_TASKS[stem][1]
        out.append((stem, path, lang))
    return out


def convert(
    *,
    hdf5_dir: Path,
    output_root: Path,
    tasks: list[str],
    max_episodes: int | None,
    max_episodes_per_task: int | None,
    overwrite: bool,
    episodes_per_parquet: int,
) -> Path:
    out_dir = output_root / DATASET_NAME
    if out_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{out_dir} exists; pass --overwrite to replace")
        shutil.rmtree(out_dir)

    meta = out_dir / "meta"
    video_keys = [
        "observation.images.image",
        "observation.images.wrist_right",
        "observation.images.wrist_left",
    ]
    for key in video_keys:
        (out_dir / "videos" / key).mkdir(parents=True, exist_ok=True)
    (meta / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)

    task_files = _iter_task_files(hdf5_dir, tasks)
    languages = [lang for _, _, lang in task_files]
    # Unique language list preserving order.
    uniq_langs: list[str] = []
    for lang in languages:
        if lang not in uniq_langs:
            uniq_langs.append(lang)
    lang_to_idx = {lang: i for i, lang in enumerate(uniq_langs)}
    pd.DataFrame({"task_index": list(range(len(uniq_langs))), "task": uniq_langs}).to_parquet(
        meta / "tasks.parquet", index=False
    )
    (meta / "modality.json").write_text(json.dumps(MODALITY, indent=2), encoding="utf-8")

    all_states: list[np.ndarray] = []
    all_actions: list[np.ndarray] = []
    episode_rows: list[dict[str, Any]] = []
    frame_rows: list[dict[str, Any]] = []
    global_index = 0
    ep_global = 0
    parquet_file_idx = 0
    frames_in_current_parquet = 0

    def _flush_parquet() -> None:
        nonlocal frame_rows, parquet_file_idx, frames_in_current_parquet
        if not frame_rows:
            return
        chunk_idx = parquet_file_idx // max(CHUNK_SIZE, 1)
        # Keep data chunking simple: one chunk dir, multiple files.
        data_dir = out_dir / "data" / "chunk-000"
        data_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(frame_rows), data_dir / f"file-{parquet_file_idx:03d}.parquet")
        parquet_file_idx += 1
        frame_rows = []
        frames_in_current_parquet = 0
        del chunk_idx

    for stem, path, lang in task_files:
        task_index = lang_to_idx[lang]
        with h5py.File(path, "r") as f:
            data = f["data"]
            demo_names = sorted(data.keys(), key=lambda x: int(x.split("_")[-1]) if "_" in x else x)
            limit = max_episodes_per_task
            if max_episodes is not None:
                remaining = max_episodes - ep_global
                if remaining <= 0:
                    break
                limit = remaining if limit is None else min(limit, remaining)
            if limit is not None:
                demo_names = demo_names[:limit]

            for demo_name in demo_names:
                demo = data[demo_name]
                actions = np.asarray(demo["actions"], dtype=np.float32)
                if actions.shape[-1] != ACTION_DIM:
                    raise ValueError(
                        f"{stem}/{demo_name}: expected action_dim={ACTION_DIM}, got {actions.shape[-1]}"
                    )
                states = _build_state(demo["obs"])
                if states.shape[0] != actions.shape[0]:
                    n = min(states.shape[0], actions.shape[0])
                    states, actions = states[:n], actions[:n]
                t_len = int(actions.shape[0])

                primary = _camera_frames(demo["obs"], "agentview_image")
                wrist_r = _camera_frames(demo["obs"], "robot0_eye_in_hand_image")
                wrist_l = _camera_frames(demo["obs"], "robot1_eye_in_hand_image")
                primary, wrist_r, wrist_l = primary[:t_len], wrist_r[:t_len], wrist_l[:t_len]

                video_chunk = ep_global // CHUNK_SIZE
                video_file = ep_global % CHUNK_SIZE
                for key, frames in zip(
                    video_keys,
                    (primary, wrist_r, wrist_l),
                    strict=True,
                ):
                    vdir = out_dir / "videos" / key / f"chunk-{video_chunk:03d}"
                    _write_mp4(vdir / f"file-{video_file:03d}.mp4", frames)

                data_from = global_index
                for i in range(t_len):
                    frame_rows.append(
                        {
                            "observation.state": states[i].tolist(),
                            "action": actions[i].tolist(),
                            "task_index": task_index,
                            "timestamp": float(i / FPS),
                            "episode_index": ep_global,
                            "frame_index": i,
                            "index": global_index,
                        }
                    )
                    global_index += 1
                    frames_in_current_parquet += 1

                episode_rows.append(
                    {
                        "episode_index": ep_global,
                        "tasks": [lang],
                        "length": t_len,
                        "dataset_from_index": data_from,
                        "dataset_to_index": global_index,
                        "data/chunk_index": 0,
                        "data/file_index": parquet_file_idx,
                        "videos/observation.images.image/chunk_index": video_chunk,
                        "videos/observation.images.image/file_index": video_file,
                        "videos/observation.images.wrist_right/chunk_index": video_chunk,
                        "videos/observation.images.wrist_right/file_index": video_file,
                        "videos/observation.images.wrist_left/chunk_index": video_chunk,
                        "videos/observation.images.wrist_left/file_index": video_file,
                        "source_hdf5": stem,
                        "source_demo": demo_name,
                    }
                )
                all_states.append(states)
                all_actions.append(actions)
                ep_global += 1

                if frames_in_current_parquet >= episodes_per_parquet * 50:
                    # Flush periodically by approximate frame budget.
                    _flush_parquet()
                elif (ep_global % episodes_per_parquet) == 0:
                    _flush_parquet()

                if ep_global % 10 == 0:
                    print(f"[convert] wrote {ep_global} episodes (last={stem}/{demo_name})", flush=True)

        if max_episodes is not None and ep_global >= max_episodes:
            break

    _flush_parquet()

    if ep_global == 0:
        raise RuntimeError("No episodes converted; check --hdf5-dir / task filters.")

    ep_meta_dir = meta / "episodes" / "chunk-000"
    ep_meta_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(episode_rows), ep_meta_dir / "file-000.parquet")

    info = {
        "codebase_version": "v3.0",
        "robot_type": ROBOT_TYPE,
        "total_episodes": ep_global,
        "total_frames": global_index,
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
            "observation.images.wrist_right": {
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
            "observation.images.wrist_left": {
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
            "observation.state": {"dtype": "float32", "shape": [STATE_DIM], "fps": FPS},
            "action": {"dtype": "float32", "shape": [ACTION_DIM], "fps": FPS},
            "task_index": {"dtype": "int64", "shape": [1]},
            "timestamp": {"dtype": "float32", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    stats = _compute_stats(np.concatenate(all_states, axis=0), np.concatenate(all_actions, axis=0))
    (meta / "stats_gr00t.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")

    manifest = {
        "dataset_name": DATASET_NAME,
        "robot_type": ROBOT_TYPE,
        "tasks": tasks,
        "total_episodes": ep_global,
        "total_frames": global_index,
        "fps": FPS,
        "action_dim": ACTION_DIM,
        "state_dim": STATE_DIM,
        "hdf5_dir": str(hdf5_dir),
        "note": "Converted from DexMimicGen PandaDex HDF5 for LaWAM SFT + sim eval.",
    }
    (out_dir / "CONVERSION_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[convert] done -> {out_dir} episodes={ep_global} frames={global_index}")
    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--hdf5-dir",
        type=Path,
        default=Path("/9950backfile/zhangyafei/dexmimicgen_datasets/generated"),
    )
    parser.add_argument("--output-root", type=Path, default=Path("dataset"))
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=list(PANDADEX_TASKS.keys()),
        choices=list(PANDADEX_TASKS.keys()),
    )
    parser.add_argument("--max-episodes", type=int, default=None, help="Cap total episodes (smoke)")
    parser.add_argument(
        "--max-episodes-per-task",
        type=int,
        default=None,
        help="Cap episodes per HDF5 task file",
    )
    parser.add_argument(
        "--episodes-per-parquet",
        type=int,
        default=20,
        help="Flush parquet approximately every N episodes",
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    convert(
        hdf5_dir=args.hdf5_dir.expanduser().resolve(),
        output_root=args.output_root.expanduser().resolve(),
        tasks=list(args.tasks),
        max_episodes=args.max_episodes,
        max_episodes_per_task=args.max_episodes_per_task,
        overwrite=args.overwrite,
        episodes_per_parquet=max(1, int(args.episodes_per_parquet)),
    )


if __name__ == "__main__":
    main()
