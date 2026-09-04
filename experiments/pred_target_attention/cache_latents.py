"""Encode robotwin_merged frames with a frozen DINOv3 ViT-B/16 and cache the
patch-token latents (plus a few RGB frames for visualisation).

Run once before training:
    python cache_latents.py
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import imageio
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

import common as C


def load_episode_index() -> pd.DataFrame:
    import glob
    files = sorted(glob.glob(os.path.join(C.DATASET_ROOT, "meta/episodes/*/*.parquet")))
    ep = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    keep = [
        "episode_index",
        "length",
        f"videos/{C.CAMERA_KEY}/chunk_index",
        f"videos/{C.CAMERA_KEY}/file_index",
        f"videos/{C.CAMERA_KEY}/from_timestamp",
        f"videos/{C.CAMERA_KEY}/to_timestamp",
    ]
    return ep[keep].copy()


def video_path(chunk_index: int, file_index: int) -> str:
    return os.path.join(
        C.DATASET_ROOT,
        "videos",
        C.CAMERA_KEY,
        f"chunk-{int(chunk_index):03d}",
        f"file-{int(file_index):03d}.mp4",
    )


@torch.no_grad()
def encode_frames(model, frames_uint8: np.ndarray, device: str, bs: int = 64) -> np.ndarray:
    """(T,H,W,3) uint8 -> (T,196,768) float16 patch tokens."""
    x = C.imagenet_normalise(frames_uint8)
    outs = []
    for i in range(0, x.shape[0], bs):
        chunk = x[i : i + bs].to(device)
        hs = model(pixel_values=chunk).last_hidden_state  # [b, 5+196, 768]
        patch = hs[:, C.NUM_PREFIX_TOKENS :, :]           # [b, 196, 768]
        outs.append(patch.float().cpu().half())
    return torch.cat(outs, 0).numpy()


def read_episode_frames(reader, start: int, count: int) -> np.ndarray:
    """Read frames [start, start+count) from an already-opened imageio reader."""
    frames = []
    for idx in range(start, start + count):
        try:
            frames.append(reader.get_data(idx))
        except (IndexError, RuntimeError):
            break
    return np.stack(frames, 0) if frames else np.empty((0,), dtype=np.uint8)


def main() -> None:
    C.set_seed(0)
    cfg = C.ExpConfig()
    device = cfg.device

    print("Loading frozen DINOv3 backbone ...")
    model = AutoModel.from_pretrained(C.DINOV3_PATH, dtype=torch.float32).eval().to(device)
    for p in model.parameters():
        p.requires_grad = False

    ep_df = load_episode_index()
    n_total = cfg.num_train_episodes + cfg.num_val_episodes
    ep_df = ep_df.iloc[:n_total].reset_index(drop=True)

    # group episodes by video file so each mp4 is opened once
    by_file = defaultdict(list)
    for _, row in ep_df.iterrows():
        key = (
            int(row[f"videos/{C.CAMERA_KEY}/chunk_index"]),
            int(row[f"videos/{C.CAMERA_KEY}/file_index"]),
        )
        by_file[key].append(row)

    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    os.makedirs(lat_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)

    manifest = {"train": [], "val": [], "config": cfg.__dict__.copy()}
    val_start = cfg.num_train_episodes

    ep_counter = 0
    for (chunk_index, file_index), rows in sorted(by_file.items()):
        path = video_path(chunk_index, file_index)
        reader = imageio.get_reader(path, "ffmpeg")
        for row in rows:
            ep_idx = int(row["episode_index"])
            from_ts = float(row[f"videos/{C.CAMERA_KEY}/from_timestamp"])
            length = int(row["length"])
            start = int(round(from_ts * C.FPS))
            count = min(length, cfg.max_frames_per_episode)

            frames = read_episode_frames(reader, start, count)
            if frames.shape[0] < 3 * cfg.frame_stride + 1:
                print(f"  skip ep {ep_idx}: only {frames.shape[0]} frames")
                continue

            lat = encode_frames(model, frames, device)  # [T,196,768] fp16
            np.save(os.path.join(lat_dir, f"ep{ep_idx:05d}.npy"), lat)

            is_val = ep_counter >= val_start
            split = "val" if is_val else "train"
            entry = {
                "episode_index": ep_idx,
                "num_frames": int(frames.shape[0]),
                "video_path": path,
                "start_frame": start,
                "latent_file": f"ep{ep_idx:05d}.npy",
            }
            if is_val:
                # keep resized RGB for overlays (uint8, 224x224)
                rgb = (
                    C.imagenet_normalise(frames) * torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)
                    + torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
                )
                rgb = (rgb.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
                np.save(os.path.join(rgb_dir, f"ep{ep_idx:05d}.npy"), rgb)
                entry["rgb_file"] = f"ep{ep_idx:05d}.npy"

            manifest[split].append(entry)
            ep_counter += 1
            print(f"  cached ep {ep_idx} [{split}] frames={frames.shape[0]} lat={lat.shape}")
        reader.close()

    with open(os.path.join(C.CACHE_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(
        f"Done. train={len(manifest['train'])} val={len(manifest['val'])} episodes cached to {C.CACHE_DIR}"
    )


if __name__ == "__main__":
    main()
