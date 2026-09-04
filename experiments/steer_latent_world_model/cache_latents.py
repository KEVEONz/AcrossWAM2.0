"""Cache frozen DINOv3 patch latents + RGB (val) + frozen text features for the
selected RoboTwin episodes.

Run once before training:
    CUDA_VISIBLE_DEVICES=0 python cache_latents.py
"""

from __future__ import annotations

import glob
import json
import os
from collections import defaultdict

import common as C  # NOTE: import first so HF offline env vars are set before transformers/hf_hub

import imageio
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from text_encoder import FrozenTextEncoder, encode_unique


def load_episode_meta() -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(C.DATASET_ROOT, "meta/episodes/*/*.parquet")))
    ep = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    return ep


def video_path(chunk_index: int, file_index: int) -> str:
    return os.path.join(
        C.DATASET_ROOT, "videos", C.CAMERA_KEY,
        f"chunk-{int(chunk_index):03d}", f"file-{int(file_index):03d}.mp4",
    )


@torch.no_grad()
def encode_frames(model, frames_uint8: np.ndarray, device: str, bs: int = 64) -> np.ndarray:
    x = C.imagenet_normalise(frames_uint8)
    outs = []
    for i in range(0, x.shape[0], bs):
        chunk = x[i:i + bs].to(device)
        hs = model(pixel_values=chunk).last_hidden_state
        patch = hs[:, C.NUM_PREFIX_TOKENS:, :]
        outs.append(patch.float().cpu().half())
    return torch.cat(outs, 0).numpy()


def read_episode_frames(reader, start: int, count: int) -> np.ndarray:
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

    train_eps, val_eps = C.select_episodes(cfg)
    selected = set(train_eps) | set(val_eps)
    print(f"selected {len(selected)} episodes "
          f"(train {len(train_eps)} / val {len(val_eps)})")

    ep_meta = load_episode_meta().set_index("episode_index")

    model = None  # lazily loaded only if some latents are missing

    def get_model():
        nonlocal model
        if model is None:
            print("Loading frozen DINOv3 backbone ...")
            model = AutoModel.from_pretrained(C.DINOV3_PATH, dtype=torch.float32).eval().to(device)
            for p in model.parameters():
                p.requires_grad = False
        return model

    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    os.makedirs(lat_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)

    # group selected episodes by video file so each mp4 opens once
    by_file = defaultdict(list)
    for ep_idx in sorted(selected):
        if ep_idx not in ep_meta.index:
            print(f"  ep {ep_idx} not in meta, skip")
            continue
        row = ep_meta.loc[ep_idx]
        key = (int(row[f"videos/{C.CAMERA_KEY}/chunk_index"]),
               int(row[f"videos/{C.CAMERA_KEY}/file_index"]))
        by_file[key].append(ep_idx)

    val_set = set(val_eps)
    entries = {}   # ep_idx -> entry dict (task text etc.)
    for (chunk_index, file_index), eps in sorted(by_file.items()):
        path = video_path(chunk_index, file_index)
        reader = None
        for ep_idx in eps:
            row = ep_meta.loc[ep_idx]
            from_ts = float(row[f"videos/{C.CAMERA_KEY}/from_timestamp"])
            length = int(row["length"])
            start = int(round(from_ts * C.FPS))
            count = min(length, cfg.max_frames_per_episode)
            task = str(np.asarray(row["tasks"]).reshape(-1)[0])

            lat_path = os.path.join(lat_dir, f"ep{ep_idx:05d}.npy")
            rgb_path = os.path.join(rgb_dir, f"ep{ep_idx:05d}.npy")
            need_lat = not os.path.exists(lat_path)
            need_rgb = ep_idx in val_set and not os.path.exists(rgb_path)

            if need_lat or need_rgb:
                if reader is None:
                    reader = imageio.get_reader(path, "ffmpeg")
                frames = read_episode_frames(reader, start, count)
                if frames.shape[0] < 3 * cfg.frame_stride + 1:
                    print(f"  skip ep {ep_idx}: only {frames.shape[0]} frames")
                    continue
                if need_lat:
                    lat = encode_frames(get_model(), frames, device)
                    np.save(lat_path, lat)
                if need_rgb:
                    rgb = (
                        C.imagenet_normalise(frames) * torch.tensor(C.IMAGENET_STD).view(1, 3, 1, 1)
                        + torch.tensor(C.IMAGENET_MEAN).view(1, 3, 1, 1)
                    )
                    rgb = (rgb.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
                    np.save(rgb_path, rgb)

            num_frames = int(np.load(lat_path, mmap_mode="r").shape[0])
            entry = {
                "episode_index": ep_idx,
                "num_frames": num_frames,
                "video_path": path,
                "start_frame": start,
                "task": task,
                "latent_file": f"ep{ep_idx:05d}.npy",
            }
            if ep_idx in val_set:
                entry["rgb_file"] = f"ep{ep_idx:05d}.npy"
            entries[ep_idx] = entry
            print(f"  ep {ep_idx} frames={num_frames} | {task[:60]}")
        if reader is not None:
            reader.close()

    # ---- text features (frozen MiniLM) for every unique instruction ----
    print("Encoding task instructions with frozen text encoder ...")
    txt_enc = FrozenTextEncoder(device=device)
    all_eps = [e for e in sorted(entries)]
    texts = [entries[e]["task"] for e in all_eps]
    feats, masks, uniq, idx = encode_unique(txt_enc, texts)
    np.save(os.path.join(C.CACHE_DIR, "text_feats.npy"), feats)     # [U,L,D] fp16
    np.save(os.path.join(C.CACHE_DIR, "text_masks.npy"), masks)     # [U,L] bool
    with open(os.path.join(C.CACHE_DIR, "text_table.json"), "w") as f:
        json.dump(uniq, f, indent=2)
    for e, ti in zip(all_eps, idx.tolist()):
        entries[e]["text_index"] = int(ti)

    manifest = {"train": [], "val": [], "config": cfg.__dict__.copy()}
    for e in train_eps:
        if e in entries:
            manifest["train"].append(entries[e])
    for e in val_eps:
        if e in entries:
            manifest["val"].append(entries[e])
    with open(os.path.join(C.CACHE_DIR, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Done. train={len(manifest['train'])} val={len(manifest['val'])} "
          f"unique_instructions={len(uniq)} -> {C.CACHE_DIR}")


if __name__ == "__main__":
    main()
