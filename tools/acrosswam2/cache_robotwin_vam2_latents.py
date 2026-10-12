#!/usr/bin/env python3
"""Cache Wan2.2 VAE latents for a RoboTwin adaptation set.

Training clips come only from the manifest's train split. Each clip is 17
frames at 10 fps (every third 30 fps frame), cropped with the VAM2 loader
contract, then encoded to the trainer's [48, 5, 30, 52] latent.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
WAN_CODE = Path(os.environ.get("ACROSSVAM2_WAN_CODE", "/data/models/acrossvam2/code/Wan2.2"))
VAE_PATH = Path(os.environ.get("ACROSSVAM2_VAE", "/data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B/Wan2.2_VAE.pth"))
DATASET = ROOT / "dataset/robotwin_merged"
MANIFEST = ROOT / "manifests/robotwin_merged_task_stratified_seed2026.json"
EPISODES = DATASET / "meta/episodes/chunk-000/file-000.parquet"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps  # noqa: E402

FPS = 30.0
TARGET_FPS = 10.0
FRAMES = 17
HEIGHT = 480
WIDTH = 832
STEP = int(round(FPS / TARGET_FPS))


def resize_crop(frame: np.ndarray) -> np.ndarray:
    image = Image.fromarray(frame)
    scale = max(WIDTH / image.width, HEIGHT / image.height)
    image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    left, top = (image.width - WIDTH) // 2, (image.height - HEIGHT) // 2
    return np.asarray(image.crop((left, top, left + WIDTH, top + HEIGHT)), dtype=np.uint8).copy()


def select(limit: int) -> list[dict]:
    import pyarrow.parquet as pq

    manifest = json.loads(MANIFEST.read_text())
    table = pq.read_table(
        EPISODES,
        columns=[
            "episode_index",
            "length",
            "videos/observation.images.cam_high/chunk_index",
            "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
        ],
    )
    rows = table.to_pydict()
    meta = {
        int(episode): {
            "length": int(length),
            "chunk": int(chunk),
            "file": int(file),
            "from_timestamp": float(start),
        }
        for episode, length, chunk, file, start in zip(
            rows["episode_index"],
            rows["length"],
            rows["videos/observation.images.cam_high/chunk_index"],
            rows["videos/observation.images.cam_high/file_index"],
            rows["videos/observation.images.cam_high/from_timestamp"],
        )
    }
    span = (FRAMES - 1) * STEP
    eligible = []
    for episode in manifest["episodes"]:
        if episode["split"] != "train" or int(episode["length"]) < span + 16:
            continue
        info = meta[int(episode["episode_id"])]
        relative = min(int(episode["length"]) // 3, int(episode["length"]) - span - 1)
        eligible.append({**info, "episode_id": int(episode["episode_id"]), "task": episode["task"], "relative": relative})
    eligible.sort(key=lambda row: row["episode_id"])
    if limit > len(eligible):
        raise RuntimeError(f"only {len(eligible)} eligible train episodes")
    return [eligible[round(i * (len(eligible) - 1) / (limit - 1))] for i in range(limit)]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to one physical GPU")
    args.output.mkdir(parents=True, exist_ok=True)
    windows = select(args.limit)
    print(f"selected {len(windows)} train clips; loading VAE", flush=True)
    root = WAN_CODE / "wan"
    for name, path in (("wan", root), ("wan.modules", root / "modules")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    from wan.modules.vae2_2 import Wan2_2_VAE  # noqa: PLC0415

    vae = Wan2_2_VAE(vae_pth=str(VAE_PATH), device=torch.device("cuda:0"))
    index_path = args.output / "index.jsonl"
    written = 0
    with index_path.open("w", encoding="utf-8") as stream:
        for position, window in enumerate(windows):
            clip_id = f"rt{window['episode_id']:05d}s{window['relative']:05d}"
            target = args.output / "latents" / "train" / clip_id[:2] / f"{clip_id}.safetensors"
            target.parent.mkdir(parents=True, exist_ok=True)
            video_path = (
                DATASET / "videos/observation.images.cam_high"
                / f"chunk-{window['chunk']:03d}" / f"file-{window['file']:03d}.mp4"
            )
            reused = False
            if target.is_file():
                with safe_open(target, framework="pt", device="cpu") as handle:
                    reused = handle.get_slice("latent").get_shape() == [48, 5, 30, 52]
            if not reused:
                times = [window["from_timestamp"] + (window["relative"] + i * STEP) / FPS for i in range(FRAMES)]
                frames = get_frames_by_timestamps(str(video_path), times)
                cropped = np.stack([resize_crop(frame) for frame in frames])
                tensor = torch.from_numpy(cropped).float().div_(255.0).sub_(0.5).div_(0.5)
                tensor = tensor.permute(3, 0, 1, 2).contiguous()
                with torch.inference_mode():
                    latent = vae.encode([tensor.cuda()])[0].detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
                if tuple(latent.shape) != (48, 5, 30, 52) or not bool(torch.isfinite(latent.float()).all()):
                    raise RuntimeError(f"bad latent {clip_id}: {tuple(latent.shape)}")
                save_file({"latent": latent}, target, metadata={"clip_id": clip_id, "schema_version": "vam2-wan22-latent-v1"})
            row = {
                "cache_schema_version": "vam2-wan22-latent-v1",
                "clip_id": clip_id,
                "domain": "robotwin",
                "episode_id": window["episode_id"],
                "latent_dtype": "bfloat16",
                "latent_shape": [48, 5, 30, 52],
                "latent_uri": str(target),
                "num_output_frames": FRAMES,
                "source_fps": FPS,
                "source_frame_step": STEP,
                "split": "train",
                "start_frame": window["relative"],
                "task": window["task"],
                "training_allowed": True,
                "video_uri": str(video_path),
            }
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            stream.flush()
            written += 1
            if written == 1 or written % 25 == 0:
                print(f"cached {written}/{len(windows)} {clip_id}", flush=True)
    print(json.dumps({"records": written, "index": str(index_path)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
