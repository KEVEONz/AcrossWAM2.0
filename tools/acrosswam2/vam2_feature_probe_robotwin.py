#!/usr/bin/env python3
"""Does a frozen VAM2 frame encoding carry the next 0.4s of end-effector motion?

The delivered checkpoints lose to persistence as pixel forecasters. This probe
does not sample a video. It encodes the real current frame and the real frame
0.4s later, and asks whether their feature difference linearly predicts the
6D end-effector translation better than OpenCLIP on the same crop. Fit on one
set of validation episodes, score on held-out episodes. No policy training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps  # noqa: E402
from starVLA.model.framework.acrosswam2.targets import OpenCLIPConvNeXtSpatialEncoder  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_real_bridge import native_resize_crop  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_target_encoder import VAM2DiTSpatialEncoder  # noqa: E402

DATASET = ROOT / "dataset/robotwin_merged"
MANIFEST = ROOT / "manifests/robotwin_merged_task_stratified_seed2026.json"
EPISODES = DATASET / "meta/episodes/chunk-000/file-000.parquet"
RELEASE = Path("/data/models/vam2-data-2/training_runs/vam2_wan22_5b_s1_flowfix_20260923/checkpoints/step-00010000")
CLIP = ROOT / "CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/open_clip_pytorch_model.bin"
FPS = 30.0
FUTURE_FRAMES = 12
N_WINDOWS = 96
HOLD_EVERY = 4
XYZ = (0, 1, 2, 8, 9, 10)


def gpu_used_mib(index: int) -> int:
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in text.splitlines():
        gpu, used = [part.strip() for part in line.split(",")]
        if int(gpu) == index:
            return int(used)
    raise RuntimeError(f"GPU {index} not listed")


def select_windows(num_windows: int = N_WINDOWS) -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    table = pq.read_table(
        EPISODES,
        columns=[
            "episode_index",
            "length",
            "data/chunk_index",
            "data/file_index",
            "videos/observation.images.cam_high/chunk_index",
            "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
        ],
    )
    rows = table.to_pydict()
    meta = {
        int(episode): {
            "length": int(length),
            "data_chunk": int(data_chunk),
            "data_file": int(data_file),
            "chunk": int(chunk),
            "file": int(file),
            "from_timestamp": float(start),
        }
        for episode, length, data_chunk, data_file, chunk, file, start in zip(
            rows["episode_index"],
            rows["length"],
            rows["data/chunk_index"],
            rows["data/file_index"],
            rows["videos/observation.images.cam_high/chunk_index"],
            rows["videos/observation.images.cam_high/file_index"],
            rows["videos/observation.images.cam_high/from_timestamp"],
        )
    }
    eligible = []
    for episode in manifest["episodes"]:
        if episode["split"] != "validation" or int(episode["length"]) < 48:
            continue
        info = meta[int(episode["episode_id"])]
        step = int(episode["length"]) // 3
        if step + FUTURE_FRAMES >= int(episode["length"]):
            step = int(episode["length"]) - FUTURE_FRAMES - 1
        eligible.append({**info, "episode_id": int(episode["episode_id"]), "task": episode["task"], "step": step})
    eligible.sort(key=lambda row: row["episode_id"])
    if num_windows < 96 or num_windows > len(eligible):
        raise ValueError(f'num_windows must be between 96 and {len(eligible)}')
    return [eligible[round(i * (len(eligible) - 1) / (num_windows - 1))] for i in range(num_windows)]


def decode_pair(window: dict) -> torch.Tensor:
    path = DATASET / "videos/observation.images.cam_high" / f"chunk-{window['chunk']:03d}" / f"file-{window['file']:03d}.mp4"
    start = window["from_timestamp"]
    times = [start + window["step"] / FPS, start + (window["step"] + FUTURE_FRAMES) / FPS]
    frames = get_frames_by_timestamps(str(path), times)
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div(255.0)


def load_deltas(windows: list[dict]) -> np.ndarray:
    grouped: dict[tuple[int, int], list[dict]] = defaultdict(list)
    for window in windows:
        grouped[(window["data_chunk"], window["data_file"])].append(window)
    deltas = np.zeros((len(windows), 6), dtype=np.float64)
    index = {window["episode_id"]: position for position, window in enumerate(windows)}
    for (chunk, file), group in grouped.items():
        path = DATASET / "data" / f"chunk-{chunk:03d}" / f"file-{file:03d}.parquet"
        table = pq.read_table(path, columns=["episode_index", "frame_index", "timestamp", "observation.state"])
        wanted = pa.array([window["episode_id"] for window in group], type=pa.int64())
        table = table.filter(pc.is_in(table["episode_index"], value_set=wanted))
        by_episode: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
        stamps: dict[int, dict[int, float]] = defaultdict(dict)
        for episode, frame, stamp, state in zip(
            table["episode_index"].to_pylist(),
            table["frame_index"].to_pylist(),
            table["timestamp"].to_pylist(),
            table["observation.state"].to_pylist(),
        ):
            by_episode[int(episode)][int(frame)] = np.asarray(state, dtype=np.float64)
            stamps[int(episode)][int(frame)] = float(stamp)
        for window in group:
            current = by_episode[window["episode_id"]][window["step"]]
            future = by_episode[window["episode_id"]][window["step"] + FUTURE_FRAMES]
            elapsed = stamps[window["episode_id"]][window["step"] + FUTURE_FRAMES] - stamps[window["episode_id"]][window["step"]]
            if abs(elapsed - 0.4) > 0.02:
                raise RuntimeError(f"episode {window['episode_id']} future is {elapsed:.3f}s, not 0.4s")
            deltas[index[window["episode_id"]]] = future[list(XYZ)] - current[list(XYZ)]
    return deltas


def pool(encoder, frames: torch.Tensor, batch: int = 4) -> np.ndarray:
    pieces = []
    for start in range(0, frames.shape[0], batch):
        encoded = encoder(frames[start:start + batch].cuda())
        pieces.append(encoded.float().mean(dim=1).cpu())
        print(f"  encoded {min(start + batch, frames.shape[0])}/{frames.shape[0]}", flush=True)
    return torch.cat(pieces).numpy()


def ridge_r2(train_x: np.ndarray, train_y: np.ndarray, test_x: np.ndarray, test_y: np.ndarray) -> dict:
    x_mean, x_scale = train_x.mean(0), np.clip(train_x.std(0), 1e-6, None)
    train_x = (train_x - x_mean) / x_scale
    test_x = (test_x - x_mean) / x_scale
    y_mean = train_y.mean(0)
    train_y_centered = train_y - y_mean
    components = min(32, train_x.shape[0] - 1, train_x.shape[1])
    _, _, vt = np.linalg.svd(train_x, full_matrices=False)
    basis = vt[:components].T
    train_z, test_z = train_x @ basis, test_x @ basis
    cut = max(components + 1, int(train_z.shape[0] * 0.8))
    best_alpha, best_mse = 1.0, float("inf")
    eye = np.eye(components)
    for alpha in np.logspace(-3, 3, 13):
        weight = np.linalg.solve(train_z[:cut].T @ train_z[:cut] + alpha * eye, train_z[:cut].T @ train_y_centered[:cut])
        mse = float(((train_z[cut:] @ weight - train_y_centered[cut:]) ** 2).mean())
        if mse < best_mse:
            best_alpha, best_mse = float(alpha), mse
    weight = np.linalg.solve(train_z.T @ train_z + best_alpha * eye, train_z.T @ train_y_centered)
    prediction = test_z @ weight + y_mean
    residual = float(((prediction - test_y) ** 2).sum())
    total = float(((test_y - test_y.mean(0)) ** 2).sum())
    mean_prediction = np.broadcast_to(y_mean, test_y.shape)
    return {
        "test_r2": 1.0 - residual / total,
        "test_rmse_mm": float(np.sqrt(((prediction - test_y) ** 2).mean()) * 1000.0),
        "mean_predictor_rmse_mm": float(np.sqrt(((mean_prediction - test_y) ** 2).mean()) * 1000.0),
        "alpha": best_alpha,
        "components": components,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--release', type=Path, default=RELEASE)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--num-windows', type=int, default=256)
    args = parser.parse_args()
    gpu = args.gpu
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        raise SystemExit("set CUDA_VISIBLE_DEVICES to the single physical GPU")
    if os.environ['CUDA_VISIBLE_DEVICES'].strip() != str(gpu):
        raise SystemExit('CUDA_VISIBLE_DEVICES must match the single physical --gpu')
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'probe.json').exists():
        raise SystemExit('Refusing to overwrite a completed feature probe')
    used = gpu_used_mib(gpu)
    if used > 2000:
        raise SystemExit(f"GPU {gpu} is occupied ({used} MiB)")
    windows = select_windows(args.num_windows)
    print(f"decoding {len(windows)} windows", flush=True)
    frames = torch.stack([decode_pair(window) for window in windows])
    cropped = native_resize_crop(frames.reshape(-1, *frames.shape[-3:])).reshape(len(windows), 2, 3, 480, 832)
    deltas = load_deltas(windows)
    test = np.zeros(len(windows), dtype=bool)
    test[::HOLD_EVERY] = True
    print(
        f"train {( ~test).sum()} test {test.sum()}  "
        f"mean |delta| {np.linalg.norm(deltas, axis=1).mean() * 1000:.1f} mm",
        flush=True,
    )

    print(f"encoding VAM2 {args.release}", flush=True)
    vam = VAM2DiTSpatialEncoder(str(args.release), use_structure=False).cuda()
    vam_current = pool(vam, cropped[:, 0])
    vam_future = pool(vam, cropped[:, 1])
    del vam
    torch.cuda.empty_cache()
    print("encoding OpenCLIP", flush=True)
    clip = OpenCLIPConvNeXtSpatialEncoder(str(CLIP)).cuda()
    clip_crop_current = pool(clip, cropped[:, 0], batch=16)
    clip_crop_future = pool(clip, cropped[:, 1], batch=16)
    clip_full_current = pool(clip, frames[:, 0], batch=16)
    clip_full_future = pool(clip, frames[:, 1], batch=16)
    del clip
    torch.cuda.empty_cache()

    features = {
        "vam2_flowfix10k_residual": vam_future - vam_current,
        "openclip_same_crop_residual": clip_crop_future - clip_crop_current,
        "openclip_full_frame_residual": clip_full_future - clip_full_current,
    }
    report = {
        "release": str(args.release),
        "dataset_manifest_sha256": hashlib.sha256(MANIFEST.read_bytes()).hexdigest(),
        "windows": [{**row, 'probe_split': 'test' if test[i] else 'fit'} for i, row in enumerate(windows)],
        "interpretation": "Oracle real-future feature probe with disjoint fit/test episodes; this is not a deployable current-frame motion predictor or a closed-loop result.",
        "use_structure": False,
        "label": "left xyz + right xyz delta over 0.4s, meters",
        "n_train": int((~test).sum()),
        "n_test": int(test.sum()),
        "mean_delta_norm_mm": float(np.linalg.norm(deltas, axis=1).mean() * 1000.0),
        "features": {},
    }
    for name, value in features.items():
        scores = ridge_r2(value[~test], deltas[~test], value[test], deltas[test])
        report["features"][name] = scores
        print(f"{name}: R2 {scores['test_r2']:.3f}  rmse {scores['test_rmse_mm']:.1f} mm", flush=True)
    vam_r2 = report["features"]["vam2_flowfix10k_residual"]["test_r2"]
    clip_r2 = report["features"]["openclip_same_crop_residual"]["test_r2"]
    report["status"] = "PASS" if vam_r2 > 0.0 and vam_r2 > clip_r2 else "FAIL"
    report["rule"] = (
        "Held-out R2 of the VAM2 future-minus-current feature must be positive and "
        "higher than OpenCLIP on the same 480x832 crop."
    )
    (output / "probe.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
