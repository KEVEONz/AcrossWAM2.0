#!/usr/bin/env python3
"""Teacher gate: does the delivered VAM2 checkpoint beat persistence at +0.4s?

Samples the RoboTwin validation split (the same manifest as E1 / E1-Flow),
runs one native VAM2 forward per window on a single GPU, and compares the
decoded frame at the valid latent time (+0.4s, 10 fps frame 4) with holding
the current frame. Both sides are scored in the VAM2 native 480x832 crop.
Robot state and action are not sent. This does not train a policy.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader.gr00t_lerobot.video import get_frames_by_timestamps  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_native_bridge import WAMInput  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_real_bridge import (  # noqa: E402
    VAM2SubprocessRunner,
    from_native_vam_output,
    native_resize_crop,
    to_native_vam_input,
)

DATASET = ROOT / "dataset/robotwin_merged"
MANIFEST = ROOT / "manifests/robotwin_merged_task_stratified_seed2026.json"
EPISODES = DATASET / "meta/episodes/chunk-000/file-000.parquet"
FPS = 30.0
FUTURE_S = 0.4
FUTURE_FRAMES = 12  # 0.4s at 30 fps
N_WINDOWS = 16
# A window counts as moving when holding the current frame is already a poor
# match to the future frame. Static windows make persistence win by default.
MOVING_PSNR_BELOW = 28.0
MIN_MOVING = 8


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float((a.float() - b.float()).square().mean())
    return float("inf") if mse == 0.0 else 10.0 * math.log10(1.0 / mse)


def gpu_used_mib(index: int) -> int:
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in text.splitlines():
        gpu, used = [part.strip() for part in line.split(",")]
        if int(gpu) == index:
            return int(used)
    raise RuntimeError(f"GPU {index} not listed by nvidia-smi")


def load_video_index() -> dict[int, dict]:
    table = pq.read_table(
        EPISODES,
        columns=[
            "episode_index",
            "videos/observation.images.cam_high/chunk_index",
            "videos/observation.images.cam_high/file_index",
            "videos/observation.images.cam_high/from_timestamp",
            "length",
        ],
    )
    rows = table.to_pydict()
    return {
        int(episode): {
            "chunk": int(chunk),
            "file": int(file),
            "from_timestamp": float(start),
            "length": int(length),
        }
        for episode, chunk, file, start, length in zip(
            rows["episode_index"],
            rows["videos/observation.images.cam_high/chunk_index"],
            rows["videos/observation.images.cam_high/file_index"],
            rows["videos/observation.images.cam_high/from_timestamp"],
            rows["length"],
        )
    }


def select_windows() -> list[dict]:
    manifest = json.loads(MANIFEST.read_text())
    videos = load_video_index()
    eligible = []
    for episode in manifest["episodes"]:
        if episode["split"] != "validation" or int(episode["length"]) < 48:
            continue
        meta = videos[int(episode["episode_id"])]
        if meta["length"] != int(episode["length"]):
            raise RuntimeError(f"episode {episode['episode_id']} length mismatch")
        step = int(episode["length"]) // 3
        if step + FUTURE_FRAMES >= int(episode["length"]):
            step = int(episode["length"]) - FUTURE_FRAMES - 1
        eligible.append({**episode, **meta, "step": step})
    eligible.sort(key=lambda row: int(row["episode_id"]))
    if len(eligible) < N_WINDOWS:
        raise RuntimeError(f"only {len(eligible)} usable validation episodes")
    picks = [eligible[round(i * (len(eligible) - 1) / (N_WINDOWS - 1))] for i in range(N_WINDOWS)]
    return picks


def decode_pair(window: dict) -> torch.Tensor:
    path = (
        DATASET
        / "videos/observation.images.cam_high"
        / f"chunk-{window['chunk']:03d}"
        / f"file-{window['file']:03d}.mp4"
    )
    start = window["from_timestamp"]
    times = [start + window["step"] / FPS, start + (window["step"] + FUTURE_FRAMES) / FPS]
    frames = get_frames_by_timestamps(str(path), times)
    if frames.shape != (2, 480, 640, 3):
        raise RuntimeError(f"unexpected frames {frames.shape} from {path}")
    return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float().div(255.0)


def save_strip(path: Path, tiles: list[torch.Tensor], labels: list[str]) -> None:
    height, width = 240, 416
    canvas = Image.new("RGB", (width * len(tiles), height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (tile, label) in enumerate(zip(tiles, labels)):
        array = (tile.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        canvas.paste(Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR), (index * width, 22))
        draw.text((index * width + 4, 4), label, fill="black")
    canvas.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--tag", default="e03_step1000")
    parser.add_argument(
        "--release-run",
        default="/data/models/vam2-data-2/training_runs/vam2_e03_pcgrad_global_seed20260926_1000step_20260928",
    )
    parser.add_argument("--release-step", default="step-00001000")
    parser.add_argument("--skip-structure", action="store_true")
    args = parser.parse_args()
    os.environ["ACROSSVAM2_RELEASE_RUN"] = args.release_run
    os.environ["ACROSSVAM2_RELEASE_STEP"] = args.release_step
    os.environ["ACROSSVAM2_SKIP_STRUCTURE"] = "1" if args.skip_structure else "0"
    gpu = args.gpu
    output = ROOT / "results" / f"vam2_teacher_gate_{args.tag}"
    output.mkdir(parents=True, exist_ok=True)
    used = gpu_used_mib(gpu)
    if used > 2000:
        raise SystemExit(f"GPU {gpu} is occupied ({used} MiB); refusing to start")
    windows = select_windows()
    frames = [decode_pair(window) for window in windows]
    requests = []
    for window, pair in zip(windows, frames):
        observation = window["step"] / FPS
        requests.append(WAMInput(
            episode_id=f"robotwin:{window['episode_id']}",
            segment_id=f"step{window['step']}",
            observation_time_s=observation,
            context_video=pair[:1][None, None],
            context_valid_mask=torch.ones(1, 1, 1, dtype=torch.bool),
            context_times_s=torch.tensor([[[observation]]]),
            camera_ids=(0,),
            instructions=(window["task"],),
            target_times_s=torch.tensor([[observation + FUTURE_S]]),
            attention_mode="causal",
        ))
    print(f"decoded {len(windows)} windows; starting VAM2 on GPU {gpu}", flush=True)
    runner = VAM2SubprocessRunner(gpu, workdir=output)
    result = runner.run([to_native_vam_input(request) for request in requests], timeout_s=1800)
    if result.status != "ok":
        (output / "runner_error.txt").write_text(result.message)
        raise SystemExit(f"VAM2 runner {result.status}: {result.message[-1500:]}")

    rows = []
    for index, (window, pair, request, response) in enumerate(zip(windows, frames, requests, result.responses)):
        mapped, mapping = from_native_vam_output(response, request)
        if not mapped.video_valid_mask[0, 0] or not mapped.metadata["latent_valid_mask"][0][0]:
            raise RuntimeError(f"window {index} has no valid +0.4s rgb/latent: {mapping}")
        cropped = native_resize_crop(pair)
        context, future = cropped[0], cropped[1]
        predicted = mapped.rgb_video[0, 0]
        reconstructed = response.rgb_video[0, 0]
        row = {
            "episode_id": int(window["episode_id"]),
            "step": int(window["step"]),
            "length": int(window["length"]),
            "task": window["task"],
            "psnr_pred_vs_gt": psnr(predicted, future),
            "psnr_persistence_vs_gt": psnr(context, future),
            "psnr_context_reconstruction": psnr(reconstructed, context),
            "rgb_index": mapping["rgb_index"][0][0],
            "latent_index": mapping["latent_index"][0][0],
        }
        row["pred_minus_persistence_db"] = row["psnr_pred_vs_gt"] - row["psnr_persistence_vs_gt"]
        rows.append(row)
        if index < 4:
            save_strip(
                output / f"window{index}_ep{window['episode_id']}.png",
                [context, predicted, future],
                ["context", "VAM2 +0.4s", "GT +0.4s"],
            )
        print(
            f"ep {row['episode_id']}: pred {row['psnr_pred_vs_gt']:.2f} dB, "
            f"hold {row['psnr_persistence_vs_gt']:.2f} dB, "
            f"delta {row['pred_minus_persistence_db']:+.2f}",
            flush=True,
        )

    moving = [row for row in rows if row["psnr_persistence_vs_gt"] < MOVING_PSNR_BELOW]

    def mean(items: list[dict], key: str) -> float | None:
        return None if not items else float(sum(row[key] for row in items) / len(items))

    moving_wins = sum(row["pred_minus_persistence_db"] > 0 for row in moving)
    passed = (
        len(moving) >= MIN_MOVING
        and mean(moving, "psnr_pred_vs_gt") > mean(moving, "psnr_persistence_vs_gt")
        and moving_wins > len(moving) / 2
    )
    report = {
        "status": "PASS" if passed else "FAIL",
        "rule": (
            f"On windows whose persistence PSNR is below {MOVING_PSNR_BELOW} dB "
            f"(at least {MIN_MOVING}), mean VAM2 +0.4s PSNR must exceed mean persistence "
            "PSNR and VAM2 must win on more than half of those windows. "
            "Compared in the native 480x832 center crop. RGB only."
        ),
        "checkpoint": result.capabilities.get("release_run"),
        "release_step": result.capabilities.get("release_step"),
        "weight_hash": result.capabilities.get("weight_hash"),
        "structure_feedback_gate": result.responses[0].metadata.get("structure_feedback_gate"),
        "elapsed_s": result.elapsed_s,
        "cuda_peak_allocated_bytes": result.responses[0].metadata.get("cuda_peak_allocated_bytes"),
        "n_windows": len(rows),
        "n_moving": len(moving),
        "moving_wins": moving_wins,
        "all_mean_pred_db": mean(rows, "psnr_pred_vs_gt"),
        "all_mean_persistence_db": mean(rows, "psnr_persistence_vs_gt"),
        "moving_mean_pred_db": mean(moving, "psnr_pred_vs_gt"),
        "moving_mean_persistence_db": mean(moving, "psnr_persistence_vs_gt"),
        "mean_context_reconstruction_db": mean(rows, "psnr_context_reconstruction"),
        "windows": rows,
    }
    (output / "teacher_gate.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in report if k != "windows"}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
