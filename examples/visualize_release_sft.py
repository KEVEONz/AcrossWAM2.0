#!/usr/bin/env python3
"""Replay official SFT release policies on real sim dataset videos (GIF viz).

Does not require LIBERO/RoboTwin simulator packages — only the policy server + LeRobot videos.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy
from starVLA.dataloader.gr00t_lerobot.embodiment_tags import (
    EMBODIMENT_TAG_MAPPING,
    ROBOT_TYPE_TO_EMBODIMENT_TAG,
)
from starVLA.model.tools import read_mode_config

SPECS = {
    "libero": {
        "ckpt": REPO_ROOT / "results/Checkpoints/libero/lawam_libero_sft_release/final_model/pytorch_model.pt",
        "data_root": REPO_ROOT / "dataset/libero_merged_no_noops_20hz",
        "primary_video": "videos/observation.images.image/chunk-000",
        "wrist_video": "videos/observation.images.wrist_image/chunk-000",
        "embodiment_key": "libero_franka",
        "action_hz": 20.0,
        "stats_key": "franka",
        "action_dim": 7,
        "out_dir": REPO_ROOT / "results/eval_runs/libero/videos",
    },
    "robotwin": {
        "ckpt": REPO_ROOT / "results/Checkpoints/robotwin/lawam_robotwin_sft_release/final_model/pytorch_model.pt",
        "data_root": REPO_ROOT / "dataset/robotwin_merged",
        "primary_video": "videos/observation.images.cam_high/chunk-000",
        "wrist_video": "videos/observation.images.cam_left_wrist/chunk-000",
        "embodiment_key": "robotwin_eef",
        "action_hz": 30.0,
        "stats_key": "agilex",
        "action_dim": 16,
        "out_dir": REPO_ROOT / "results/eval_runs/robotwin/videos",
    },
}


def _read_mp4(path: Path, max_frames: int) -> list[np.ndarray]:
    container = av.open(str(path))
    frames = []
    for frame in container.decode(video=0):
        frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) >= max_frames:
            break
    container.close()
    return frames


def _task_map(data_root: Path) -> dict[int, str]:
    tasks = pq.read_table(data_root / "meta/tasks.parquet").to_pandas()
    # Common layouts: index=task string + task_index col, or task_index + task cols.
    mapping: dict[int, str] = {}
    if "task_index" in tasks.columns and tasks.index.dtype == object:
        for lang, idx in tasks["task_index"].items():
            mapping[int(idx)] = str(lang)
    elif "task" in tasks.columns and "task_index" in tasks.columns:
        for _, row in tasks.iterrows():
            mapping[int(row["task_index"])] = str(row["task"])
    else:
        for i, (idx, row) in enumerate(tasks.iterrows()):
            mapping[int(i)] = str(idx)
    return mapping


def _unnormalize(action: np.ndarray, stats: dict | None, key: str) -> np.ndarray:
    if stats is None or key not in stats:
        return action
    action_stats = stats[key].get("action")
    if action_stats is None:
        return action
    lo = np.asarray(action_stats.get("q01", action_stats.get("min")), dtype=np.float32)
    hi = np.asarray(action_stats.get("q99", action_stats.get("max")), dtype=np.float32)
    flat = np.asarray(action, dtype=np.float32)
    dim = min(flat.shape[-1], lo.shape[0], hi.shape[0])
    out = flat.copy()
    out[..., :dim] = 0.5 * (out[..., :dim] + 1.0) * (hi[:dim] - lo[:dim]) + lo[:dim]
    return out


def _overlay(primary, wrist, *, gt, pred, step, ep, lang, err) -> Image.Image:
    p = Image.fromarray(primary).resize((320, 240))
    w = Image.fromarray(wrist).resize((320, 240))
    canvas = Image.new("RGB", (640, 300), (16, 16, 20))
    canvas.paste(p, (0, 0))
    canvas.paste(w, (320, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 240, 640, 300], fill=(24, 26, 32))
    title = f"ep={ep} step={step} |err|={err:.3f}  {lang[:70]}"
    draw.text((8, 8), title, fill=(250, 250, 250), font=font)
    draw.text((8, 220), "primary", fill=(230, 230, 230), font=font)
    draw.text((328, 220), "wrist", fill=(230, 230, 230), font=font)
    dims = min(3, gt.shape[0], pred.shape[0])
    for d in range(dims):
        x = 20 + d * 200
        g = float(np.clip(abs(gt[d]) / max(abs(gt[d]), abs(pred[d]), 1e-3), 0, 1)) if False else None
        # scale bars by relative magnitude within this step's first dims
        scale = max(np.max(np.abs(gt[:dims])), np.max(np.abs(pred[:dims])), 1e-3)
        gh = int(40 * abs(float(gt[d])) / scale)
        ph = int(40 * abs(float(pred[d])) / scale)
        draw.rectangle([x, 290 - gh, x + 50, 290], fill=(80, 200, 120))
        draw.rectangle([x + 60, 290 - ph, x + 110, 290], fill=(80, 140, 220))
        draw.text((x, 248), f"d{d} GT/Pred", fill=(200, 200, 200), font=font)
    return canvas


def replay_dataset(
    bench: str,
    *,
    host: str,
    port: int,
    episodes: list[int],
    max_steps: int,
    ckpt: Path | None = None,
    out_dir: Path | None = None,
    tag: str = "replay",
) -> dict:
    spec = SPECS[bench]
    ckpt = Path(ckpt) if ckpt is not None else Path(spec["ckpt"])
    data_root = Path(spec["data_root"])
    out_dir = Path(out_dir) if out_dir is not None else Path(spec["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    _, norm_stats = read_mode_config(ckpt)
    # Prefer checkpoint-adjacent dataset_statistics.json when available.
    stats_path = ckpt.parent.parent / "dataset_statistics.json"
    if stats_path.exists():
        norm_stats = json.loads(stats_path.read_text())

    embodiment_tag = ROBOT_TYPE_TO_EMBODIMENT_TAG[spec["embodiment_key"]]
    embodiment_id = int(EMBODIMENT_TAG_MAPPING[embodiment_tag.value])
    task_map = _task_map(data_root)
    parquet = data_root / "data/chunk-000/file-000.parquet"
    df = pq.read_table(parquet).to_pandas()
    client = WebsocketClientPolicy(host, port)

    reports = []
    try:
        for ep in episodes:
            primary_path = data_root / spec["primary_video"] / f"file-{ep:03d}.mp4"
            wrist_path = data_root / spec["wrist_video"] / f"file-{ep:03d}.mp4"
            if not primary_path.exists():
                # robotwin may use larger indices / more files
                primary_path = data_root / spec["primary_video"] / f"file-{ep:03d}.mp4"
            if not primary_path.exists():
                print(f"[skip] missing {primary_path}")
                continue
            ep_df = df[df["episode_index"] == ep]
            if len(ep_df) == 0:
                print(f"[skip] episode {ep} not in parquet chunk-000")
                continue
            primary = _read_mp4(primary_path, max_steps)
            wrist = _read_mp4(wrist_path, max_steps)
            n = min(len(primary), len(wrist), len(ep_df), max_steps)
            states = np.stack([np.asarray(s, dtype=np.float32) for s in ep_df["observation.state"].tolist()[:n]])
            gts = np.stack([np.asarray(a, dtype=np.float32) for a in ep_df["action"].tolist()[:n]])
            task_idx = int(ep_df["task_index"].iloc[0])
            lang = task_map.get(task_idx, f"task_{task_idx}")

            action_queue: list[np.ndarray] = []
            frames_out = []
            errs = []
            for i in range(n):
                if not action_queue:
                    example = {
                        "primary_image": [primary[i]],
                        "wrist_image": [wrist[i]],
                        "lang": lang,
                        "state": states[i],
                        "action_hz": float(spec["action_hz"]),
                        "embodiment_id": embodiment_id,
                    }
                    resp = client.predict_action({"examples": [example], "return_intermediates": False})
                    if not resp.get("ok", False):
                        raise RuntimeError(resp.get("error", resp))
                    acts = np.asarray(resp["data"]["normalized_actions"], dtype=np.float32)
                    if acts.ndim == 3:
                        acts = acts[0]
                    for row in acts:
                        action_queue.append(
                            _unnormalize(row[: spec["action_dim"]], norm_stats, spec["stats_key"])
                        )
                pred = action_queue.pop(0)
                gt = gts[i]
                dim = min(gt.shape[0], pred.shape[0], spec["action_dim"])
                err = float(np.mean(np.abs(gt[:dim] - pred[:dim])))
                errs.append(err)
                frames_out.append(
                    _overlay(primary[i], wrist[i], gt=gt, pred=pred, step=i, ep=ep, lang=lang, err=err)
                )

            stride = max(1, n // 120)
            gif_frames = frames_out[::stride]
            gif = out_dir / f"{tag}_ep{ep:03d}.gif"
            gif_frames[0].save(
                gif, save_all=True, append_images=gif_frames[1:], duration=80, loop=0, optimize=True
            )
            for k, idx in enumerate([0, n // 2, n - 1]):
                frames_out[idx].save(out_dir / f"{tag}_ep{ep:03d}_f{k}.png")
            summary = {
                "episode": ep,
                "steps": n,
                "mean_abs_err": float(np.mean(errs)),
                "gif": str(gif),
                "lang": lang,
                "ckpt": str(ckpt),
            }
            print(json.dumps(summary, ensure_ascii=False))
            reports.append(summary)
    finally:
        client.close()

    report_path = out_dir / f"{tag}_summary.json"
    report_path.write_text(
        json.dumps(
            {
                "bench": bench,
                "ckpt": str(ckpt),
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "episodes": reports,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return {"report": str(report_path), "episodes": reports}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", choices=sorted(SPECS), required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--tag", default="replay")
    args = parser.parse_args()
    replay_dataset(
        args.bench,
        host=args.host,
        port=args.port,
        episodes=args.episodes,
        max_steps=args.max_steps,
        ckpt=args.ckpt,
        out_dir=args.out_dir,
        tag=args.tag,
    )


if __name__ == "__main__":
    main()
