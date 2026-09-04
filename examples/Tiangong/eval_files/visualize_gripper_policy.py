#!/usr/bin/env python3
"""Visualize Tiangong gripper policy on scripted training demos (no MuJoCo GL needed).

Replays dataset RGB through the policy websocket server and writes:
  - side-by-side primary|wrist GIFs with GT vs predicted action overlay
  - a summary JSON of action MSE
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import av
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.Tiangong.eval_files.model2tiangong_interface import TiangongModelClient


def _read_mp4(path: Path) -> list[np.ndarray]:
    container = av.open(str(path))
    frames = [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]
    container.close()
    return frames


def _load_episode_actions(parquet_path: Path, episode_index: int) -> np.ndarray:
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path)
    df = table.to_pandas()
    if "episode_index" in df.columns:
        ep = df[df["episode_index"] == episode_index]
    else:
        # fallback: assume single-file chunk with contiguous episodes via index meta
        ep = df
    if "action" not in ep.columns:
        raise KeyError(f"No action column in {parquet_path}")
    acts = np.stack([np.asarray(a, dtype=np.float32) for a in ep["action"].tolist()], axis=0)
    return acts


def _draw_overlay(
    primary: np.ndarray,
    wrist: np.ndarray,
    *,
    gt: np.ndarray,
    pred: np.ndarray,
    step: int,
    ep: int,
) -> Image.Image:
    p = Image.fromarray(primary).resize((256, 256))
    w = Image.fromarray(wrist).resize((256, 256))
    canvas = Image.new("RGB", (512, 320), (18, 18, 22))
    canvas.paste(p, (0, 0))
    canvas.paste(w, (256, 0))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.load_default()
    except Exception:  # noqa: BLE001
        font = None

    # Action strip chart: first 3 dims (xyz) GT vs pred.
    chart_y0, chart_h = 260, 50
    draw.rectangle([0, 256, 512, 320], fill=(24, 26, 32))
    dims = min(3, gt.shape[0], pred.shape[0])
    colors_gt = [(80, 200, 120), (80, 180, 220), (220, 180, 80)]
    colors_pred = [(40, 120, 70), (40, 100, 140), (140, 110, 40)]
    for d in range(dims):
        x = 20 + d * 160
        g = float(np.clip((gt[d] + 1.0) * 0.5, 0.0, 1.0)) if abs(gt[d]) <= 2 else float(np.clip(gt[d], 0, 1))
        pr = float(np.clip((pred[d] + 1.0) * 0.5, 0.0, 1.0)) if abs(pred[d]) <= 2 else float(np.clip(pred[d], 0, 1))
        # If values look like meters (~0.2-0.5), rescale for bar.
        if 0.0 <= gt[d] <= 1.0 and 0.0 <= pred[d] <= 1.0:
            g, pr = float(gt[d]), float(pred[d])
        elif gt[d] > 1.0 or pred[d] > 1.0:
            g = float(np.clip(gt[d] / 0.6, 0, 1))
            pr = float(np.clip(pred[d] / 0.6, 0, 1))
        gh = int(chart_h * g)
        ph = int(chart_h * pr)
        draw.rectangle([x, chart_y0 + chart_h - gh, x + 40, chart_y0 + chart_h], fill=colors_gt[d])
        draw.rectangle([x + 50, chart_y0 + chart_h - ph, x + 90, chart_y0 + chart_h], fill=colors_pred[d])
        draw.text((x, chart_y0 - 14), f"d{d} GT/Pred", fill=(200, 200, 200), font=font)

    err = float(np.mean(np.abs(gt[: dims] - pred[: dims])))
    draw.text((8, 8), f"ep={ep} step={step} |action err|={err:.3f}", fill=(240, 240, 240), font=font)
    draw.text((8, 236), "primary", fill=(220, 220, 220), font=font)
    draw.text((264, 236), "wrist", fill=(220, 220, 220), font=font)
    return canvas


def visualize_episode(
    *,
    client: TiangongModelClient,
    data_root: Path,
    episode: int,
    out_dir: Path,
    max_steps: int,
) -> dict:
    primary_path = data_root / "videos/observation.images.image/chunk-000" / f"file-{episode:03d}.mp4"
    wrist_path = data_root / "videos/observation.images.wrist_image/chunk-000" / f"file-{episode:03d}.mp4"
    parquet = data_root / "data/chunk-000/file-000.parquet"
    if not primary_path.exists():
        raise FileNotFoundError(primary_path)

    primary_frames = _read_mp4(primary_path)
    wrist_frames = _read_mp4(wrist_path)
    gt_actions = _load_episode_actions(parquet, episode)
    n = min(len(primary_frames), len(wrist_frames), len(gt_actions), max_steps)

    # Rough state from GT trajectory positions when available in parquet.
    try:
        import pyarrow.parquet as pq

        df = pq.read_table(parquet).to_pandas()
        ep = df[df["episode_index"] == episode] if "episode_index" in df.columns else df
        if "observation.state" in ep.columns:
            states = np.stack([np.asarray(s, dtype=np.float32) for s in ep["observation.state"].tolist()], axis=0)
        else:
            states = np.zeros((n, 8), dtype=np.float32)
    except Exception:  # noqa: BLE001
        states = np.zeros((n, 8), dtype=np.float32)

    language = "pick up the red cube and place it in the bin"
    client.reset()
    frames_out: list[Image.Image] = []
    errs = []
    for i in range(n):
        state = states[i] if i < len(states) else np.zeros(8, np.float32)
        pred = client.step(
            primary_image=primary_frames[i],
            wrist_image=wrist_frames[i],
            state=state,
            language=language,
        )
        gt = gt_actions[i]
        dim = min(gt.shape[0], pred.shape[0])
        errs.append(float(np.mean(np.abs(gt[:dim] - pred[:dim]))))
        frames_out.append(
            _draw_overlay(primary_frames[i], wrist_frames[i], gt=gt, pred=pred, step=i, ep=episode)
        )

    gif_path = out_dir / f"policy_replay_ep{episode:03d}.gif"
    frames_out[0].save(
        gif_path,
        save_all=True,
        append_images=frames_out[1:],
        duration=100,
        loop=0,
        optimize=True,
    )
    # Also save a few keyframe PNGs for chat preview.
    for k, idx in enumerate([0, n // 2, n - 1]):
        frames_out[idx].save(out_dir / f"policy_replay_ep{episode:03d}_frame{k}.png")

    summary = {
        "episode": episode,
        "steps": n,
        "mean_abs_err": float(np.mean(errs)) if errs else None,
        "gif": str(gif_path),
    }
    print(json.dumps(summary))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=REPO_ROOT
        / "results/Checkpoints/tiangong/gripper/20260714_211858+tiangong_gripper_full_sft/final_model/pytorch_model.pt",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=REPO_ROOT / "dataset/tiangong_gripper_v0",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "results/eval_runs/tiangong/gripper/videos",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=10095)
    parser.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = TiangongModelClient(args.ckpt, task="gripper", host=args.host, port=args.port)
    reports = []
    try:
        for ep in args.episodes:
            reports.append(
                visualize_episode(
                    client=client,
                    data_root=args.data_root,
                    episode=ep,
                    out_dir=args.out_dir,
                    max_steps=args.max_steps,
                )
            )
    finally:
        client.close()

    report_path = args.out_dir / "policy_replay_summary.json"
    report_path.write_text(
        json.dumps({"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"), "episodes": reports}, indent=2),
        encoding="utf-8",
    )
    print(f"summary -> {report_path}")


if __name__ == "__main__":
    main()
