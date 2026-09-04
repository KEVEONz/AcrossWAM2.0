#!/usr/bin/env python3
"""Full LIBERO offline visualization for a trained SFT checkpoint.

Reads LeRobot v3 episode timestamps from meta/episodes, seeks into merged mp4
files, runs policy replay, and writes GIFs + action-curve plots.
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

DATA_ROOT = REPO_ROOT / "dataset/libero_merged_no_noops_20hz"
DEFAULT_CKPT = (
    REPO_ROOT
    / "results/Checkpoints/libero/20260716_103334+libero_sft_from_pretrain/final_model/pytorch_model.pt"
)
DEFAULT_OUT = REPO_ROOT / "results/eval_runs/libero/videos_full_sft"


def _task_map(data_root: Path) -> dict[int, str]:
    tasks = pq.read_table(data_root / "meta/tasks.parquet").to_pandas()
    mapping: dict[int, str] = {}
    if "task_index" in tasks.columns and tasks.index.dtype == object:
        for lang, idx in tasks["task_index"].items():
            mapping[int(idx)] = str(lang)
    elif "task" in tasks.columns and "task_index" in tasks.columns:
        for _, row in tasks.iterrows():
            mapping[int(row["task_index"])] = str(row["task"])
    else:
        for i, (idx, _) in enumerate(tasks.iterrows()):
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


def _read_video_segment(path: Path, t0: float, t1: float, max_frames: int) -> list[np.ndarray]:
    container = av.open(str(path))
    stream = container.streams.video[0]
    # Seek near start using stream time_base (seconds -> pts).
    try:
        tb = float(stream.time_base) if stream.time_base is not None else 1.0 / 20.0
        pts = int(max(0.0, t0) / max(tb, 1e-9))
        container.seek(pts, stream=stream, any_frame=False, backward=True)
    except Exception:
        pass
    frames: list[np.ndarray] = []
    for frame in container.decode(video=0):
        ts = float(frame.time) if frame.time is not None else 0.0
        if ts + 1e-3 < t0:
            continue
        if ts > t1 + 1e-3:
            break
        frames.append(frame.to_ndarray(format="rgb24"))
        if len(frames) >= max_frames:
            break
    container.close()
    return frames


def _overlay(primary, wrist, *, gt, pred, step, ep, lang, err) -> Image.Image:
    p = Image.fromarray(primary).resize((320, 240))
    w = Image.fromarray(wrist).resize((320, 240))
    canvas = Image.new("RGB", (640, 320), (16, 16, 20))
    canvas.paste(p, (0, 0))
    canvas.paste(w, (320, 0))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    draw.rectangle([0, 240, 640, 320], fill=(24, 26, 32))
    draw.text((8, 8), f"ep={ep} step={step} |err|={err:.3f}", fill=(250, 250, 250), font=font)
    draw.text((8, 24), lang[:78], fill=(220, 220, 220), font=font)
    draw.text((8, 220), "primary", fill=(230, 230, 230), font=font)
    draw.text((328, 220), "wrist", fill=(230, 230, 230), font=font)
    dims = min(3, gt.shape[0], pred.shape[0])
    scale = max(np.max(np.abs(gt[:dims])), np.max(np.abs(pred[:dims])), 1e-3)
    for d in range(dims):
        x = 20 + d * 200
        gh = int(50 * abs(float(gt[d])) / scale)
        ph = int(50 * abs(float(pred[d])) / scale)
        draw.rectangle([x, 310 - gh, x + 50, 310], fill=(80, 200, 120))
        draw.rectangle([x + 60, 310 - ph, x + 110, 310], fill=(80, 140, 220))
        draw.text((x, 248), f"d{d} GT/Pred", fill=(200, 200, 200), font=font)
    return canvas


def _plot_curves(path: Path, gt: np.ndarray, pred: np.ndarray, lang: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dims = min(7, gt.shape[1], pred.shape[1])
    fig, axes = plt.subplots(dims, 1, figsize=(10, 1.6 * dims), sharex=True)
    if dims == 1:
        axes = [axes]
    t = np.arange(len(gt))
    for d, ax in enumerate(axes):
        ax.plot(t, gt[:, d], label="GT", color="#50c878", linewidth=1.2)
        ax.plot(t, pred[:, d], label="Pred", color="#508cd0", linewidth=1.0, alpha=0.9)
        ax.set_ylabel(f"a[{d}]")
        ax.grid(True, alpha=0.25)
        if d == 0:
            ax.legend(loc="upper right", fontsize=8)
            ax.set_title(lang[:90], fontsize=9)
    axes[-1].set_xlabel("step")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--num-tasks", type=int, default=8, help="Number of distinct tasks to visualize")
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--tag", default="full_sft")
    args = parser.parse_args()

    data_root = args.data_root
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.ckpt.resolve()

    _, norm_stats = read_mode_config(ckpt)
    stats_path = ckpt.parent.parent / "dataset_statistics.json"
    if stats_path.exists():
        norm_stats = json.loads(stats_path.read_text())

    embodiment_id = int(EMBODIMENT_TAG_MAPPING[ROBOT_TYPE_TO_EMBODIMENT_TAG["libero_franka"].value])
    task_map = _task_map(data_root)
    ep_meta = pq.read_table(data_root / "meta/episodes/chunk-000/file-000.parquet").to_pandas()
    # Prefer first episode of each task present in data chunk-000.
    data_df = pq.read_table(data_root / "data/chunk-000/file-000.parquet").to_pandas()

    selected: list[int] = []
    for tid in sorted(data_df["task_index"].unique()):
        ep = int(data_df.loc[data_df["task_index"] == tid, "episode_index"].iloc[0])
        selected.append(ep)
        if len(selected) >= args.num_tasks:
            break

    client = WebsocketClientPolicy(args.host, args.port)
    reports = []
    try:
        for ep in selected:
            row = ep_meta[ep_meta["episode_index"] == ep].iloc[0]
            v_chunk = int(row["videos/observation.images.image/chunk_index"])
            v_file = int(row["videos/observation.images.image/file_index"])
            t0 = float(row["videos/observation.images.image/from_timestamp"])
            t1 = float(row["videos/observation.images.image/to_timestamp"])
            w_chunk = int(row["videos/observation.images.wrist_image/chunk_index"])
            w_file = int(row["videos/observation.images.wrist_image/file_index"])
            wt0 = float(row["videos/observation.images.wrist_image/from_timestamp"])
            wt1 = float(row["videos/observation.images.wrist_image/to_timestamp"])

            primary_path = (
                data_root
                / f"videos/observation.images.image/chunk-{v_chunk:03d}/file-{v_file:03d}.mp4"
            )
            wrist_path = (
                data_root
                / f"videos/observation.images.wrist_image/chunk-{w_chunk:03d}/file-{w_file:03d}.mp4"
            )
            if not primary_path.exists() or not wrist_path.exists():
                print(json.dumps({"skip": ep, "reason": "missing_video", "primary": str(primary_path)}))
                continue

            ep_df = data_df[data_df["episode_index"] == ep]
            if len(ep_df) == 0:
                print(json.dumps({"skip": ep, "reason": "missing_rows"}))
                continue

            primary = _read_video_segment(primary_path, t0, t1, args.max_steps)
            wrist = _read_video_segment(wrist_path, wt0, wt1, args.max_steps)
            n = min(len(primary), len(wrist), len(ep_df), args.max_steps)
            if n < 8:
                print(json.dumps({"skip": ep, "reason": "too_short", "n": n, "t0": t0, "t1": t1}))
                continue

            states = np.stack([np.asarray(s, dtype=np.float32) for s in ep_df["observation.state"].tolist()[:n]])
            gts = np.stack([np.asarray(a, dtype=np.float32) for a in ep_df["action"].tolist()[:n]])
            task_idx = int(ep_df["task_index"].iloc[0])
            lang = task_map.get(task_idx, f"task_{task_idx}")

            action_queue: list[np.ndarray] = []
            preds = []
            frames_out = []
            errs = []
            for i in range(n):
                if not action_queue:
                    example = {
                        "primary_image": [primary[i]],
                        "wrist_image": [wrist[i]],
                        "lang": lang,
                        "state": states[i],
                        "action_hz": 20.0,
                        "embodiment_id": embodiment_id,
                    }
                    resp = client.predict_action({"examples": [example], "return_intermediates": False})
                    if not resp.get("ok", False):
                        raise RuntimeError(resp.get("error", resp))
                    acts = np.asarray(resp["data"]["normalized_actions"], dtype=np.float32)
                    if acts.ndim == 3:
                        acts = acts[0]
                    for row_a in acts:
                        action_queue.append(_unnormalize(row_a[:7], norm_stats, "franka"))
                pred = action_queue.pop(0)
                preds.append(pred)
                gt = gts[i]
                dim = min(7, gt.shape[0], pred.shape[0])
                err = float(np.mean(np.abs(gt[:dim] - pred[:dim])))
                errs.append(err)
                frames_out.append(
                    _overlay(primary[i], wrist[i], gt=gt, pred=pred, step=i, ep=ep, lang=lang, err=err)
                )

            pred_arr = np.stack(preds, axis=0)
            stride = max(1, n // 100)
            gif_frames = frames_out[::stride]
            gif = out_dir / f"{args.tag}_ep{ep:03d}.gif"
            gif_frames[0].save(
                gif, save_all=True, append_images=gif_frames[1:], duration=70, loop=0, optimize=True
            )
            for k, idx in enumerate([0, n // 4, n // 2, (3 * n) // 4, n - 1]):
                frames_out[idx].save(out_dir / f"{args.tag}_ep{ep:03d}_f{k}.png")
            curve = out_dir / f"{args.tag}_ep{ep:03d}_actions.png"
            _plot_curves(curve, gts[:n], pred_arr, lang)

            summary = {
                "episode": ep,
                "task_index": task_idx,
                "lang": lang,
                "steps": n,
                "mean_abs_err": float(np.mean(errs)),
                "gif": str(gif),
                "actions_plot": str(curve),
            }
            print(json.dumps(summary, ensure_ascii=False))
            reports.append(summary)
    finally:
        client.close()

    report = {
        "ckpt": str(ckpt),
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "num_episodes": len(reports),
        "mean_abs_err_all": float(np.mean([r["mean_abs_err"] for r in reports])) if reports else None,
        "episodes": reports,
    }
    report_path = out_dir / f"{args.tag}_summary.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"report": str(report_path), **{k: report[k] for k in ("num_episodes", "mean_abs_err_all")}}))


if __name__ == "__main__":
    main()
