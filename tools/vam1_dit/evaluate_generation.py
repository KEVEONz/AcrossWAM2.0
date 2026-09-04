#!/usr/bin/env python3
"""Sample future video and compare against persistence with standard metrics."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
import torch
from einops import rearrange
from skimage.metrics import structural_similarity

from common import ModelSpec, build_model, file_sha256, load_cache, load_model_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--producer-root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vrs-root", type=Path, required=True)
    parser.add_argument("--vae-model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-clips", type=int, default=16)
    parser.add_argument("--sampling-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20260904)
    parser.add_argument("--fps", type=int, default=5)
    parser.add_argument("--text-mode", choices=("correct", "shuffled", "zero"), default="correct")
    return parser.parse_args()


def load_raw_clip(vrs_root: Path, split: str, clip_id: str, size: int = 256) -> torch.Tensor:
    physical_split = "train" if split == "val" else split
    paths = sorted((vrs_root / physical_split / "image" / clip_id).glob("*.jpg"))[:9]
    if len(paths) != 9:
        raise RuntimeError(f"{clip_id}: expected 9 raw frames, found {len(paths)}")
    frames = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"failed to decode {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
        frames.append(torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0)
    return torch.stack(frames)


@torch.inference_mode()
def sample_future(model, clean: torch.Tensor, text: torch.Tensor, steps: int, seed: int) -> torch.Tensor:
    from models.vam1_dit import build_context_mask

    if steps < 1:
        raise ValueError("sampling steps must be positive")
    device = clean.device
    b, frames = clean.shape[:2]
    context = build_context_mask(b, frames, 4, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    current = torch.randn(clean.shape, generator=generator, device=device, dtype=clean.dtype)
    current = torch.where(context[..., None, None, None], clean, current)
    dt = 1.0 / steps
    for index in range(steps):
        scalar_t = 1.0 - index * dt
        tau = torch.full((b, frames), scalar_t, device=device, dtype=clean.dtype)
        velocity = model(current, tau * 999.0, text, context_mask=context)
        updated = current - dt * velocity
        current = torch.where(context[..., None, None, None], clean, updated)
    return current[:, 4:]


def frame_metrics(pred: torch.Tensor, target: torch.Tensor, lpips_model) -> dict[str, list[float]]:
    pred = pred.clamp(0, 1)
    target = target.clamp(0, 1)
    mse = (pred - target).square().mean(dim=(1, 2, 3))
    psnr = (-10.0 * torch.log10(mse.clamp_min(1e-10))).cpu().tolist()
    pred_np = pred.permute(0, 2, 3, 1).cpu().numpy()
    target_np = target.permute(0, 2, 3, 1).cpu().numpy()
    ssim = [
        float(structural_similarity(a, b, data_range=1.0, channel_axis=-1))
        for a, b in zip(pred_np, target_np)
    ]
    lp = lpips_model(pred.mul(2).sub(1), target.mul(2).sub(1)).flatten().cpu().tolist()
    return {"psnr": psnr, "ssim": ssim, "lpips": lp}


def labelled_panel(persistence: np.ndarray, prediction: np.ndarray, target: np.ndarray) -> np.ndarray:
    panels = []
    for label, frame in (("persistence", persistence), ("VAM1-DiT", prediction), ("ground truth", target)):
        canvas = frame.copy()
        cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
        panels.append(canvas)
    return np.concatenate(panels, axis=1)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    latents, text = load_cache(args.cache)
    manifest_path = args.cache.with_suffix(".json")
    if not manifest_path.is_file():
        raise FileNotFoundError(f"cache manifest required: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("split") not in ("val", "test"):
        raise ValueError("generation metrics must use validation or test cache, never train")
    count = min(args.max_clips, len(latents)) if args.max_clips > 0 else len(latents)
    if count < 1:
        raise ValueError("no evaluation clips")

    spec = ModelSpec(input_size=latents.shape[-1], in_channels=latents.shape[2], num_frames=latents.shape[1])
    model = build_model(spec, args.producer_root, device)
    load_model_checkpoint(model, args.checkpoint, device)
    model.eval()

    sys.path.insert(0, str(args.producer_root.resolve() / "src"))
    from latent_codecs.base import LatentShape
    from latent_codecs.factory import load_autoencoder_kl
    from latent_codecs.sd_vae import SDVAELatentCodec

    vae = load_autoencoder_kl(str(args.vae_model)).to(device).eval()
    codec = SDVAELatentCodec(vae, "fp32", LatentShape(4, 32, 32))
    import lpips

    lpips_model = lpips.LPIPS(net="alex").to(device).eval()
    permutation = torch.roll(torch.arange(count), 1)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    all_metrics: dict[str, dict[str, list[float]]] = {
        "model": {"psnr": [], "ssim": [], "lpips": []},
        "persistence": {"psnr": [], "ssim": [], "lpips": []},
        "vae_reconstruction": {"psnr": [], "ssim": [], "lpips": []},
    }

    for index in range(count):
        clean = latents[index : index + 1].to(device)
        if args.text_mode == "correct":
            condition = text[index : index + 1]
        elif args.text_mode == "shuffled":
            shuffled_index = int(permutation[index])
            condition = text[shuffled_index : shuffled_index + 1]
        else:
            condition = torch.zeros_like(text[index : index + 1])
        condition = condition.to(device)
        predicted_latents = sample_future(
            model, clean, condition, args.sampling_steps, args.seed + index
        )
        predicted = codec.decode(rearrange(predicted_latents, "b t c h w -> (b t) c h w"))
        predicted = predicted.add(1).div(2).clamp(0, 1)
        oracle = codec.decode(clean[:, 4:].reshape(-1, 4, 32, 32)).add(1).div(2).clamp(0, 1)
        raw = load_raw_clip(
            args.vrs_root, manifest["split"], manifest["clip_ids"][index]
        ).to(device)
        target = raw[4:]
        persistence = raw[3:4].expand_as(target)
        current = {
            "model": frame_metrics(predicted, target, lpips_model),
            "persistence": frame_metrics(persistence, target, lpips_model),
            "vae_reconstruction": frame_metrics(oracle, target, lpips_model),
        }
        for method, metrics in current.items():
            for metric, values in metrics.items():
                all_metrics[method][metric].extend(values)
        row = {"index": index, "clip_id": manifest["clip_ids"][index], "metrics": current}
        rows.append(row)

        pred_np = (predicted.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
        target_np = (target.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
        persistence_np = (persistence.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)
        panels = [labelled_panel(a, b, c) for a, b, c in zip(persistence_np, pred_np, target_np)]
        imageio.mimsave(args.output_dir / f"sample_{index:03d}.mp4", panels, fps=args.fps)

    summary = {
        method: {
            metric: {"mean": float(np.mean(values)), "std": float(np.std(values)), "n_frames": len(values)}
            for metric, values in metrics.items()
        }
        for method, metrics in all_metrics.items()
    }
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": file_sha256(args.checkpoint),
        "cache": str(args.cache),
        "cache_sha256": file_sha256(args.cache),
        "split": manifest["split"],
        "num_clips": count,
        "sampling_steps": args.sampling_steps,
        "sampling_seed": args.seed,
        "text_mode": args.text_mode,
        "summary": summary,
        "clips": rows,
    }
    (args.output_dir / "generation_metrics.json").write_text(
        json.dumps(payload, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({k: v for k, v in payload.items() if k != "clips"}, indent=2))


if __name__ == "__main__":
    main()
