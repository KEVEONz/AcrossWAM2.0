#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from PIL import Image, ImageDraw
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader import build_dataloaders
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import apply_training_freeze_policy
from tools.acrosswam2.text_gate_utils import select_stratified_samples


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def feature_tile(tokens: torch.Tensor, *, size: int = 192) -> Image.Image:
    values = tokens.float().norm(dim=-1).reshape(8, 8).cpu().numpy()
    low, high = float(values.min()), float(values.max())
    values = (values - low) / max(high - low, 1e-8)
    rgb = np.stack((values, 1.0 - np.abs(2.0 * values - 1.0), 1.0 - values), axis=-1)
    array = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(array).resize((size, size), Image.Resampling.NEAREST)


def save_triptych(current: torch.Tensor, prediction: torch.Tensor, target: torch.Tensor, path: Path) -> None:
    labels = ("current / persistence", "predicted future", "GT future")
    tiles = [feature_tile(value) for value in (current, prediction, target)]
    canvas = Image.new("RGB", (576, 224), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, tile) in enumerate(zip(labels, tiles)):
        x = 192 * index
        canvas.paste(tile, (x, 32))
        draw.text((x + 8, 9), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def load_compact_checkpoint(model, checkpoint: Path) -> None:
    state = load_file(str(checkpoint), device="cpu")
    result = model.load_state_dict(state, strict=False)
    allowed_tied = {"policy_backend.adapter.model.lm_head.weight"}
    invalid_missing = {
        key
        for key in result.missing_keys
        if not key.startswith("policy_backend.target_encoder.") and key not in allowed_tied
    }
    if invalid_missing or result.unexpected_keys:
        raise RuntimeError(
            f"checkpoint audit failed: missing={sorted(invalid_missing)}, "
            f"unexpected={sorted(result.unexpected_keys)}"
        )
    if hasattr(model.policy_backend.adapter.model, "tie_weights"):
        model.policy_backend.adapter.model.tie_weights()


@torch.inference_mode()
def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate AcrossWAM2 feature prediction against persistence.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.num_samples <= 0 or args.batch_size <= 0:
        raise ValueError("num-samples and batch-size must be positive")

    PartialState(cpu=True)
    cfg = OmegaConf.load(args.config)
    cfg.output_dir = str(args.output.parent / f"{args.output.stem}_artifacts")
    cfg.framework.acrosswam2.formal_run = False  # Evaluation validates the frozen manifest separately.
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    cfg.datasets.vla_data.num_workers = 0
    cfg.datasets.vla_data.val_num_workers = 0
    cfg.datasets.vla_data.pin_memory = False
    _, val_loader = build_dataloaders(cfg)
    if val_loader is None or not hasattr(val_loader.dataset, "sample_identity"):
        raise RuntimeError("validation dataset does not expose stable sample identities")
    candidates = [val_loader.dataset.sample_identity(i) for i in range(len(val_loader.dataset))]
    identities = select_stratified_samples(candidates, num_samples=args.num_samples, seed=args.seed, min_families=8)
    indices = [int(item["mixture_index"]) for item in identities]
    samples = [val_loader.dataset[index] for index in indices]

    model = apply_training_freeze_policy(build_framework(cfg), cfg)
    if model.policy_backend.world is None or model.policy_backend.target_encoder is None:
        raise ValueError("feature-world evaluation requires direct or residual world mode")
    load_compact_checkpoint(model, args.checkpoint)
    device = torch.device(args.device)
    model.to(device).eval()

    horizon_stats: list[dict[str, float]] | None = None
    sample_rows = []
    sample_dir = args.output.parent / f"{args.output.stem}_samples"
    for start in range(0, len(samples), args.batch_size):
        batch_samples = samples[start : start + args.batch_size]
        batch = move_batch(val_loader.collate_fn(batch_samples), device)
        context = model.policy_backend.adapter.encode_train(batch)
        target_times = model.policy_backend._target_times(
            context.tokens.shape[0], context.tokens.device, context.tokens.dtype
        )
        prediction = model.policy_backend.world(context, target_times)
        target = model.policy_backend.target_encoder(
            batch["primary_video"], batch["video_times_s"], batch["video_valid_mask"], target_times
        ).to(context.tokens.device, dtype=context.tokens.dtype)
        valid = prediction.valid_mask & target.valid_mask
        if horizon_stats is None:
            horizon_stats = [
                {"pred_squared_sum": 0.0, "persist_squared_sum": 0.0, "pred_cos_sum": 0.0,
                 "persist_cos_sum": 0.0, "element_count": 0.0, "slot_count": 0.0}
                for _ in range(target.tokens.shape[1])
            ]
        for horizon in range(target.tokens.shape[1]):
            slot_mask = valid[:, horizon]
            element_mask = slot_mask.unsqueeze(-1).expand_as(target.tokens[:, horizon])
            pred = prediction.future_tokens[:, horizon]
            persist = target.current_anchor[:, horizon]
            truth = target.tokens[:, horizon]
            stats = horizon_stats[horizon]
            stats["pred_squared_sum"] += float((pred - truth).square().masked_fill(~element_mask, 0).sum().cpu())
            stats["persist_squared_sum"] += float((persist - truth).square().masked_fill(~element_mask, 0).sum().cpu())
            stats["pred_cos_sum"] += float(
                torch.nn.functional.cosine_similarity(pred, truth, dim=-1).masked_fill(~slot_mask, 0).sum().cpu()
            )
            stats["persist_cos_sum"] += float(
                torch.nn.functional.cosine_similarity(persist, truth, dim=-1).masked_fill(~slot_mask, 0).sum().cpu()
            )
            stats["element_count"] += float(element_mask.sum().cpu())
            stats["slot_count"] += float(slot_mask.sum().cpu())
            for offset in range(len(batch_samples)):
                sample_index = start + offset
                image_path = sample_dir / f"sample_{sample_index:03d}_t{float(target_times[offset,horizon]):.1f}s.png"
                save_triptych(persist[offset], pred[offset], truth[offset], image_path)
                sample_rows.append(
                    {
                        "sample_index": sample_index,
                        "identity": identities[sample_index],
                        "target_time_s": float(target_times[offset, horizon].cpu()),
                        "feature_visualization": str(image_path.resolve()),
                    }
                )

    assert horizon_stats is not None
    horizons = []
    for target_time, stats in zip(cfg.framework.acrosswam2.world.target_times_s, horizon_stats):
        pred_mse = stats["pred_squared_sum"] / max(stats["element_count"], 1.0)
        persistence_mse = stats["persist_squared_sum"] / max(stats["element_count"], 1.0)
        horizons.append(
            {
                "target_time_s": float(target_time),
                "prediction_mse": pred_mse,
                "persistence_mse": persistence_mse,
                "relative_mse_gain_vs_persistence": (persistence_mse - pred_mse) / max(persistence_mse, 1e-12),
                "prediction_cosine": stats["pred_cos_sum"] / max(stats["slot_count"], 1.0),
                "persistence_cosine": stats["persist_cos_sum"] / max(stats["slot_count"], 1.0),
                "valid_elements": int(stats["element_count"]),
            }
        )
    not_applicable = {
        "status": "not_applicable",
        "reason": "OpenCLIP spatial features have no deterministic pixel decoder; pixel metrics would be invalid.",
    }
    output = {
        "schema_version": "acrosswam2-feature-world-eval/1.0",
        "status": "pass",
        "representation": "openclip_convnext_large_d_320_spatial_64x512",
        "config": str(args.config.resolve()),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": sha256(args.checkpoint),
        "num_samples": len(samples),
        "horizons": horizons,
        "pixel_metrics": {"psnr": not_applicable, "ssim": not_applicable, "lpips": not_applicable},
        "sample_video": not_applicable,
        "feature_visualizations": sample_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "output": str(args.output), "horizons": horizons}, sort_keys=True))


if __name__ == "__main__":
    main()
