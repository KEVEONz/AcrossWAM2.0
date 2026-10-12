#!/usr/bin/env python3
"""Evaluate whether AcrossWAM2 action predictions causally use world tokens."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Sequence

import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader import build_dataloaders
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import apply_training_freeze_policy
from tools.acrosswam2.text_gate_utils import cluster_bootstrap_ci, select_stratified_samples


MODES = ("default", "gate_zero", "future_zero", "future_batch_shuffle", "future_time_swap")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


@torch.inference_mode()
def _predict_modes(model, batch: dict[str, Any], *, sampling_seed: int = 20261004) -> dict[str, torch.Tensor]:
    backend = model.policy_backend
    if backend.world is None:
        raise ValueError("world causal gates require a direct or residual checkpoint")
    context = backend.adapter.encode_train(batch)
    target_times = backend._target_times(
        context.tokens.shape[0], context.tokens.device, context.tokens.dtype
    )
    world = backend.world(context, target_times)
    if world.future_tokens is None:
        raise RuntimeError("world model did not produce future_tokens")

    variants = {
        "default": (world, None),
        "gate_zero": (world, 0.0),
        "future_zero": (replace(world, future_tokens=torch.zeros_like(world.future_tokens)), None),
        "future_batch_shuffle": (
            replace(
                world,
                future_tokens=torch.roll(world.future_tokens, shifts=1, dims=0),
                valid_mask=torch.roll(world.valid_mask, shifts=1, dims=0),
            ),
            None,
        ),
        "future_time_swap": (replace(world, future_tokens=world.future_tokens.flip(1), valid_mask=world.valid_mask.flip(1)), None),
    }
    predictions = {}
    for mode, (world_variant, gate_override) in variants.items():
        condition = backend.fusion(context, world_variant, gate_override=gate_override)
        predictions[mode] = backend.action_expert.predict(
            condition,
            batch["state"],
            batch["state_mask"],
            batch["embodiment_id"],
            batch["action_hz"],
            generator=torch.Generator(device=batch["state"].device).manual_seed(sampling_seed),
        )
    return predictions


def _summarize(
    predictions: Sequence[torch.Tensor],
    targets: Sequence[torch.Tensor],
    masks: Sequence[torch.Tensor],
    default_predictions: Sequence[torch.Tensor],
) -> dict[str, float | int]:
    squared = absolute = delta_squared = 0.0
    valid_count = prediction_count = 0
    for prediction, target, mask, default in zip(predictions, targets, masks, default_predictions):
        error = (prediction - target).float()
        float_mask = mask.float()
        squared += float((error.square() * float_mask).sum())
        absolute += float((error.abs() * float_mask).sum())
        valid_count += int(float_mask.sum())
        delta_squared += float((prediction.float() - default.float()).square().sum())
        prediction_count += prediction.numel()
    return {
        "action_mse": squared / max(valid_count, 1),
        "action_l1": absolute / max(valid_count, 1),
        "prediction_mse_vs_default": delta_squared / max(prediction_count, 1),
        "valid_action_values": valid_count,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--min-task-families", type=int, default=8)
    parser.add_argument("--selection-seed", type=int, default=2026)
    parser.add_argument("--sampling-seed", type=int, default=20261004)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if args.num_samples < 2 or args.batch_size < 2:
        raise ValueError("num-samples and batch-size must both be >=2")
    if not args.config.is_file() or not args.checkpoint.is_file():
        raise FileNotFoundError(f"missing config/checkpoint: {args.config}, {args.checkpoint}")

    PartialState(cpu=True)
    cfg = OmegaConf.load(args.config)
    cfg.output_dir = str(args.output.parent / "world_causal_artifacts")
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    cfg.datasets.vla_data.num_workers = 0
    cfg.datasets.vla_data.val_num_workers = 0
    cfg.datasets.vla_data.pin_memory = False
    cfg.trainer.freeze = {"vlm_mode": "adapter-only"}
    _, val_loader = build_dataloaders(cfg)
    if val_loader is None or not hasattr(val_loader.dataset, "sample_identity"):
        raise RuntimeError("validation dataset with sample_identity is required")

    candidates = [val_loader.dataset.sample_identity(i) for i in range(len(val_loader.dataset))]
    identities = select_stratified_samples(
        candidates,
        num_samples=args.num_samples,
        seed=args.selection_seed,
        min_families=args.min_task_families,
    )
    samples = [val_loader.dataset[int(item["mixture_index"])] for item in identities]

    device = torch.device(args.device)
    model = apply_training_freeze_policy(build_framework(cfg, inference_only=True), cfg)
    state = load_file(str(args.checkpoint), device="cpu")
    result = model.load_state_dict(state, strict=False)
    invalid_missing = {key for key in result.missing_keys if key != "policy_backend.adapter.model.lm_head.weight"}
    if invalid_missing or result.unexpected_keys:
        raise RuntimeError(
            f"strict checkpoint audit failed: missing={sorted(invalid_missing)}, "
            f"unexpected={sorted(result.unexpected_keys)}"
        )
    if hasattr(model.policy_backend.adapter.model, "tie_weights"):
        model.policy_backend.adapter.model.tie_weights()
    model.to(device).eval()

    by_mode: dict[str, list[torch.Tensor]] = {mode: [] for mode in MODES}
    targets: list[torch.Tensor] = []
    masks: list[torch.Tensor] = []
    collator = val_loader.collate_fn
    for start in range(0, len(samples), args.batch_size):
        batch = _move_batch(collator(samples[start : start + args.batch_size]), device)
        predictions = _predict_modes(model, batch, sampling_seed=args.sampling_seed + start)
        for mode in MODES:
            by_mode[mode].append(predictions[mode].float().cpu())
        targets.append(batch["actions"].float().cpu())
        masks.append(batch["actions_mask"].cpu())

    summaries = {
        mode: _summarize(by_mode[mode], targets, masks, by_mode["default"])
        for mode in MODES
    }
    sample_mse = {}
    for mode in MODES:
        errors = []
        for pred, target, mask in zip(by_mode[mode], targets, masks):
            counts = mask.reshape(mask.shape[0], -1).sum(1).clamp_min(1)
            values = ((pred - target).square() * mask).reshape(mask.shape[0], -1).sum(1) / counts
            errors.extend(values.tolist())
        sample_mse[mode] = errors
    paired_effects = {
        mode: cluster_bootstrap_ci(
            [changed - correct for changed, correct in zip(sample_mse[mode], sample_mse['default'])],
            [str(item['task_family']) for item in identities], seed=args.selection_seed, draws=2000,
        ) for mode in MODES if mode != 'default'
    }
    gate = float(torch.sigmoid(model.policy_backend.fusion.gate_logit.float()).cpu())
    payload = {
        "schema_version": "acrosswam2-world-causal-gates/1.0",
        "status": "PASS",
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "config": str(args.config.resolve()),
        "config_sha256": _sha256(args.config),
        "world_mode": str(model.policy_cfg.world.mode),
        "learned_world_gate": gate,
        "selection_seed": args.selection_seed,
        "sampling_seed": args.sampling_seed,
        "sampling_protocol": "Same local generator seed per arm; seed=sampling_seed+sample_offset.",
        "num_samples": len(samples),
        "num_exact_tasks": len({item["normalized_instruction"] for item in identities}),
        "num_task_families": len({item["task_family"] for item in identities}),
        "batch_size": args.batch_size,
        "arms": summaries,
        "paired_mse_increase_vs_default": paired_effects,
        "paired_effect_interpretation": "Positive means the intervention worsens action MSE; confidence intervals resample task families. Offline sensitivity does not prove closed-loop benefit.",
        "samples": [{**item, 'action_mse': {mode: sample_mse[mode][i] for mode in MODES}} for i, item in enumerate(identities)],
        "interpretation": (
            "Prediction MSE versus default quantifies causal action sensitivity. "
            "This evaluator does not establish closed-loop success."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
