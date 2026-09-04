#!/usr/bin/env python3
"""Train VAM1-DiT with online validation, text dropout and best selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from common import (
    ModelSpec,
    apply_text_dropout,
    append_jsonl,
    build_model,
    evaluate_flow_conditions,
    load_cache,
    save_model,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--producer-root", type=Path, required=True)
    parser.add_argument("--train-cache", type=Path, required=True)
    parser.add_argument("--val-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--text-dropout", type=float, default=0.15)
    parser.add_argument("--val-every", type=int, default=500)
    parser.add_argument("--val-mc", type=int, default=2)
    parser.add_argument("--save-every", type=int, default=1_000)
    parser.add_argument("--log-every", type=int, default=20)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--patch-size", type=int, default=2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.text_dropout < 1.0:
        raise ValueError("text-dropout must be in [0,1)")
    if args.val_every < 1 or args.save_every < 1:
        raise ValueError("validation and save intervals must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    train_latents, train_text = load_cache(args.train_cache)
    val_latents, val_text = load_cache(args.val_cache)
    if tuple(train_latents.shape[1:]) != tuple(val_latents.shape[1:]):
        raise ValueError("train/validation latent shapes differ")
    _, frames, channels, height, width = train_latents.shape
    spec = ModelSpec(
        input_size=height,
        patch_size=args.patch_size,
        in_channels=channels,
        hidden_size=args.hidden_size,
        depth=args.depth,
        num_heads=args.num_heads,
        num_frames=frames,
    )
    model = build_model(spec, args.producer_root, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        TensorDataset(train_latents, train_text),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        generator=generator,
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    events_path = args.output_dir / "events.jsonl"
    if events_path.exists():
        raise FileExistsError(f"refusing to append to existing run: {events_path}")

    from models.vam1_dit import (
        build_context_mask,
        future_only_mse,
        prepare_rectified_flow_batch,
    )

    launch = {
        "status": "running",
        "seed": args.seed,
        "started_unix": time.time(),
        "train_cache": str(args.train_cache),
        "train_cache_sha256": sha256(args.train_cache),
        "val_cache": str(args.val_cache),
        "val_cache_sha256": sha256(args.val_cache),
        "num_train": len(train_latents),
        "num_val": len(val_latents),
        "steps": args.steps,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "text_dropout": args.text_dropout,
        "model_spec": asdict(spec),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(launch, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    step = 0
    best_step = 0
    best_correct = float("inf")
    best_metrics: dict | None = None
    model.train()
    while step < args.steps:
        for clean_cpu, text_cpu in loader:
            clean = clean_cpu.to(device)
            text = text_cpu.to(device)
            if args.text_dropout:
                text, _ = apply_text_dropout(text, args.text_dropout)
            context = build_context_mask(len(clean), frames, spec.context_frames, device=device)
            tau = torch.rand(len(clean), frames, device=device)
            model_input, target, future = prepare_rectified_flow_batch(clean, context, tau)
            prediction = model(model_input, tau * 999.0, text, context_mask=context)
            loss = future_only_mse(prediction, target, future)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1

            if step == 1 or step % args.log_every == 0:
                row = {
                    "type": "train",
                    "step": step,
                    "loss": float(loss.detach()),
                    "grad_norm": float(grad_norm),
                    "time_unix": time.time(),
                }
                append_jsonl(events_path, [row])
                print(json.dumps(row), flush=True)

            if step % args.val_every == 0 or step == args.steps:
                metrics = evaluate_flow_conditions(
                    model,
                    val_latents,
                    val_text,
                    context_frames=spec.context_frames,
                    batch_size=args.batch_size,
                    mc_repeats=args.val_mc,
                    seed=20260904,
                )
                row = {"type": "validation", "step": step, **metrics, "time_unix": time.time()}
                append_jsonl(events_path, [row])
                print(json.dumps(row), flush=True)
                if metrics["correct"] < best_correct:
                    best_correct = float(metrics["correct"])
                    best_step = step
                    best_metrics = dict(metrics)
                    save_model(
                        model,
                        args.output_dir / "best_model.safetensors",
                        spec,
                        {"step": str(step), "selection_metric": "val_correct_flow_mse"},
                    )
                model.train()

            if step % args.save_every == 0 or step == args.steps:
                save_model(
                    model,
                    args.output_dir / "latest_model.safetensors",
                    spec,
                    {"step": str(step)},
                )
                torch.save(
                    {"step": step, "optimizer": optimizer.state_dict(), "seed": args.seed},
                    args.output_dir / "trainer_state.pt",
                )
            if step >= args.steps:
                break

    summary = {
        **launch,
        "status": "completed",
        "completed_unix": time.time(),
        "best_step": best_step,
        "best_val_correct_flow_mse": best_correct,
        "best_validation": best_metrics,
        "text_gate_pass_at_best": bool(best_metrics and best_metrics["text_gate_pass"]),
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
