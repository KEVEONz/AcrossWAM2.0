#!/usr/bin/env python3
"""Train VAM1-DiT with online validation, text dropout and best selection."""
from __future__ import annotations

import argparse
import json
import random
import shutil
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
    file_sha256,
    load_cache,
    save_model,
)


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
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from OUTPUT_DIR/latest_model.safetensors and trainer_state.pt",
    )
    return parser.parse_args()


def capture_rng_state() -> dict:
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict | None) -> bool:
    """Restore stochastic state; return False for legacy checkpoints."""
    if not state:
        return False
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    return True


def validation_best(events_path: Path) -> tuple[int, float, dict | None]:
    best_step, best_correct, best_metrics = 0, float("inf"), None
    if not events_path.is_file():
        return best_step, best_correct, best_metrics
    for line in events_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("type") == "validation" and float(row["correct"]) < best_correct:
            best_step = int(row["step"])
            best_correct = float(row["correct"])
            best_metrics = {
                key: value
                for key, value in row.items()
                if key not in ("type", "step", "time_unix")
            }
    return best_step, best_correct, best_metrics


def validate_resume_config(
    args: argparse.Namespace, config: dict, spec: ModelSpec, launch: dict
) -> None:
    expected = {
        "seed": args.seed,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "text_dropout": args.text_dropout,
        "model_spec": asdict(spec),
        "train_cache_sha256": launch["train_cache_sha256"],
        "val_cache_sha256": launch["val_cache_sha256"],
    }
    mismatches = {
        key: (config.get(key), value)
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatches:
        raise ValueError(f"resume configuration mismatch: {mismatches}")
    if args.steps < int(config["steps"]):
        raise ValueError("resume target steps cannot be lower than the original run target")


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
    if events_path.exists() and not args.resume:
        raise FileExistsError(f"refusing to append to existing run: {events_path}")
    if args.resume and not events_path.exists():
        raise FileNotFoundError(f"resume requires existing events: {events_path}")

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
        "train_cache_sha256": file_sha256(args.train_cache),
        "val_cache": str(args.val_cache),
        "val_cache_sha256": file_sha256(args.val_cache),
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
    config_path = args.output_dir / "run_config.json"
    step = 0
    epoch = 0
    resume_skip_batches = 0
    resume_epoch_generator_state = None
    resume_rng_state = None
    resumed_from_step = None
    best_step, best_correct, best_metrics = validation_best(events_path)
    if args.resume:
        checkpoint_path = args.output_dir / "latest_model.safetensors"
        state_path = args.output_dir / "trainer_state.pt"
        if not checkpoint_path.is_file() or not state_path.is_file() or not config_path.is_file():
            raise FileNotFoundError("resume requires latest model, trainer state and run config")
        original_config = json.loads(config_path.read_text(encoding="utf-8"))
        validate_resume_config(args, original_config, spec, launch)
        state = torch.load(state_path, map_location="cpu", weights_only=False)
        step = int(state["step"])
        resumed_from_step = step
        if step >= args.steps:
            raise ValueError(f"checkpoint step {step} already reached target {args.steps}")
        from common import load_model_checkpoint

        load_model_checkpoint(model, checkpoint_path, device)
        optimizer.load_state_dict(state["optimizer"])
        epoch = int(state.get("epoch", 0))
        resume_skip_batches = int(state.get("batch_in_epoch", 0))
        resume_epoch_generator_state = state.get("epoch_generator_state")
        resume_rng_state = state.get("rng_state")
        archived = args.output_dir / f"events.before_resume_step_{step}_{int(time.time())}.jsonl"
        shutil.copy2(events_path, archived)
        resume_row = {
            "type": "resume",
            "step": step,
            "exact_rng_restore": bool(resume_rng_state and resume_epoch_generator_state is not None),
            "uncheckpointed_event_tail_present": any(
                int(json.loads(line).get("step", 0)) > step
                for line in events_path.read_text(encoding="utf-8").splitlines()
            ),
            "archived_events": archived.name,
            "time_unix": time.time(),
        }
        append_jsonl(events_path, [resume_row])
        print(json.dumps(resume_row), flush=True)
    else:
        config_path.write_text(
            json.dumps(launch, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

    model.train()
    first_epoch_after_resume = args.resume
    while step < args.steps:
        if first_epoch_after_resume and resume_epoch_generator_state is not None:
            generator.set_state(resume_epoch_generator_state)
        epoch_generator_state = generator.get_state()
        iterator = iter(loader)
        first_batch_index = 0
        if first_epoch_after_resume and resume_skip_batches:
            for _ in range(resume_skip_batches):
                try:
                    next(iterator)
                except StopIteration as error:
                    raise ValueError("saved batch position exceeds loader length") from error
            first_batch_index = resume_skip_batches
        if first_epoch_after_resume:
            restore_rng_state(resume_rng_state)
            first_epoch_after_resume = False
        for batch_index, (clean_cpu, text_cpu) in enumerate(iterator, start=first_batch_index):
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
                trainer_state = {
                    "step": step,
                    "optimizer": optimizer.state_dict(),
                    "seed": args.seed,
                    "epoch": epoch,
                    "batch_in_epoch": batch_index + 1,
                    "epoch_generator_state": epoch_generator_state,
                    "rng_state": capture_rng_state(),
                    "best_step": best_step,
                    "best_correct": best_correct,
                    "best_metrics": best_metrics,
                }
                state_path = args.output_dir / "trainer_state.pt"
                temporary_state = state_path.with_name(state_path.name + ".tmp")
                torch.save(
                    trainer_state,
                    temporary_state,
                )
                temporary_state.replace(state_path)
            if step >= args.steps:
                break
        epoch += 1

    summary = {
        **launch,
        "status": "completed",
        "completed_unix": time.time(),
        "best_step": best_step,
        "best_val_correct_flow_mse": best_correct,
        "best_validation": best_metrics,
        "text_gate_pass_at_best": bool(best_metrics and best_metrics["text_gate_pass"]),
        "resumed_from_step": resumed_from_step,
    }
    (args.output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
