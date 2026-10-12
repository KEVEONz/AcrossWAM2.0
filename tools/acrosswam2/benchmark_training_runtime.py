#!/usr/bin/env python3
"""Compare runtimes on the same saved real training batch without touching a run."""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def kernel_check() -> dict:
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m
    if m.chunk_gated_delta_rule is None:
        return {"status": "NO_FLA", "full_fast_path": m.is_fast_path_available}
    torch.manual_seed(42)
    checks = []
    for length in (128, 256, 512):
        shape = (1, length, 4, 64)
        tensors = [torch.randn(shape, device="cuda", dtype=torch.bfloat16) * .1 for _ in range(3)]
        tensors += [-torch.rand((1, length, 4), device="cuda"), torch.rand((1, length, 4), device="cuda", dtype=torch.bfloat16)]
        outputs, gradients = [], []
        weights = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for fn in (m.torch_chunk_gated_delta_rule, m.chunk_gated_delta_rule):
            inputs = [x.detach().clone().requires_grad_() for x in tensors]
            out, _ = fn(*inputs, use_qk_l2norm_in_kernel=True)
            (out.float() * weights.float()).sum().backward()
            outputs.append(out.detach().float())
            gradients.append([x.grad.detach().float() for x in inputs])
        relative = lambda a, b: float((a - b).norm() / b.norm().clamp_min(1e-8))
        check = {"sequence_length": length, "output_relative_l2": relative(outputs[1], outputs[0]),
                 "gradient_relative_l2": [relative(a, b) for a, b in zip(gradients[1], gradients[0])]}
        checks.append(check)
    passed = all(c["output_relative_l2"] < .03 and max(c["gradient_relative_l2"]) < .05 for c in checks)
    convolution = None
    if m.causal_conv1d_fn is not None:
        import torch.nn.functional as F
        source = [torch.randn(2, 128, 256, device='cuda', dtype=torch.bfloat16),
                  torch.randn(128, 4, device='cuda', dtype=torch.bfloat16),
                  torch.randn(128, device='cuda', dtype=torch.bfloat16)]
        outputs, gradients = [], []
        weights = torch.randn_like(source[0])
        for fast in (False, True):
            x, weight, bias = [value.detach().clone().requires_grad_() for value in source]
            output = m.causal_conv1d_fn(x, weight, bias, activation='silu') if fast else F.silu(F.conv1d(x, weight[:, None], bias, padding=3, groups=128)[:, :, :256])
            (output.float() * weights.float()).sum().backward()
            outputs.append(output.detach().float())
            gradients.append([value.grad.detach().float() for value in (x, weight, bias)])
        convolution = {'output_relative_l2': relative(outputs[1], outputs[0]),
                       'gradient_relative_l2': [relative(a, b) for a, b in zip(gradients[1], gradients[0])]}
        passed = passed and convolution['output_relative_l2'] < .03 and max(convolution['gradient_relative_l2']) < .05
    return {"status": "PASS" if passed else "FAIL", "full_fast_path": m.is_fast_path_available,
            "chunk_kernel": m.chunk_gated_delta_rule is not None, "conv_kernel": m.causal_conv1d_fn is not None,
            "checks": checks, "convolution_check": convolution, "tolerance_note": "BF16 reduction-order tolerance; not bitwise identity"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--batch-file", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--kernel-only", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import torch
    if args.kernel_only:
        report = kernel_check()
    else:
        from accelerate import PartialState
        from accelerate.utils import set_seed, send_to_device
        from omegaconf import OmegaConf
        from starVLA.dataloader import build_dataloaders
        from starVLA.model.framework import build_framework
        from starVLA.training.train_starvla import apply_training_freeze_policy, setup_optimizer_and_scheduler
        from transformers.models.qwen3_5 import modeling_qwen3_5 as m

        PartialState()
        cfg = OmegaConf.load(args.config)
        cfg.output_dir = str(args.output.parent / "batch_metadata")
        cfg.datasets.vla_data.num_workers = 0
        cfg.datasets.vla_data.val_num_workers = 0
        set_seed(int(cfg.seed))
        if not args.batch_file.exists():
            loader, _ = build_dataloaders(cfg)
            batch = next(iter(loader))
            args.batch_file.parent.mkdir(parents=True, exist_ok=True)
            torch.save(batch, args.batch_file)
        else:
            batch = torch.load(args.batch_file, map_location="cpu", weights_only=False)
        batch_sha256 = hashlib.sha256(args.batch_file.read_bytes()).hexdigest()
        set_seed(int(cfg.seed))
        model = apply_training_freeze_policy(build_framework(cfg), cfg).to("cuda").train()
        optimizer, scheduler = setup_optimizer_and_scheduler(model, cfg)
        batch = send_to_device(batch, "cuda")
        timings, losses = [], []
        for step in range(args.warmup + args.steps):
            model.policy_backend.set_flow_train_step(step) if hasattr(model.policy_backend, "set_flow_train_step") else None
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            began = time.perf_counter()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch)
            result["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.trainer.gradient_clipping))
            optimizer.step()
            scheduler.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - began
            loss = float(result["total_loss"].detach())
            if not torch.isfinite(result["total_loss"]):
                raise RuntimeError("Non-finite benchmark loss")
            losses.append(loss)
            if step >= args.warmup:
                timings.append(elapsed)
            print(json.dumps({"benchmark_step": step, "seconds": elapsed, "loss": loss}), flush=True)
        report = {"status": "PASS", "config": str(args.config), "batch_sha256": batch_sha256,
                  "steps": args.steps, "warmup": args.warmup, "batch_size": int(cfg.datasets.vla_data.per_device_batch_size),
                  "median_step_seconds": statistics.median(timings), "mean_step_seconds": statistics.mean(timings),
                  "step_seconds": timings, "losses": losses,
                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                  "full_fast_path": m.is_fast_path_available, "chunk_kernel": m.chunk_gated_delta_rule is not None,
                  "conv_kernel": m.causal_conv1d_fn is not None,
                  "scope": "single-GPU real-batch forward/backward/clip/AdamW; excludes dataloading, DDP, validation"}
    report["runtime"] = {"python": sys.executable, "torch": torch.__version__,
                         "transformers": importlib.metadata.version("transformers"), "gpu": torch.cuda.get_device_name()}
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ["losses", "step_seconds"]}), flush=True)
    if report["status"] not in {"PASS", "NO_FLA"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
