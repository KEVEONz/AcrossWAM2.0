#!/usr/bin/env python3
"""Production-loader and LIBERO request-schema smoke for an AcrossWAM2 checkpoint."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260913)
    return parser.parse_args()


def main() -> int:
    from deployment.model_server.server_policy import load_policy_from_checkpoint

    args = parse_args()
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable for requested device {args.device}")

    torch_device = torch.device(args.device)
    cuda_index: int | None = None
    if str(args.device).startswith("cuda"):
        cuda_index = 0 if torch_device.index is None else int(torch_device.index)
        torch.cuda.set_device(cuda_index)
        torch.cuda.reset_peak_memory_stats(cuda_index)
    started = time.perf_counter()
    policy = load_policy_from_checkpoint(
        str(checkpoint),
        use_bf16=bool(args.bf16),
        device=str(args.device),
    )
    load_seconds = time.perf_counter() - started
    backend = policy.policy_backend
    if backend.target_encoder is not None:
        raise RuntimeError("deployment loader materialized the training-only target encoder")

    rng = np.random.default_rng(args.seed)
    image = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    example = {
        "primary_image": [image],
        "lang": "pick up the black bowl and place it on the plate",
        "state": np.zeros((1, 7), dtype=np.float32),
        "embodiment_id": 25,
        "action_hz": 20.0,
    }
    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize(cuda_index)
    infer_started = time.perf_counter()
    response = policy.predict_action(examples=[example])
    if str(args.device).startswith("cuda"):
        torch.cuda.synchronize(cuda_index)
    inference_seconds = time.perf_counter() - infer_started
    actions = np.asarray(response["normalized_actions"], dtype=np.float32)
    expected_shape = (1, int(policy.policy_cfg.action.horizon), int(policy.policy_cfg.action.action_dim))
    if actions.shape != expected_shape:
        raise RuntimeError(f"action shape mismatch: actual={actions.shape}, expected={expected_shape}")
    if not np.isfinite(actions).all():
        raise RuntimeError("policy returned non-finite normalized actions")

    parameter_count = sum(parameter.numel() for parameter in policy.parameters())
    report = {
        "schema_version": "acrosswam2-libero-deployment-smoke/1.0",
        "checkpoint": str(checkpoint),
        "framework": policy.__class__.__name__,
        "device": str(args.device),
        "dtype": "bfloat16" if args.bf16 else "checkpoint_default",
        "inference_only": bool(getattr(policy, "inference_only", False)),
        "training_target_materialized": backend.target_encoder is not None,
        "parameter_count": int(parameter_count),
        "action_shape": list(actions.shape),
        "action_min": float(actions.min()),
        "action_max": float(actions.max()),
        "load_seconds": float(load_seconds),
        "inference_seconds": float(inference_seconds),
        "peak_allocated_gib": (
            float(torch.cuda.max_memory_allocated(cuda_index) / 2**30)
            if str(args.device).startswith("cuda")
            else None
        ),
        "status": "PASS",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
