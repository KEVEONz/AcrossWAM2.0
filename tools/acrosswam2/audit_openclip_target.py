#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.model.framework.acrosswam2.targets import FrozenFutureTargetEncoder


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    cpu = value.detach().float().cpu().contiguous()
    return {
        "shape": list(cpu.shape),
        "dtype": str(value.dtype),
        "finite": bool(torch.isfinite(cpu).all()),
        "mean": float(cpu.mean()),
        "std": float(cpu.std()),
        "sha256": hashlib.sha256(cpu.numpy().tobytes()).hexdigest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit the frozen OpenCLIP spatial target adapter.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(
            "/9950backfile/zhangyafei/CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup/"
            "open_clip_pytorch_model.bin"
        ),
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/acrosswam2/g2/openclip_target_audit.json")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    checkpoint = args.checkpoint.resolve()
    config_path = checkpoint.parent / "open_clip_config.json"
    device = torch.device(args.device)
    started = time.perf_counter()
    target_encoder = FrozenFutureTargetEncoder(
        encoder_name="openclip_convnext_large_d_320",
        checkpoint=str(checkpoint),
        output_dim=512,
        num_slots=64,
        encoder_dim=1536,
        freeze=True,
        max_time_error_s=0.026,
    ).to(device)
    load_seconds = time.perf_counter() - started

    # Analytic, deterministic image avoids embedding private dataset pixels in the audit artifact.
    values = torch.linspace(0.0, 1.0, 3 * 256 * 256, dtype=torch.float32)
    frame = values.reshape(1, 3, 256, 256).to(device)
    torch.cuda.reset_peak_memory_stats(device) if device.type == "cuda" else None
    started = time.perf_counter()
    with torch.inference_mode():
        first_tokens, first_mask = target_encoder.encode_frames(frame[:, None], torch.ones(1, 1, dtype=torch.bool, device=device))
        second_tokens, second_mask = target_encoder.encode_frames(frame[:, None], torch.ones(1, 1, dtype=torch.bool, device=device))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - started
    torch.testing.assert_close(first_tokens, second_tokens, rtol=0.0, atol=0.0)
    if not torch.equal(first_mask, second_mask):
        raise AssertionError("OpenCLIP target mask is not deterministic")

    result = {
        "schema_version": "acrosswam2-openclip-target-audit/1.0",
        "status": "pass",
        "checkpoint_sha256": sha256_file(checkpoint),
        "config_sha256": sha256_file(config_path),
        "adapter": target_encoder.metadata(),
        "golden_input": {"kind": "linspace_0_1", "shape": [1, 3, 256, 256]},
        "golden_tokens": tensor_summary(first_tokens),
        "golden_mask_true": int(first_mask.sum()),
        "deterministic_repeat": True,
        "load_seconds": load_seconds,
        "two_forward_seconds": forward_seconds,
        "device": str(device),
        "peak_allocated_gib": (
            torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else None
        ),
        "training_only": True,
        "included_in_deployment_parameters": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "output": str(args.output), "tokens": result["golden_tokens"]}))


if __name__ == "__main__":
    main()
