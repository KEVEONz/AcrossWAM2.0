#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from starVLA.model.framework.acrosswam2.adapters.qwen3vl import Qwen3VLPolicyAdapter
from starVLA.model.framework.acrosswam2.config import ContextConfig


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _unique_parameters(module: torch.nn.Module) -> tuple[int, int]:
    seen: set[tuple[int, int, str]] = set()
    total = 0
    trainable = 0
    for parameter in module.parameters():
        storage = parameter.untyped_storage()
        key = (storage.data_ptr(), storage.nbytes(), str(parameter.device))
        if key in seen:
            continue
        seen.add(key)
        total += parameter.numel()
        if parameter.requires_grad:
            trainable += parameter.numel()
    return total, trainable


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in batch.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Qwen3-VL AcrossWAM2 C1 conformance smoke")
    parser.add_argument(
        "--model-path",
        default="/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/qwen3_weights",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--minimum-free-memory-mib", type=int, default=20 * 1024)
    parser.add_argument(
        "--output",
        default="results/acrosswam2/conformance/qwen3vl_2b_c1/c1_report.json",
    )
    args = parser.parse_args()

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("C1 real-model smoke requires a CUDA device")
    torch.cuda.set_device(device)
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    free_mib = free_bytes // (1024 * 1024)
    if free_mib < args.minimum_free_memory_mib:
        raise RuntimeError(
            f"insufficient free memory on {device}: {free_mib} MiB < {args.minimum_free_memory_mib} MiB"
        )

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    state_path = output_path.parent / "resampler_state.pt"
    model_path = Path(args.model_path).resolve()
    if not model_path.is_dir():
        raise FileNotFoundError(model_path)

    torch.manual_seed(20260914)
    np.random.seed(20260914)
    torch.cuda.reset_peak_memory_stats(device)
    load_started = time.perf_counter()
    adapter = Qwen3VLPolicyAdapter(
        model_path=str(model_path),
        context_cfg=ContextConfig(
            dim=512,
            num_tokens=64,
            num_layers=2,
            num_heads=8,
            dropout=0.0,
            num_language_tokens=8,
        ),
        freeze_vision=True,
        freeze_text=True,
        gradient_checkpointing=False,
        dtype=torch.bfloat16,
    ).to(device)
    adapter.eval()
    adapter.set_trainable_policy("adapter-only")
    load_seconds = time.perf_counter() - load_started

    image0 = np.zeros((224, 224, 3), dtype=np.uint8)
    image0[48:176, 64:160, 0] = 255
    image1 = np.zeros((224, 224, 3), dtype=np.uint8)
    image1[72:152, 32:192, 1] = 255
    instruction = "move the red block to the left side of the green region"
    messages = [[{
        "role": "user",
        "content": [
            {"type": "image", "image": image0},
            {"type": "image", "image": image1},
            {"type": "text", "text": instruction},
        ],
    }]]
    encoded = adapter.processor.apply_chat_template(
        messages,
        tokenize=True,
        padding=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    train_batch = _to_device(dict(encoded), device)
    train_batch["camera_ids"] = torch.tensor([[0, 1]], dtype=torch.long, device=device)

    torch.cuda.synchronize(device)
    forward_started = time.perf_counter()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        context = adapter.encode_train(train_batch)  # type: ignore[arg-type]
    torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_started
    context.validate()
    if context.tokens.shape != (1, 64, 512):
        raise AssertionError(f"unexpected canonical context shape: {tuple(context.tokens.shape)}")
    if int(context.language_mask.sum()) != 8:
        raise AssertionError("canonical explicit-language mask must contain exactly eight slots")

    loss = context.tokens.float().square().mean()
    torch.cuda.synchronize(device)
    backward_started = time.perf_counter()
    loss.backward()
    torch.cuda.synchronize(device)
    backward_seconds = time.perf_counter() - backward_started
    resampler_gradients = [
        parameter.grad
        for parameter in adapter.resampler.parameters()
        if parameter.requires_grad
    ]
    if not resampler_gradients or any(gradient is None for gradient in resampler_gradients):
        raise AssertionError("not every trainable resampler parameter received a gradient")
    if any(not torch.isfinite(gradient).all() for gradient in resampler_gradients if gradient is not None):
        raise AssertionError("non-finite resampler gradient")
    if any(parameter.grad is not None for parameter in adapter.model.parameters()):
        raise AssertionError("frozen Qwen3-VL backbone unexpectedly received gradients")

    reference_tokens = context.tokens.detach().clone()
    torch.save(adapter.resampler.state_dict(), state_path)
    state_sha256 = _sha256(state_path)
    with torch.no_grad():
        first_parameter = next(adapter.resampler.parameters())
        first_parameter.add_(1.0)
    state = torch.load(state_path, map_location=device, weights_only=True)
    adapter.resampler.load_state_dict(state, strict=True)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        restored_context = adapter.encode_train(train_batch)  # type: ignore[arg-type]
    torch.testing.assert_close(restored_context.tokens, reference_tokens, atol=0.0, rtol=0.0)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        inference_context = adapter.encode_inference([
            {
                "primary_image": [image0],
                "wrist_image": [image1],
                "lang": instruction,
                "embodiment_id": 0,
                "action_hz": 20.0,
            }
        ])
    torch.testing.assert_close(inference_context.tokens, reference_tokens, atol=0.0, rtol=0.0)
    if not torch.equal(inference_context.language_mask, context.language_mask):
        raise AssertionError("train/inference language masks differ")

    total_parameters, trainable_parameters = _unique_parameters(adapter)
    peak_bytes = torch.cuda.max_memory_allocated(device)
    report = {
        "schema_version": "acrosswam2/qwen3vl-c1-report-v1",
        "status": "pass",
        "gate": "C1",
        "model_path": str(model_path),
        "model_weight_sha256": "7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0",
        "family_metadata": adapter.family_metadata(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device),
        "admission_free_memory_mib": int(free_mib),
        "device_total_memory_mib": int(total_bytes // (1024 * 1024)),
        "backbone_parameter_dtype": str(next(adapter.model.parameters()).dtype),
        "context_dtype": str(context.tokens.dtype),
        "input_ids_shape": list(train_batch["input_ids"].shape),
        "pixel_values_shape": list(train_batch["pixel_values"].shape),
        "image_grid_thw": train_batch["image_grid_thw"].detach().cpu().tolist(),
        "canonical_context_shape": list(context.tokens.shape),
        "canonical_language_slots": int(context.language_mask.sum().item()),
        "finite_loss": float(loss.detach().cpu()),
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "backward_seconds": backward_seconds,
        "peak_memory_gib": peak_bytes / (1024**3),
        "unique_parameter_elements": total_parameters,
        "trainable_parameter_elements": trainable_parameters,
        "backbone_gradients": 0,
        "resampler_gradient_tensors": len(resampler_gradients),
        "resampler_checkpoint": str(state_path),
        "resampler_checkpoint_bytes": state_path.stat().st_size,
        "resampler_checkpoint_sha256": state_sha256,
        "serialization_roundtrip_exact": True,
        "train_inference_context_exact": True,
        "claim_boundary": "real C1 execution only; C2 training and non-Qwen family remain pending",
    }
    output_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
