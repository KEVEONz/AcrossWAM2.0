#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.model.framework.acrosswam2.action_head import ParallelL1ActionExpert
from starVLA.model.framework.acrosswam2.adapters.qwen35 import Qwen35PolicyAdapter
from starVLA.model.framework.acrosswam2.config import ContextConfig
from starVLA.model.framework.acrosswam2.types import ActionCondition


def main() -> None:
    parser = argparse.ArgumentParser(description="Real Qwen3.5 → PolicyContext GPU smoke.")
    parser.add_argument("--model-path", default="/9950backfile/zhangyafei/Qwen3.5-0.8B")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--context-tokens", type=int, default=16)
    parser.add_argument("--output", type=Path, default=ROOT / "results/acrosswam2/e0_qwen35_gpu_smoke.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; run this smoke in the host GPU environment")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)

    start = time.perf_counter()
    adapter = Qwen35PolicyAdapter(
        args.model_path,
        ContextConfig(num_tokens=args.context_tokens, num_layers=1),
        freeze_vision=True,
        freeze_text=True,
        gradient_checkpointing=False,
    ).to(device)
    adapter.set_trainable_policy("adapter-only")
    load_seconds = time.perf_counter() - start

    generator = np.random.default_rng(20260910)
    image = Image.fromarray(
        generator.integers(0, 256, (args.image_size, args.image_size, 3), dtype=np.uint8)
    )
    messages = [[{
        "role": "user",
        "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": "fold the towel"},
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
    batch = {key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in encoded.items()}

    forward_start = time.perf_counter()
    context = adapter.encode_train(batch)  # type: ignore[arg-type]
    torch.cuda.synchronize(device)
    forward_seconds = time.perf_counter() - forward_start
    context.validate()

    condition = ActionCondition(
        tokens=context.tokens,
        valid_mask=context.valid_mask,
        world_gate=torch.zeros((), device=device, dtype=context.tokens.dtype),
    )
    head = ParallelL1ActionExpert(
        action_dim=4,
        state_dim=5,
        horizon=3,
        depth=1,
        num_heads=8,
    ).to(device=device, dtype=context.tokens.dtype)
    loss_output = head.compute_loss(
        condition,
        torch.zeros(1, 5, device=device, dtype=context.tokens.dtype),
        torch.ones(1, 5, device=device, dtype=torch.bool),
        torch.zeros(1, 3, 4, device=device, dtype=context.tokens.dtype),
        torch.ones(1, 3, 4, device=device, dtype=torch.bool),
        torch.zeros(1, device=device, dtype=torch.long),
        torch.full((1,), 20.0, device=device, dtype=context.tokens.dtype),
    )
    loss_output["action_loss"].backward()
    torch.cuda.synchronize(device)

    result = {
        "schema_version": "acrosswam2-qwen35-smoke/1.0",
        "status": "pass",
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "model_path": str(args.model_path),
        "native_hidden_size": adapter.native_hidden_size(),
        "policy_context_shape": list(context.tokens.shape),
        "policy_context_dtype": str(context.tokens.dtype),
        "language_queries": int(context.language_mask.sum().item()),
        "load_seconds": load_seconds,
        "forward_seconds": forward_seconds,
        "peak_memory_gib": torch.cuda.max_memory_allocated(device) / (1024**3),
        "action_loss": float(loss_output["action_loss"].detach().float().cpu()),
        "trainable_adapter_parameters": sum(p.numel() for p in adapter.parameters() if p.requires_grad),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
