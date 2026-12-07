#!/usr/bin/env python3
"""Cache Wan2.2 UMT5 contexts without evaluating the whole prompt map at once.

The pinned cache utility evaluates every prompt in one UMT5 forward pass.  A
large per-clip vocabulary then makes attention activations exceed a 40 GiB
A100 even though the resulting contexts are small.  This helper keeps the
same encoder, checkpoint, tensor dtype, and safetensors metadata contract but
encodes prompts in bounded batches.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file


def load_prompts(path: Path) -> dict[str, str]:
    prompts = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(prompts, dict) or not prompts:
        raise SystemExit("--prompts must be a non-empty JSON object")
    prompts = {str(key): str(value) for key, value in prompts.items()}
    prompts.setdefault("null", "")
    if any(not key.replace("_", "").isalnum() for key in prompts):
        raise SystemExit("prompt keys may contain only letters, digits, and underscores")
    return dict(sorted(prompts.items()))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--wan-code", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")

    prompts = load_prompts(args.prompts)
    sys.path.insert(0, os.fspath(args.wan_code.resolve()))
    from wan.modules.t5 import T5EncoderModel  # noqa: PLC0415

    device = torch.device(args.device)
    encoder = T5EncoderModel(
        text_len=512,
        dtype=torch.bfloat16,
        device=device,
        checkpoint_path=os.fspath(args.checkpoint_dir / "models_t5_umt5-xxl-enc-bf16.pth"),
        tokenizer_path=os.fspath(args.checkpoint_dir / "google/umt5-xxl"),
    )

    keys = list(prompts)
    tensors: dict[str, torch.Tensor] = {}
    with torch.inference_mode():
        for start in range(0, len(keys), args.batch_size):
            batch_keys = keys[start : start + args.batch_size]
            batch_contexts = encoder([prompts[key] for key in batch_keys], device)
            for key, tensor in zip(batch_keys, batch_contexts):
                tensors[key] = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
            del batch_contexts
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(
                json.dumps(
                    {"completed": min(start + len(batch_keys), len(keys)), "total": len(keys)},
                    sort_keys=True,
                ),
                flush=True,
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    save_file(
        tensors,
        temporary,
        metadata={
            "schema_version": "vam2-wan22-text-context-v1",
            "prompts": json.dumps(prompts, ensure_ascii=False, sort_keys=True),
        },
    )
    os.replace(temporary, args.output)
    print(
        json.dumps(
            {
                "output": os.fspath(args.output),
                "keys": keys,
                "shapes": {key: list(value.shape) for key, value in tensors.items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
