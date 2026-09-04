#!/usr/bin/env python3
"""Prove a deployment-slimmed checkpoint is equivalent to its source, tensor by tensor.

A short RoboTwin run cannot establish equivalence: on tasks the baseline already
solves, both arms score 100% and there are no discordant episodes to test. The
claim being made about the slim export is stronger than "similar success rate"
anyway -- it is that the two checkpoints instantiate the same policy. That is a
statement about tensors, so check it directly:

1. every key kept by the export is bitwise identical to the source;
2. every dropped key is either a training-only LAM submodule, or an alias whose
   bytes are reproduced exactly by a key that was kept;
3. nothing the source had is silently missing from both categories.

Passing all three means no inference-reachable value changed, which is a stronger
guarantee than any finite number of evaluation episodes could give.

Usage:
    python tools/verify_deploy_checkpoint.py \
        --src-ckpt results/Checkpoints/robotwin/<run>/final_model/pytorch_model.pt \
        --slim-ckpt results/Checkpoints/deploy/<run>_slim/final_model/pytorch_model.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from export_deploy_checkpoint import ALIAS_PREFIXES, TRAINING_ONLY_PREFIXES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src-ckpt", required=True)
    parser.add_argument("--slim-ckpt", required=True)
    return parser.parse_args()


def alias_target(key: str) -> str | None:
    """Map an alias key to the `policy_backend` key holding the same tensor."""
    if key.startswith("policy_action_head."):
        return "policy_backend.flow." + key[len("policy_action_head."):]
    # The adapter stores the same VLM object under `.model`, so
    # `policy_vlm_adapter.model.<rest>` is `policy_backend.vlm.<rest>`.
    if key.startswith("policy_vlm_adapter.model."):
        return "policy_backend.vlm." + key[len("policy_vlm_adapter.model."):]
    return None


def main() -> int:
    args = parse_args()
    src = torch.load(Path(args.src_ckpt), map_location="cpu", mmap=True)
    slim = torch.load(Path(args.slim_ckpt), map_location="cpu", mmap=True)

    kept_mismatch: list[str] = []
    for key, tensor in slim.items():
        if key not in src:
            kept_mismatch.append(f"{key}: absent from source")
            continue
        ref = src[key]
        if tensor.shape != ref.shape or tensor.dtype != ref.dtype:
            kept_mismatch.append(f"{key}: {tuple(ref.shape)}/{ref.dtype} -> {tuple(tensor.shape)}/{tensor.dtype}")
        elif not torch.equal(tensor, ref):
            kept_mismatch.append(f"{key}: values differ")

    training_only: list[str] = []
    alias_ok: list[str] = []
    alias_bad: list[str] = []
    unexplained: list[str] = []
    for key in src:
        if key in slim:
            continue
        if any(key.startswith(p) for p in TRAINING_ONLY_PREFIXES):
            training_only.append(key)
            continue
        if any(key.startswith(p) for p in ALIAS_PREFIXES):
            target = alias_target(key)
            if target is not None and target in slim and torch.equal(src[key], slim[target]):
                alias_ok.append(key)
            else:
                alias_bad.append(f"{key} -> {target}")
            continue
        unexplained.append(key)

    def total(keys) -> float:
        return sum(src[k].numel() for k in keys if hasattr(src[k], "numel")) / 1e6

    print(f"source keys        : {len(src)}")
    print(f"slim keys          : {len(slim)}")
    print(f"kept bitwise-equal : {len(slim) - len(kept_mismatch)}/{len(slim)}")
    print(f"dropped training-only: {len(training_only)} keys, {total(training_only):.1f}M params")
    print(f"dropped aliases, byte-identical to a kept key: {len(alias_ok)} keys, {total(alias_ok):.1f}M params")

    failures = []
    if kept_mismatch:
        failures.append(f"{len(kept_mismatch)} kept tensors are not identical to the source")
        for line in kept_mismatch[:10]:
            print(f"  MISMATCH {line}")
    if alias_bad:
        failures.append(f"{len(alias_bad)} alias keys have no identical counterpart")
        for line in alias_bad[:10]:
            print(f"  ALIAS-UNBACKED {line}")
    if unexplained:
        failures.append(f"{len(unexplained)} dropped keys fit neither category")
        for line in unexplained[:10]:
            print(f"  UNEXPLAINED {line}")

    if failures:
        print("\nFAIL: " + "; ".join(failures))
        return 1
    print("\nPASS: every inference-reachable tensor is bitwise unchanged; "
          "the export drops only the training-only teacher path and duplicate aliases.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
