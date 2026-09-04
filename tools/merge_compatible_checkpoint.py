#!/usr/bin/env python3
"""Overlay selected, shape-compatible donor tensors onto a recipient checkpoint.

The recipient defines the target architecture.  This is important for cross-VLM
migration: all target-only and shape-incompatible tensors retain the recipient
values, while explicitly selected policy modules can be transplanted from a
strong donor checkpoint.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable

import torch


DEFAULT_INCLUDE_PREFIXES = (
    "policy_backend.flow.",
    "policy_action_head.",
    "policy_backend.lam.decoder.",
    "policy_backend.vlm_to_lam.",
)


def merge_state_dicts(
    donor: dict[str, torch.Tensor],
    recipient: dict[str, torch.Tensor],
    include_prefixes: Iterable[str],
) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
    prefixes = tuple(include_prefixes)
    if not prefixes or any(not prefix for prefix in prefixes):
        raise ValueError("include_prefixes must contain non-empty prefixes")

    merged = dict(recipient)
    transferred: list[str] = []
    missing_in_recipient: list[str] = []
    shape_mismatches: list[dict[str, object]] = []
    transferred_numel = 0

    for key, donor_value in donor.items():
        if not key.startswith(prefixes):
            continue
        if key not in recipient:
            missing_in_recipient.append(key)
            continue
        recipient_value = recipient[key]
        if tuple(donor_value.shape) != tuple(recipient_value.shape):
            shape_mismatches.append(
                {
                    "key": key,
                    "donor_shape": list(donor_value.shape),
                    "recipient_shape": list(recipient_value.shape),
                }
            )
            continue
        merged[key] = donor_value
        transferred.append(key)
        transferred_numel += donor_value.numel()

    report: dict[str, object] = {
        "include_prefixes": list(prefixes),
        "donor_tensor_count": len(donor),
        "recipient_tensor_count": len(recipient),
        "transferred_tensor_count": len(transferred),
        "transferred_parameter_count": transferred_numel,
        "missing_in_recipient_count": len(missing_in_recipient),
        "shape_mismatch_count": len(shape_mismatches),
        "transferred_keys": transferred,
        "missing_in_recipient_keys": missing_in_recipient,
        "shape_mismatches": shape_mismatches,
    }
    return merged, report


def load_checkpoint(path: Path) -> dict[str, torch.Tensor]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if not isinstance(checkpoint, dict) or not all(isinstance(key, str) for key in checkpoint):
        raise TypeError(f"expected a string-keyed state dict: {path}")
    return checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--recipient", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--include-prefix",
        action="append",
        dest="include_prefixes",
        default=None,
        help="Prefix to transplant; repeat for multiple prefixes.",
    )
    parser.add_argument("--min-transferred-tensors", type=int, default=1)
    parser.add_argument("--verify", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    donor_path = args.donor.resolve()
    recipient_path = args.recipient.resolve()
    output_path = args.output.resolve()
    report_path = args.report.resolve()
    if output_path in {donor_path, recipient_path}:
        raise ValueError("output must not overwrite donor or recipient")
    if not donor_path.is_file() or not recipient_path.is_file():
        raise FileNotFoundError("donor and recipient checkpoints must both exist")

    prefixes = args.include_prefixes or list(DEFAULT_INCLUDE_PREFIXES)
    donor = load_checkpoint(donor_path)
    recipient = load_checkpoint(recipient_path)
    merged, report = merge_state_dicts(donor, recipient, prefixes)
    transferred_count = int(report["transferred_tensor_count"])
    if transferred_count < args.min_transferred_tensors:
        raise RuntimeError(
            f"only {transferred_count} tensors matched; required {args.min_transferred_tensors}"
        )
    if any(key.startswith("policy_backend.vlm.") for key in report["transferred_keys"]):
        raise RuntimeError("refusing to transplant donor VLM tensors")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + f".tmp.{os.getpid()}")
    try:
        torch.save(merged, temporary_path)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)

    report.update(
        {
            "donor": str(donor_path),
            "recipient": str(recipient_path),
            "output": str(output_path),
            "output_size_bytes": output_path.stat().st_size,
        }
    )

    if args.verify:
        written = load_checkpoint(output_path)
        bad_keys = [
            key
            for key in report["transferred_keys"]
            if key not in written or not torch.equal(written[key], donor[key])
        ]
        if bad_keys:
            raise RuntimeError(f"verification failed for {len(bad_keys)} keys: {bad_keys[:10]}")
        report["verified_transferred_tensor_count"] = transferred_count

    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if not key.endswith("_keys") and key != "shape_mismatches"}, indent=2))


if __name__ == "__main__":
    main()
