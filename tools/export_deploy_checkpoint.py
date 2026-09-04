#!/usr/bin/env python3
"""Export a deployment-slimmed LaWAM checkpoint.

Two independent reductions are applied:

1. Training-only LAM submodules are dropped from both the checkpoint and the
   rebuilt model (via `framework.action_model.lam_inference_only`). These never
   run on the `predict_action` path:
     - `lam.encoder`       frozen latent-action teacher, feeds `loss_distill`
     - `lam.vq`            quantizer for that same teacher
     - `lam.state_decoder` proprioceptive state head, unreachable from the policy
   `lam.decoder` is deliberately kept: it produces the 256-token future-vision
   conditioning `h_t1_pred` that the flow head consumes at inference.

2. Alias keys are de-duplicated. `LaWAMFramework` registers the flow head and the
   VLM twice (`policy_action_head` is `policy_backend.flow`, and the VLM adapter
   holds the same VLM object), so `state_dict()` serializes those tensors twice.
   Dropping the alias copies shrinks the file without changing the loaded model,
   because both names resolve to the same module object.

Reduction 1 lowers the live parameter count; reduction 2 only lowers file size.

Usage:
    python tools/export_deploy_checkpoint.py \
        --src-ckpt results/Checkpoints/robotwin/<run>/final_model/pytorch_model.pt \
        --out-dir  results/Checkpoints/deploy/<run>_slim
"""
from __future__ import annotations

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path

import torch
import yaml

# Prefixes inside `policy_backend` that only training losses ever touch.
TRAINING_ONLY_PREFIXES = (
    "policy_backend.lam.encoder.",
    "policy_backend.lam.state_decoder.",
    "policy_backend.lam.vq.",
)

# Duplicate registrations of modules that already appear under `policy_backend`.
ALIAS_PREFIXES = (
    "policy_action_head.",
    "policy_vlm_adapter.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--src-ckpt",
        required=True,
        help="Source pytorch_model.pt; its run dir (two levels up) must hold config.yaml + dataset_statistics.json.",
    )
    parser.add_argument("--out-dir", required=True, help="Destination run dir to create.")
    parser.add_argument(
        "--keep-aliases",
        action="store_true",
        help="Keep the duplicated alias tensors (larger file, identical model).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Rebuild the exported model and report its live parameter count.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Allow writing into an existing --out-dir.")
    return parser.parse_args()


def summarize(state_dict: dict[str, torch.Tensor]) -> tuple[Counter, int]:
    buckets: Counter = Counter()
    for key, value in state_dict.items():
        if not hasattr(value, "numel"):
            continue
        n = value.numel()
        if key.startswith("policy_backend.vlm."):
            buckets["policy_backend.vlm"] += n
        elif key.startswith("policy_backend.lam."):
            buckets["policy_backend.lam." + key.split(".")[2]] += n
        elif key.startswith("policy_backend.flow."):
            buckets["policy_backend.flow"] += n
        elif key.startswith("policy_backend."):
            buckets["policy_backend.<other>"] += n
        else:
            buckets["alias:" + key.split(".")[0]] += n
    return buckets, sum(buckets.values())


def slim_config(config: dict) -> dict:
    action_model = config.setdefault("framework", {}).setdefault("action_model", {})
    action_model["lam_inference_only"] = True
    # loss_distill needs the teacher we just dropped; refuse to leave it on so the
    # exported config cannot be accidentally reused for training.
    action_model["enable_loss_distill"] = False
    return config


def main() -> int:
    args = parse_args()
    src_ckpt = Path(args.src_ckpt).resolve()
    if not src_ckpt.is_file():
        raise FileNotFoundError(f"source checkpoint not found: {src_ckpt}")

    src_run_dir = src_ckpt.parents[1]
    src_config = src_run_dir / "config.yaml"
    src_stats = src_run_dir / "dataset_statistics.json"
    for path in (src_config, src_stats):
        if not path.is_file():
            raise FileNotFoundError(f"missing `{path.name}` next to the checkpoint: {path}")

    out_dir = Path(args.out_dir).resolve()
    if out_dir.exists() and not args.overwrite:
        raise FileExistsError(f"--out-dir already exists (pass --overwrite): {out_dir}")
    (out_dir / src_ckpt.parent.name).mkdir(parents=True, exist_ok=True)

    print(f"[export] loading {src_ckpt}")
    state_dict = torch.load(src_ckpt, map_location="cpu", mmap=True)

    before_buckets, before_total = summarize(state_dict)

    drop_prefixes = list(TRAINING_ONLY_PREFIXES)
    if not args.keep_aliases:
        drop_prefixes += list(ALIAS_PREFIXES)

    kept: dict[str, torch.Tensor] = {}
    dropped_counts: Counter = Counter()
    for key, value in state_dict.items():
        matched = next((p for p in drop_prefixes if key.startswith(p)), None)
        if matched is None:
            # Clone out of the mmap so torch.save writes real storage.
            kept[key] = value.clone() if hasattr(value, "clone") else value
        else:
            dropped_counts[matched] += value.numel() if hasattr(value, "numel") else 0

    after_buckets, after_total = summarize(kept)

    def fmt(n: int) -> str:
        return f"{n / 1e6:10.1f}M"

    print("\n[export] parameter accounting")
    print(f"  {'component':40} {'before':>12} {'after':>12}")
    for name in sorted(set(before_buckets) | set(after_buckets)):
        print(f"  {name:40} {fmt(before_buckets.get(name, 0))} {fmt(after_buckets.get(name, 0))}")
    print(f"  {'TOTAL (serialized tensors)':40} {fmt(before_total)} {fmt(after_total)}")

    print("\n[export] dropped by prefix")
    for prefix in drop_prefixes:
        tag = "training-only" if prefix in TRAINING_ONLY_PREFIXES else "duplicate alias"
        print(f"  {prefix:42} {fmt(dropped_counts.get(prefix, 0))}  ({tag})")

    live_saved = sum(dropped_counts.get(p, 0) for p in TRAINING_ONLY_PREFIXES)
    print(f"\n[export] live parameter reduction: {fmt(live_saved)}")

    out_ckpt = out_dir / src_ckpt.parent.name / src_ckpt.name
    print(f"[export] writing {out_ckpt}")
    torch.save(kept, out_ckpt)

    with open(src_config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config = slim_config(config)
    with open(out_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    shutil.copy2(src_stats, out_dir / "dataset_statistics.json")
    if (src_run_dir / "config.json").is_file():
        shutil.copy2(src_run_dir / "config.json", out_dir / "config.json")

    manifest = {
        "source_checkpoint": str(src_ckpt),
        "dropped_training_only_prefixes": list(TRAINING_ONLY_PREFIXES),
        "dropped_alias_prefixes": [] if args.keep_aliases else list(ALIAS_PREFIXES),
        "serialized_params_before": before_total,
        "serialized_params_after": after_total,
        "live_param_reduction": live_saved,
        "src_file_bytes": src_ckpt.stat().st_size,
        "out_file_bytes": out_ckpt.stat().st_size,
    }
    with open(out_dir / "export_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(
        f"[export] file size {src_ckpt.stat().st_size / 2**30:.2f} GiB "
        f"-> {out_ckpt.stat().st_size / 2**30:.2f} GiB"
    )

    if args.verify:
        verify_live_params(out_ckpt, src_ckpt)

    print(f"\n[export] done: {out_dir}")
    return 0


def verify_live_params(out_ckpt: Path, src_ckpt: Path) -> None:
    """Build both models and compare live parameter counts."""
    import sys

    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from starVLA.model.framework.base_framework import baseframework

    print("\n[verify] building slimmed model ...")
    slim = baseframework.from_pretrained(str(out_ckpt))
    slim_n = sum(p.numel() for p in slim.parameters())
    print(f"[verify] slimmed live params : {slim_n / 1e6:.1f}M")
    del slim

    print("[verify] building source model ...")
    full = baseframework.from_pretrained(str(src_ckpt))
    full_n = sum(p.numel() for p in full.parameters())
    print(f"[verify] source  live params : {full_n / 1e6:.1f}M")
    print(f"[verify] reduction           : {(full_n - slim_n) / 1e6:.1f}M "
          f"({100.0 * (full_n - slim_n) / max(1, full_n):.1f}%)")


if __name__ == "__main__":
    raise SystemExit(main())
