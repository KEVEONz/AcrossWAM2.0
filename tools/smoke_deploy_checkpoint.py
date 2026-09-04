#!/usr/bin/env python3
"""Load a deployment checkpoint through the production policy loader.

Tensor equivalence proves that export did not change retained values, while
this smoke test proves that the exported checkpoint can still be materialized
by the same loader used by the websocket policy server.  It intentionally does
not run a simulator; use the benchmark launcher for a closed-loop smoke after
this check passes.

Example:
    /path/to/python tools/smoke_deploy_checkpoint.py \
        --ckpt results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


REQUIRED_COMPONENTS = (
    "policy_backend.vlm",
    "policy_backend.lam.decoder",
    "policy_backend.flow",
    "policy_backend.vlm_to_lam",
    "policy_backend.act_query",
    "policy_backend.flow_action_query",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", required=True, help="Path to final_model/pytorch_model.pt.")
    parser.add_argument("--device", default="cpu", help="Load destination; use cuda only on an available GPU.")
    parser.add_argument("--bf16", action="store_true", help="Cast the materialized policy to bfloat16.")
    parser.add_argument("--output-json", help="Optional path for a machine-readable smoke report.")
    return parser.parse_args()


def resolve_attr(root, dotted_path: str):
    value = root
    for part in dotted_path.split("."):
        if not hasattr(value, part):
            return None
        value = getattr(value, part)
    return value


def main() -> int:
    from deployment.model_server.server_policy import build_policy_server_metadata, load_policy_from_checkpoint

    args = parse_args()
    ckpt = Path(args.ckpt)
    if not ckpt.is_file():
        raise FileNotFoundError(f"checkpoint not found: {ckpt}")
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"device={args.device!r} requested but CUDA is unavailable")

    policy = load_policy_from_checkpoint(
        str(ckpt),
        use_bf16=bool(args.bf16),
        device=args.device,
    )
    missing = [path for path in REQUIRED_COMPONENTS if resolve_attr(policy, path) is None]
    if missing:
        raise RuntimeError(f"loaded policy is missing inference components: {missing}")

    unique_params = sum(parameter.numel() for parameter in policy.parameters())
    trainable_params = sum(parameter.numel() for parameter in policy.parameters() if parameter.requires_grad)
    metadata = build_policy_server_metadata(
        policy,
        ckpt_path=ckpt,
        server_type="deploy_checkpoint_smoke",
        env="libero",
        supported_eval_envs=["libero"],
    )
    report = {
        "checkpoint": str(ckpt.resolve()),
        "device": str(args.device),
        "dtype_cast": "bfloat16" if args.bf16 else "config_default",
        "policy_class": policy.__class__.__name__,
        "unique_parameters": unique_params,
        "trainable_parameters": trainable_params,
        "required_components": {path: True for path in REQUIRED_COMPONENTS},
        "server_metadata": metadata,
        "status": "PASS",
    }
    print(json.dumps(report, indent=2))
    if args.output_json:
        output_path = Path(args.output_json)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"wrote {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
