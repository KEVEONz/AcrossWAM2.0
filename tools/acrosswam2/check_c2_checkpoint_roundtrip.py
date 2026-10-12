#!/usr/bin/env python3
"""Qwen3-VL C2 checkpoint round-trip and resume audit.

1. ``final_model/pytorch_model.pt`` strictly loads into a freshly built framework
   and equals the accelerate training checkpoint tensor-for-tensor.
2. Save -> reload into a second fresh framework is bit-exact, and both copies
   give identical forward losses on fixed validation batches.
3. The resumed run (step 201) changes only trainable tensors relative to step
   200; frozen VLM tensors stay bit-identical.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from accelerate import PartialState  # noqa: E402

from starVLA.dataloader import build_dataloaders  # noqa: E402
from starVLA.model.framework import build_framework  # noqa: E402

RUNS = ROOT / "results/acrosswam2"
DDP = RUNS / "qwen3vl_c2_ddp200_s0+acrosswam2_libero_qwen3vl_c2_s0"
RESUME = RUNS / "qwen3vl_c2_resume201_s0+acrosswam2_libero_qwen3vl_c2_s0"


def compare(a: dict, b: dict) -> dict:
    common = sorted(set(a) & set(b))
    diffs = {k: float((a[k].float() - b[k].float()).abs().max()) for k in common}
    return {
        "only_left": sorted(set(a) - set(b))[:10],
        "only_right": sorted(set(b) - set(a))[:10],
        "common": len(common),
        "nonzero_diff": sum(1 for v in diffs.values() if v != 0.0),
        "max_abs_diff": max(diffs.values()) if diffs else None,
        "changed_keys": [k for k, v in diffs.items() if v != 0.0],
    }


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(v, device) for v in value)
    return value


def losses(model, batches) -> list[dict]:
    model.eval()
    device = next(model.parameters()).device
    out = []
    with torch.no_grad():
        for batch in batches:
            result = model.forward(to_device(batch, device))
            out.append({k: float(v) for k, v in result.items() if torch.is_tensor(v) and v.numel() == 1})
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=DDP / "c2_roundtrip_report.json")
    args = parser.parse_args()
    PartialState(cpu=args.device == "cpu")
    cfg = OmegaConf.load(DDP / "config.yaml")
    cfg.datasets.vla_data.per_device_batch_size, cfg.datasets.vla_data.num_workers = 2, 0
    cfg.datasets.vla_data.val_num_workers = 0
    cfg.output_dir = tempfile.mkdtemp(prefix="c2_roundtrip_")
    _, val_loader = build_dataloaders(cfg)
    iterator = iter(val_loader)
    batches = [next(iterator) for _ in range(2)]

    final = torch.load(DDP / "final_model/pytorch_model.pt", map_location="cpu", weights_only=True)
    accel = load_file(str(DDP / "checkpoints/final_step_200/model.safetensors"))
    report = {"final_model_vs_accelerate_checkpoint": compare(final, accel)}
    tied = {"policy_backend.adapter.model.lm_head.weight": "policy_backend.adapter.model.model.language_model.embed_tokens.weight"}
    report["safetensors_deduplicated_tied_aliases"] = {
        alias: {"tied_to": target, "bit_equal": bool(torch.equal(final[alias], final[target]))}
        for alias, target in tied.items() if alias in final and alias not in accel
    }

    model_a = build_framework(cfg)
    model_a.load_state_dict(final, strict=True)
    model_a.to(args.device)
    with tempfile.TemporaryDirectory() as tmp:
        model_a.save_pretrained(tmp)
        resaved = torch.load(Path(tmp) / "pytorch_model.pt", map_location="cpu", weights_only=True)
    report["save_reload_state"] = compare(final, resaved)
    report["save_reload_state"].pop("changed_keys")
    model_b = build_framework(cfg)
    model_b.load_state_dict(resaved, strict=True)
    model_b.to(args.device)
    loss_a, loss_b = losses(model_a, batches), losses(model_b, batches)
    report["forward_losses_original"] = loss_a
    report["forward_losses_reloaded"] = loss_b
    report["forward_bit_exact"] = loss_a == loss_b

    resumed = torch.load(RESUME / "final_model/pytorch_model.pt", map_location="cpu", weights_only=True)
    step = compare(final, resumed)
    trainable = {n for n, p in model_a.named_parameters() if p.requires_grad}
    changed = set(step.pop("changed_keys"))
    report["resume_201_vs_200"] = {
        **step,
        "changed_trainable": len(changed & trainable),
        "changed_frozen_or_buffer": sorted(changed - trainable)[:10],
        "trainable_tensors": len(trainable),
        "frozen_vlm_unchanged": not any(k.startswith("policy_backend.adapter.model.") for k in changed),
    }
    report["resume_trainer_state"] = json.loads((RESUME / "checkpoints/final_step_201/trainer_state.json").read_text())
    report["gates"] = {
        "final_model_equals_training_checkpoint": report["final_model_vs_accelerate_checkpoint"]["nonzero_diff"] == 0
        and not report["final_model_vs_accelerate_checkpoint"]["only_right"]
        and set(report["final_model_vs_accelerate_checkpoint"]["only_left"])
        == {k for k, v in report["safetensors_deduplicated_tied_aliases"].items() if v["bit_equal"]},
        "save_reload_bit_exact": report["save_reload_state"]["nonzero_diff"] == 0,
        "forward_bit_exact": report["forward_bit_exact"],
        "resume_updates_only_trainable": report["resume_201_vs_200"]["frozen_vlm_unchanged"]
        and not report["resume_201_vs_200"]["changed_frozen_or_buffer"]
        and report["resume_201_vs_200"]["changed_trainable"] > 0,
    }
    report["final_model_vs_accelerate_checkpoint"].pop("changed_keys")
    args.output.write_text(json.dumps(report, indent=2, default=str) + "\n")
    print(json.dumps(report["gates"], indent=2))
    return 0 if all(report["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
