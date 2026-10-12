#!/usr/bin/env python3
"""10/2 Qwen3-VL transfer smoke analysis: freeze audit and representation alignment.

Context tokens (adapter output, [B,64,512]) are extracted on identical LIBERO
validation batches for the Qwen3.5 E1 source model and the three Qwen3-VL
transfer arms; linear CKA is reported on per-sample mean-pooled tokens and on
flattened slot tokens. Diagnostic only: 200-step single-seed smokes.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from accelerate import PartialState  # noqa: E402

from starVLA.dataloader import build_dataloaders  # noqa: E402
from starVLA.model.framework import build_framework  # noqa: E402

RUNS = ROOT / "results/acrosswam2"
SOURCE = RUNS / "e1_a10040_s0+acrosswam2_libero_e1_a10040_s0"
ARMS = {arm: RUNS / f"qwen3vl_transfer_{arm}_s0+acrosswam2_libero_qwen3vl_transfer_{arm}_s0" for arm in ("new", "reuse", "adapter")}
CORE_INIT = RUNS / "transfer_init/qwen35_e1_a10040_s0_core_only.pt"


def linear_cka(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.double() - x.double().mean(0, keepdim=True)
    y = y.double() - y.double().mean(0, keepdim=True)
    hsic = (x.T @ y).norm() ** 2
    return float(hsic / ((x.T @ x).norm() * (y.T @ y).norm()))


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: to_device(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(v, device) for v in value)
    return value


def contexts(run: Path, batches, device: str) -> tuple[torch.Tensor, dict]:
    cfg = OmegaConf.load(run / "config.yaml")
    model = build_framework(cfg)
    model.load_state_dict(torch.load(run / "final_model/pytorch_model.pt", map_location="cpu", weights_only=True), strict=True)
    model.to(device).eval()
    tokens = []
    with torch.no_grad():
        for batch in batches:
            tokens.append(model.policy_backend.adapter.encode_train(to_device(batch, device)).tokens.float().cpu())
    state = {k: v.detach().cpu() for k, v in model.state_dict().items() if not k.startswith("policy_backend.adapter.model.")}
    del model
    torch.cuda.empty_cache()
    return torch.cat(tokens), state


def val_batches(run: Path, count: int) -> list:
    cfg = OmegaConf.load(run / "config.yaml")
    data = cfg.datasets.vla_data
    data.per_device_batch_size, data.num_workers, data.val_num_workers = 8, 0, 0
    cfg.output_dir = tempfile.mkdtemp(prefix="transfer_analysis_")
    _, val_loader = build_dataloaders(cfg)
    iterator = iter(val_loader)
    return [next(iterator) for _ in range(count)]


def drift(state: dict, init: dict, prefix: str) -> dict:
    keys = [k for k in init if k.startswith(prefix) and k in state and state[k].shape == init[k].shape]
    skipped = [k for k in init if k.startswith(prefix) and k in state and state[k].shape != init[k].shape]
    changed = [k for k in keys if not torch.equal(state[k], init[k])]
    num = sum(float((state[k].float() - init[k].float()).norm() ** 2) for k in keys) ** 0.5
    den = sum(float(init[k].float().norm() ** 2) for k in keys) ** 0.5
    return {"tensors": len(keys), "changed": len(changed), "relative_l2_change": num / max(den, 1e-12),
            "shape_mismatched_not_transferred": skipped}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batches", type=int, default=16)
    parser.add_argument("--output", type=Path, default=RUNS / "qwen3vl_transfer_analysis_20261007.json")
    args = parser.parse_args()
    PartialState()
    batches = val_batches(ARMS["new"], args.batches)
    source_batches = val_batches(SOURCE, args.batches)
    for a, b in zip(batches, source_batches):
        if not (torch.equal(a["actions"], b["actions"]) and torch.equal(a["state"], b["state"])):
            raise RuntimeError("Qwen3.5 and Qwen3-VL validation loaders yield different samples")

    source_tokens, _ = contexts(SOURCE, source_batches, args.device)
    init = torch.load(CORE_INIT, map_location="cpu", weights_only=True)
    report = {"samples": int(source_tokens.shape[0]), "arms": {}}
    arm_tokens = {}
    for arm, run in ARMS.items():
        tokens, state = contexts(run, batches, args.device)
        arm_tokens[arm] = tokens
        summary = [json.loads(line) for line in (run / "summary.jsonl").read_text().splitlines()]
        best = [row for row in summary if row["checkpoint_kind"] == "best"][-1]
        report["arms"][arm] = {
            "val_action_mse_step200": best["metrics"]["val/action_mse"],
            "val_action_l1_step200": best["metrics"]["val/action_l1"],
            "cka_vs_qwen35_e1_mean_pooled": linear_cka(tokens.mean(1), source_tokens.mean(1)),
            "cka_vs_qwen35_e1_slot_flattened": linear_cka(tokens.flatten(1), source_tokens.flatten(1)),
            "drift_from_qwen35_core": {
                "action_expert": drift(state, init, "policy_backend.action_expert."),
                "fusion": drift(state, init, "policy_backend.fusion."),
                "resampler": drift(state, init, "policy_backend.adapter.resampler."),
            },
        }
    report["cka_between_arms_mean_pooled"] = {
        f"{a}-{b}": linear_cka(arm_tokens[a].mean(1), arm_tokens[b].mean(1))
        for i, a in enumerate(ARMS) for b in list(ARMS)[i + 1:]
    }
    adapter_drift = report["arms"]["adapter"]["drift_from_qwen35_core"]
    report["gates"] = {
        "adapter_only_core_frozen": adapter_drift["action_expert"]["changed"] == 0 and adapter_drift["fusion"]["changed"] == 0,
        "adapter_only_resampler_trained": adapter_drift["resampler"]["changed"] > 0,
        "reuse_core_trained": report["arms"]["reuse"]["drift_from_qwen35_core"]["action_expert"]["changed"] > 0,
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if all(report["gates"].values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
