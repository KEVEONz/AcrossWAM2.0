#!/usr/bin/env python3
"""Count unique stored policy tensors from frozen seed-0 validation-best states.

Safetensors stores a tied weight only once. This is a parameter/byte audit, not
an empirical latency or memory benchmark. The WAM1 reference is a separately
verified local CPU load-smoke and is labelled as such.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from safetensors import safe_open


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("e1", "e2d", "e2r", "e2w")
BUDGET = 1_200_000_000


def group_name(key: str) -> str:
    if key.startswith("policy_backend.adapter.model."):
        return "vlm_backbone"
    if key.startswith("policy_backend.adapter."):
        return "vlm_adapter"
    for name in ("action_expert", "world", "fusion"):
        if key.startswith(f"policy_backend.{name}."):
            return name
    raise ValueError(f"unexpected parameter key outside deployment policy: {key}")


def audit_arm(arm: str) -> dict:
    run = ROOT / f"results/acrosswam2/{arm}_mature_gpu567_s0+acrosswam2_libero_{arm}_mature_gpu567_s0"
    pointer = json.loads((run / "checkpoints/best_checkpoint.json").read_text())
    checkpoint = Path(pointer["checkpoint_path"]).resolve()
    if not checkpoint.is_relative_to(run.resolve()):
        raise ValueError(f"best pointer escapes run: {arm}")
    if not (checkpoint / "checkpoint_complete.json").is_file():
        raise ValueError(f"best checkpoint incomplete: {arm}")
    source = checkpoint / "model.safetensors"
    if not source.is_file():
        raise FileNotFoundError(source)
    deploy_manifest_path = ROOT / f"results/deploy/{arm}_mature_gpu567_s0_best/export_manifest.json"
    deploy_manifest = json.loads(deploy_manifest_path.read_text())
    if deploy_manifest.get("status") != "PASS" or Path(deploy_manifest["source_checkpoint"]).resolve() != source:
        raise ValueError(f"validation-best export identity mismatch: {arm}")

    counts: dict[str, int] = {}
    tensor_count = 0
    with safe_open(str(source), framework="pt", device="cpu") as state:
        for key in state.keys():
            group = group_name(key)
            numel = math.prod(state.get_slice(key).get_shape())
            counts[group] = counts.get(group, 0) + numel
            tensor_count += 1
    total = sum(counts.values())
    return {
        "run_dir": str(run),
        "source_checkpoint": str(source),
        "source_sha256_recorded_by_export": deploy_manifest["source_sha256"],
        "source_hash_recomputed_now": False,
        "best_step": pointer["step"],
        "best_val_action_mse": pointer["metric"],
        "tensor_count": tensor_count,
        "unique_stored_parameters": total,
        "by_module": counts,
        "source_checkpoint_bytes": source.stat().st_size,
        "deploy_checkpoint_bytes": Path(deploy_manifest["output_checkpoint"]).stat().st_size,
        "under_1p2b_budget": total <= BUDGET,
    }


def build_report() -> dict:
    wam1_path = ROOT / "docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json"
    wam1 = json.loads(wam1_path.read_text())
    if wam1.get("status") != "PASS" or int(wam1.get("unique_parameters", 0)) <= 0:
        raise ValueError("WAM1 local unique-parameter reference is not verified")
    baseline = int(wam1["unique_parameters"])
    arms = {arm: audit_arm(arm) for arm in ARMS}
    for row in arms.values():
        row["reduction_vs_wam1_slim_unique_parameters"] = 1 - row["unique_stored_parameters"] / baseline
    if arms["e2d"]["unique_stored_parameters"] != arms["e2r"]["unique_stored_parameters"]:
        raise ValueError("Direct/Residual parameter counts differ")
    return {
        "schema_version": "acrosswam2-s0-parameter-audit/1.0",
        "status": "PASS" if all(row["under_1p2b_budget"] for row in arms.values()) else "BUDGET_FAIL",
        "measurement": "unique safetensors tensor elements at validation-best; no runtime latency/peak-memory claim",
        "budget_unique_parameters": BUDGET,
        "wam1_slim_reference": {
            "source": str(wam1_path),
            "unique_parameters": baseline,
            "evidence": "local CPU load-smoke, different checkpoint family; parameter-only comparison",
        },
        "arms": arms,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build_report()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "unique_parameters": {arm: row["unique_stored_parameters"] for arm, row in report["arms"].items()}},
                     sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
