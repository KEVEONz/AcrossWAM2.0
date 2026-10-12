#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import torch
from accelerate import PartialState
from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader import build_dataloaders
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config
from starVLA.model.framework.acrosswam2.types import validate_train_batch


def _tensor_summary(value: torch.Tensor) -> dict[str, Any]:
    result: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    if value.numel() and (value.is_floating_point() or value.dtype in (torch.int32, torch.int64)):
        result["finite"] = bool(torch.isfinite(value).all()) if value.is_floating_point() else True
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Decode and validate one real AcrossWAM2 dataset batch.")
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "starVLA/config/training/acrosswam2_libero_common.yaml",
    )
    parser.add_argument("--output", type=Path, default=ROOT / "results/acrosswam2/e0_dataset_audit.json")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    if args.batch_size <= 0:
        raise ValueError("batch size must be positive")
    PartialState(cpu=True)
    cfg = OmegaConf.load(args.config)
    cfg.output_dir = str(args.output.parent / "dataset_audit_artifacts")
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    cfg.datasets.vla_data.num_workers = 0
    cfg.datasets.vla_data.val_num_workers = 0
    cfg.datasets.vla_data.pin_memory = False
    train_loader, val_loader = build_dataloaders(cfg)
    batch = next(iter(train_loader))
    validate_train_batch(batch)

    info_path = Path(str(cfg.datasets.vla_data.data_root_dir)) / "libero_merged_no_noops_20hz/meta/info.json"
    policy_cfg = AcrossWAM2Config.from_omegaconf(cfg)
    result = {
        "schema_version": "acrosswam2-dataset-audit/1.0",
        "status": "pass",
        "config": str(args.config.resolve()),
        "config_fingerprint": policy_cfg.config_fingerprint(),
        "hf_home": os.environ.get("HF_HOME"),
        "train_samples": len(train_loader.dataset),
        "validation_samples": len(val_loader.dataset) if val_loader is not None else 0,
        "dataset_info_sha256": hashlib.sha256(info_path.read_bytes()).hexdigest(),
        "batch": {key: _tensor_summary(value) for key, value in batch.items() if torch.is_tensor(value)},
        "instructions": list(batch["instructions"]),
        "video_times_s": batch["video_times_s"].tolist(),
        "valid_action_values": int(batch["actions_mask"].sum().item()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
