#!/usr/bin/env python3
"""Derive immutable GPU567 seed-1/2 configs from the completed seed-0 cohort."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from omegaconf import OmegaConf


ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = ROOT / "starVLA/config/training"
ARMS = ("e1", "e2d", "e2r", "e2w")
BASE_GROUP = "libero_qwen35_fullft_bs96_25k_gpu567_s0_v1"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(seed: int, *, write: bool) -> dict:
    if seed not in (1, 2):
        raise ValueError("this registered continuation covers only seeds 1 and 2")
    configs = {}
    for arm in ARMS:
        source = CONFIG_DIR / f"acrosswam2_libero_{arm}_mature_gpu567_s0.yaml"
        cfg = OmegaConf.load(source)
        old_run_id = f"acrosswam2_libero_{arm}_mature_gpu567_s0"
        old_experiment = f"{arm.upper()}-MATURE-3GPU-S0"
        if cfg.run_id != old_run_id or cfg.seed != 0:
            raise ValueError(f"unexpected seed-0 identity in {source}")
        if cfg.framework.acrosswam2.comparison_group != BASE_GROUP:
            raise ValueError(f"unexpected comparison group in {source}")
        if cfg.framework.acrosswam2.experiment_id != old_experiment:
            raise ValueError(f"unexpected experiment ID in {source}")
        if cfg.datasets.vla_data.per_device_batch_size != 32 or cfg.trainer.max_train_steps != 25000:
            raise ValueError(f"seed-0 training contract changed in {source}")
        cfg.run_id = f"acrosswam2_libero_{arm}_mature_gpu567_s{seed}"
        cfg.seed = seed
        cfg.framework.acrosswam2.experiment_id = f"{arm.upper()}-MATURE-3GPU-S{seed}"
        cfg.framework.acrosswam2.comparison_group = f"libero_qwen35_fullft_bs96_25k_gpu567_s{seed}_v1"
        target = CONFIG_DIR / f"acrosswam2_libero_{arm}_mature_gpu567_s{seed}.yaml"
        if target.exists():
            current = OmegaConf.load(target)
            if OmegaConf.to_container(current, resolve=True) != OmegaConf.to_container(cfg, resolve=True):
                raise ValueError(f"existing config differs from registered derivation: {target}")
        elif write:
            OmegaConf.save(cfg, target)
        configs[arm] = {
            "source": str(source.relative_to(ROOT)),
            "source_sha256": sha256(source),
            "config": str(target.relative_to(ROOT)),
            "sha256": sha256(target) if target.is_file() else None,
            "run_id": cfg.run_id,
            "experiment_id": cfg.framework.acrosswam2.experiment_id,
            "world_mode": cfg.framework.acrosswam2.world.mode,
        }
    return {
        "schema_version": "acrosswam2-training-queue/1.1",
        "cohort": f"libero_qwen35_fullft_bs96_25k_gpu567_s{seed}_v1",
        "gpu_ids": [5, 6, 7],
        "world_size": 3,
        "per_device_batch": 32,
        "effective_batch": 96,
        "seed": seed,
        "updates": 25000,
        "data_manifest": "manifests/libero_task_stratified_seed2026.json",
        "comparison_to_seed0": "same recipe/resource mode; distinct training initialization and sampler seed; no checkpoint inheritance",
        "order": list(ARMS),
        "configs": configs,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write configs and manifests; otherwise dry-run")
    args = parser.parse_args()
    for seed in (1, 2):
        manifest = prepare(seed, write=args.write)
        path = ROOT / f"manifests/e2_mature_gpu567_s{seed}_queue.json"
        if args.write:
            path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps({"seed": seed, "manifest": str(path), "written": args.write}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
