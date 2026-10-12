#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config, validate_experiment_contract


DEFAULT_CONFIGS = (
    ROOT / "starVLA/config/training/acrosswam2_libero_common.yaml",
    ROOT / "starVLA/config/training/acrosswam2_libero_no_world.yaml",
    ROOT / "starVLA/config/training/acrosswam2_libero_direct.yaml",
    ROOT / "starVLA/config/training/acrosswam2_libero_residual.yaml",
)


def _source_manifest() -> dict[str, str]:
    files = sorted((ROOT / "starVLA/model/framework/acrosswam2").rglob("*.py"))
    return {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in files
    }


def _fairness_signature(cfg: AcrossWAM2Config) -> dict:
    value = asdict(cfg)
    value.pop("experiment_id", None)
    value.pop("formal_run", None)
    value["world"].pop("mode", None)
    return value


def run(config_paths: list[Path]) -> dict:
    parsed = {}
    for path in config_paths:
        cfg = AcrossWAM2Config.from_omegaconf(OmegaConf.load(path))
        validate_experiment_contract(cfg)
        parsed[path.stem] = cfg

    direct = next((cfg for cfg in parsed.values() if cfg.experiment_id.upper().startswith("E2D")), None)
    residual = next((cfg for cfg in parsed.values() if cfg.experiment_id.upper().startswith("E2R")), None)
    if direct is None or residual is None:
        raise ValueError("smoke requires direct and residual configs")
    direct_signature = _fairness_signature(direct)
    residual_signature = _fairness_signature(residual)
    if direct_signature != residual_signature:
        differing = sorted(
            key
            for key in set(direct_signature) | set(residual_signature)
            if direct_signature.get(key) != residual_signature.get(key)
        )
        raise AssertionError(f"E2D/E2R fairness-critical config mismatch: {differing}")

    return {
        "schema_version": "acrosswam2-contract-smoke/1.0",
        "status": "pass",
        "configs": {
            name: {
                "experiment_id": cfg.experiment_id,
                "world_mode": cfg.world.mode,
                "fingerprint": cfg.config_fingerprint(),
            }
            for name, cfg in parsed.items()
        },
        "direct_residual_fairness": True,
        "source_manifest": _source_manifest(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate AcrossWAM2 configs and source contract.")
    parser.add_argument("--config", action="append", type=Path, dest="configs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "results/acrosswam2/e0_contract_smoke.json",
    )
    args = parser.parse_args()
    result = run(args.configs or list(DEFAULT_CONFIGS))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output)}, sort_keys=True))


if __name__ == "__main__":
    main()
