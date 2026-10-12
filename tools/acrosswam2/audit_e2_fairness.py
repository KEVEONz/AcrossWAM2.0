#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.model.framework.acrosswam2.action_head import build_action_expert
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config, validate_experiment_contract
from starVLA.model.framework.acrosswam2.fusion import GatedWorldFusion
from starVLA.model.framework.acrosswam2.residual_world import PredictiveWorldStudent


def count_parameters(module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def action_parameters(cfg: AcrossWAM2Config) -> int:
    action = cfg.action
    return count_parameters(
        build_action_expert(
            kind=action.kind,
            action_dim=action.action_dim,
            state_dim=action.state_dim,
            horizon=action.horizon,
            hidden_dim=action.hidden_dim,
            depth=action.depth,
            num_heads=action.num_heads,
            ffn_ratio=action.ffn_ratio,
            flow_steps=action.flow_steps,
            language_fusion=action.language_fusion,
        )
    )


def world_parameters(cfg: AcrossWAM2Config) -> int:
    if cfg.world.mode == "none":
        return 0
    return count_parameters(
        PredictiveWorldStudent(
            dim=cfg.context.dim,
            depth=cfg.world.depth,
            num_heads=cfg.world.num_heads,
            ffn_ratio=cfg.world.ffn_ratio,
            num_world_tokens=cfg.world.num_tokens,
            max_targets=len(cfg.world.target_times_s),
            mode=cfg.world.mode,
        )
    )


def fusion_parameters(cfg: AcrossWAM2Config) -> int:
    return count_parameters(
        GatedWorldFusion(
            dim=cfg.context.dim,
            num_heads=cfg.world.num_heads,
            gate_init=cfg.world.gate_init,
            dropout=cfg.context.dropout,
        )
    )


def normalized_contract(cfg: AcrossWAM2Config) -> dict[str, Any]:
    value = asdict(cfg)
    value.pop("experiment_id")
    value["world"].pop("mode")
    value["action"].pop("depth")
    value["action"].pop("ffn_ratio")
    value["action"].pop("capacity_match_target_params")
    value["action"].pop("capacity_match_tolerance")
    value["loss"].pop("future_weight")
    value["loss"].pop("anchor_weight")
    return value


def load(path: Path) -> AcrossWAM2Config:
    cfg = AcrossWAM2Config.from_omegaconf(OmegaConf.load(path))
    validate_experiment_contract(cfg)
    return cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit E2D/E2R/E2W single-variable and capacity contracts.")
    parser.add_argument("--direct", type=Path, required=True)
    parser.add_argument("--residual", type=Path, required=True)
    parser.add_argument("--wider", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = {"E2D": args.direct.resolve(), "E2R": args.residual.resolve(), "E2W": args.wider.resolve()}
    configs = {name: load(path) for name, path in paths.items()}
    if normalized_contract(configs["E2D"]) != normalized_contract(configs["E2R"]):
        raise AssertionError("E2D/E2R differ outside world.mode")
    # E2W normalization permits only the pre-registered capacity and no-world loss fields.
    if normalized_contract(configs["E2R"]) != normalized_contract(configs["E2W"]):
        raise AssertionError("E2W differs outside world/action-capacity/future-loss fields")

    counts = {}
    for name, cfg in configs.items():
        action = action_parameters(cfg)
        world = world_parameters(cfg)
        fusion = fusion_parameters(cfg)
        counts[name] = {
            "action": action,
            "world": world,
            "fusion": fusion,
            "controlled_deploy_subsystem": action + world + fusion,
        }
    reference = counts["E2R"]["controlled_deploy_subsystem"]
    candidate = counts["E2W"]["controlled_deploy_subsystem"]
    relative_error = abs(candidate - reference) / reference
    tolerance = configs["E2W"].action.capacity_match_tolerance
    if relative_error > tolerance:
        raise AssertionError(f"E2W capacity relative error {relative_error:.6f} exceeds {tolerance:.6f}")

    result = {
        "schema_version": "acrosswam2-e2-fairness/1.0",
        "status": "pass",
        "configs": {
            name: {
                "path": str(path),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "fingerprint": configs[name].config_fingerprint(),
            }
            for name, path in paths.items()
        },
        "allowed_primary_changes": {
            "E2D_vs_E2R": ["world.mode"],
            "E2R_vs_E2W": [
                "world.mode",
                "action.depth",
                "action.ffn_ratio",
                "action.capacity_match_target_params",
                "action.capacity_match_tolerance",
                "loss.future_weight",
                "loss.anchor_weight",
            ],
        },
        "counts": counts,
        "e2w_vs_e2r_relative_parameter_error": relative_error,
        "tolerance": tolerance,
        "training_only_target_excluded": True,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "pass", "output": str(args.output), "relative_error": relative_error}))


if __name__ == "__main__":
    main()
