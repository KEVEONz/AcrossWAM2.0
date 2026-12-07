#!/usr/bin/env python3
"""Offline audit for the RoboTwin EEF train/deploy action contract.

This deliberately does not load the 1.8 GB policy weights or start a simulator.
It checks the frozen 16-D ordering, checkpoint statistics, train-side min/max
normalization semantics, deploy-side inverse mapping, quaternion handling, and
the temporal control contract.  A failure here is actionable before spending a
full 2,500-episode rollout.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples/Robotwin/eval_files"))

from model2robotwin_interface import ModelClient, resolve_robotwin_control_from_data_mix  # noqa: E402
from starVLA.model.tools import read_mode_config  # noqa: E402


EXPECTED_NAMES = [
    "left_x", "left_y", "left_z", "left_q1", "left_q2", "left_q3", "left_q4", "left_gripper",
    "right_x", "right_y", "right_z", "right_q1", "right_q2", "right_q3", "right_q4", "right_gripper",
]
QUAT_GROUPS = ((3, 4, 5, 6), (11, 12, 13, 14))
GRIPPER = (7, 15)
PASSTHROUGH = (3, 4, 5, 6, 11, 12, 13, 14)


def _as_float_array(value: object) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _normalize_quat(x: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32).copy()
    for group in QUAT_GROUPS:
        q = y[..., list(group)]
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        valid = np.isfinite(n[..., 0]) & (n[..., 0] > 1e-8)
        q = np.where(valid[..., None], q / np.where(valid[..., None], n, 1.0), q)
        y[..., list(group)] = q
    return y


def _train_forward(raw: np.ndarray, stats: dict) -> np.ndarray:
    """Independent reproduction of RobotwinEEFDataConfig's min_max transform."""
    x = np.asarray(raw, dtype=np.float32).copy()
    low = _as_float_array(stats["min"])
    high = _as_float_array(stats["max"])
    continuous = np.ones(16, dtype=bool)
    continuous[list(PASSTHROUGH)] = False
    valid = continuous & (np.abs(high - low) > 1e-12)
    x[..., valid] = (x[..., valid] - low[valid]) / (high[valid] - low[valid]) * 2.0 - 1.0
    x[..., valid] = np.clip(x[..., valid], -1.0, 1.0)
    x[..., continuous & ~valid] = 0.0
    # StateActionTransform flips min_max grippers after normalization.
    x[..., list(GRIPPER)] = -x[..., list(GRIPPER)]
    return x


def _sample_rows(dataset_root: Path, max_rows: int) -> tuple[np.ndarray, np.ndarray]:
    actions: list[np.ndarray] = []
    states: list[np.ndarray] = []
    total = 0
    files = sorted((dataset_root / "data").glob("chunk-*/*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files under {dataset_root / 'data'}")
    # A few deterministic shards are enough to catch layout/normalization bugs;
    # this is intentionally bounded so it remains a cheap pre-rollout check.
    for path in files:
        table = pq.read_table(path, columns=["observation.state", "action"])
        state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float32)
        action = np.asarray(table["action"].to_pylist(), dtype=np.float32)
        take = min(len(action), max_rows - total)
        if take > 0:
            # Include both early and late rows from each selected shard.
            idx = np.linspace(0, take - 1, num=take, dtype=np.int64)
            states.append(state[idx])
            actions.append(action[idx])
            total += take
        if total >= max_rows:
            break
    return np.concatenate(states, axis=0), np.concatenate(actions, axis=0)


def _feature_contract(dataset_root: Path) -> dict:
    info = json.loads((dataset_root / "meta/info.json").read_text())
    features = info["features"]
    state_names = features["observation.state"]["names"][0]
    action_names = features["action"]["names"][0]
    return {
        "fps": int(info["fps"]),
        "state_shape": features["observation.state"]["shape"],
        "action_shape": features["action"]["shape"],
        "state_names": state_names,
        "action_names": action_names,
        "state_order_matches_expected": state_names == EXPECTED_NAMES,
        "action_order_matches_expected": action_names == EXPECTED_NAMES,
    }


def audit(ckpt: Path, dataset_root: Path, protocol: Path, max_rows: int) -> dict:
    config, norm_stats = read_mode_config(str(ckpt))
    data_cfg = config["datasets"]["vla_data"]
    action_cfg = config["framework"]["acrosswam2"]["action"]
    control = resolve_robotwin_control_from_data_mix(data_cfg["data_mix"])
    stats_key = next(iter(norm_stats))
    stats = norm_stats[stats_key]
    action_stats = stats["action"]
    state_stats = stats["state"]

    feature = _feature_contract(dataset_root)
    states, actions = _sample_rows(dataset_root, max_rows=max_rows)
    state_norm = ModelClient.normalize_state(
        states,
        state_stats,
        binary_indices=(),
        passthrough_indices=PASSTHROUGH,
        invert_indices=GRIPPER,
    )
    train_state_norm = _train_forward(states, state_stats)
    # ModelClient's state path should be identical to the train transform.
    state_forward_max_abs = float(np.max(np.abs(state_norm - train_state_norm)))

    train_action_norm = _train_forward(actions, action_stats)
    recovered = ModelClient.unnormalize_actions(
        train_action_norm,
        action_stats,
        gripper_indices=(),  # EEF grippers are min_max-normalized, not binary.
        passthrough_indices=PASSTHROUGH,
        invert_indices=GRIPPER,
    )
    target = _normalize_quat(actions)
    # Values outside min/max are intentionally clipped by the train transform.
    clipped_target = target.copy()
    low = _as_float_array(action_stats["min"])
    high = _as_float_array(action_stats["max"])
    continuous = np.ones(16, dtype=bool)
    continuous[list(PASSTHROUGH)] = False
    clipped_target[..., continuous] = np.clip(clipped_target[..., continuous], low[continuous], high[continuous])
    action_roundtrip_abs = np.abs(recovered - clipped_target)
    action_roundtrip_max_abs = float(np.max(action_roundtrip_abs))
    action_roundtrip_mean_abs = float(np.mean(action_roundtrip_abs))
    quat_norms = []
    for group in QUAT_GROUPS:
        quat_norms.append(np.linalg.norm(actions[..., list(group)], axis=-1))
    quat_norms = np.concatenate(quat_norms)

    protocol_data = json.loads(protocol.read_text())
    control_contract = protocol_data["control_contract"]
    result = {
        "schema_version": "acrosswam2-robotwin-deploy-contract-audit/1.0",
        "status": "PASS",
        "checkpoint": str(ckpt.resolve()),
        "dataset": str(dataset_root.resolve()),
        "stats_key": stats_key,
        "sample_rows": int(len(actions)),
        "feature_contract": feature,
        "checkpoint_contract": {
            "data_mix": data_cfg["data_mix"],
            "control_mode": control.mode,
            "env_action_type": control.env_action_type,
            "action_hz": control.action_hz,
            "action_dim": int(action_cfg["action_dim"]),
            "state_dim": int(action_cfg["state_dim"]),
            "horizon": int(action_cfg["horizon"]),
            "sec_chunk": float(data_cfg["sec_chunk"]),
            "action_mask": [bool(x) for x in action_stats.get("mask", [])],
        },
        "normalization_contract": {
            "state_forward_max_abs": state_forward_max_abs,
            "action_roundtrip_max_abs": action_roundtrip_max_abs,
            "action_roundtrip_mean_abs": action_roundtrip_mean_abs,
            "gripper_indices": list(GRIPPER),
            "quaternion_passthrough_indices": list(PASSTHROUGH),
            "quaternion_norm_min": float(np.min(quat_norms)),
            "quaternion_norm_max": float(np.max(quat_norms)),
            "raw_gripper_values": sorted(set(float(x) for x in actions[:, list(GRIPPER)].reshape(-1))),
        },
        "protocol_contract": {
            "dataset_fps": int(control_contract["dataset_control_rate_hz"]),
            "replan_steps": int(control_contract["replan_steps"]),
            "action_ensemble": bool(control_contract["action_ensemble"]),
            "horizon_matches_sec_chunk": int(action_cfg["horizon"]) == int(round(float(data_cfg["sec_chunk"]) * feature["fps"])),
            "eval_rate_matches_dataset": int(control.action_hz) == feature["fps"] == int(control_contract["dataset_control_rate_hz"]),
        },
    }
    checks = {
        "feature_order": feature["state_order_matches_expected"] and feature["action_order_matches_expected"],
        "feature_dims": feature["state_shape"] == [16] and feature["action_shape"] == [16],
        "checkpoint_dims": result["checkpoint_contract"]["action_dim"] == 16 and result["checkpoint_contract"]["state_dim"] == 16,
        "state_forward_equivalence": state_forward_max_abs <= 1e-6,
        "action_roundtrip": action_roundtrip_max_abs <= 2e-5,
        "quaternion_norm": float(np.min(quat_norms)) >= 1.0 - 2e-3 and float(np.max(quat_norms)) <= 1.0 + 2e-3,
        "horizon_contract": result["protocol_contract"]["horizon_matches_sec_chunk"],
        "rate_contract": result["protocol_contract"]["eval_rate_matches_dataset"],
    }
    result["checks"] = checks
    result["status"] = "PASS" if all(checks.values()) else "FAIL"
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=ROOT / "results/acrosswam2_robotwin/deploy_e1flow_h36_a10040_s0_best/final_model/pytorch_model.pt")
    ap.add_argument("--dataset", type=Path, default=ROOT / "dataset/robotwin_merged")
    ap.add_argument("--protocol", type=Path, default=ROOT / "manifests/robotwin_randomized_full50_seed0_protocol_v1.json")
    ap.add_argument("--max-rows", type=int, default=10000)
    ap.add_argument("--output", type=Path, default=ROOT / "results/diagnostics/robotwin_deploy_contract_audit.json")
    args = ap.parse_args()
    result = audit(args.ckpt, args.dataset, args.protocol, args.max_rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"status": result["status"], "output": str(args.output), "checks": result["checks"]}, sort_keys=True))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
