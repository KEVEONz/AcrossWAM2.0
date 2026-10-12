#!/usr/bin/env python3
"""Validate and aggregate frozen full-suite randomized RoboTwin paired runs.

The tool fails closed on incomplete runs, control/protocol drift, or any
task-wise accepted-seed mismatch. It never intersects away unmatched episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def canonical_sha256(payload: dict[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_protocol(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = raw.get("manifest_sha256")
    payload = {key: value for key, value in raw.items() if key != "manifest_sha256"}
    if payload.get("schema_version") != "acrosswam2-robotwin-eval-protocol/1.0":
        raise ValueError("unsupported RoboTwin evaluation protocol schema")
    if recorded_hash != canonical_sha256(payload):
        raise ValueError("RoboTwin protocol manifest self-hash mismatch")
    if payload.get("status") != "FROZEN_PROTOCOL_NOT_RUN":
        raise ValueError("protocol must still be frozen; aggregate inputs must be separate run directories")
    payload["manifest_sha256"] = recorded_hash
    return payload


def _read_checkpoint_config(checkpoint_path: str) -> tuple[dict[str, Any], Path]:
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"checkpoint from run metadata is missing: {checkpoint}")
    config_path = checkpoint.parent.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"checkpoint config.json is missing: {config_path}")
    return json.loads(config_path.read_text(encoding="utf-8")), config_path


def _validate_checkpoint_config(config: dict[str, Any], method: str) -> None:
    data_mix = config.get("datasets", {}).get("vla_data", {}).get("data_mix")
    if data_mix != "robotwin_merged":
        raise ValueError(f"{method} checkpoint data_mix must be robotwin_merged, got {data_mix!r}")
    framework = config.get("framework", {})
    framework_name = framework.get("name")
    if method.startswith("AcrossWAM2"):
        wam = framework.get("acrosswam2", {})
        if framework_name != "AcrossWAM2":
            raise ValueError(f"{method} checkpoint must use AcrossWAM2 framework")
        if int(wam.get("action", {}).get("horizon", -1)) != 12:
            raise ValueError(f"{method} checkpoint must predict the frozen 12-step RoboTwin action chunk")
        if int(wam.get("action", {}).get("action_dim", -1)) != 16:
            raise ValueError(f"{method} checkpoint action dim must be the source 16-D EEF vector")
        if int(wam.get("action", {}).get("state_dim", -1)) != 16:
            raise ValueError(f"{method} checkpoint state dim must be 16")
    elif framework_name != "LaWAM":
        raise ValueError(f"{method} baseline must load through the AcrossWAM LaWAM framework")


def validate_run(
    run_dir: Path,
    *,
    method: str,
    protocol: dict[str, Any],
) -> dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    meta_path = run_dir / "run_meta.json"
    if not meta_path.is_file():
        raise FileNotFoundError(f"run_meta.json missing from {run_dir}")
    run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    expected_tasks = protocol["benchmark"]["tasks"]
    expected_episodes = int(protocol["benchmark"]["episodes_per_task"])
    contract = protocol["execution_contract"]
    controls = protocol["control_contract"]
    seed_contract = protocol["seed_contract"]

    if run_meta.get("task_config") != protocol["benchmark"]["task_config"]:
        raise ValueError(f"{method} has wrong task_config")
    if run_meta.get("requested_tasks") != expected_tasks:
        raise ValueError(f"{method} task set/order differs from frozen protocol")
    if int(run_meta.get("expected_test_num", -1)) != expected_episodes:
        raise ValueError(f"{method} expected_test_num differs from frozen protocol")
    if int(run_meta.get("num_workers", -1)) != int(contract["one_policy_server_worker_per_gpu"]):
        raise ValueError(f"{method} worker count differs from frozen protocol")
    if [str(gpu) for gpu in run_meta.get("gpu_ids", [])] != [str(gpu) for gpu in contract["physical_gpu_ids"]]:
        raise ValueError(f"{method} physical GPU IDs differ from frozen protocol")
    if int(run_meta.get("robotwin_num_slots", -1)) != int(contract["robotwin_slots_per_worker"]):
        raise ValueError(f"{method} Robotwin slots differ from frozen protocol")
    if bool(run_meta.get("save_video", True)) is not bool(contract["save_video"]):
        raise ValueError(f"{method} video logging differs from frozen protocol")
    if str(run_meta.get("task_assignment_strategy")) != "dynamic_shared_queue":
        raise ValueError(f"{method} must use the versioned dynamic task queue")

    server_log_hashes: dict[str, str] = {}
    for worker_index in range(int(contract["one_policy_server_worker_per_gpu"])):
        server_log_path = run_dir / "workers" / f"worker_{worker_index}" / "server.log"
        if not server_log_path.is_file():
            raise FileNotFoundError(f"{method}: worker {worker_index} server.log is missing")
        server_log = server_log_path.read_text(encoding="utf-8", errors="replace")
        if "Casting policy to bfloat16" not in server_log or "Policy cast to bfloat16" not in server_log:
            raise ValueError(f"{method}: worker {worker_index} log does not prove BF16 policy casting")
        server_log_hashes[str(worker_index)] = file_sha256(server_log_path)

    checkpoint_path = str(Path(run_meta.get("checkpoint_path", "")).expanduser().resolve())
    config, config_path = _read_checkpoint_config(checkpoint_path)
    _validate_checkpoint_config(config, method)
    task_summaries: dict[str, dict[str, Any]] = {}
    for task_name in expected_tasks:
        task_dir = run_dir / "tasks" / task_name
        task_meta_path = task_dir / "meta.json"
        summary_path = task_dir / "summary.json"
        result_path = task_dir / "_result.txt"
        if not all(path.is_file() for path in (task_meta_path, summary_path, result_path)):
            raise FileNotFoundError(f"{method}/{task_name}: missing per-task meta/summary/result artifact")
        task_meta = json.loads(task_meta_path.read_text(encoding="utf-8"))
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        usr_args = task_meta.get("usr_args", {})

        if task_meta.get("task_name") != task_name or task_meta.get("task_config") != protocol["benchmark"]["task_config"]:
            raise ValueError(f"{method}/{task_name}: task metadata mismatch")
        if int(task_meta.get("seed", -1)) != int(seed_contract["base_seed"]):
            raise ValueError(f"{method}/{task_name}: base seed differs from protocol")
        if int(task_meta.get("test_num", -1)) != expected_episodes:
            raise ValueError(f"{method}/{task_name}: test_num must be explicitly {expected_episodes}")
        if int(task_meta.get("num_slots", -1)) != int(contract["robotwin_slots_per_worker"]):
            raise ValueError(f"{method}/{task_name}: slot count differs from protocol")
        if task_meta.get("instruction_override") is not None or task_meta.get("instruction_pool_json") is not None:
            raise ValueError(f"{method}/{task_name}: language override/pool is forbidden in primary suite")
        if usr_args.get("policy_ckpt_path") != run_meta.get("checkpoint_path"):
            if Path(str(usr_args.get("policy_ckpt_path", ""))).resolve() != Path(checkpoint_path):
                raise ValueError(f"{method}/{task_name}: policy checkpoint path differs from run metadata")
        if int(usr_args.get("resolved_replan_steps", -1)) != int(controls["replan_steps"]):
            raise ValueError(f"{method}/{task_name}: resolved replan interval must be {controls['replan_steps']}")
        if bool(usr_args.get("resolved_action_ensemble", True)) is not bool(controls["action_ensemble"]):
            raise ValueError(f"{method}/{task_name}: action ensemble setting differs from protocol")
        if bool(usr_args.get("skip_get_obs_within_replan", False)) is not bool(controls["skip_get_obs_within_replan"]):
            raise ValueError(f"{method}/{task_name}: observation-query setting differs from protocol")
        if summary.get("task_name") != task_name or summary.get("task_config") != protocol["benchmark"]["task_config"]:
            raise ValueError(f"{method}/{task_name}: summary identity mismatch")
        if int(summary.get("n_episodes", -1)) != expected_episodes or len(summary.get("episodes", [])) != expected_episodes:
            raise ValueError(f"{method}/{task_name}: incomplete evaluation episodes")
        if int(summary.get("num_slots", -1)) != int(contract["robotwin_slots_per_worker"]):
            raise ValueError(f"{method}/{task_name}: summary slot count differs")
        if bool(summary.get("skip_get_obs_within_replan")) is not bool(controls["skip_get_obs_within_replan"]):
            raise ValueError(f"{method}/{task_name}: summary observation-query setting differs")

        episodes = summary["episodes"]
        episode_ids = [int(item["episode_id"]) for item in episodes]
        if sorted(episode_ids) != list(range(expected_episodes)) or len(set(episode_ids)) != expected_episodes:
            raise ValueError(f"{method}/{task_name}: episode IDs must cover exactly 0..{expected_episodes - 1}")
        seed_to_success: dict[int, bool] = {}
        for item in episodes:
            env_seed = int(item["seed"])
            success = item["success"]
            if env_seed < int(seed_contract["runner_candidate_seed_start"]):
                raise ValueError(f"{method}/{task_name}: accepted environment seed is below frozen candidate start")
            if not isinstance(success, bool):
                raise ValueError(f"{method}/{task_name}: success values must be booleans")
            if env_seed in seed_to_success:
                raise ValueError(f"{method}/{task_name}: duplicate accepted environment seed {env_seed}")
            seed_to_success[env_seed] = success
        successes = sum(seed_to_success.values())
        success_rate = successes / expected_episodes
        if int(summary.get("successes", -1)) != successes or not math.isclose(
            float(summary.get("success_rate", -1.0)), success_rate, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"{method}/{task_name}: successes/rate inconsistent with episode records")
        result_lines = [line.strip() for line in result_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not result_lines or not math.isclose(float(result_lines[-1]), success_rate, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(f"{method}/{task_name}: _result.txt inconsistent with episode records")

        task_summaries[task_name] = {
            "seed_to_success": seed_to_success,
            "successes": successes,
            "success_rate": success_rate,
            "summary_sha256": file_sha256(summary_path),
            "meta_sha256": file_sha256(task_meta_path),
            "result_sha256": file_sha256(result_path),
        }

    checkpoint = Path(checkpoint_path)
    return {
        "method": method,
        "run_dir": str(run_dir),
        "run_meta_sha256": file_sha256(meta_path),
        "checkpoint_path": str(checkpoint),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "checkpoint_config_path": str(config_path),
        "checkpoint_config_sha256": file_sha256(config_path),
        "server_log_sha256_by_worker": server_log_hashes,
        "task_summaries": task_summaries,
    }


def _hierarchical_bootstrap_ci(
    differences: np.ndarray,
    *,
    bootstrap_seed: int,
    replicates: int = 10_000,
    chunk_size: int = 200,
) -> tuple[float, float]:
    task_count, episodes_per_task = differences.shape
    rng = np.random.default_rng(int(bootstrap_seed))
    samples = np.empty(replicates, dtype=np.float64)
    offset = 0
    while offset < replicates:
        count = min(chunk_size, replicates - offset)
        task_draws = rng.integers(0, task_count, size=(count, task_count))
        episode_draws = rng.integers(0, episodes_per_task, size=(count, task_count, episodes_per_task))
        draws = differences[task_draws[:, :, None], episode_draws]
        samples[offset : offset + count] = draws.mean(axis=(1, 2))
        offset += count
    low, high = np.quantile(samples, [0.025, 0.975])
    return float(low), float(high)


def _paired_exact_mcnemar(left: np.ndarray, right: np.ndarray) -> dict[str, Any]:
    from scipy.stats import binomtest

    left_success_right_failure = int(np.count_nonzero((left == 1) & (right == 0)))
    left_failure_right_success = int(np.count_nonzero((left == 0) & (right == 1)))
    discordant = left_success_right_failure + left_failure_right_success
    if discordant == 0:
        p_value = 1.0
    else:
        p_value = float(
            binomtest(
                min(left_success_right_failure, left_failure_right_success),
                n=discordant,
                p=0.5,
                alternative="less",
            ).pvalue
            * 2.0
        )
        p_value = min(p_value, 1.0)
    return {
        "left_success_right_failure": left_success_right_failure,
        "left_failure_right_success": left_failure_right_success,
        "discordant_pairs": discordant,
        "two_sided_exact_mcnemar_p": p_value,
    }


def aggregate_runs(
    *,
    protocol: dict[str, Any],
    method_run_dirs: dict[str, Path],
) -> dict[str, Any]:
    method_specs = protocol["execution_contract"]["model_methods"]
    required_methods = [spec["method"] for spec in method_specs]
    if list(method_run_dirs) != required_methods:
        raise ValueError(f"methods must be supplied in frozen order: {required_methods}")
    validated = {
        method: validate_run(run_dir, method=method, protocol=protocol)
        for method, run_dir in method_run_dirs.items()
    }
    tasks = protocol["benchmark"]["tasks"]
    episode_counts = int(protocol["benchmark"]["episodes_per_task"])

    reference = required_methods[0]
    for method in required_methods[1:]:
        for task_name in tasks:
            reference_seeds = set(validated[reference]["task_summaries"][task_name]["seed_to_success"])
            candidate_seeds = set(validated[method]["task_summaries"][task_name]["seed_to_success"])
            if reference_seeds != candidate_seeds:
                missing = sorted(reference_seeds - candidate_seeds)
                extra = sorted(candidate_seeds - reference_seeds)
                raise ValueError(
                    f"paired accepted-seed set mismatch for {method}/{task_name}: "
                    f"missing={missing[:8]} extra={extra[:8]}"
                )

    method_results: dict[str, Any] = {}
    for method in required_methods:
        per_task = {
            task_name: {
                "successes": validated[method]["task_summaries"][task_name]["successes"],
                "episodes": episode_counts,
                "success_rate": validated[method]["task_summaries"][task_name]["success_rate"],
            }
            for task_name in tasks
        }
        total_successes = sum(value["successes"] for value in per_task.values())
        per_task_rates = [value["success_rate"] for value in per_task.values()]
        method_results[method] = {
            "per_task": per_task,
            "total_successes": total_successes,
            "total_episodes": len(tasks) * episode_counts,
            "pooled_success_rate": total_successes / (len(tasks) * episode_counts),
            "macro_task_success_rate": float(np.mean(per_task_rates)),
        }

    try:
        bootstrap_seed = int(protocol["statistics_contract"].get("bootstrap_seed", 20261004))
    except (TypeError, ValueError):
        bootstrap_seed = 20261004
    pairwise: dict[str, Any] = {}
    for left_index, left_method in enumerate(required_methods):
        for right_method in required_methods[left_index + 1 :]:
            task_differences = []
            all_left: list[int] = []
            all_right: list[int] = []
            pair_keys: list[list[Any]] = []
            for task_name in tasks:
                left_map = validated[left_method]["task_summaries"][task_name]["seed_to_success"]
                right_map = validated[right_method]["task_summaries"][task_name]["seed_to_success"]
                shared_seeds = sorted(left_map)
                left_values = [int(left_map[seed]) for seed in shared_seeds]
                right_values = [int(right_map[seed]) for seed in shared_seeds]
                if len(shared_seeds) != episode_counts:
                    raise ValueError(f"{task_name}: paired seeds do not equal frozen episode count")
                task_differences.append(np.asarray(left_values, dtype=np.float64) - np.asarray(right_values, dtype=np.float64))
                all_left.extend(left_values)
                all_right.extend(right_values)
                pair_keys.extend([[task_name, seed] for seed in shared_seeds])
            differences = np.stack(task_differences, axis=0)
            low, high = _hierarchical_bootstrap_ci(differences, bootstrap_seed=bootstrap_seed)
            # Difference convention is right_method minus left_method.
            right_minus_left = -differences
            mcnemar = _paired_exact_mcnemar(np.asarray(all_left), np.asarray(all_right))
            key_payload = json.dumps(pair_keys, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
            key_hash = hashlib.sha256(key_payload).hexdigest()
            pairwise[f"{right_method}_minus_{left_method}"] = {
                "difference": float(right_minus_left.mean()),
                "hierarchical_bootstrap_95ci": [-high, -low],
                "bootstrap_seed": bootstrap_seed,
                "bootstrap_replicates": 10_000,
                "paired_key_sha256": key_hash,
                **mcnemar,
            }

    return {
        "schema_version": "acrosswam2-robotwin-paired-results/1.0",
        "status": "PASS",
        "protocol_id": protocol["protocol_id"],
        "protocol_manifest_sha256": protocol["manifest_sha256"],
        "task_count": len(tasks),
        "episodes_per_task": episode_counts,
        "paired_key": protocol["seed_contract"]["pairing_key"],
        "runs": {
            method: {key: value for key, value in validated[method].items() if key != "task_summaries"}
            for method in required_methods
        },
        "methods": method_results,
        "pairwise": pairwise,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("manifests/robotwin_randomized_full50_seed0_protocol_v1.json"))
    parser.add_argument("--wam1", type=Path, required=True)
    parser.add_argument("--e1", type=Path, required=True)
    parser.add_argument("--e2d", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = load_protocol(args.protocol)
    methods = [spec["method"] for spec in protocol["execution_contract"]["model_methods"]]
    result = aggregate_runs(
        protocol=protocol,
        method_run_dirs={methods[0]: args.wam1, methods[1]: args.e1, methods[2]: args.e2d},
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output.resolve()), "protocol_manifest_sha256": result["protocol_manifest_sha256"]}, sort_keys=True))


if __name__ == "__main__":
    main()

