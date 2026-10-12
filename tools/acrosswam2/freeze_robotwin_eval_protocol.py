#!/usr/bin/env python3
"""Freeze/verify the full-suite randomized RoboTwin comparison protocol.

This tool hashes source/config inputs and writes a protocol manifest only. It
does not start RoboTwin, load a checkpoint, query CUDA, or launch evaluation.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WAM1_ROOT = Path("/9950backfile/zhangyafei/AcrossWAM")
DEFAULT_ROBOTWIN_ROOT = Path("/9950backfile/zhangyafei/RoboTwin")
DEFAULT_OUTPUT = ROOT / "manifests/robotwin_randomized_full50_seed0_protocol_v1.json"
TASKS_REL = Path("examples/Robotwin/eval_files/robotwin_eval_common.py")
EVAL_FILES = (
    "examples/Robotwin/eval_files/robotwin_eval_common.py",
    "examples/Robotwin/eval_files/batched_eval_runner.py",
    "examples/Robotwin/eval_files/robotwin_batch_bridge.py",
    "examples/Robotwin/eval_files/model2robotwin_interface.py",
    "examples/Robotwin/eval_files/deploy_policy.yml",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_hash(payload: dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _extract_default_tasks(eval_root: Path) -> list[str]:
    source = eval_root / TASKS_REL
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in tree.body:
        if (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.target.id == "DEFAULT_TASKS"
        ):
            tasks = list(ast.literal_eval(node.value))
            if not tasks or len(tasks) != len(set(tasks)):
                raise ValueError(f"task list must be nonempty and unique: {source}")
            return [str(task) for task in tasks]
    raise ValueError(f"DEFAULT_TASKS declaration missing: {source}")


def _hash_sources(label: str, root: Path, relative_paths: list[Path]) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for relative in sorted(set(relative_paths), key=lambda value: value.as_posix()):
        path = root / relative
        if not path.is_file():
            raise FileNotFoundError(f"required {label} source file missing: {path}")
        output[f"{label}/{relative.as_posix()}"] = {
            "bytes": path.stat().st_size,
            "sha256": _sha256(path),
        }
    return output


def build_protocol_manifest(
    *,
    wam1_root: Path,
    wam2_root: Path,
    robotwin_root: Path,
    episodes_per_task: int = 50,
    base_seed: int = 0,
) -> dict[str, Any]:
    wam1_root = wam1_root.expanduser().resolve()
    wam2_root = wam2_root.expanduser().resolve()
    robotwin_root = robotwin_root.expanduser().resolve()
    wam1_tasks = _extract_default_tasks(wam1_root)
    wam2_tasks = _extract_default_tasks(wam2_root)
    if wam1_tasks != wam2_tasks:
        raise ValueError("AcrossWAM1 and AcrossWAM2 default RoboTwin task lists differ")
    task_names = wam2_tasks

    task_cfg_path = robotwin_root / "task_config/demo_randomized.yml"
    randomized_cfg = yaml.safe_load(task_cfg_path.read_text(encoding="utf-8"))
    if not isinstance(randomized_cfg, dict):
        raise ValueError("demo_randomized.yml must be a mapping")
    domain = randomized_cfg.get("domain_randomization")
    if not isinstance(domain, dict):
        raise ValueError("demo_randomized.yml lacks domain_randomization settings")
    if not all(bool(domain.get(name)) for name in ("random_background", "cluttered_table", "random_light")):
        raise ValueError("demo_randomized.yml does not enable the required randomization families")

    task_sources = [Path("envs") / f"{task}.py" for task in task_names]
    robotwin_paths = [
        Path("task_config/demo_randomized.yml"),
        Path("task_config/_eval_step_limit.yml"),
        Path("task_config/_camera_config.yml"),
        Path("task_config/_embodiment_config.yml"),
        Path("envs/_base_task.py"),
        Path("envs/utils/create_actor.py"),
        Path("script/eval_policy.py"),
        *task_sources,
    ]
    sources = {}
    sources.update(_hash_sources("wam1", wam1_root, [Path(path) for path in EVAL_FILES]))
    sources.update(_hash_sources("wam2", wam2_root, [Path(path) for path in EVAL_FILES]))
    sources.update(_hash_sources("robotwin", robotwin_root, robotwin_paths))

    split_manifest_path = wam2_root / "manifests/robotwin_merged_task_stratified_seed2026.json"
    split_manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    if split_manifest.get("manifest_type") != "episode_split":
        raise ValueError("RoboTwin training split manifest has unexpected type")

    protocol: dict[str, Any] = {
        "schema_version": "acrosswam2-robotwin-eval-protocol/1.0",
        "protocol_id": "acrosswam2_robotwin_demo_randomized_full50_n50_base_seed0_v1",
        "status": "FROZEN_PROTOCOL_NOT_RUN",
        "benchmark": {
            "environment": "RoboTwin",
            "task_config": "demo_randomized",
            "tasks": task_names,
            "task_count": len(task_names),
            "episodes_per_task": int(episodes_per_task),
            "planned_episodes_per_method": len(task_names) * int(episodes_per_task),
            "task_aggregation": "unweighted mean of per-task success rates; equal episodes/task makes this equal to pooled rate",
            "success_signal": "RoboTwin task eval_success and task-defined check_success; policy-independent seed prefilter requires plan_success and check_success",
        },
        "randomization": {
            "task_config_sha256": _sha256(task_cfg_path),
            "domain_randomization": domain,
            "camera": randomized_cfg.get("camera"),
            "embodiment": randomized_cfg.get("embodiment"),
        },
        "seed_contract": {
            "base_seed": int(base_seed),
            "runner_candidate_seed_start": 100000 * (1 + int(base_seed)),
            "candidate_seed_increment": 1,
            "candidate_filter": "accept only when environment setup_demo/play_once yields plan_success && check_success; rejected candidates are skipped",
            "pairing_key": "(task_name, accepted_environment_seed), not just local episode_idx",
            "paired_gate": "all methods must have identical accepted environment seed sets for every task; local episode order may differ, any set mismatch blocks paired aggregate, and no unmatched episodes may be silently dropped",
        },
        "control_contract": {
            "dataset_control_rate_hz": 30,
            "wam2_action_horizon_steps": 12,
            "replan_steps": 12,
            "action_ensemble": False,
            "skip_get_obs_within_replan": True,
            "reason": "WAM2 RoboTwin smoke config is 16-D and 30 FPS x 0.4 s = 12 action steps; truncate WAM1 actions to the same executed chunk/replan interval",
            "note": "WAM1's historical 50-step prediction horizon is not a 50-step execution interval under this matched 12-step client contract",
        },
        "execution_contract": {
            "physical_gpu_ids": [4, 5, 6, 7],
            "one_policy_server_worker_per_gpu": 1,
            "robotwin_slots_per_worker": 4,
            "bf16": True,
            "save_video": False,
            "run_methods_sequentially": True,
            "model_methods": [
                {
                    "method": "WAM1-Qwen3.5-0.8B-RoboTwin",
                    "checkpoint": "/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/robotwin/20260828_230420+robotwin_qwen35_0p8b_sft/final_model/pytorch_model.pt",
                    "loader_root": str(wam1_root),
                    "loader_rule": "use AcrossWAM original loader/config semantics",
                    "training_exposure_caveat": "historical WAM1 config omits train_split_all; original loader defaults it to true, so it may have seen all 27,500 episodes; compare as an existing product checkpoint, not a matched-training ablation",
                },
                {
                    "method": "AcrossWAM2-E1-RoboTwin",
                    "checkpoint": None,
                    "checkpoint_status": "not_yet_trained_on_RoboTwin",
                    "training_config": "starVLA/config/training/acrosswam2_robotwin_e1_smoke.yaml is a 200-step engineering smoke only; it is not a formal checkpoint",
                },
                {
                    "method": "AcrossWAM2-E2D-RoboTwin",
                    "checkpoint": None,
                    "checkpoint_status": "not_yet_trained_on_RoboTwin",
                    "training_config": "formal direct-world RoboTwin run must be separately defined and gated after E1 pipeline smoke",
                },
            ],
            "training_data_split_manifest_sha256": split_manifest.get("manifest_sha256"),
        },
        "statistics_contract": {
            "primary_metric": "per-task success rate and macro mean over frozen 50 tasks",
            "uncertainty": "hierarchical bootstrap, resample tasks then episodes within task; paired episodes share exact accepted seed",
            "pairwise_test": "paired exact McNemar on identical (task_name, accepted_environment_seed) keys; task-cluster uncertainty remains primary",
        },
        "source_sha256": sources,
        "source_tree_version_note": "RoboTwin checkout has no root Git metadata in this environment; per-file source/config SHA-256s pin the audited subset",
    }
    protocol["manifest_sha256"] = _canonical_hash(protocol)
    return protocol


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wam1-root", type=Path, default=DEFAULT_WAM1_ROOT)
    parser.add_argument("--wam2-root", type=Path, default=ROOT)
    parser.add_argument("--robotwin-root", type=Path, default=DEFAULT_ROBOTWIN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--episodes-per-task", type=int, default=50)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.episodes_per_task <= 0 or args.base_seed < 0:
        raise ValueError("episodes-per-task must be positive and base-seed non-negative")

    current = build_protocol_manifest(
        wam1_root=args.wam1_root,
        wam2_root=args.wam2_root,
        robotwin_root=args.robotwin_root,
        episodes_per_task=args.episodes_per_task,
        base_seed=args.base_seed,
    )
    if args.verify:
        recorded = json.loads(args.output.read_text(encoding="utf-8"))
        recorded_hash = recorded.pop("manifest_sha256", None)
        if recorded_hash != _canonical_hash(recorded):
            raise ValueError("protocol manifest self-hash mismatch")
        if recorded_hash != current["manifest_sha256"]:
            raise ValueError("protocol source/config snapshot has drifted")
        status = "PASS"
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(current, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        status = "FROZEN_NOT_RUN"
    print(
        json.dumps(
            {
                "status": status,
                "output": str(args.output.resolve()),
                "manifest_sha256": current["manifest_sha256"],
                "tasks": current["benchmark"]["task_count"],
                "episodes_per_task": current["benchmark"]["episodes_per_task"],
                "planned_episodes_per_method": current["benchmark"]["planned_episodes_per_method"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

