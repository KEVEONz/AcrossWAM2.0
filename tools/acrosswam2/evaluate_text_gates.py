#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from safetensors.torch import load_file


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader import build_dataloaders
from starVLA.model.framework import build_framework
from starVLA.training.trainer_utils.trainer_tools import apply_training_freeze_policy
from tools.acrosswam2.text_gate_utils import (
    cluster_bootstrap_ci,
    constrained_permutation,
    normalize_instruction,
    select_stratified_samples,
    task_family,
    token_jaccard,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_hash(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {key: value.to(device) if torch.is_tensor(value) else value for key, value in batch.items()}


def _arm_chunk(
    samples: Sequence[dict[str, Any]],
    indices: range,
    *,
    mode: str,
    permutation: Sequence[int] | None,
    zero_text: str,
) -> list[dict[str, Any]]:
    instructions = [str(sample["lang"]) for sample in samples]
    result: list[dict[str, Any]] = []
    for index in indices:
        item = dict(samples[index])
        if mode == "zero":
            item["lang"] = zero_text
        elif mode == "shuffled":
            if permutation is None:
                raise ValueError("shuffled arm requires a permutation")
            item["lang"] = instructions[int(permutation[index])]
        elif mode != "correct":
            raise ValueError(mode)
        result.append(item)
    return result


@torch.inference_mode()
def _evaluate_arm(
    model,
    collator,
    samples: Sequence[dict[str, Any]],
    device: torch.device,
    *,
    batch_size: int,
    mode: str,
    permutation: Sequence[int] | None,
    zero_text: str,
) -> tuple[dict[str, float | int], list[dict[str, float | int]], torch.Tensor]:
    per_sample: list[dict[str, float | int]] = []
    predictions: list[torch.Tensor] = []
    squared_sum = 0.0
    absolute_sum = 0.0
    valid_total = 0
    for start in range(0, len(samples), batch_size):
        stop = min(start + batch_size, len(samples))
        arm_samples = _arm_chunk(
            samples,
            range(start, stop),
            mode=mode,
            permutation=permutation,
            zero_text=zero_text,
        )
        batch = _move_batch(collator(arm_samples), device)
        predicted, target, mask = model.policy_runner.infer_step_with_aligned_targets_from_train_batch(batch)
        error = (predicted - target).float()
        float_mask = mask.to(dtype=error.dtype)
        reduce_dims = tuple(range(1, error.ndim))
        valid = float_mask.sum(dim=reduce_dims).clamp_min(1.0)
        squared = (error.square() * float_mask).sum(dim=reduce_dims)
        absolute = (error.abs() * float_mask).sum(dim=reduce_dims)
        for offset in range(stop - start):
            count = int(valid[offset].item())
            per_sample.append(
                {
                    "action_mse": float((squared[offset] / valid[offset]).cpu()),
                    "action_l1": float((absolute[offset] / valid[offset]).cpu()),
                    "valid_action_values": count,
                }
            )
            squared_sum += float(squared[offset].cpu())
            absolute_sum += float(absolute[offset].cpu())
            valid_total += count
        predictions.append(predicted.float().cpu())
    summary: dict[str, float | int] = {
        "action_mse": squared_sum / max(valid_total, 1),
        "action_l1": absolute_sum / max(valid_total, 1),
        "valid_action_values": valid_total,
    }
    return summary, per_sample, torch.cat(predictions, dim=0)


def _per_task_summary(
    identities: Sequence[dict[str, Any]],
    correct: Sequence[dict[str, float | int]],
    zero: Sequence[dict[str, float | int]],
    shuffled: Sequence[dict[str, float | int]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, identity in enumerate(identities):
        grouped[str(identity["normalized_instruction"])].append(index)
    result: dict[str, dict[str, Any]] = {}
    for task, indices in sorted(grouped.items()):
        row: dict[str, Any] = {
            "instruction": identities[indices[0]]["task"],
            "task_family": identities[indices[0]]["task_family"],
            "num_samples": len(indices),
        }
        for name, records in (("correct", correct), ("zero", zero), ("shuffled", shuffled)):
            row[name] = {
                metric: float(sum(float(records[index][metric]) for index in indices) / len(indices))
                for metric in ("action_mse", "action_l1")
            }
        row["paired_action_mse_delta"] = {
            "shuffled_vs_correct": row["shuffled"]["action_mse"] - row["correct"]["action_mse"],
            "zero_vs_correct": row["zero"]["action_mse"] - row["correct"]["action_mse"],
        }
        result[task] = row
    return result


def _parse_seeds(value: str) -> list[int]:
    seeds = [int(item.strip()) for item in value.split(",") if item.strip()]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("permutation-seeds must contain at least three distinct integers")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description="AcrossWAM2 stratified correct/shuffled/zero text gate.")
    parser.add_argument("--config", type=Path, default=ROOT / "starVLA/config/training/acrosswam2_libero_common.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "results/acrosswam2/e1_stratified_text_gate.json")
    parser.add_argument("--manifest-output", type=Path, default=None)
    parser.add_argument("--num-samples", type=int, default=128)
    parser.add_argument("--minimum-effective-samples", type=int, default=128)
    parser.add_argument("--min-task-families", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--permutation-seeds", default="2026,2027,2028")
    parser.add_argument("--max-semantic-jaccard", type=float, default=0.65)
    parser.add_argument("--bootstrap-draws", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--zero-text", default="Perform the default behavior.")
    args = parser.parse_args()
    if args.num_samples < 2 or args.batch_size < 1:
        raise ValueError("num-samples must be >=2 and batch-size must be >=1")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)
    permutation_seeds = _parse_seeds(args.permutation_seeds)

    PartialState(cpu=True)
    cfg = OmegaConf.load(args.config)
    if str(cfg.datasets.vla_data.get("val_split_strategy", "tail")) != "task_stratified":
        raise ValueError("schema-v2 text gate requires val_split_strategy=task_stratified")
    cfg.output_dir = str(args.output.parent / "text_gate_artifacts")
    cfg.datasets.vla_data.per_device_batch_size = args.batch_size
    cfg.datasets.vla_data.num_workers = 0
    cfg.datasets.vla_data.val_num_workers = 0
    cfg.datasets.vla_data.pin_memory = False
    cfg.trainer.freeze = {"vlm_mode": "adapter-only"}
    _, val_loader = build_dataloaders(cfg)
    if val_loader is None or len(val_loader.dataset) < args.num_samples:
        raise RuntimeError("validation dataset is unavailable or too small")
    if not hasattr(val_loader.dataset, "sample_identity"):
        raise TypeError("validation dataset does not expose decode-free sample_identity")

    candidates = [val_loader.dataset.sample_identity(index) for index in range(len(val_loader.dataset))]
    identities = select_stratified_samples(
        candidates,
        num_samples=args.num_samples,
        seed=args.seed,
        min_families=args.min_task_families,
    )
    sample_indices = [int(item["mixture_index"]) for item in identities]
    samples = [val_loader.dataset[index] for index in sample_indices]
    for index, (identity, sample) in enumerate(zip(identities, samples)):
        if normalize_instruction(sample["lang"]) != identity["normalized_instruction"]:
            raise RuntimeError(f"decoded sample identity changed at selected position {index}")
    instructions = [str(sample["lang"]) for sample in samples]
    families = [task_family(value) for value in instructions]
    permutations = {
        str(seed): constrained_permutation(
            instructions, families, seed=seed, max_jaccard=args.max_semantic_jaccard
        )
        for seed in permutation_seeds
    }

    manifest = {
        "schema_version": "acrosswam2-text-gate-manifest/2.0",
        "selection_seed": args.seed,
        "num_samples": len(identities),
        "minimum_effective_samples": args.minimum_effective_samples,
        "num_exact_tasks": len({item["normalized_instruction"] for item in identities}),
        "num_task_families": len(set(families)),
        "samples": identities,
        "permutations": permutations,
        "max_semantic_jaccard": args.max_semantic_jaccard,
    }
    manifest["manifest_sha256"] = _json_hash(manifest)
    manifest_path = args.manifest_output or args.output.with_name(args.output.stem + "_manifest.json")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    device = torch.device(args.device)
    model = apply_training_freeze_policy(build_framework(cfg), cfg)
    state = load_file(str(args.checkpoint), device="cpu")
    load_result = model.load_state_dict(state, strict=False)
    allowed_tied_missing = {"policy_backend.adapter.model.lm_head.weight"}
    invalid_missing = {
        key
        for key in load_result.missing_keys
        if key not in allowed_tied_missing and not key.startswith("policy_backend.target_encoder.")
    }
    if invalid_missing or load_result.unexpected_keys:
        raise RuntimeError(
            f"strict checkpoint audit failed: missing={sorted(invalid_missing)}, "
            f"unexpected={sorted(load_result.unexpected_keys)}"
        )
    if hasattr(model.policy_backend.adapter.model, "tie_weights"):
        model.policy_backend.adapter.model.tie_weights()
    model.to(device).eval()
    collator = val_loader.collate_fn

    correct_summary, correct_rows, correct_predictions = _evaluate_arm(
        model, collator, samples, device,
        batch_size=args.batch_size, mode="correct", permutation=None, zero_text=args.zero_text,
    )
    zero_summary, zero_rows, zero_predictions = _evaluate_arm(
        model, collator, samples, device,
        batch_size=args.batch_size, mode="zero", permutation=None, zero_text=args.zero_text,
    )
    shuffled_by_seed: dict[str, dict[str, Any]] = {}
    shuffled_rows_by_seed: dict[str, list[dict[str, float | int]]] = {}
    for seed_text, permutation in permutations.items():
        summary, rows, predictions = _evaluate_arm(
            model, collator, samples, device,
            batch_size=args.batch_size, mode="shuffled", permutation=permutation, zero_text=args.zero_text,
        )
        summary["prediction_mse_vs_correct"] = float(
            (predictions - correct_predictions).square().mean().item()
        )
        shuffled_by_seed[seed_text] = summary
        shuffled_rows_by_seed[seed_text] = rows
    zero_summary["prediction_mse_vs_correct"] = float(
        (zero_predictions - correct_predictions).square().mean().item()
    )

    shuffled_rows: list[dict[str, float | int]] = []
    for index in range(len(samples)):
        shuffled_rows.append(
            {
                metric: float(
                    sum(float(shuffled_rows_by_seed[str(seed)][index][metric]) for seed in permutation_seeds)
                    / len(permutation_seeds)
                )
                for metric in ("action_mse", "action_l1", "valid_action_values")
            }
        )
    shuffled_summary: dict[str, float | int] = {
        metric: float(sum(float(value[metric]) for value in shuffled_by_seed.values()) / len(shuffled_by_seed))
        for metric in ("action_mse", "action_l1", "valid_action_values", "prediction_mse_vs_correct")
    }

    exact_tasks = [str(item["normalized_instruction"]) for item in identities]
    shuffled_deltas = [
        float(shuffled_rows[index]["action_mse"]) - float(correct_rows[index]["action_mse"])
        for index in range(len(samples))
    ]
    zero_deltas = [
        float(zero_rows[index]["action_mse"]) - float(correct_rows[index]["action_mse"])
        for index in range(len(samples))
    ]
    bootstrap = {
        "shuffled_vs_correct": cluster_bootstrap_ci(
            shuffled_deltas, exact_tasks, seed=args.seed + 10_001, draws=args.bootstrap_draws
        ),
        "zero_vs_correct": cluster_bootstrap_ci(
            zero_deltas, exact_tasks, seed=args.seed + 10_002, draws=args.bootstrap_draws
        ),
    }
    per_sample = []
    for index, identity in enumerate(identities):
        per_sample.append(
            {
                "identity": identity,
                "correct": correct_rows[index],
                "zero": zero_rows[index],
                "shuffled_mean": shuffled_rows[index],
                "shuffled_by_seed": {
                    str(seed): shuffled_rows_by_seed[str(seed)][index] for seed in permutation_seeds
                },
            }
        )

    arms = {
        "correct": correct_summary,
        "shuffled": shuffled_summary,
        "shuffled_by_seed": shuffled_by_seed,
        "zero": zero_summary,
    }
    correct_mse = float(correct_summary["action_mse"])
    effects = {
        name: {
            "action_mse_delta_vs_correct": float(summary["action_mse"]) - correct_mse,
            "relative_action_mse_degradation_vs_correct": (
                float(summary["action_mse"]) - correct_mse
            ) / max(correct_mse, 1e-12),
        }
        for name, summary in (("shuffled", shuffled_summary), ("zero", zero_summary))
    }
    all_permutations_valid = all(
        target != source
        and normalize_instruction(instructions[target]) != normalize_instruction(instructions[source])
        and families[target] != families[source]
        and token_jaccard(instructions[target], instructions[source]) <= args.max_semantic_jaccard
        for permutation in permutations.values()
        for target, source in enumerate(permutation)
    )
    coverage_valid = (
        len(samples) >= args.minimum_effective_samples
        and len(set(families)) >= args.min_task_families
    )
    gate_pass = (
        coverage_valid
        and all_permutations_valid
        and correct_mse < float(shuffled_summary["action_mse"])
        and correct_mse < float(zero_summary["action_mse"])
    )
    statistically_supported = all(
        float(bootstrap[name]["ci95_low"]) > 0.0
        for name in ("shuffled_vs_correct", "zero_vs_correct")
    )
    resolved_config = OmegaConf.to_container(cfg, resolve=True)
    result = {
        "schema_version": "acrosswam2-text-gate/2.0",
        "status": "pass" if gate_pass else "fail",
        "statistically_supported": statistically_supported,
        "criterion": (
            f"coverage>={args.minimum_effective_samples} samples/{args.min_task_families} semantic families; "
            "all shuffles are semantic derangements; "
            "correct action_mse < mean(shuffled seeds) and zero action_mse"
        ),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": _sha256(args.checkpoint),
        "config": str(args.config.resolve()),
        "resolved_config_sha256": _json_hash(resolved_config),
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": manifest["manifest_sha256"],
        "coverage": {
            "num_samples": len(samples),
            "minimum_effective_samples": args.minimum_effective_samples,
            "num_exact_tasks": len(set(exact_tasks)),
            "num_task_families": len(set(families)),
            "coverage_valid": coverage_valid,
            "all_permutations_valid": all_permutations_valid,
        },
        "arms": arms,
        "effect_sizes": effects,
        "task_cluster_bootstrap": bootstrap,
        "per_task": _per_task_summary(identities, correct_rows, zero_rows, shuffled_rows),
        "per_sample": per_sample,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "statistically_supported": statistically_supported,
                "output": str(args.output),
                "manifest": str(manifest_path),
                "coverage": result["coverage"],
                "arms": arms,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
