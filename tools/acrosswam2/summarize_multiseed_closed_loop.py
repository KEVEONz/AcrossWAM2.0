#!/usr/bin/env python3
"""Aggregate exact paired closed-loop evaluations across training seeds.

The bootstrap resamples training seeds, then task IDs within seed, then episode
indices within task. The number of training seeds is small, so intervals are
descriptive and are never treated as a substitute for additional model seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path
from typing import Any

try:  # package import for tests
    from .summarize_closed_loop import EpisodeKey, load_episodes, percentile, summarize_method, pairwise
except ImportError:  # direct script execution
    from summarize_closed_loop import EpisodeKey, load_episodes, percentile, summarize_method, pairwise


LABELS = ("e1", "e2d", "e2r", "e2w")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_paired_seed(seed: int, paired_path: Path, suite: str) -> dict[str, Any]:
    payload = json.loads(paired_path.read_text(encoding="utf-8"))
    if payload.get("status") != "PASS" or payload.get("suite") != suite:
        raise ValueError(f"seed {seed}: paired summary failed or suite mismatch: {paired_path}")
    runs = payload.get("runs")
    if not isinstance(runs, dict) or set(runs) != set(LABELS):
        raise ValueError(f"seed {seed}: expected exactly {LABELS} in runs")
    protocol_path = paired_path.parent / "protocol.txt"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"seed {seed}: missing evaluation protocol: {protocol_path}")
    protocol = dict(
        line.split("=", 1)
        for line in protocol_path.read_text(encoding="utf-8").splitlines()
        if "=" in line
    )
    expected_protocol = {
        "training_seed": str(seed),
        "simulator_seed": "0",
        "suite": suite,
        "max_tasks": "10",
        "trials_per_task": "10",
        "execution_chunk": "8",
        "training_gpus": "5,6,7",
        "eval_gpu": "4",
    }
    for key, value in expected_protocol.items():
        if protocol.get(key) != value:
            raise ValueError(f"seed {seed}: protocol {key}={protocol.get(key)!r}, expected {value!r}")
    loaded: dict[str, dict[EpisodeKey, dict[str, Any]]] = {}
    episode_paths: dict[str, str] = {}
    episode_hashes: dict[str, str] = {}
    for label in LABELS:
        run_dir = Path(runs[label]).resolve()
        summary_path = run_dir / "suites" / suite / "summary.json"
        episode_path = run_dir / "suites" / suite / "episodes.jsonl"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("task_suite_name") != suite:
            raise ValueError(f"seed {seed}/{label}: summary task suite mismatch")
        if (
            summary.get("total_episodes") != 100
            or summary.get("max_tasks") != 10
            or summary.get("num_trials_per_task") != 10
            or summary.get("seed") != 0
        ):
            raise ValueError(f"seed {seed}/{label}: expected 10x10 evaluation")
        if summary.get("language_arm") != "correct" or summary.get("world_gate_override") is not None:
            raise ValueError(f"seed {seed}/{label}: evaluation protocol is not correct-text/default-world")
        loaded[label] = load_episodes(run_dir, suite)
        checkpoint_path = str(Path(summary["checkpoint_path"]).resolve())
        protocol_checkpoint = str(Path(protocol.get(f"{label}_checkpoint", "")).resolve())
        if checkpoint_path != protocol_checkpoint:
            raise ValueError(f"seed {seed}/{label}: evaluated checkpoint differs from frozen protocol")
        expected_checkpoint_hash = protocol.get(f"{label}_sha256")
        if not expected_checkpoint_hash or sha256_file(Path(checkpoint_path)) != expected_checkpoint_hash:
            raise ValueError(f"seed {seed}/{label}: checkpoint SHA-256 differs from frozen protocol")
        episode_paths[label] = str(episode_path)
        episode_hashes[label] = sha256_file(episode_path)
    reference = set(loaded[LABELS[0]])
    if len(reference) != 100:
        raise ValueError(f"seed {seed}: expected 100 episode keys, found {len(reference)}")
    for label in LABELS[1:]:
        if set(loaded[label]) != reference:
            raise ValueError(f"seed {seed}: episode keys are not exactly paired for {label}")
    return {
        "seed": seed,
        "paired_summary_path": str(paired_path.resolve()),
        "paired_summary_sha256": sha256_file(paired_path),
        "episodes": loaded,
        "episode_paths": episode_paths,
        "episode_sha256": episode_hashes,
    }


def _percentile_ci(values: list[float]) -> list[float]:
    values.sort()
    return [percentile(values, 0.025), percentile(values, 0.975)]


def hierarchical_bootstrap(
    seed_data: list[dict[str, Any]], *, draws: int, rng_seed: int
) -> dict[str, Any]:
    if len(seed_data) < 2:
        raise ValueError("multi-seed aggregation requires at least two training seeds")
    if draws <= 0:
        raise ValueError("bootstrap draws must be positive")
    labels = list(LABELS)
    structured: list[dict[tuple[int, str], dict[str, list[bool]]]] = []
    reference_tasks: list[tuple[int, str]] | None = None
    for entry in seed_data:
        rows_by_task: dict[tuple[int, str], dict[str, list[bool]]] = {}
        for label in labels:
            for key, row in sorted(entry["episodes"][label].items()):
                task = (key.task_id, key.task_name)
                rows_by_task.setdefault(task, {}).setdefault(label, []).append(bool(row["success"]))
        tasks = sorted(rows_by_task)
        if reference_tasks is None:
            reference_tasks = tasks
        if tasks != reference_tasks:
            raise ValueError(f"seed {entry['seed']}: task list differs across training seeds")
        for task in tasks:
            counts = {label: len(rows_by_task[task].get(label, [])) for label in labels}
            if set(counts.values()) != {10}:
                raise ValueError(f"seed {entry['seed']} task {task}: expected 10 paired episodes per arm")
        structured.append(rows_by_task)

    assert reference_tasks is not None
    rng = random.Random(rng_seed)
    rate_samples: dict[str, list[float]] = {label: [] for label in labels}
    delta_samples: dict[tuple[str, str], list[float]] = {
        (a, b): [] for i, a in enumerate(labels) for b in labels[i + 1 :]
    }
    n_tasks = len(reference_tasks)
    n_episodes_per_task = 10
    denominator = len(seed_data) * n_tasks * n_episodes_per_task
    for _ in range(draws):
        totals = {label: 0 for label in labels}
        sampled_seeds = [rng.randrange(len(seed_data)) for _ in seed_data]
        for seed_index in sampled_seeds:
            per_task = structured[seed_index]
            for _ in range(n_tasks):
                task = reference_tasks[rng.randrange(n_tasks)]
                episode_indices = [rng.randrange(n_episodes_per_task) for _ in range(n_episodes_per_task)]
                for episode_index in episode_indices:
                    for label in labels:
                        totals[label] += int(per_task[task][label][episode_index])
        for label in labels:
            rate_samples[label].append(totals[label] / denominator)
        for pair in delta_samples:
            delta_samples[pair].append((totals[pair[1]] - totals[pair[0]]) / denominator)

    rates: dict[str, Any] = {}
    for label in labels:
        samples = rate_samples[label]
        rates[label] = {
            "hierarchical_bootstrap_95ci": _percentile_ci(samples),
            "bootstrap_draws": draws,
            "bootstrap_seed": rng_seed,
        }
    comparisons: list[dict[str, Any]] = []
    for (left, right), samples in delta_samples.items():
        positive = sum(value > 0 for value in samples) / len(samples)
        comparisons.append(
            {
                "label_a": left,
                "label_b": right,
                "delta_b_minus_a_hierarchical_bootstrap_95ci": _percentile_ci(samples),
                "bootstrap_fraction_delta_positive": positive,
                "training_seed_deltas": [
                    _seed_rate(seed, right) - _seed_rate(seed, left) for seed in seed_data
                ],
            }
        )
    return {
        "rates": rates,
        "comparisons": comparisons,
        "resampling": "training_seed_then_task_then_episode; paired draws shared across arms",
        "inference_note": (
            "Descriptive percentile intervals only: three training seeds provide limited information "
            "about the training-seed population; no bootstrap fraction is a hypothesis-test p-value."
        ),
    }


def _seed_rate(seed: dict[str, Any], label: str) -> float:
    rows = seed["episodes"][label]
    return sum(bool(row["success"]) for row in rows.values()) / len(rows)


def aggregate(seed_data: list[dict[str, Any]], *, suite: str, draws: int, rng_seed: int) -> dict[str, Any]:
    seeds = [entry["seed"] for entry in seed_data]
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seed values must be unique")
    base_keys = set(seed_data[0]["episodes"][LABELS[0]])
    for entry in seed_data[1:]:
        keys = set(entry["episodes"][LABELS[0]])
        if keys != base_keys:
            raise ValueError(f"seed {entry['seed']}: episode keys differ across training seeds")

    per_seed: list[dict[str, Any]] = []
    for entry in seed_data:
        methods = {
            label: summarize_method(entry["episodes"][label], bootstrap_draws=draws, bootstrap_seed=rng_seed)
            for label in LABELS
        }
        comparisons = [
            pairwise(a, b, entry["episodes"][a], entry["episodes"][b])
            for i, a in enumerate(LABELS)
            for b in LABELS[i + 1 :]
        ]
        per_seed.append(
            {
                "training_seed": entry["seed"],
                "paired_summary": entry["paired_summary_path"],
                "paired_summary_sha256": entry["paired_summary_sha256"],
                "episode_paths": entry["episode_paths"],
                "episode_sha256": entry["episode_sha256"],
                "methods": methods,
                "pairwise": comparisons,
            }
        )

    across_seed: dict[str, Any] = {}
    for label in LABELS:
        values = [_seed_rate(entry, label) for entry in seed_data]
        across_seed[label] = {
            "per_training_seed_success_rate": values,
            "mean_training_seed_success_rate": statistics.mean(values),
            "sample_sd_across_training_seeds": statistics.stdev(values),
            "range": [min(values), max(values)],
        }
    mean_delta_table: list[dict[str, Any]] = []
    for i, left in enumerate(LABELS):
        for right in LABELS[i + 1 :]:
            values = [_seed_rate(entry, right) - _seed_rate(entry, left) for entry in seed_data]
            mean_delta_table.append(
                {
                    "label_a": left,
                    "label_b": right,
                    "per_training_seed_delta_b_minus_a": values,
                    "mean_delta_equal_weighted_over_seeds": statistics.mean(values),
                    "seeds_positive": sum(value > 0 for value in values),
                    "seeds_negative": sum(value < 0 for value in values),
                    "seeds_tied": sum(value == 0 for value in values),
                }
            )

    return {
        "schema_version": "acrosswam2-multiseed-paired-closed-loop/1.0",
        "status": "PASS",
        "suite": suite,
        "training_seeds": seeds,
        "simulator_seed": 0,
        "episode_pairing": "exact within every training seed and common keys across seeds",
        "per_training_seed": per_seed,
        "equal_weighted_seed_summary": across_seed,
        "paired_seed_delta_summary": mean_delta_table,
        "hierarchical_bootstrap": hierarchical_bootstrap(seed_data, draws=draws, rng_seed=rng_seed),
        "interpretation": (
            "Use training-seed means, per-seed paired deltas and hierarchical intervals together. "
            "Do not pool all rollout episodes as independent training replicates."
        ),
    }


def parse_seed_path(value: str) -> tuple[int, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--seed-summary must be SEED=PAIRED_SUMMARY_JSON")
    raw_seed, raw_path = value.split("=", 1)
    try:
        seed = int(raw_seed)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("seed must be an integer") from exc
    return seed, Path(raw_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-summary", action="append", type=parse_seed_path, required=True)
    parser.add_argument("--suite", default="libero_10")
    parser.add_argument("--bootstrap-draws", type=int, default=10000)
    parser.add_argument("--bootstrap-seed", type=int, default=20261004)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.seed_summary) < 2:
        parser.error("at least two --seed-summary values are required")
    seed_data = [load_paired_seed(seed, path.resolve(), args.suite) for seed, path in args.seed_summary]
    payload = aggregate(seed_data, suite=args.suite, draws=args.bootstrap_draws, rng_seed=args.bootstrap_seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], "output": str(args.output), "summary": payload["equal_weighted_seed_summary"], "paired_seed_delta_summary": payload["paired_seed_delta_summary"], "hierarchical_bootstrap": payload["hierarchical_bootstrap"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
