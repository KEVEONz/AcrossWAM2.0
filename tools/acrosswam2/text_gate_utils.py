from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def normalize_instruction(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    normalized = re.sub(r"[^\w]+", " ", normalized, flags=re.UNICODE)
    return " ".join(normalized.split())


def task_family(text: str) -> str:
    """Collapse obvious LIBERO lexical variants into semantic task families."""
    value = normalize_instruction(text)
    if "pick up the black bowl" in value and "place it on the plate" in value:
        return "pick_black_bowl_from_location_to_plate"
    if value.startswith("pick up the") and "place it in the basket" in value:
        return "pick_object_to_basket"
    if value.startswith("put both") and "in the basket" in value:
        return "put_two_objects_in_basket"
    if value.startswith("put both") and "on the stove" in value:
        return "put_two_objects_on_stove"
    if value.startswith("put the bowl on"):
        return "put_bowl_on_surface"
    if value.startswith("put the wine bottle"):
        return "put_wine_bottle_on_surface"
    if value.startswith("open the") and "put the bowl inside" in value:
        return "open_drawer_and_put_bowl"
    if "turn on the stove" in value and "put" in value:
        return "activate_stove_and_place_object"
    if value == "turn on the stove":
        return "activate_stove"
    if "microwave" in value and "close it" in value:
        return "place_object_in_microwave_and_close"
    if "drawer" in value and "close it" in value:
        return "place_object_in_drawer_and_close"
    if value.startswith("push the plate"):
        return "push_plate"
    if "cream cheese in the bowl" in value:
        return "place_object_in_bowl"
    if "book" in value and "caddy" in value:
        return "place_object_in_caddy"
    return value


def token_jaccard(left: str, right: str) -> float:
    left_tokens = set(normalize_instruction(left).split())
    right_tokens = set(normalize_instruction(right).split())
    union = left_tokens | right_tokens
    return float(len(left_tokens & right_tokens) / len(union)) if union else 1.0


def stable_hash(value: Any) -> str:
    return hashlib.sha256(repr(value).encode("utf-8")).hexdigest()


def select_stratified_samples(
    candidates: Sequence[dict[str, Any]],
    *,
    num_samples: int,
    seed: int,
    min_families: int,
) -> list[dict[str, Any]]:
    """Select unique task-balanced samples by round-robin over exact tasks."""
    unique: dict[tuple[str, int, int], dict[str, Any]] = {}
    for raw in candidates:
        item = dict(raw)
        item["task"] = str(item["task"])
        item["normalized_instruction"] = normalize_instruction(item["task"])
        item["task_family"] = task_family(item["task"])
        identity = (str(item["dataset"]), int(item["episode_id"]), int(item["step"]))
        unique.setdefault(identity, item)

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in unique.values():
        grouped[item["normalized_instruction"]].append(item)
    if not grouped:
        raise ValueError("no text-gate candidates were available")

    for task, items in grouped.items():
        items.sort(key=lambda item: stable_hash((seed, task, item["episode_id"], item["step"])))
    task_order = sorted(grouped, key=lambda task: stable_hash((seed, task)))
    selected: list[dict[str, Any]] = []
    depth = 0
    while len(selected) < num_samples:
        added = False
        for task in task_order:
            if depth < len(grouped[task]):
                selected.append(grouped[task][depth])
                added = True
                if len(selected) == num_samples:
                    break
        if not added:
            break
        depth += 1
    if len(selected) < num_samples:
        raise ValueError(f"requested {num_samples} unique samples, only {len(selected)} are available")
    families = {item["task_family"] for item in selected}
    if len(families) < min_families:
        raise ValueError(
            f"text gate requires at least {min_families} task families, selected only {len(families)}"
        )
    return selected


def constrained_permutation(
    instructions: Sequence[str],
    families: Sequence[str],
    *,
    seed: int,
    max_jaccard: float,
) -> list[int]:
    """Find a one-to-one semantic derangement with deterministic matching."""
    if len(instructions) != len(families):
        raise ValueError("instructions and families must have equal length")
    size = len(instructions)
    if size < 2:
        raise ValueError("text shuffle gate requires at least two examples")
    normalized = [normalize_instruction(value) for value in instructions]
    rng = np.random.default_rng(int(seed))
    candidates: list[list[int]] = []
    for target in range(size):
        valid = [
            source
            for source in range(size)
            if source != target
            and normalized[source] != normalized[target]
            and families[source] != families[target]
            and token_jaccard(instructions[source], instructions[target]) <= float(max_jaccard)
        ]
        rng.shuffle(valid)
        if not valid:
            raise ValueError(f"no semantically valid shuffled source for target sample {target}")
        candidates.append(valid)

    source_to_target: dict[int, int] = {}

    def assign(target: int, visited_sources: set[int]) -> bool:
        for source in candidates[target]:
            if source in visited_sources:
                continue
            visited_sources.add(source)
            previous_target = source_to_target.get(source)
            if previous_target is None or assign(previous_target, visited_sources):
                source_to_target[source] = target
                return True
        return False

    target_order = sorted(range(size), key=lambda index: (len(candidates[index]), stable_hash((seed, index))))
    for target in target_order:
        if not assign(target, set()):
            raise ValueError("unable to construct a complete semantic derangement")
    permutation = [-1] * size
    for source, target in source_to_target.items():
        permutation[target] = source
    if sorted(permutation) != list(range(size)):
        raise RuntimeError("semantic derangement is not a permutation")
    return permutation


def cluster_bootstrap_ci(
    deltas: Sequence[float],
    clusters: Sequence[str],
    *,
    seed: int,
    draws: int = 10_000,
) -> dict[str, float | int]:
    """Macro-average paired deltas with task-cluster bootstrap confidence intervals."""
    if len(deltas) != len(clusters) or not deltas:
        raise ValueError("deltas and clusters must be non-empty and have equal length")
    grouped: dict[str, list[float]] = defaultdict(list)
    for delta, cluster in zip(deltas, clusters):
        grouped[str(cluster)].append(float(delta))
    cluster_means = np.asarray([np.mean(grouped[key]) for key in sorted(grouped)], dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    indices = rng.integers(0, len(cluster_means), size=(int(draws), len(cluster_means)))
    bootstrap = cluster_means[indices].mean(axis=1)
    return {
        "macro_mean": float(cluster_means.mean()),
        "ci95_low": float(np.quantile(bootstrap, 0.025)),
        "ci95_high": float(np.quantile(bootstrap, 0.975)),
        "probability_positive": float(np.mean(bootstrap > 0.0)),
        "num_clusters": int(len(cluster_means)),
        "draws": int(draws),
    }
