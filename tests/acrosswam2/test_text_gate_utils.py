from tools.acrosswam2.text_gate_utils import (
    cluster_bootstrap_ci,
    constrained_permutation,
    normalize_instruction,
    select_stratified_samples,
    task_family,
    token_jaccard,
)


def test_normalization_and_semantic_family_collapse_variants() -> None:
    assert normalize_instruction(" Pick-up,  Bowl! ") == "pick up bowl"
    first = "pick up the black bowl on the stove and place it on the plate"
    second = "pick up the black bowl next to the ramekin and place it on the plate"
    assert task_family(first) == task_family(second)
    assert token_jaccard(first, first) == 1.0


def test_stratified_selection_is_unique_balanced_and_stable() -> None:
    candidates = []
    for task_index in range(8):
        for step in range(5):
            candidates.append(
                {
                    "mixture_index": task_index * 10 + step,
                    "dataset": "fixture",
                    "episode_id": task_index,
                    "step": step,
                    "task": f"unique task {task_index}",
                }
            )
    first = select_stratified_samples(candidates, num_samples=24, seed=7, min_families=8)
    second = select_stratified_samples(candidates, num_samples=24, seed=7, min_families=8)
    assert first == second
    assert len({(item["episode_id"], item["step"]) for item in first}) == 24
    counts = {}
    for item in first:
        counts[item["task"]] = counts.get(item["task"], 0) + 1
    assert set(counts.values()) == {3}


def test_constrained_permutation_has_no_exact_or_semantic_self_match() -> None:
    instructions = [f"perform semantically distinct operation number {index}" for index in range(12)]
    families = [f"family-{index}" for index in range(12)]
    permutation = constrained_permutation(
        instructions, families, seed=2026, max_jaccard=0.8
    )
    assert sorted(permutation) == list(range(12))
    for target, source in enumerate(permutation):
        assert source != target
        assert families[source] != families[target]


def test_cluster_bootstrap_reports_positive_paired_effect() -> None:
    result = cluster_bootstrap_ci(
        [0.1, 0.2, 0.3, 0.4], ["a", "a", "b", "b"], seed=9, draws=2_000
    )
    assert result["macro_mean"] == 0.25
    assert result["ci95_low"] > 0.0
    assert result["probability_positive"] == 1.0
