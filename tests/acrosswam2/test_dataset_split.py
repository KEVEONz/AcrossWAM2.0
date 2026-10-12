from pathlib import Path

from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.datasets import select_validation_episode_ids


ROOT = Path(__file__).resolve().parents[2]


def test_all_acrosswam2_configs_reserve_validation_episodes() -> None:
    configs = sorted((ROOT / "starVLA/config/training").glob("acrosswam2_libero_*.yaml"))
    assert configs
    for path in configs:
        cfg = OmegaConf.load(path)
        assert cfg.datasets.vla_data.train_split_all is False, path.name
        assert 0.0 < float(cfg.datasets.vla_data.val_tail_ratio) < 1.0, path.name
        assert cfg.datasets.vla_data.val_split_strategy == "task_stratified", path.name
        assert int(cfg.datasets.vla_data.val_split_seed) == 2026, path.name


def test_task_stratified_split_is_stable_disjoint_and_covers_every_task() -> None:
    episode_ids = list(range(12))
    tasks = ["task-a"] * 4 + ["task-b"] * 3 + ["task-c"] * 5
    first = select_validation_episode_ids(
        episode_ids, tasks, ratio=0.01, strategy="task_stratified", seed=2026
    )
    second = select_validation_episode_ids(
        episode_ids, tasks, ratio=0.01, strategy="task_stratified", seed=2026
    )
    assert first == second
    assert len(first) == 3
    selected_tasks = {task for episode_id, task in zip(episode_ids, tasks) if episode_id in first}
    assert selected_tasks == {"task-a", "task-b", "task-c"}
    for task in selected_tasks:
        assert any(ep not in first for ep, label in zip(episode_ids, tasks) if label == task)


def test_tail_split_remains_backward_compatible() -> None:
    selected = select_validation_episode_ids(
        list(range(10)), ["same"] * 10, ratio=0.2, strategy="tail", seed=7
    )
    assert selected == {8, 9}
