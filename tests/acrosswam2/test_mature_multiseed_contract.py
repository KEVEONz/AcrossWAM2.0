from __future__ import annotations

import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
ARMS = ("e1", "e2d", "e2r", "e2w")


def _config(arm: str, seed: int) -> dict:
    return yaml.safe_load(
        (ROOT / f"starVLA/config/training/acrosswam2_libero_{arm}_mature_gpu567_s{seed}.yaml").read_text()
    )


def test_seed_continuations_match_frozen_seed0_except_registered_identifiers() -> None:
    for seed in (1, 2):
        manifest = json.loads((ROOT / f"manifests/e2_mature_gpu567_s{seed}_queue.json").read_text())
        assert manifest["gpu_ids"] == [5, 6, 7]
        assert manifest["effective_batch"] == 96
        assert manifest["order"] == list(ARMS)
        for arm in ARMS:
            old = _config(arm, 0)
            new = _config(arm, seed)
            assert new["seed"] == seed
            assert new["run_id"] == f"acrosswam2_libero_{arm}_mature_gpu567_s{seed}"
            assert new["datasets"] == old["datasets"]
            assert new["trainer"] == old["trainer"]
            old_world = old["framework"]["acrosswam2"]
            new_world = new["framework"]["acrosswam2"]
            for identity in ("experiment_id", "comparison_group"):
                old_world.pop(identity)
                new_world.pop(identity)
            assert new_world == old_world
            assert manifest["configs"][arm]["world_mode"] == new_world["world"]["mode"]


def test_multiseed_launcher_is_strictly_three_card_and_resume_is_same_run() -> None:
    script = (ROOT / "experiments/run_scripts/run_e2_mature_gpu567_multiseed.sh").read_text()
    assert "export CUDA_VISIBLE_DEVICES=5,6,7" in script
    assert "--nproc_per_node 3" in script
    assert "-i 5,6,7" in script
    assert "checkpoint_complete.json" in script
    assert "--trainer.resume_from_checkpoint" in script
    assert "config hash changed" in script
    assert "--nproc_per_node 4" not in script
