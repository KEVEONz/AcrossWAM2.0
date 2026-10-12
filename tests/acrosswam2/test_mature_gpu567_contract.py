from __future__ import annotations

import copy
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]


def _config(arm: str) -> dict:
    return yaml.safe_load(
        (ROOT / f"starVLA/config/training/acrosswam2_libero_{arm}_mature_gpu567_s0.yaml").read_text()
    )


def test_three_card_mature_arms_have_identical_exposure_and_optimizer() -> None:
    configs = [_config(arm) for arm in ("e2r", "e2d", "e2w", "e1")]
    for cfg in configs:
        assert cfg["seed"] == 0
        assert cfg["datasets"] == configs[0]["datasets"]
        assert cfg["trainer"] == configs[0]["trainer"]
        assert cfg["datasets"]["vla_data"]["per_device_batch_size"] * 3 == 96
        assert cfg["trainer"]["max_train_steps"] == 25000
        assert cfg["trainer"]["freeze"]["vlm_mode"] == "full"
        assert cfg["trainer"]["resume_from_checkpoint"] is None
        assert cfg["datasets"]["vla_data"]["train_split_all"] is False


def test_direct_residual_differ_only_in_registered_world_parameterization() -> None:
    residual = copy.deepcopy(_config("e2r")["framework"]["acrosswam2"])
    direct = _config("e2d")["framework"]["acrosswam2"]
    residual["experiment_id"] = direct["experiment_id"]
    residual["world"]["mode"] = "direct"
    assert residual == direct
    for arm in ("e1", "e2w"):
        cfg = _config(arm)["framework"]["acrosswam2"]
        assert cfg["world"]["mode"] == "none"
        assert cfg["loss"]["future_weight"] == cfg["loss"]["anchor_weight"] == 0.0


def test_launcher_is_scoped_to_gpu567_and_three_workers() -> None:
    script = (ROOT / "experiments/run_scripts/run_e2_mature_gpu567.sh").read_text()
    assert "export CUDA_VISIBLE_DEVICES=5,6,7" in script
    assert "--nproc_per_node 3" in script
    assert "-i 5,6,7" in script
    assert "--nproc_per_node 4" not in script
    assert "utilization.gpu" not in script
    assert "flock -n" in script


def test_mature_paired_eval_uses_validation_best_exports_and_gpu567() -> None:
    script = (ROOT / "experiments/run_scripts/run_e2_mature_gpu567_paired_eval.sh").read_text()
    for arm in ("e1", "e2d", "e2r", "e2w"):
        assert f"results/deploy/{arm}_mature_gpu567_s0_best" in script
    assert 'LIBERO_RUN_GROUP="acrosswam2_mature_gpu567_${name}_s0"' in script
    assert "export_manifest.json" in script
    assert "output_sha256" in script
    assert "sha256sum" in script
    assert "GPUS=(5 6 7 5)" in script
    assert "-i 5,6,7" in script
    assert "MAX_TASKS=\"${MAX_TASKS:-10}\"" in script
    assert "NUM_TRIALS_PER_TASK=\"${NUM_TRIALS_PER_TASK:-10}\"" in script
    assert "EVAL_ACTION_CHUNK_LEN=\"${EVAL_ACTION_CHUNK_LEN:-8}\"" in script
    assert "checkpoints/final_step" not in script


def test_nonsaturated_queue_waits_for_spatial_and_runs_libero10() -> None:
    script = (ROOT / "experiments/run_scripts/run_e2_mature_gpu567_nonsaturated_queue.sh").read_text()
    assert "mature_paired_eval.status" in script
    assert '[[ "$spatial_status" != "0" ]]' in script
    assert "export TASK_SUITE=libero_10" in script
    assert "run_e2_mature_gpu567_paired_eval.sh" in script
