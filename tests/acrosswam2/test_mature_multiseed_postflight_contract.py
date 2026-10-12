from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_multiseed_postflight_uses_best_checkpoint_and_gpu4_paired_protocol():
    script = (ROOT / "experiments/run_scripts/run_mature_multiseed_postflight_gpu4.sh").read_text()
    assert "checkpoints/final_step_25000/checkpoint_complete.json" in script
    assert "checkpoints/best_checkpoint.json" in script
    assert "tools/acrosswam2/export_best_deploy.py" in script
    assert "export_manifest.json" in script and "output_sha256" in script
    assert "--run-dir \"$RUN_DIR\" --out-dir \"$DEPLOY\"" in script
    assert "export GPU_ID=4 EVAL_GPU_ID=4" in script
    assert "EVAL_ACTION_CHUNK_LEN=8" in script
    assert "NUM_TRIALS_PER_TASK=10" in script and "MAX_TASKS=10" in script
    assert "ACROSSWAM2_LANGUAGE_ARM=correct" in script
    assert "unset ACROSSWAM2_LANGUAGE_MANIFEST ACROSSWAM2_WORLD_GATE_OVERRIDE" in script
    for arm in ("e1", "e2d", "e2r", "e2w"):
        assert f'--run "{arm}=' in script
