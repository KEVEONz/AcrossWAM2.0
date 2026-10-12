from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def test_world_gate_launcher_is_paired_gpu4_and_validation_best_only():
    script = (ROOT / "experiments/run_scripts/run_world_gate_cf_gpu4.sh").read_text()
    assert "logs/language_cf/full_queue.status" in script
    assert "export GPU_ID=4 EVAL_GPU_ID=4" in script
    assert "-i 4" in script
    assert "ACROSSWAM2_WORLD_GATE_OVERRIDE=0" in script
    assert "unset ACROSSWAM2_WORLD_GATE_OVERRIDE" in script
    assert "export_manifest.json" in script
    assert "output_sha256" in script
    assert "e2d_default" in script and "e2d_gatezero" in script
    assert "e2r_default" in script and "e2r_gatezero" in script
    assert "--suite \"$TASK_SUITE\"" in script
