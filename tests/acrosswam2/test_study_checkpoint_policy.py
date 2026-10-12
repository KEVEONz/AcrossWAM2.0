from pathlib import Path

import pytest

from tools.acrosswam2.study_checkpoint_policy import compact_study_checkpoints


def make_checkpoint(run, name):
    p = run / 'checkpoints' / name
    p.mkdir(parents=True)
    (p / 'checkpoint_complete.json').write_text('{}')
    (p / 'model.safetensors').write_bytes(name.encode())
    (p / 'optimizer.bin').write_bytes(b'optimizer-state')
    return p


def test_active_policy_preserves_latest_resume_best_and_all_model_bytes(tmp_path):
    run = tmp_path / 'formal_study_flow'
    old = make_checkpoint(run, 'steps_25000')
    latest = make_checkpoint(run, 'steps_50000')
    best = make_checkpoint(run, 'best_step_49000')
    compact_study_checkpoints(run, study_root=tmp_path)
    assert (old / 'model.safetensors').read_bytes() == b'steps_25000'
    assert (old / 'learning_curve_complete.json').exists()
    assert not (old / 'optimizer.bin').exists()
    assert not (old / 'checkpoint_complete.json').exists()
    assert (latest / 'optimizer.bin').exists() and (best / 'optimizer.bin').exists()
    compact_study_checkpoints(run, study_root=tmp_path)
    final = make_checkpoint(run, 'final_step_75000')
    compact_study_checkpoints(run, study_root=tmp_path, finished=True)
    assert (final / 'optimizer.bin').exists()
    assert (best / 'model.safetensors').read_bytes() == b'best_step_49000'
    assert not (best / 'optimizer.bin').exists()


def test_policy_refuses_historical_runs_and_unfinished_finalization(tmp_path):
    with pytest.raises(ValueError):
        compact_study_checkpoints(tmp_path / 'historical_run', study_root=tmp_path)
    run = tmp_path / 'formal_study_flow'
    make_checkpoint(run, 'steps_25000')
    with pytest.raises(ValueError):
        compact_study_checkpoints(run, study_root=tmp_path, finished=True)
