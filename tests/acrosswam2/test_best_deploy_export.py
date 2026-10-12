from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from tools.acrosswam2.export_best_deploy import (
    QWEN_EMBED_KEY,
    QWEN_LM_HEAD_KEY,
    export_best_deploy,
    resolve_best_checkpoint,
    sha256_file,
)


def _fake_run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    best = run / "checkpoints" / "best_step_7"
    best.mkdir(parents=True)
    save_file(
        {
            "policy_backend.fake.weight": torch.arange(6).reshape(2, 3),
            QWEN_EMBED_KEY: torch.arange(12).reshape(4, 3),
        },
        str(best / "model.safetensors"),
    )
    (best / "checkpoint_complete.json").write_text("{}\n", encoding="utf-8")
    (run / "checkpoints" / "best_checkpoint.json").write_text(
        json.dumps(
            {
                "checkpoint_path": str(best),
                "selection_metric": "val/action_mse",
                "metric": 0.25,
                "step": 7,
            }
        ),
        encoding="utf-8",
    )
    (run / "config.json").write_text('{"framework": {"name": "AcrossWAM2"}}\n', encoding="utf-8")
    (run / "config.yaml").write_text("framework:\n  name: AcrossWAM2\n", encoding="utf-8")
    (run / "dataset_statistics.json").write_text("{}\n", encoding="utf-8")
    return run


def test_export_uses_validation_selected_checkpoint_and_is_idempotent(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    out = tmp_path / "deploy"
    report = export_best_deploy(run, out)
    assert report["step"] == 7
    assert report["selection_metric"] == "val/action_mse"
    output = out / "final_model" / "pytorch_model.pt"
    state = torch.load(output, map_location="cpu")
    assert torch.equal(state["policy_backend.fake.weight"], torch.arange(6).reshape(2, 3))
    assert torch.equal(state[QWEN_LM_HEAD_KEY], state[QWEN_EMBED_KEY])
    assert state[QWEN_LM_HEAD_KEY].untyped_storage().data_ptr() == state[QWEN_EMBED_KEY].untyped_storage().data_ptr()
    assert report["restored_tied_aliases"] == {QWEN_LM_HEAD_KEY: QWEN_EMBED_KEY}
    assert report["output_sha256"] == sha256_file(output)
    assert export_best_deploy(run, out) == report


def test_export_rejects_incomplete_or_escaping_best_pointer(tmp_path: Path) -> None:
    run = _fake_run(tmp_path)
    best = run / "checkpoints" / "best_step_7"
    (best / "checkpoint_complete.json").unlink()
    with pytest.raises(FileNotFoundError, match="incomplete"):
        resolve_best_checkpoint(run)

    outside = tmp_path / "outside"
    outside.mkdir()
    (run / "checkpoints" / "best_checkpoint.json").write_text(
        json.dumps({"checkpoint_path": str(outside), "step": 7}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="escapes"):
        resolve_best_checkpoint(run)


def test_model_only_best_remains_exportable_without_a_full_resume_marker(tmp_path):
    run = _fake_run(tmp_path)
    best = run / 'checkpoints/best_step_7'
    (best / 'checkpoint_complete.json').rename(best / 'learning_curve_complete.json')
    (best / 'model_only_checkpoint.json').write_text(json.dumps({
        'schema': 'study-model-only/1', 'resume_supported': False, 'model': 'model.safetensors',
    }))
    report = export_best_deploy(run, tmp_path / 'deploy')
    assert report['step'] == 7
    assert not (best / 'checkpoint_complete.json').exists()
