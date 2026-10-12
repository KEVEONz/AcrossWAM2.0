from pathlib import Path

from tools.acrosswam2.deduplicate_checkpoints import deduplicate


def test_deduplication_preserves_every_byte_and_unique_snapshot(tmp_path):
    for name in ["best_step_2", "final_step_2", "steps_1"]:
        p = tmp_path / "checkpoints" / name
        p.mkdir(parents=True)
        (p / "checkpoint_complete.json").write_text("{}")
        (p / "model.safetensors").write_bytes(b"same" if name != "steps_1" else b"old!")
        (p / "optimizer.bin").write_bytes(b"optimizer")
    (tmp_path / "final_model").mkdir()
    (tmp_path / "final_model/pytorch_model.pt").write_bytes(b"deploy")
    result = deduplicate(tmp_path, apply=True)
    assert result["saved_bytes"] == len(b"sameoptimizer")
    for name in ["model.safetensors", "optimizer.bin"]:
        assert (tmp_path / "checkpoints/best_step_2" / name).samefile(tmp_path / "checkpoints/final_step_2" / name)
    assert (tmp_path / "checkpoints/steps_1/model.safetensors").read_bytes() == b"old!"
    assert deduplicate(tmp_path, apply=True)["saved_bytes"] == 0


def test_incomplete_run_is_not_modified(tmp_path):
    p = tmp_path / "checkpoints/steps_2"
    p.mkdir(parents=True)
    (p / "model.safetensors").write_bytes(b"live")
    assert deduplicate(tmp_path, apply=True)["status"] == "SKIP_NOT_FINAL"
    assert (p / "model.safetensors").read_bytes() == b"live"
