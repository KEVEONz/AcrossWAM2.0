from __future__ import annotations

import json

import torch
import yaml

from starVLA.model.framework.share_tools import read_mode_config as framework_read_mode_config
from starVLA.model.tools import read_mode_config as client_read_mode_config


def test_reload_prefers_immutable_full_json_over_pruned_access_yaml(tmp_path) -> None:
    run_dir = tmp_path / "run"
    final_dir = run_dir / "final_model"
    final_dir.mkdir(parents=True)
    checkpoint = final_dir / "pytorch_model.pt"
    torch.save({}, checkpoint)

    full = {
        "framework": {
            "name": "AcrossWAM2",
            "acrosswam2": {"experiment_id": "E2R-S0", "world": {"mode": "residual"}},
        }
    }
    pruned = {"framework": {"name": "AcrossWAM2"}}
    (run_dir / "config.json").write_text(json.dumps(full), encoding="utf-8")
    (run_dir / "config.yaml").write_text(yaml.safe_dump(pruned), encoding="utf-8")
    (run_dir / "dataset_statistics.json").write_text("{}", encoding="utf-8")

    for read_mode_config in (framework_read_mode_config, client_read_mode_config):
        loaded, stats = read_mode_config(checkpoint)
        assert loaded == full
        assert stats == {}
