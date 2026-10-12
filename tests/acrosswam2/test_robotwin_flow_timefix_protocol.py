from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import torch
import yaml

from starVLA.dataloader.lerobot_datasets import _sample_video_delta_indices
from starVLA.model.framework.acrosswam2.config import AcrossWAM2Config, validate_experiment_contract
from starVLA.model.framework.acrosswam2.targets import select_future_frame_indices


ROOT = Path(__file__).resolve().parents[2]


def test_robotwin_flow_timefix_manifest_and_config_fairness():
    manifest = json.loads((ROOT / "manifests/robotwin_flow_timefix_20261012_s0.json").read_text())
    recorded = manifest.pop("manifest_sha256")
    calculated = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    assert recorded == calculated
    assert manifest["gpu_ids"] == [1, 2, 3, 5]
    configs = {}
    for arm, path in manifest["configs"].items():
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == manifest["source_sha256"][path]
        configs[arm] = yaml.safe_load((ROOT / path).read_text())
    baseline, direct = configs["e1flow"], configs["e2dflow"]
    for cfg in configs.values():
        parsed = AcrossWAM2Config.from_omegaconf(cfg)
        validate_experiment_contract(parsed)
        assert parsed.vam2.enabled is False
        assert parsed.action.kind == "flow" and parsed.action.horizon == 36
        assert parsed.action.state_dim == parsed.action.action_dim == 16
        assert parsed.target.encoder_name == "openclip_convnext_large_d_320"
        assert cfg["datasets"]["vla_data"]["num_frames"] == 7
        assert cfg["trainer"]["resume_from_checkpoint"] is None
        assert cfg["trainer"]["pretrained_checkpoint"] is None
        assert len(manifest["gpu_ids"]) * cfg["datasets"]["vla_data"]["per_device_batch_size"] * cfg["trainer"]["gradient_accumulation_steps"] == manifest["effective_batch"] == 96
        assert cfg["trainer"]["max_train_steps"] == 25000
        assert "timefix" in cfg["run_root_dir"]
    comparable = copy.deepcopy(direct)
    comparable["run_id"] = baseline["run_id"]
    comparable["framework"]["acrosswam2"]["experiment_id"] = baseline["framework"]["acrosswam2"]["experiment_id"]
    comparable["framework"]["acrosswam2"]["world"]["mode"] = "none"
    comparable["framework"]["acrosswam2"]["loss"] = baseline["framework"]["acrosswam2"]["loss"]
    assert comparable == baseline
    assert direct["framework"]["acrosswam2"]["world"]["mode"] == "direct"
    assert direct["framework"]["acrosswam2"]["loss"]["future_weight"] > 0


def test_h36_video_sampling_covers_both_physical_world_targets():
    indices = _sample_video_delta_indices(range(36), 7, include_window_end=True)
    assert indices == [0, 6, 12, 18, 24, 30, 36]
    times = torch.tensor([indices], dtype=torch.float32) / 30.0
    chosen, valid = select_future_frame_indices(
        times, torch.ones_like(times, dtype=torch.bool), torch.tensor([[0.2, 0.4]]), tolerance_s=0.026,
    )
    assert chosen.tolist() == [[1, 2]]
    assert valid.all()
