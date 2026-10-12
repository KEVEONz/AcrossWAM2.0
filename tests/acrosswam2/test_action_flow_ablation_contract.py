from __future__ import annotations

import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "manifests/action_flow_ablation_gpu567_s0_v1.json"


def test_action_flow_ablation_configs_and_manifest_are_frozen_and_matched() -> None:
    payload = json.loads(MANIFEST.read_text())
    recorded = payload.pop("manifest_sha256")
    calculated = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    ).hexdigest()
    assert recorded == calculated
    assert payload["status"] == "FROZEN"
    assert payload["gpu_ids"] == [5, 6, 7]
    assert payload["seed"] == 0 and payload["effective_batch"] == 96
    assert payload["max_train_steps"] == 25_000 and payload["smoke_steps"] == 200
    configs = {}
    for arm, record in payload["configs"].items():
        # The immutable manifest retains the original host path. Resolve the
        # versioned config in this checkout and still require its exact hash.
        path = ROOT / "starVLA/config/training" / Path(record["config"]).name
        assert path.is_file()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]
        configs[arm] = yaml.safe_load(path.read_text())

    no_world = configs["flow_no_world"]
    direct = configs["flow_direct"]
    assert no_world["seed"] == direct["seed"] == 0
    assert no_world["trainer"]["max_train_steps"] == direct["trainer"]["max_train_steps"] == 25_000
    assert no_world["datasets"] == direct["datasets"]
    no_world_policy = no_world["framework"]["acrosswam2"]
    direct_policy = direct["framework"]["acrosswam2"]
    assert no_world_policy["action"] == direct_policy["action"]
    assert no_world_policy["action"]["kind"] == "flow"
    assert no_world_policy["action"]["flow_steps"] == 4
    assert no_world_policy["action"]["flow_validation_seed"] == 20261004
    assert no_world_policy["world"]["mode"] == "none"
    assert direct_policy["world"]["mode"] == "direct"
    assert no_world_policy["loss"]["future_weight"] == 0
    assert direct_policy["loss"]["future_weight"] > 0


def test_action_flow_launcher_respects_only_registered_cards_and_rng_contract() -> None:
    script = (ROOT / "experiments/run_scripts/run_action_flow_ablation_gpu567_s0.sh").read_text()
    assert 'export CUDA_VISIBLE_DEVICES="5,6,7"' in script
    assert 'nvidia-smi --query-gpu=index,memory.free' in script
    assert "ACROSSWAM2_FLOW_SAMPLE_SEED" in script
    assert "MIN_FREE_MEMORY_MIB" in script
    assert "--trainer.max_train_steps 200" in script
    assert "--nproc_per_node 3" in script
    assert "0,1,2,3" not in script
