from __future__ import annotations

import hashlib
import json

import pytest

from examples.Robotwin.eval_files.robotwin_batch_bridge import (
    load_paired_seed_schedule,
    paired_seed_candidate,
)
from examples.Robotwin.eval_files.robotwin_recovery import EvaluationInfrastructureError


def _manifest(path, *, seeds=None):
    core = {
        "schema": "robotwin-paired-accepted-seeds/1",
        "episodes_per_task": 2,
        "tasks": {"dump_bin_bigbin": seeds if seeds is not None else [100007, 100012]},
    }
    encoded = json.dumps(core, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
    path.write_text(json.dumps({**core, "manifest_sha256": hashlib.sha256(encoded).hexdigest()}))


def test_paired_schedule_has_exact_order_and_fails_on_tamper(monkeypatch, tmp_path):
    path = tmp_path / "paired.json"
    _manifest(path)
    monkeypatch.setenv("ROBOTWIN_PAIRED_SEED_MANIFEST", str(path))
    seeds, sha = load_paired_seed_schedule("dump_bin_bigbin", 2)
    assert seeds == [100007, 100012] and len(sha) == 64
    payload = json.loads(path.read_text())
    payload["tasks"]["dump_bin_bigbin"][1] = 100013
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="checksum"):
        load_paired_seed_schedule("dump_bin_bigbin", 2)


def test_paired_schedule_rejects_missing_or_repeated_seeds(monkeypatch, tmp_path):
    path = tmp_path / "paired.json"
    monkeypatch.setenv("ROBOTWIN_PAIRED_SEED_MANIFEST", str(path))
    _manifest(path, seeds=[100007, 100007])
    with pytest.raises(ValueError, match="Invalid paired seed schedule"):
        load_paired_seed_schedule("dump_bin_bigbin", 2)
    _manifest(path)
    with pytest.raises(ValueError, match="Invalid paired seed schedule"):
        load_paired_seed_schedule("another_task", 2)


def test_paired_seed_retry_never_substitutes_and_is_bounded():
    attempts = {}
    for _ in range(3):
        assert paired_seed_candidate([100007, 100012], 0, 0, None, attempts, 3) == 100007
    with pytest.raises(EvaluationInfrastructureError, match="refusing to substitute"):
        paired_seed_candidate([100007, 100012], 0, 0, None, attempts, 3)
    assert paired_seed_candidate([100007, 100012], 1, 0, None, attempts, 3) == 100012
    with pytest.raises(EvaluationInfrastructureError, match="Recovery seed differs"):
        paired_seed_candidate([100007, 100012], 1, 0, 100013, attempts, 3)
