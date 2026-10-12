from __future__ import annotations

import hashlib

import pytest
import torch

from starVLA.model.framework.acrosswam2.vam2_provider import (
    MockVAM2Provider,
    SUPPORTED_SCHEMA,
    VAM2Request,
    build_cache_key,
)


def _request(instruction: str = "fold the towel", context_hash: str = "frames-a") -> VAM2Request:
    return VAM2Request(
        schema_version=SUPPORTED_SCHEMA,
        request_id="req-1",
        episode_id="ep-1",
        segment_id="seg-0",
        observation_time_s=1.0,
        context_hash=context_hash,
        instruction=instruction,
        instruction_hash=hashlib.sha256(instruction.encode()).hexdigest(),
        camera_ids=(0, 1),
        frame_times_s=(0.0, 0.0),
        frame_roles=("context", "context"),
        target_times_s=(0.2, 0.4),
        num_samples=1,
        seed=7,
        task_profile="robot_prediction",
        sampling_config={"steps": 4},
    )


def test_cache_key_changes_with_text_context_and_teacher() -> None:
    provider = MockVAM2Provider(torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
    capabilities = provider.capabilities()
    base = build_cache_key(_request(), capabilities)
    assert base != build_cache_key(_request(instruction="open the drawer"), capabilities)
    assert base != build_cache_key(_request(context_hash="frames-b"), capabilities)


def test_mock_response_is_identity_checked_and_marked_mock() -> None:
    provider = MockVAM2Provider(torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
    request = _request()
    response = provider.predict(request, timeout_s=1.0)
    assert response.status == "ok"
    assert response.mock is True
    response.validate_for(request, provider.capabilities())


def test_timeout_is_explicit_and_has_no_tensor() -> None:
    provider = MockVAM2Provider(torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool))
    response = provider.predict(_request(), timeout_s=0.0)
    assert response.status == "timeout"
    assert response.tensor is None


def test_unknown_schema_and_bad_instruction_hash_fail_closed() -> None:
    request = _request()
    with pytest.raises(ValueError, match="unsupported"):
        VAM2Request(**{**request.__dict__, "schema_version": "unknown"}).validate()
    with pytest.raises(ValueError, match="instruction_hash"):
        VAM2Request(**{**request.__dict__, "instruction_hash": "wrong"}).validate()
