from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from starVLA.model.framework.acrosswam2.vam2_native_bridge import (
    FIXTURE_SCHEMA,
    WAMInput,
    from_vam_fixture,
    to_vam_fixture,
)


def _request() -> WAMInput:
    return WAMInput(
        episode_id="ep-1",
        segment_id="seg-0",
        observation_time_s=1.0,
        context_video=torch.zeros(2, 2, 3, 3, 8, 8),
        context_valid_mask=torch.ones(2, 2, 3, dtype=torch.bool),
        context_times_s=torch.tensor([[[0.6, 0.8, 1.0], [0.6, 0.8, 1.0]]] * 2),
        camera_ids=(0, 1),
        instructions=("fold towel", "open drawer"),
        target_times_s=torch.tensor([[1.2, 1.4], [1.2, 1.4]]),
        state=torch.randn(2, 32),
        actions=torch.randn(2, 50, 32),
    )


def _output(request: WAMInput) -> dict:
    return {
        "schema_version": FIXTURE_SCHEMA,
        "episode_id": request.episode_id,
        "segment_id": request.segment_id,
        "target_times_s": request.target_times_s.clone(),
        "video_valid_mask": torch.ones(2, 2, dtype=torch.bool),
        "video_latents": torch.zeros(2, 48, 2, 4, 4),
        "feature_taps": {"dit.layer_12": torch.zeros(2, 2, 8)},
        "predicted_amst": {
            "tokens": torch.zeros(2, 2, 4, 16),
            "valid_mask": torch.ones(2, 2, 4, dtype=torch.bool),
            "confidence": torch.ones(2, 2, 4),
            "type_ids": torch.zeros(2, 2, 4, dtype=torch.long),
        },
        "metadata": {"weight_hash": "fixture-only"},
    }


def test_fixture_roundtrip_preserves_time_view_and_excludes_robot_inputs() -> None:
    request = _request()
    payload = to_vam_fixture(request)
    assert payload["camera_ids"] == (0, 1)
    assert torch.equal(payload["context_video"], request.context_video)
    assert set(payload).isdisjoint({"state", "actions", "proprio", "embodiment", "value"})
    result = from_vam_fixture(_output(request), request)
    assert result.video_latents.shape == (2, 48, 2, 4, 4)
    assert result.predicted_amst is not None
    assert result.predicted_amst.valid_mask.shape == (2, 2, 4)


def test_future_context_leakage_is_rejected() -> None:
    request = _request()
    times = request.context_times_s.clone()
    times[0, 0, -1] = 1.2
    with pytest.raises(ValueError, match="GT future leaked"):
        to_vam_fixture(replace(request, context_times_s=times))


def test_view_count_and_target_time_contracts_fail_closed() -> None:
    request = _request()
    with pytest.raises(ValueError, match="camera IDs"):
        to_vam_fixture(replace(request, camera_ids=(0,)))
    with pytest.raises(ValueError, match="strictly future"):
        to_vam_fixture(replace(request, target_times_s=torch.tensor([[1.0, 1.4], [1.2, 1.4]])))


def test_stale_episode_or_time_output_is_rejected() -> None:
    request = _request()
    output = _output(request)
    output["segment_id"] = "seg-previous"
    with pytest.raises(ValueError, match="stale"):
        from_vam_fixture(output, request)
    output = _output(request)
    output["target_times_s"][0, 0] = 1.3
    with pytest.raises(ValueError, match="target times differ"):
        from_vam_fixture(output, request)


def test_latent_and_amst_masks_fail_closed() -> None:
    request = _request()
    output = _output(request)
    output["video_latents"] = torch.zeros(2, 47, 2, 4, 4)
    with pytest.raises(ValueError, match="video_latents"):
        from_vam_fixture(output, request)
    output = _output(request)
    output["predicted_amst"]["valid_mask"][0, 0, 0] = False
    with pytest.raises(ValueError, match="zero confidence"):
        from_vam_fixture(output, request)


def test_schema_and_empty_response_fail_closed() -> None:
    request = _request()
    output = _output(request)
    output["schema_version"] = "unknown"
    with pytest.raises(ValueError, match="unsupported"):
        from_vam_fixture(output, request)
    output = _output(request)
    output["video_latents"] = None
    output["feature_taps"] = {}
    output["predicted_amst"] = None
    with pytest.raises(ValueError, match="empty VAM output"):
        from_vam_fixture(output, request)
