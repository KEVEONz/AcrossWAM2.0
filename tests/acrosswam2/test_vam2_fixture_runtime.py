from __future__ import annotations

from dataclasses import replace

import torch

from starVLA.model.framework.acrosswam2.vam2_fixture_runtime import VAM2FixtureSessionBridge
from starVLA.model.framework.acrosswam2.vam2_native_bridge import FIXTURE_SCHEMA, WAMInput


def _request(episode="ep1", segment="seg0", time=1.0):
    return WAMInput(
        episode_id=episode, segment_id=segment, observation_time_s=time,
        context_video=torch.zeros(1, 1, 2, 3, 4, 4),
        context_valid_mask=torch.ones(1, 1, 2, dtype=torch.bool),
        context_times_s=torch.tensor([[[time - 0.2, time]]]),
        camera_ids=(0,), instructions=("fold towel",),
        target_times_s=torch.tensor([[time + 0.2]]),
    )


class Provider:
    def __init__(self):
        self.requests = []
        self.reset_ids = []
        self.mode = "ok"

    def reset(self, session_id):
        self.reset_ids.append(session_id)

    def predict(self, payload, *, timeout_s):
        self.requests.append(payload)
        if self.mode == "timeout":
            raise TimeoutError("mock provider timeout")
        if self.mode == "unsupported":
            raise NotImplementedError
        if self.mode == "error":
            raise RuntimeError("mock provider crash")
        mask = torch.ones_like(payload["target_times_s"], dtype=torch.bool)
        if self.mode == "partial":
            mask[:] = False
        return {
            "schema_version": FIXTURE_SCHEMA,
            "status": "ok",
            "episode_id": payload["episode_id"],
            "segment_id": payload["segment_id"],
            "target_times_s": payload["target_times_s"],
            "video_valid_mask": mask,
            "video_latents": torch.zeros(1, 48, 1, 2, 2),
            "streaming_state": {"cursor": len(self.requests)},
        }


def test_fixture_session_state_continues_only_within_episode_segment():
    provider = Provider()
    bridge = VAM2FixtureSessionBridge(provider)
    first = bridge.predict(_request(), timeout_s=1)
    assert first.status == "ok" and first.fixture_only
    assert "streaming_state" not in provider.requests[0]
    second = bridge.predict(_request(time=1.1), timeout_s=1)
    assert second.status == "ok"
    assert provider.requests[1]["streaming_state"] == {"cursor": 1}
    third = bridge.predict(_request(episode="ep2"), timeout_s=1)
    assert third.status == "ok"
    assert "streaming_state" not in provider.requests[2]
    assert len(provider.reset_ids) >= 2


def test_stale_time_and_changed_segment_clear_streaming_state():
    provider = Provider()
    bridge = VAM2FixtureSessionBridge(provider)
    assert bridge.predict(_request(time=1.0), timeout_s=1).status == "ok"
    stale = bridge.predict(_request(time=0.9), timeout_s=1)
    assert stale.status == "fallback" and stale.fallback_reason == "stale"
    assert len(provider.requests) == 1
    assert bridge.predict(_request(segment="seg1"), timeout_s=1).status == "ok"
    assert "streaming_state" not in provider.requests[-1]


def test_timeout_unsupported_partial_and_error_are_explicit_fallbacks():
    for mode, reason in (("timeout", "timeout"), ("unsupported", "unsupported"),
                         ("partial", "partial"), ("error", "error")):
        provider = Provider()
        provider.mode = mode
        result = VAM2FixtureSessionBridge(provider).predict(_request(), timeout_s=1)
        assert result.status == "fallback"
        assert result.output is None
        assert result.fallback_reason == reason
    assert VAM2FixtureSessionBridge(None).predict(_request(), timeout_s=1).fallback_reason == "unsupported"
    assert VAM2FixtureSessionBridge(Provider()).predict(_request(), timeout_s=0).fallback_reason == "timeout"


def test_wam_state_and_action_perturbations_never_reach_fixture_provider():
    provider = Provider()
    bridge = VAM2FixtureSessionBridge(provider)
    base = _request()
    altered = replace(base, state=torch.randn(1, 32), actions=torch.randn(1, 50, 32))
    assert bridge.predict(base, timeout_s=1).status == "ok"
    bridge.reset()
    assert bridge.predict(altered, timeout_s=1).status == "ok"
    for payload in provider.requests:
        assert set(payload).isdisjoint({"state", "actions", "proprio", "value", "future_video"})
        assert torch.equal(payload["context_video"], base.context_video)


def test_broken_provider_reset_fails_closed_without_reusing_state():
    class BrokenReset(Provider):
        def reset(self, session_id):
            raise RuntimeError("reset failed")

    bridge = VAM2FixtureSessionBridge(BrokenReset())
    result = bridge.predict(_request(), timeout_s=1)
    assert result.status == "fallback" and result.fallback_reason == "error"
    assert result.output is None
