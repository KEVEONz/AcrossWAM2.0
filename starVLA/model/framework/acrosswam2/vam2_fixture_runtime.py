"""Fail-closed optional runtime for VAM2 *fixtures*, not a real VAM runner.

The provider must cooperatively honor ``timeout_s``. A future real provider
requires an enforceable process/RPC deadline before this can be used online.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping, Protocol

import torch

from .vam2_native_bridge import WAMInput, WAMOutput, from_vam_fixture, to_vam_fixture


FallbackReason = Literal["unsupported", "timeout", "partial", "stale", "error"]


class FixtureProvider(Protocol):
    def predict(self, payload: Mapping[str, Any], *, timeout_s: float) -> Mapping[str, Any]: ...

    def reset(self, session_id: str) -> None: ...


@dataclass(frozen=True)
class FixtureBridgeResult:
    status: Literal["ok", "fallback"]
    output: WAMOutput | None
    fallback_reason: FallbackReason | None
    fixture_only: bool = True


class VAM2FixtureSessionBridge:
    """One session lane; never reuses streaming state across episode/segment IDs."""

    def __init__(self, provider: FixtureProvider | None) -> None:
        self.provider = provider
        self._session_id: str | None = None
        self._last_observation_time_s: float | None = None
        self._streaming_state: Any = None

    def reset(self) -> None:
        old_session = self._session_id
        self._session_id = None
        self._last_observation_time_s = None
        self._streaming_state = None
        if self.provider is not None and old_session is not None:
            self.provider.reset(old_session)

    def _clear_safely(self) -> None:
        try:
            self.reset()
        except Exception:
            # Clear state even if a broken fixture provider refuses its reset.
            self._session_id = None
            self._last_observation_time_s = None
            self._streaming_state = None

    @staticmethod
    def _fallback(reason: FallbackReason) -> FixtureBridgeResult:
        return FixtureBridgeResult(status="fallback", output=None, fallback_reason=reason)

    def predict(self, request: WAMInput, *, timeout_s: float) -> FixtureBridgeResult:
        request.validate()
        if self.provider is None:
            return self._fallback("unsupported")
        session_id = f"{len(request.episode_id)}:{request.episode_id}{len(request.segment_id)}:{request.segment_id}"
        if self._session_id != session_id:
            try:
                self.reset()
                self.provider.reset(session_id)
            except Exception:
                self._clear_safely()
                return self._fallback("error")
            self._session_id = session_id
        elif self._last_observation_time_s is not None and request.observation_time_s < self._last_observation_time_s:
            self._clear_safely()
            return self._fallback("stale")
        if timeout_s <= 0:
            self._clear_safely()
            return self._fallback("timeout")
        payload = to_vam_fixture(request)
        if self._streaming_state is not None:
            payload["streaming_state"] = self._streaming_state
        try:
            response = self.provider.predict(payload, timeout_s=timeout_s)
        except TimeoutError:
            self._clear_safely()
            return self._fallback("timeout")
        except NotImplementedError:
            self._clear_safely()
            return self._fallback("unsupported")
        except Exception:
            self._clear_safely()
            return self._fallback("error")
        if not isinstance(response, Mapping):
            self._clear_safely()
            return self._fallback("error")
        status = response.get("status", "ok")
        if status != "ok":
            self._clear_safely()
            return self._fallback(status if status in {"unsupported", "timeout", "partial", "stale", "error"} else "error")
        if (response.get("episode_id"), response.get("segment_id")) != (request.episode_id, request.segment_id):
            self._clear_safely()
            return self._fallback("stale")
        response_times = response.get("target_times_s")
        if not isinstance(response_times, torch.Tensor) or not torch.equal(response_times, request.target_times_s):
            self._clear_safely()
            return self._fallback("stale")
        try:
            output = from_vam_fixture(response, request)
        except (KeyError, TypeError, ValueError):
            self._clear_safely()
            return self._fallback("error")
        if not bool(torch.all(output.video_valid_mask)):
            self._clear_safely()
            return self._fallback("partial")
        self._last_observation_time_s = float(request.observation_time_s)
        self._streaming_state = output.streaming_state
        return FixtureBridgeResult(status="ok", output=output, fallback_reason=None)


__all__ = ["FixtureBridgeResult", "FixtureProvider", "VAM2FixtureSessionBridge"]
