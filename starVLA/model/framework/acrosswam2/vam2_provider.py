from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, Protocol

from torch import Tensor


SUPPORTED_SCHEMA = "across-vam/2.0"
RepresentationKind = Literal[
    "clean_future_rgb",
    "shared_encoder_tokens",
    "vae_latent",
    "dit_hidden",
    "velocity",
]
ResponseStatus = Literal["ok", "unsupported", "timeout", "partial", "stale", "error"]


@dataclass(frozen=True)
class VAM2Capabilities:
    schema_versions: tuple[str, ...] = (SUPPORTED_SCHEMA,)
    representation_kinds: tuple[str, ...] = ("clean_future_rgb",)
    max_samples: int = 1
    max_cameras: int = 1
    provider_version: str = "unknown"
    weight_hash: str = "unknown"
    encoder_hash: str = "unknown"
    projector_hash: str = "none"


@dataclass(frozen=True)
class VAM2Request:
    schema_version: str
    request_id: str
    episode_id: str
    segment_id: str
    observation_time_s: float
    context_hash: str
    instruction: str
    instruction_hash: str
    camera_ids: tuple[int, ...]
    frame_times_s: tuple[float, ...]
    frame_roles: tuple[str, ...]
    target_times_s: tuple[float, ...]
    num_samples: int
    seed: int
    task_profile: str
    sampling_config: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if self.schema_version != SUPPORTED_SCHEMA:
            raise ValueError(f"unsupported VAM2 schema: {self.schema_version}")
        if not all((self.request_id, self.episode_id, self.segment_id, self.context_hash, self.instruction_hash)):
            raise ValueError("request identity fields must be non-empty")
        if hashlib.sha256(self.instruction.encode("utf-8")).hexdigest() != self.instruction_hash:
            raise ValueError("instruction_hash does not match instruction")
        if not (len(self.camera_ids) == len(self.frame_times_s) == len(self.frame_roles)):
            raise ValueError("camera_ids, frame_times_s, and frame_roles must have equal length")
        if not self.camera_ids:
            raise ValueError("at least one conditioning frame is required")
        if any(role not in {"context", "reference"} for role in self.frame_roles):
            raise ValueError("frame role must be context or reference")
        if not self.target_times_s or any(t <= 0 for t in self.target_times_s):
            raise ValueError("target times must be positive and non-empty")
        if any(b <= a for a, b in zip(self.target_times_s, self.target_times_s[1:])):
            raise ValueError("target times must be strictly increasing")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")


@dataclass(frozen=True)
class VAM2Response:
    schema_version: str
    request_id: str
    status: ResponseStatus
    representation_kind: RepresentationKind | None
    provider_version: str
    weight_hash: str
    encoder_hash: str
    projector_hash: str
    context_hash: str
    instruction_hash: str
    target_times_s: tuple[float, ...]
    tensor: Tensor | None = None
    valid_mask: Tensor | None = None
    sampling_config: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    mock: bool = False

    def validate_for(self, request: VAM2Request, capabilities: VAM2Capabilities) -> None:
        if self.schema_version not in capabilities.schema_versions:
            raise ValueError("response schema is not declared by provider")
        if self.request_id != request.request_id:
            raise ValueError("stale or misrouted response request_id")
        if self.context_hash != request.context_hash or self.instruction_hash != request.instruction_hash:
            raise ValueError("stale response context/instruction identity")
        if self.target_times_s != request.target_times_s:
            raise ValueError("response target times differ from request")
        if self.status == "ok":
            if self.representation_kind not in capabilities.representation_kinds:
                raise ValueError("response representation is not declared by provider")
            if self.tensor is None or self.valid_mask is None:
                raise ValueError("ok response requires tensor and valid_mask")


class VAM2Provider(Protocol):
    def capabilities(self) -> VAM2Capabilities: ...

    def predict(self, request: VAM2Request, timeout_s: float) -> VAM2Response: ...

    def reset(self, session_id: str) -> None: ...


def build_cache_key(request: VAM2Request, capabilities: VAM2Capabilities) -> str:
    request.validate()
    payload = {
        "schema_version": request.schema_version,
        "episode_id": request.episode_id,
        "segment_id": request.segment_id,
        "observation_time_s": request.observation_time_s,
        "context_hash": request.context_hash,
        "instruction": request.instruction,
        "instruction_hash": request.instruction_hash,
        "camera_ids": request.camera_ids,
        "frame_times_s": request.frame_times_s,
        "frame_roles": request.frame_roles,
        "target_times_s": request.target_times_s,
        "num_samples": request.num_samples,
        "seed": request.seed,
        "task_profile": request.task_profile,
        "sampling_config": request.sampling_config,
        "provider_version": capabilities.provider_version,
        "weight_hash": capabilities.weight_hash,
        "encoder_hash": capabilities.encoder_hash,
        "projector_hash": capabilities.projector_hash,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class MockVAM2Provider:
    def __init__(
        self,
        response_tensor: Tensor | None,
        response_mask: Tensor | None,
        *,
        status: ResponseStatus = "ok",
        representation_kind: RepresentationKind = "shared_encoder_tokens",
    ) -> None:
        self.response_tensor = response_tensor
        self.response_mask = response_mask
        self.status = status
        self.representation_kind = representation_kind
        self.reset_sessions: list[str] = []
        self._capabilities = VAM2Capabilities(
            representation_kinds=(representation_kind,),
            provider_version="mock-v1",
            weight_hash="mock",
            encoder_hash="mock",
        )

    def capabilities(self) -> VAM2Capabilities:
        return self._capabilities

    def predict(self, request: VAM2Request, timeout_s: float) -> VAM2Response:
        request.validate()
        if timeout_s <= 0:
            status: ResponseStatus = "timeout"
        else:
            status = self.status
        response = VAM2Response(
            schema_version=request.schema_version,
            request_id=request.request_id,
            status=status,
            representation_kind=self.representation_kind if status == "ok" else None,
            provider_version=self._capabilities.provider_version,
            weight_hash=self._capabilities.weight_hash,
            encoder_hash=self._capabilities.encoder_hash,
            projector_hash=self._capabilities.projector_hash,
            context_hash=request.context_hash,
            instruction_hash=request.instruction_hash,
            target_times_s=request.target_times_s,
            tensor=self.response_tensor if status == "ok" else None,
            valid_mask=self.response_mask if status == "ok" else None,
            sampling_config=dict(request.sampling_config),
            message="mock response",
            mock=True,
        )
        response.validate_for(request, self._capabilities)
        return response

    def reset(self, session_id: str) -> None:
        self.reset_sessions.append(str(session_id))


def request_payload(request: VAM2Request) -> dict[str, Any]:
    """JSON-safe request metadata; frame bytes are represented by context_hash."""
    request.validate()
    return asdict(request)


__all__ = [
    "MockVAM2Provider",
    "SUPPORTED_SCHEMA",
    "VAM2Capabilities",
    "VAM2Provider",
    "VAM2Request",
    "VAM2Response",
    "build_cache_key",
    "request_payload",
]
