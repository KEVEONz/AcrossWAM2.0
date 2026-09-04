"""Capability-based providers for VAM1-DiT and future VAM2 cache shards."""
from __future__ import annotations

from pathlib import Path

from .contracts import (
    GenerationTaskProfile,
    WorldPrediction,
    WorldProviderCapabilities,
    WorldRequest,
)
from .video_world_cache import load_video_world_cache


class OfflineVideoWorldProvider:
    def __init__(self, cache_path: str | Path, expected_provider: str | None = None) -> None:
        self.cache_path = Path(cache_path)
        self._prediction = load_video_world_cache(self.cache_path)
        if expected_provider and self._prediction.provider_name != expected_provider:
            raise ValueError(
                f"provider mismatch: expected {expected_provider!r}, "
                f"cache has {self._prediction.provider_name!r}"
            )

    def capabilities(self) -> WorldProviderCapabilities:
        return WorldProviderCapabilities(
            provider_name=self._prediction.provider_name,
            supports_multisample=self._prediction.canonical_video_tokens.shape[1] > 1,
            supports_video_latents=self._prediction.video_latents is not None,
            supports_rgb=self._prediction.rendered_frames is not None,
            supports_motion_structure=bool(self._prediction.motion_structure),
        )

    def predict(self, condition: object, request: WorldRequest) -> WorldPrediction:
        del condition  # cache selection will be episode/timestamp keyed in the dataset adapter
        request.validate()
        if request.task_profile is not GenerationTaskProfile.ROBOT_VIDEO_PREDICTION:
            raise ValueError("VAM1-DiT cache supports robot_video_prediction only")
        prediction = self._prediction
        available = prediction.canonical_video_tokens.shape[1]
        if request.num_samples > available:
            raise ValueError(f"requested S={request.num_samples}, cache only contains S={available}")
        if request.return_video_latents and prediction.video_latents is None:
            raise ValueError("cache does not contain requested video_latents")
        if request.return_rgb and prediction.rendered_frames is None:
            raise ValueError("cache does not contain requested rendered_frames")
        if request.return_motion_structure and not prediction.motion_structure:
            raise ValueError("cache does not contain requested motion_structure")

        s = request.num_samples
        result = WorldPrediction(
            canonical_video_tokens=prediction.canonical_video_tokens[:, :s],
            video_latents=(prediction.video_latents[:, :s] if request.return_video_latents else None),
            rendered_frames=(prediction.rendered_frames[:, :s] if request.return_rgb else None),
            motion_structure=(prediction.motion_structure if request.return_motion_structure else {}),
            context_timestamps=prediction.context_timestamps,
            target_timestamps=prediction.target_timestamps,
            provider_name=prediction.provider_name,
            schema_version=prediction.schema_version,
            metadata=prediction.metadata,
        )
        result.validate()
        return result

