"""Canonical world-model integration APIs for AcrossWAM2."""

from .contracts import (
    SCHEMA_VERSION,
    GenerationTaskProfile,
    WorldPrediction,
    WorldProviderCapabilities,
    WorldRequest,
)
from .video_world_adapter import VideoWorldTokenAdapter

__all__ = [
    "SCHEMA_VERSION",
    "GenerationTaskProfile",
    "WorldPrediction",
    "WorldProviderCapabilities",
    "WorldRequest",
    "VideoWorldTokenAdapter",
]
