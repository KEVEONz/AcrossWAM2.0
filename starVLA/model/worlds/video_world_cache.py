"""Read AcrossVAM video-world cache shards without importing AcrossVAM."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from .contracts import SCHEMA_VERSION, WorldPrediction


FORBIDDEN_INPUT_KEYS = frozenset(
    {"action", "actions", "state", "robot_state", "success", "gt_future", "future_rgb"}
)


def _paths(path: str | Path) -> tuple[Path, Path]:
    tensor_path = Path(path)
    if tensor_path.suffix != ".safetensors":
        tensor_path = tensor_path.with_suffix(".safetensors")
    return tensor_path, tensor_path.with_suffix(".json")


def load_video_world_cache(path: str | Path) -> WorldPrediction:
    tensor_path, manifest_path = _paths(path)
    metadata = json.loads(manifest_path.read_text(encoding="utf-8"))
    if metadata.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"unsupported schema_version={metadata.get('schema_version')!r}")
    if not metadata.get("inference_inputs_only", False):
        raise ValueError("cache lacks inference-input-only certification")
    input_keys = set(metadata.get("metadata", {}).get("input_keys", ()))
    forbidden = sorted(input_keys.intersection(FORBIDDEN_INPUT_KEYS))
    if forbidden:
        raise ValueError(f"cache manifest leaks forbidden inputs: {forbidden}")

    tensors = load_file(str(tensor_path), device="cpu")
    if "canonical_video_tokens" not in tensors:
        raise KeyError("cache is missing canonical_video_tokens")
    prediction = WorldPrediction(
        canonical_video_tokens=tensors["canonical_video_tokens"],
        video_latents=tensors.get("video_latents"),
        rendered_frames=tensors.get("rendered_frames"),
        motion_structure={
            key.removeprefix("motion_structure."): value
            for key, value in tensors.items()
            if key.startswith("motion_structure.")
        },
        context_timestamps=tensors.get("context_timestamps"),
        target_timestamps=tensors.get("target_timestamps"),
        provider_name=str(metadata.get("provider_name", "")),
        schema_version=str(metadata["schema_version"]),
        metadata=metadata,
    )
    prediction.validate()
    return prediction

