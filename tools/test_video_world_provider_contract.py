"""Contract tests for the VAM1-DiT/VAM2 provider swap in WAM2."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from starVLA.model.worlds.contracts import WorldRequest
from starVLA.model.worlds.video_world_adapter import VideoWorldTokenAdapter
from starVLA.model.worlds.video_world_provider import OfflineVideoWorldProvider


def write_cache(root: Path, provider: str, input_keys=None) -> Path:
    path = root / f"{provider}.safetensors"
    save_file(
        {
            "canonical_video_tokens": torch.randn(2, 1, 16, 32),
            "video_latents": torch.randn(2, 1, 5, 4, 8, 8),
            "context_timestamps": torch.tensor([[0.0, 0.1, 0.2, 0.3]])
            .expand(2, -1)
            .contiguous(),
            "target_timestamps": torch.tensor([[0.4, 0.5, 0.6, 0.7, 0.8]])
            .expand(2, -1)
            .contiguous(),
        },
        str(path),
    )
    manifest = {
        "provider_name": provider,
        "task_profile": "robot_video_prediction",
        "schema_version": "across-world/2.0",
        "frame_roles": ["context"] * 4 + ["target"] * 5,
        "fps": 10.0,
        "checkpoint_hashes": {"dit": "test", "vae": "test"},
        "tensor_axes": {
            "canonical_video_tokens": "B,S,N,D",
            "video_latents": "B,S,T,C,H,W",
        },
        "inference_inputs_only": True,
        "metadata": {"input_keys": input_keys or ["frames", "instruction", "timestamps"]},
    }
    path.with_suffix(".json").write_text(json.dumps(manifest), encoding="utf-8")
    return path


def test_vam1_to_vam2_provider_swap_keeps_wam_contract(tmp_path: Path) -> None:
    request = WorldRequest(num_samples=1, return_video_latents=True)
    outputs = []
    for provider_name in ("acrossvam1_dit", "acrossvam2"):
        provider = OfflineVideoWorldProvider(
            write_cache(tmp_path, provider_name), expected_provider=provider_name
        )
        assert not provider.capabilities().supports_action_condition
        assert not provider.capabilities().supports_state_condition
        outputs.append(provider.predict(condition=None, request=request))
    assert outputs[0].canonical_video_tokens.shape == outputs[1].canonical_video_tokens.shape
    assert outputs[0].video_latents.shape == outputs[1].video_latents.shape
    adapter = VideoWorldTokenAdapter(input_dim=32, world_dim=48, num_world_tokens=8)
    for output in outputs:
        world_tokens, world_mask = adapter(output)
        assert world_tokens.shape == (2, 8, 48)
        assert world_mask.shape == (2, 8)
        assert world_mask.all()


def test_cache_rejects_robot_state_or_action_leakage(tmp_path: Path) -> None:
    path = write_cache(tmp_path, "bad_provider", input_keys=["frames", "instruction", "action"])
    with pytest.raises(ValueError, match="forbidden inputs"):
        OfflineVideoWorldProvider(path)


def test_provider_fails_when_optional_payload_was_not_exported(tmp_path: Path) -> None:
    path = write_cache(tmp_path, "acrossvam1_dit")
    provider = OfflineVideoWorldProvider(path)
    with pytest.raises(ValueError, match="rendered_frames"):
        provider.predict(None, WorldRequest(return_rgb=True))

