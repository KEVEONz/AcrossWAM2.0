from __future__ import annotations

import json
import hashlib
import math
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .types import CONTEXT_DIM, FutureTarget


def select_future_frame_indices(
    video_times_s: Tensor,
    valid_mask: Tensor,
    target_times_s: Tensor,
    tolerance_s: float,
) -> tuple[Tensor, Tensor]:
    """Select the nearest valid frame for each physical target time."""
    if video_times_s.ndim != 2 or valid_mask.shape != video_times_s.shape:
        raise ValueError("video_times_s and valid_mask must both have shape [B,T]")
    if target_times_s.ndim != 2 or target_times_s.shape[0] != video_times_s.shape[0]:
        raise ValueError("target_times_s must have shape [B,K]")
    if valid_mask.dtype is not torch.bool:
        raise TypeError("valid_mask must be bool")
    if tolerance_s < 0:
        raise ValueError("tolerance_s must be non-negative")
    if torch.any(video_times_s[:, 1:] < video_times_s[:, :-1]):
        raise ValueError("video_times_s must be non-decreasing")
    if torch.any(target_times_s <= 0):
        raise ValueError("target_times_s must be positive")

    distances = (video_times_s[:, None, :] - target_times_s[:, :, None]).abs()
    distances = distances.masked_fill(~valid_mask[:, None, :], float("inf"))
    best_distance, indices = distances.min(dim=-1)
    selected_valid = torch.isfinite(best_distance) & (best_distance <= tolerance_s)
    return indices, selected_valid


class SyntheticPatchEncoder(nn.Module):
    """Dependency-light E0 encoder; formal experiments must provide a pretrained encoder."""

    def __init__(self, output_dim: int = CONTEXT_DIM, patch_size: int = 16) -> None:
        super().__init__()
        self.output_dim = int(output_dim)
        self.projection = nn.Conv2d(3, output_dim, kernel_size=patch_size, stride=patch_size, bias=False)
        generator = torch.Generator(device="cpu").manual_seed(20260910)
        with torch.no_grad():
            weights = torch.randn(self.projection.weight.shape, generator=generator)
            self.projection.weight.copy_(weights / weights.flatten(1).norm(dim=1).view(-1, 1, 1, 1))

    def forward(self, frames: Tensor) -> Tensor:
        return self.projection(frames).flatten(2).transpose(1, 2)


class OpenCLIPConvNeXtSpatialEncoder(nn.Module):
    """Frozen OpenCLIP ConvNeXt visual trunk exposed as spatial feature tokens.

    OpenCLIP's ConvNeXt tower is implemented by timm. Loading only the
    ``visual.trunk`` namespace avoids constructing the unused text tower while
    preserving the exact pretrained convolutional weights and final spatial
    normalization used by the checkpoint.
    """

    ENCODER_NAME = "openclip_convnext_large_d_320"

    def __init__(self, checkpoint: str, num_slots: int = 64) -> None:
        super().__init__()
        checkpoint_path = Path(checkpoint)
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "open_clip_pytorch_model.bin"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(checkpoint_path)
        config_path = checkpoint_path.parent / "open_clip_config.json"
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        config = json.loads(config_path.read_text(encoding="utf-8"))
        vision_cfg = config.get("model_cfg", {}).get("vision_cfg", {})
        preprocess_cfg = config.get("preprocess_cfg", {})
        model_name = str(vision_cfg.get("timm_model_name", ""))
        image_size = int(vision_cfg.get("image_size", 0))
        if model_name != "convnext_large" or image_size != 320:
            raise ValueError(
                f"{self.ENCODER_NAME} requires convnext_large@320, got {model_name!r}@{image_size}"
            )
        mean = tuple(float(value) for value in preprocess_cfg.get("mean", ()))
        std = tuple(float(value) for value in preprocess_cfg.get("std", ()))
        if len(mean) != 3 or len(std) != 3 or any(value <= 0 for value in std):
            raise ValueError("OpenCLIP config must provide three-channel mean/std")
        side = math.isqrt(int(num_slots))
        if side * side != int(num_slots):
            raise ValueError("OpenCLIP spatial target num_slots must be a perfect square")

        try:
            import timm
        except ImportError as exc:  # pragma: no cover - environment error
            raise ImportError("timm is required for the OpenCLIP ConvNeXt target encoder") from exc

        self.trunk = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=0,
            global_pool="",
            drop_path_rate=float(vision_cfg.get("timm_drop_path", 0.0)),
        )
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state, Mapping) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, Mapping):
            raise TypeError("OpenCLIP checkpoint must contain a tensor state dict")
        prefix = "visual.trunk."
        visual_state = {
            str(key)[len(prefix) :]: value
            for key, value in state.items()
            if str(key).startswith(prefix)
        }
        expected = set(self.trunk.state_dict())
        actual = set(visual_state)
        missing = sorted(expected - actual)
        unexpected = sorted(actual - expected)
        if missing or unexpected:
            raise RuntimeError(
                "OpenCLIP visual trunk mismatch: "
                f"missing={missing[:8]} unexpected={unexpected[:8]}"
            )
        self.trunk.load_state_dict(visual_state, strict=True)
        self.image_size = image_size
        self.num_slots = int(num_slots)
        self.spatial_side = side
        self.output_dim = int(self.trunk.num_features)
        self.checkpoint_path = str(checkpoint_path.resolve())
        self.config_path = str(config_path.resolve())
        self.register_buffer("image_mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=True)
        self.register_buffer("image_std", torch.tensor(std).view(1, 3, 1, 1), persistent=True)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "OpenCLIPConvNeXtSpatialEncoder":
        super().train(False)
        return self

    def metadata(self) -> dict[str, Any]:
        return {
            "encoder_name": self.ENCODER_NAME,
            "checkpoint": self.checkpoint_path,
            "config": self.config_path,
            "image_size": self.image_size,
            "mean": self.image_mean.flatten().tolist(),
            "std": self.image_std.flatten().tolist(),
            "native_dim": self.output_dim,
            "num_slots": self.num_slots,
            "spatial_side": self.spatial_side,
        }

    def forward(self, frames: Tensor) -> Tensor:
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError("OpenCLIP frames must have shape [B,3,H,W]")
        if not torch.is_floating_point(frames) or not torch.isfinite(frames).all():
            raise ValueError("OpenCLIP frames must be finite floating tensors in [0,1]")
        minimum = float(frames.detach().amin())
        maximum = float(frames.detach().amax())
        if minimum < -1e-4 or maximum > 1.0001:
            raise ValueError(f"OpenCLIP input range must be [0,1], got [{minimum}, {maximum}]")
        resized = F.interpolate(
            frames,
            size=(self.image_size, self.image_size),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        normalized = (resized - self.image_mean) / self.image_std
        features = self.trunk.forward_features(normalized)
        if features.ndim != 4:
            raise ValueError(f"ConvNeXt forward_features must return NCHW, got {tuple(features.shape)}")
        features = self.trunk.head.norm(features)
        features = F.adaptive_avg_pool2d(features, (self.spatial_side, self.spatial_side))
        return features.flatten(2).transpose(1, 2).contiguous()


class FrozenFutureTargetEncoder(nn.Module):
    def __init__(
        self,
        encoder_name: str,
        checkpoint: str | None = None,
        output_dim: int = CONTEXT_DIM,
        num_slots: int = 64,
        freeze: bool = True,
        max_time_error_s: float = 0.026,
        encoder: nn.Module | None = None,
        encoder_dim: int | None = None,
    ) -> None:
        super().__init__()
        if output_dim != CONTEXT_DIM:
            raise ValueError(f"output_dim must be {CONTEXT_DIM}")
        if num_slots <= 0:
            raise ValueError("num_slots must be positive")
        if checkpoint is not None and not Path(checkpoint).exists():
            raise FileNotFoundError(checkpoint)
        self.encoder_name = str(encoder_name)
        self.checkpoint = checkpoint
        self.output_dim = int(output_dim)
        self.num_slots = int(num_slots)
        self.max_time_error_s = float(max_time_error_s)
        if encoder is None:
            if self.encoder_name == "synthetic_patch":
                encoder = SyntheticPatchEncoder(output_dim=output_dim)
            elif self.encoder_name == OpenCLIPConvNeXtSpatialEncoder.ENCODER_NAME:
                if checkpoint is None:
                    raise ValueError(f"{self.encoder_name} requires target.checkpoint")
                encoder = OpenCLIPConvNeXtSpatialEncoder(checkpoint, num_slots=num_slots)
            elif self.encoder_name == "acrossvam2_e03_dit_block15":
                if checkpoint is None:
                    raise ValueError(f"{self.encoder_name} requires target.checkpoint (VAM2 release step dir)")
                from .vam2_target_encoder import VAM2DiTSpatialEncoder

                encoder = VAM2DiTSpatialEncoder(checkpoint, num_slots=num_slots)
            else:
                raise ValueError(
                    f"unsupported target encoder {self.encoder_name!r}; provide a concrete encoder module"
                )
        self.encoder = encoder
        native_dim = int(getattr(encoder, "output_dim", output_dim))
        if encoder_dim is not None and int(encoder_dim) != native_dim:
            raise ValueError(f"configured encoder_dim={encoder_dim} does not match native_dim={native_dim}")
        inferred_dim = int(encoder_dim or native_dim)
        if inferred_dim == output_dim:
            self.output_projection = nn.Identity()
        else:
            # nn.Linear initializes from the process-global RNG. Keep the
            # projector bit-identical across DDP ranks without perturbing the
            # training sampler/model RNG stream.
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(20260913)
                self.output_projection = nn.Linear(inferred_dim, output_dim, bias=False)
                with torch.no_grad():
                    weight = torch.randn(output_dim, inferred_dim)
                    self.output_projection.weight.copy_(F.normalize(weight, dim=1))
        if freeze:
            self.requires_grad_(False)
            self.eval()

    def train(self, mode: bool = True) -> "FrozenFutureTargetEncoder":
        super().train(False)
        self.encoder.eval()
        return self

    def metadata(self) -> dict[str, Any]:
        encoder_metadata = (
            self.encoder.metadata() if hasattr(self.encoder, "metadata") else {"encoder_name": self.encoder_name}
        )
        projection = self.output_projection
        if isinstance(projection, nn.Identity):
            projection_metadata = {"kind": "identity", "sha256": None}
        else:
            weight = projection.weight.detach().cpu().contiguous()
            projection_metadata = {
                "kind": "fixed_gaussian_row_normalized",
                "seed": 20260913,
                "shape": list(weight.shape),
                "sha256": hashlib.sha256(weight.numpy().tobytes()).hexdigest(),
            }
        return {
            **encoder_metadata,
            "canonical_dim": self.output_dim,
            "canonical_slots": self.num_slots,
            "max_time_error_s": self.max_time_error_s,
            "projection": projection_metadata,
        }

    def encode_frames(self, frames: Tensor, frame_mask: Tensor) -> tuple[Tensor, Tensor]:
        if frames.ndim != 5 or frames.shape[2] != 3:
            raise ValueError("frames must have shape [B,F,3,H,W]")
        batch, frame_count = frames.shape[:2]
        if frame_mask.shape != (batch, frame_count) or frame_mask.dtype is not torch.bool:
            raise ValueError("frame_mask must be bool [B,F]")
        flat = frames.reshape(batch * frame_count, *frames.shape[2:])
        with torch.no_grad():
            encoded = self.encoder(flat)
            if isinstance(encoded, (tuple, list)):
                encoded = encoded[0]
            if isinstance(encoded, dict):
                encoded = encoded.get("last_hidden_state", encoded.get("features"))
            if not isinstance(encoded, Tensor):
                raise TypeError("target encoder must return a Tensor, tuple/list first Tensor, or dict features")
            if encoded.ndim == 4:
                encoded = encoded.flatten(2).transpose(1, 2)
            if encoded.ndim != 3:
                raise ValueError(f"target encoder output must be [BF,N,D], got {tuple(encoded.shape)}")
            encoded = self.output_projection(encoded)
            encoded = F.adaptive_avg_pool1d(encoded.transpose(1, 2), self.num_slots).transpose(1, 2)
            encoded = F.layer_norm(encoded, (encoded.shape[-1],))
        tokens = encoded.reshape(batch, frame_count, self.num_slots, self.output_dim)
        slot_mask = frame_mask[:, :, None].expand(batch, frame_count, self.num_slots).clone()
        return tokens, slot_mask

    def forward(
        self,
        primary_video: Tensor,
        video_times_s: Tensor,
        video_valid_mask: Tensor,
        target_times_s: Tensor,
    ) -> FutureTarget:
        if primary_video.ndim != 5 or primary_video.shape[2] != 3:
            raise ValueError("primary_video must have shape [B,T,3,H,W]")
        batch, frame_count = primary_video.shape[:2]
        if video_times_s.shape != (batch, frame_count) or video_valid_mask.shape != (batch, frame_count):
            raise ValueError("video time/mask shapes must match [B,T]")
        if target_times_s.ndim == 1:
            target_times_s = target_times_s.unsqueeze(0).expand(batch, -1)

        future_indices, future_valid = select_future_frame_indices(
            video_times_s,
            video_valid_mask,
            target_times_s,
            self.max_time_error_s,
        )
        current_distance = video_times_s.abs().masked_fill(~video_valid_mask, float("inf"))
        current_error, current_indices = current_distance.min(dim=-1)
        current_valid = torch.isfinite(current_error) & (current_error <= self.max_time_error_s)

        batch_ids = torch.arange(batch, device=primary_video.device)
        current_frames = primary_video[batch_ids, current_indices][:, None]
        future_frames = primary_video[batch_ids[:, None], future_indices]
        all_frames = torch.cat([current_frames, future_frames], dim=1)
        all_valid = torch.cat([current_valid[:, None], future_valid], dim=1)
        all_tokens, _ = self.encode_frames(all_frames, all_valid)
        anchor = all_tokens[:, :1].expand(-1, target_times_s.shape[1], -1, -1).detach()
        future_tokens = all_tokens[:, 1:].detach()
        target_mask = (future_valid & current_valid[:, None])[:, :, None].expand(
            -1, -1, self.num_slots
        )
        target = FutureTarget(
            tokens=future_tokens,
            valid_mask=target_mask,
            target_times_s=target_times_s,
            current_anchor=anchor,
        )
        target.validate()
        return target


def build_world_target(target: FutureTarget, mode: str) -> Tensor:
    target.validate()
    if mode == "direct":
        return target.tokens
    if mode == "residual":
        return target.tokens - target.current_anchor
    raise ValueError(f"world target is undefined for mode={mode!r}")


__all__ = [
    "FrozenFutureTargetEncoder",
    "OpenCLIPConvNeXtSpatialEncoder",
    "SyntheticPatchEncoder",
    "build_world_target",
    "select_future_frame_indices",
]
