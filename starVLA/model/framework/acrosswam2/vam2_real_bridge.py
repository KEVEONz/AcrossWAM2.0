"""WAM2 bridge to the delivered AcrossVAM2.0 native schema and runner.

The native ``VAMInput``/``VAMOutput`` dataclasses are imported from the VAM2
source tree; the 5B model runs in the VAM2 interpreter as a subprocess with an
enforced wall-clock deadline. Robot state/action never leave WAM.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import Tensor

from .vam2_native_bridge import AMSTOutput, WAMInput, WAMOutput

VAM2_ROOT = Path(os.environ.get("ACROSSVAM2_ROOT", "/root/AcrossVAM2.0"))
VAM2_PYTHON = Path(os.environ.get("ACROSSVAM2_PYTHON", str(VAM2_ROOT / ".venv/bin/python")))
RUNNER = Path(__file__).resolve().parents[4] / "tools/acrosswam2/vam2_real/vam2_native_runner.py"
NATIVE_SCHEMA = "vam2-interface-v0.1"
NATIVE_FPS = 10.0
NATIVE_FRAMES = 17
TEMPORAL_COMPRESSION = 4
DEFAULT_SAMPLING = {"steps": 12, "guide_scale": 5.0, "shift": 5.0, "seed": 20261005, "frames": NATIVE_FRAMES}
NATIVE_HEIGHT = 480
NATIVE_WIDTH = 832


def native_spatial_transform(height: int, width: int) -> dict[str, Any]:
    """VAM2 ``_resize_crop``: scale to cover 480x832, then center-crop; crop box is in source pixels."""
    scale = max(NATIVE_WIDTH / width, NATIVE_HEIGHT / height)
    resized_w, resized_h = round(width * scale), round(height * scale)
    left, top = (resized_w - NATIVE_WIDTH) // 2, (resized_h - NATIVE_HEIGHT) // 2
    return {
        "kind": "resize_cover_lanczos_center_crop",
        "source_hw": [height, width],
        "native_hw": [NATIVE_HEIGHT, NATIVE_WIDTH],
        "scale": scale,
        "source_crop_box_xyxy": [left / scale, top / scale, (left + NATIVE_WIDTH) / scale, (top + NATIVE_HEIGHT) / scale],
    }


def native_resize_crop(frames: Tensor) -> Tensor:
    """Apply the VAM2 loader contract to ``[B,3,H,W]`` frames in [0,1]; returns [0,1] at 480x832."""
    import numpy as np  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415

    out = []
    for frame in frames:
        array = frame.detach().clamp(0, 1).mul(255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
        image = Image.fromarray(array)
        scale = max(NATIVE_WIDTH / image.width, NATIVE_HEIGHT / image.height)
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
        left, top = (image.width - NATIVE_WIDTH) // 2, (image.height - NATIVE_HEIGHT) // 2
        image = image.crop((left, top, left + NATIVE_WIDTH, top + NATIVE_HEIGHT))
        out.append(torch.from_numpy(np.asarray(image, dtype=np.uint8).copy()).permute(2, 0, 1))
    return torch.stack(out).float().div(255.0)


def native_schema():
    """Import the VAM2-owned schema module from the delivered source tree."""
    source = str(VAM2_ROOT / "src")
    if source not in sys.path:
        sys.path.insert(0, source)
    module = importlib.import_module("acrossvam2.interfaces.schema")
    if module.SCHEMA_VERSION != NATIVE_SCHEMA:
        raise RuntimeError(f"VAM2 native schema changed: {module.SCHEMA_VERSION}")
    return module


def _nearest(times: Sequence[float], target: float, tolerance_s: float) -> int | None:
    best = min(range(len(times)), key=lambda k: abs(times[k] - target))
    return best if abs(times[best] - target) <= tolerance_s else None


def to_native_vam_input(request: WAMInput, sampling: dict[str, Any] | None = None):
    """Map WAM context to native ``VAMInput``; the most recent valid frame is the only condition."""
    request.validate()
    schema = native_schema()
    batch, views, frames = request.context_video.shape[:3]
    if views != 1:
        raise NotImplementedError("delivered VAM2 checkpoint supports exactly one camera")
    if request.attention_mode != "causal":
        raise NotImplementedError("delivered VAM2 checkpoint has no block-causal streaming mode")
    valid = request.context_valid_mask[:, 0]
    times = request.context_times_s[:, 0].masked_fill(~valid, float("-inf"))
    latest = times.argmax(dim=1)
    if not torch.all(valid[torch.arange(batch), latest]):
        raise ValueError("every batch item needs a valid context frame")
    frame = request.context_video[torch.arange(batch), 0, latest].float()
    spatial = native_spatial_transform(*frame.shape[-2:])
    native_video = native_resize_crop(frame).mul(2).sub(1).clamp(-1, 1).unsqueeze(2).contiguous()
    plan = {**DEFAULT_SAMPLING, **(sampling or {})}
    return schema.VAMInput(
        context_video=native_video,
        text=list(request.instructions),
        camera_condition=None,
        amst_condition=None,
        attention_mode=schema.AttentionMode.BIDIRECTIONAL_CLIP,
        metadata={
            "episode_id": request.episode_id,
            "segment_id": request.segment_id,
            "observation_time_s": float(request.observation_time_s),
            "context_frame_time_s": [float(t) for t in times[torch.arange(batch), latest]],
            "dropped_context_frames": int(valid.sum()) - batch,
            "camera_ids": list(request.camera_ids),
            "target_times_s": request.target_times_s.tolist(),
            "task_profile": request.task_profile,
            "sampling": plan,
            "spatial_transform": spatial,
        },
    )


def from_native_vam_output(native, request: WAMInput, tolerance_s: float = 0.026) -> tuple[WAMOutput, dict[str, Any]]:
    """Validate a native ``VAMOutput`` and resample it onto the WAM target-time grid."""
    schema = native_schema()
    if not isinstance(native, schema.VAMOutput) or native.schema_version != NATIVE_SCHEMA:
        raise ValueError("response is not a native VAMOutput")
    meta = dict(native.metadata)
    if (meta.get("episode_id"), meta.get("segment_id")) != (request.episode_id, request.segment_id):
        raise ValueError("stale or misrouted VAM2 response")
    if meta.get("target_times_s") != request.target_times_s.tolist():
        raise ValueError("VAM2 response target times differ from request")
    batch, targets = request.target_times_s.shape
    relative = (request.target_times_s - request.observation_time_s).tolist()
    rgb_times, latent_times = meta["rgb_relative_times_s"], meta["latent_relative_times_s"]
    rgb_index = [[_nearest(rgb_times, t, tolerance_s) for t in row] for row in relative]
    latent_index = [[_nearest(latent_times[1:], t, tolerance_s) for t in row] for row in relative]
    latent_index = [[None if k is None else k + 1 for k in row] for row in latent_index]

    def gather(source: Tensor, index: list[list[int | None]], time_dim: int) -> tuple[Tensor, Tensor]:
        shape = list(source.shape)
        shape[time_dim] = targets
        out = source.new_zeros(shape)
        mask = torch.zeros(batch, targets, dtype=torch.bool)
        for b, row in enumerate(index):
            for j, k in enumerate(row):
                if k is not None:
                    out[b].select(time_dim - 1, j).copy_(source[b].select(time_dim - 1, k))
                    mask[b, j] = True
        return out, mask

    rgb, rgb_mask = gather(native.rgb_video, rgb_index, 1)
    latents, latent_mask = gather(native.video_latents, latent_index, 2)
    tap_name, tap = next(iter(native.feature_taps.items()))
    taps, _ = gather(tap, latent_index, 1)
    amst_src = native.predicted_amst
    amst_tokens, _ = gather(amst_src.tokens, latent_index, 1)
    amst_conf, _ = gather(amst_src.confidence, latent_index, 1)
    amst_valid = latent_mask[:, :, None].expand(amst_tokens.shape[:3]).clone()
    amst = AMSTOutput(
        tokens=amst_tokens,
        valid_mask=amst_valid,
        confidence=amst_conf * amst_valid,
        type_ids=torch.zeros(amst_tokens.shape[:3], dtype=torch.long),
    )
    output = WAMOutput(
        episode_id=request.episode_id,
        segment_id=request.segment_id,
        target_times_s=request.target_times_s,
        video_valid_mask=rgb_mask,
        video_latents=latents,
        rgb_video=rgb,
        feature_taps={tap_name: taps},
        predicted_amst=amst,
        streaming_state=None,
        metadata={**meta, "rgb_valid_mask": rgb_mask.tolist(), "latent_valid_mask": latent_mask.tolist()},
    )
    output.validate_for(request)
    report = {
        "rgb_index": rgb_index,
        "latent_index": latent_index,
        "rgb_valid": rgb_mask.tolist(),
        "latent_valid": latent_mask.tolist(),
        "tolerance_s": tolerance_s,
    }
    return output, report


@dataclass
class RunnerResult:
    status: str
    responses: list[Any] = field(default_factory=list)
    capabilities: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    elapsed_s: float = 0.0


class VAM2SubprocessRunner:
    """Run native requests in the VAM2 interpreter with a hard deadline."""

    def __init__(self, gpu: int, *, python: Path = VAM2_PYTHON, workdir: Path | None = None) -> None:
        self.gpu = int(gpu)
        self.python = python
        self.workdir = workdir

    def run(self, requests: list[Any], timeout_s: float) -> RunnerResult:
        import time

        with tempfile.TemporaryDirectory(dir=self.workdir) as tmp:
            tmp_path = Path(tmp)
            request_path, response_path, caps_path = (tmp_path / n for n in ("req.pt", "resp.pt", "caps.json"))
            torch.save(requests, request_path)
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self.gpu), "PYTHONPATH": str(VAM2_ROOT / "src")}
            command = [str(self.python), str(RUNNER), "--request", str(request_path), "--response",
                       str(response_path), "--capabilities", str(caps_path), "--device", "0"]
            started = time.perf_counter()
            try:
                completed = subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout_s)
            except subprocess.TimeoutExpired:
                return RunnerResult("timeout", message=f"runner exceeded {timeout_s}s", elapsed_s=time.perf_counter() - started)
            elapsed = time.perf_counter() - started
            if completed.returncode != 0:
                return RunnerResult("error", message=completed.stderr[-4000:], elapsed_s=elapsed)
            native_schema()
            responses = torch.load(response_path, weights_only=False)
            capabilities = json.loads(caps_path.read_text())
        if len(responses) != len(requests):
            return RunnerResult("partial", responses, capabilities, "response count mismatch", elapsed)
        return RunnerResult("ok", responses, capabilities, "", elapsed)


def payload_sha256(value: Any) -> str:
    if torch.is_tensor(value):
        return hashlib.sha256(value.detach().cpu().contiguous().float().numpy().tobytes()).hexdigest()
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


__all__ = [
    "DEFAULT_SAMPLING",
    "NATIVE_SCHEMA",
    "RunnerResult",
    "VAM2SubprocessRunner",
    "from_native_vam_output",
    "native_schema",
    "payload_sha256",
    "to_native_vam_input",
]
