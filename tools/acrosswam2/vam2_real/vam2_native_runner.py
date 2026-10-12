#!/usr/bin/env python3
"""Run the delivered AcrossVAM2.0 checkpoint on native ``VAMInput`` requests.

Executed with the VAM2 interpreter (``/root/AcrossVAM2.0/.venv``) so that the
native schema, Wan2.2 code, PEFT and flash-attention match the VAM2 release.
Requests and responses are exchanged as ``torch.save`` files containing lists
of native ``acrossvam2.interfaces.schema`` dataclasses.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

VAM2_ROOT = Path(os.environ.get("ACROSSVAM2_ROOT", "/root/AcrossVAM2.0"))
WAN_CODE = Path(os.environ.get("ACROSSVAM2_WAN_CODE", "/data/models/acrossvam2/code/Wan2.2"))
BASE_DIR = Path(os.environ.get("ACROSSVAM2_BASE", "/data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B"))
RELEASE_RUN = Path(
    os.environ.get(
        "ACROSSVAM2_RELEASE_RUN",
        "/data/models/vam2-data-2/training_runs/vam2_e03_pcgrad_global_seed20260926_1000step_20260928",
    )
)
RELEASE_STEP = os.environ.get("ACROSSVAM2_RELEASE_STEP", "step-00001000")
NATIVE_FPS = 10.0
NATIVE_FRAMES = 17
TAP_BLOCK = 15
PROVIDER_VERSION = "acrossvam2-e03-pcgrad-s20260926-step1000"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: torch.Tensor) -> str:
    return hashlib.sha256(tensor.detach().cpu().contiguous().float().numpy().tobytes()).hexdigest()


def weight_identity() -> dict:
    checkpoint = RELEASE_RUN / "checkpoints" / RELEASE_STEP
    adapter = checkpoint / "adapter" / "adapter_model.safetensors"
    structure = checkpoint / "structure_adapter.safetensors"
    index = BASE_DIR / "diffusion_pytorch_model.safetensors.index.json"
    shards = sorted(BASE_DIR.glob("diffusion_pytorch_model-*.safetensors"))
    identity = {
        "release_run": str(RELEASE_RUN),
        "release_step": RELEASE_STEP,
        "lora_adapter_sha256": sha256_file(adapter),
        "structure_adapter_sha256": sha256_file(structure) if structure.is_file() else None,
        "base_index_sha256": sha256_file(index),
        "base_shards": [{"name": p.name, "bytes": p.stat().st_size} for p in shards],
        "vae": {"name": "Wan2.2_VAE.pth", "bytes": (BASE_DIR / "Wan2.2_VAE.pth").stat().st_size},
        "t5": {"name": "models_t5_umt5-xxl-enc-bf16.pth",
               "bytes": (BASE_DIR / "models_t5_umt5-xxl-enc-bf16.pth").stat().st_size},
        "structure_loaded": structure.is_file() and os.environ.get("ACROSSVAM2_SKIP_STRUCTURE") != "1",
    }
    identity["weight_hash"] = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    return identity


class NativeVAM2:
    def __init__(self, device: int) -> None:
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "all_proxy"):
            os.environ.pop(key, None)
        os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
        sys.path.insert(0, str(VAM2_ROOT / "src"))
        sys.path.insert(0, str(WAN_CODE))
        import wan  # noqa: PLC0415
        from peft import PeftModel  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415
        from wan.configs import WAN_CONFIGS  # noqa: PLC0415
        from acrossvam2.interfaces import schema  # noqa: PLC0415
        from acrossvam2.models.amst_adapter import TrackVisibilityAdapter, find_transformer_blocks  # noqa: PLC0415

        self.schema = schema
        self.device = torch.device(f"cuda:{device}")
        torch.cuda.set_device(self.device)
        self.cfg = WAN_CONFIGS["ti2v-5B"]
        self.pipeline = wan.WanTI2V(
            config=self.cfg,
            checkpoint_dir=str(BASE_DIR),
            device_id=device,
            rank=0,
            t5_cpu=False,
            init_on_cpu=True,
            convert_model_dtype=True,
        )
        checkpoint = RELEASE_RUN / "checkpoints" / RELEASE_STEP
        model = PeftModel.from_pretrained(self.pipeline.model, str(checkpoint / "adapter"), is_trainable=False)
        self.pipeline.model = model.merge_and_unload().eval().requires_grad_(False).to(self.device)
        self.pipeline.text_encoder.model.to(self.device)
        structure_path = checkpoint / "structure_adapter.safetensors"
        # E03 ships a track adapter. The S1 flowfix video model does not; skipping is
        # explicit so a missing file still fails closed on the E03 path.
        if os.environ.get("ACROSSVAM2_SKIP_STRUCTURE") == "1":
            self.structure = None
            self.hook = None
        else:
            self.structure = TrackVisibilityAdapter(hidden_dim=int(self.pipeline.model.dim), bottleneck_dim=128, mode="gated")
            self.structure.load_state_dict(load_file(str(structure_path), device="cpu"))
            self.structure = self.structure.to(self.device, dtype=torch.bfloat16).eval().requires_grad_(False)
            blocks = find_transformer_blocks(self.pipeline.model)
            self.hook = blocks[TAP_BLOCK].register_forward_hook(self.structure.block_hook)
        self.identity = weight_identity()

    def capabilities(self) -> dict:
        return {
            "schema_version": self.schema.SCHEMA_VERSION,
            "provider_version": PROVIDER_VERSION,
            "attention_modes": [self.schema.AttentionMode.BIDIRECTIONAL_CLIP.value],
            "max_cameras": 1,
            "context_frames": 1,
            "native_fps": NATIVE_FPS,
            "native_frames": NATIVE_FRAMES,
            "vae_id": "Wan2.2_VAE",
            "latent_channels": int(self.pipeline.vae.model.z_dim),
            "temporal_compression": int(self.cfg.vae_stride[0]),
            "spatial_compression": int(self.cfg.vae_stride[1]),
            "patch_size": list(self.cfg.patch_size),
            "hidden_size": int(self.pipeline.model.dim),
            "feature_tap_names": [f"dit.block{TAP_BLOCK}.cond.final_step"],
            "predicted_amst": "track_visibility_v0[dx,dy,visibility_logit]" if self.structure is not None else "not_loaded",
            "streaming_state": "not_delivered",
            **self.identity,
        }

    @torch.no_grad()
    def forward_one(self, image: torch.Tensor, prompt: str, sampling: dict) -> dict:
        from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler  # noqa: PLC0415
        from wan.utils.utils import masks_like  # noqa: PLC0415

        pipe = self.pipeline
        steps = int(sampling["steps"])
        guide = float(sampling["guide_scale"])
        shift = float(sampling["shift"])
        seed = int(sampling["seed"])
        frames = int(sampling.get("frames", NATIVE_FRAMES))
        _, _, height, width = image.shape
        if height % 32 or width % 32:
            raise ValueError("context frame height/width must be multiples of 32")
        latent_t = (frames - 1) // pipe.vae_stride[0] + 1
        grid = (latent_t, height // pipe.vae_stride[1] // pipe.patch_size[1], width // pipe.vae_stride[2] // pipe.patch_size[2])
        seq_len = grid[0] * grid[1] * grid[2]
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(pipe.vae.model.z_dim, latent_t, height // pipe.vae_stride[1], width // pipe.vae_stride[2],
                            dtype=torch.float32, generator=generator, device=self.device)
        context = pipe.text_encoder([prompt], self.device)
        context_null = pipe.text_encoder([sampling.get("negative_prompt") or pipe.sample_neg_prompt], self.device)
        z = pipe.vae.encode([image.to(self.device, torch.float32)])
        scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=pipe.num_train_timesteps, shift=1, use_dynamic_shifting=False)
        scheduler.set_timesteps(steps, device=self.device, shift=shift)
        _, mask2 = masks_like([noise], zero=True)
        latent = (1.0 - mask2[0]) * z[0] + mask2[0] * noise
        tap = amst = None
        with torch.amp.autocast("cuda", dtype=pipe.param_dtype):
            for index, t in enumerate(scheduler.timesteps):
                timestep = (mask2[0][0][:, ::2, ::2] * t).flatten()
                timestep = torch.cat([timestep, timestep.new_ones(seq_len - timestep.numel()) * t]).unsqueeze(0)
                cond = pipe.model([latent], t=timestep, context=[context[0]], seq_len=seq_len)[0]
                if index == len(scheduler.timesteps) - 1 and self.structure is not None:
                    tap = self.structure._captured.detach().float().reshape(1, *grid, -1).clone()
                    amst = self.structure.consume_prediction(grid).float()
                elif index == len(scheduler.timesteps) - 1:
                    tap = torch.zeros(1, *grid, 1, device=self.device)
                    amst = torch.zeros(1, *grid, 3, device=self.device)
                if self.structure is not None:
                    self.structure._captured = None
                uncond = pipe.model([latent], t=timestep, context=context_null, seq_len=seq_len)[0]
                if self.structure is not None:
                    self.structure._captured = None
                prediction = uncond + guide * (cond - uncond)
                latent = scheduler.step(prediction.unsqueeze(0), t, latent.unsqueeze(0), return_dict=False,
                                        generator=generator)[0].squeeze(0)
                latent = (1.0 - mask2[0]) * z[0] + mask2[0] * latent
            video = pipe.vae.decode([latent])[0]
        return {"latent": latent.float(), "video": video.float(), "tap": tap, "amst": amst, "grid": grid}

    def forward(self, request):
        schema = self.schema
        if request.schema_version != schema.SCHEMA_VERSION:
            raise ValueError(f"unsupported native schema {request.schema_version}")
        if request.attention_mode is not schema.AttentionMode.BIDIRECTIONAL_CLIP:
            raise ValueError("delivered checkpoint supports bidirectional_clip only")
        if request.camera_condition is not None or request.amst_condition is not None:
            raise ValueError("camera/AMST conditioning are not delivered by this checkpoint")
        video = request.context_video
        if not torch.is_tensor(video) or video.ndim != 5 or video.shape[1] != 3 or video.shape[2] != 1:
            raise ValueError("native context_video must be [B,3,1,H,W] in [-1,1]")
        texts = list(request.text or [])
        if len(texts) != video.shape[0]:
            raise ValueError("one text prompt per batch item is required")
        sampling = dict(request.metadata["sampling"])
        started = time.perf_counter()
        results = [self.forward_one(video[i], texts[i], sampling) for i in range(video.shape[0])]
        latents = torch.stack([r["latent"] for r in results]).cpu()
        rgb = torch.stack([r["video"] for r in results]).permute(0, 2, 1, 3, 4).clamp(-1, 1).add(1).div(2).cpu()
        taps = torch.cat([r["tap"] for r in results]).cpu()
        amst = torch.cat([r["amst"] for r in results]).cpu()
        batch, latent_t, gh, gw, width = amst.shape
        amst_tokens = amst.reshape(batch, latent_t, gh * gw, width)
        amst_valid = torch.ones(amst_tokens.shape[:3], dtype=torch.bool) if self.structure is not None else torch.zeros(amst_tokens.shape[:3], dtype=torch.bool)
        amst_batch = schema.AMSTBatch(
            tokens=amst_tokens,
            validity=amst_valid,
            confidence=torch.sigmoid(amst_tokens[..., 2]) if self.structure is not None else torch.zeros(amst_tokens.shape[:3]),
            token_types=("track_visibility_v0",) if self.structure is not None else (),
            metadata={"channels": ["dx", "dy", "visibility_logit"], "grid": list(results[0]["grid"]),
                      "loaded": self.structure is not None},
        )
        latent_times = [0.0] + [k * self.cfg.vae_stride[0] / NATIVE_FPS for k in range(1, latent_t)]
        metadata = dict(request.metadata)
        metadata.update(
            provider_version=PROVIDER_VERSION,
            weight_hash=self.identity["weight_hash"],
            native_fps=NATIVE_FPS,
            rgb_relative_times_s=[k / NATIVE_FPS for k in range(rgb.shape[1])],
            latent_relative_times_s=latent_times,
            feature_tap_grid=list(results[0]["grid"]),
            structure_feedback_gate=(None if self.structure is None else float(torch.tanh(self.structure.gate.detach()).float())),
            elapsed_s=time.perf_counter() - started,
            cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated(self.device)),
            output_sha256={"video_latents": tensor_sha256(latents), "rgb_video": tensor_sha256(rgb),
                           "feature_tap": tensor_sha256(taps), "amst": tensor_sha256(amst_tokens)},
        )
        return schema.VAMOutput(
            video_latents=latents,
            rgb_video=rgb,
            predicted_amst=amst_batch,
            feature_taps={f"dit.block{TAP_BLOCK}.cond.final_step": taps},
            streaming_state=None,
            metadata=metadata,
        )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path)
    parser.add_argument("--response", type=Path)
    parser.add_argument("--capabilities", type=Path)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    runner = NativeVAM2(args.device)
    if args.capabilities is not None:
        args.capabilities.write_text(json.dumps(runner.capabilities(), indent=2, sort_keys=True) + "\n")
    if args.request is not None:
        requests = torch.load(args.request, weights_only=False)
        responses = [runner.forward(request) for request in requests]
        torch.save(responses, args.response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
