"""Frozen AcrossVAM2.0 DiT features as a future-frame target encoder (E3).

Each frame is encoded by the Wan2.2 VAE, patch-embedded, and passed through
the LoRA-merged DiT blocks ``0..TAP_BLOCK`` at timestep 0 with a fixed
empty-prompt T5 context, i.e. the regime in which VAM2 consumes a clean
conditioning frame. The structure adapter's gated feedback is applied to the
tapped block output, matching ``TrackVisibilityAdapter._captured`` of the
delivered checkpoint. Frames follow the VAM2 loader contract (scale to cover
480x832, center crop; bicubic+antialias here instead of PIL Lanczos), giving a
15x26 token grid of width 3072 that is average-pooled to 8x8 = 64 slots.

The Wan modules are deliberately kept out of the ``nn.Module`` registry so the
multi-GB frozen weights are neither DDP-synchronised nor written into WAM
checkpoints; their identity is recorded through ``metadata()`` instead.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

WAN_CODE = Path(os.environ.get("ACROSSVAM2_WAN_CODE", "/data/models/acrossvam2/code/Wan2.2"))
BASE_DIR = Path(os.environ.get("ACROSSVAM2_BASE", "/data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B"))
TAP_BLOCK = 15
DEFAULT_NULL_CONTEXT = Path(__file__).resolve().parents[4] / "artifacts" / "vam2_target" / "null_text_context_umt5xxl.pt"
NATIVE_HW = (480, 832)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _import_wan_modules() -> tuple[Any, Any, Any]:
    """Import Wan model/VAE without the package ``__init__`` (which pulls T5, s2v, etc.)."""
    root = WAN_CODE / "wan"
    for name, path in (("wan", root), ("wan.modules", root / "modules")):
        if name not in sys.modules:
            module = types.ModuleType(name)
            module.__path__ = [str(path)]
            sys.modules[name] = module
    from wan.modules import attention as wan_attention  # noqa: PLC0415
    from wan.modules import model as wan_model  # noqa: PLC0415
    from wan.modules import vae2_2 as wan_vae  # noqa: PLC0415

    if not (wan_attention.FLASH_ATTN_2_AVAILABLE or wan_attention.FLASH_ATTN_3_AVAILABLE):
        # All sequences share one length and Wan2.2 passes context_lens=None, so the
        # SDPA fallback is exact here (no padding mask is required).
        wan_model.flash_attention = wan_attention.attention
    return wan_model, wan_vae, wan_attention


class VAM2DiTSpatialEncoder(nn.Module):
    ENCODER_NAME = "acrossvam2_e03_dit_block15"

    def __init__(self, checkpoint: str, null_context: str | Path = DEFAULT_NULL_CONTEXT, num_slots: int = 64,
                 use_structure: bool = True) -> None:
        super().__init__()
        release = Path(checkpoint)
        self.lora_path = release / "adapter" / "adapter_model.safetensors"
        self.lora_config_path = release / "adapter" / "adapter_config.json"
        self.structure_path = release / "structure_adapter.safetensors"
        self.null_context_path = Path(null_context)
        self.use_structure = bool(use_structure)
        required = [self.lora_path, self.lora_config_path, self.null_context_path,
                    BASE_DIR / "config.json", BASE_DIR / "Wan2.2_VAE.pth"]
        if self.use_structure:
            required.append(self.structure_path)
        for path in required:
            if not path.is_file():
                raise FileNotFoundError(path)
        if int(num_slots) != 64:
            raise ValueError("VAM2 DiT target is pooled to exactly 64 (8x8) slots")
        self.release_dir = str(release.resolve())
        self.num_slots = int(num_slots)
        self.output_dim = 3072
        self._runtime: dict[str, Any] | None = None
        self._identity: dict[str, Any] | None = None
        self.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> "VAM2DiTSpatialEncoder":
        super().train(False)
        return self

    def _load(self, device: torch.device) -> dict[str, Any]:
        from safetensors import safe_open  # noqa: PLC0415
        from safetensors.torch import load_file  # noqa: PLC0415

        wan_model, wan_vae, _ = _import_wan_modules()
        config = json.loads((BASE_DIR / "config.json").read_text(encoding="utf-8"))
        kwargs = {k: config[k] for k in ("model_type", "dim", "ffn_dim", "freq_dim", "in_dim", "num_heads",
                                         "out_dim", "text_len", "eps")}
        with torch.device("meta"):
            dit = wan_model.WanModel(**kwargs, num_layers=TAP_BLOCK + 1)
        keep = set(dit.state_dict())
        index = json.loads((BASE_DIR / "diffusion_pytorch_model.safetensors.index.json").read_text())
        state: dict[str, Tensor] = {}
        for shard in sorted(set(index["weight_map"].values())):
            with safe_open(str(BASE_DIR / shard), "pt", device="cpu") as handle:
                for key in handle.keys():
                    if key in keep:
                        state[key] = handle.get_tensor(key)
        lora_cfg = json.loads(self.lora_config_path.read_text())
        scale = float(lora_cfg["lora_alpha"]) / float(lora_cfg["r"])
        lora = load_file(str(self.lora_path), device="cpu")
        merged = 0
        for key_a in [k for k in lora if k.endswith(".lora_A.weight")]:
            target = key_a[len("base_model.model."):-len(".lora_A.weight")] + ".weight"
            if target not in state:
                continue
            delta = lora[key_a.replace("lora_A", "lora_B")].float() @ lora[key_a].float()
            state[target] = (state[target].float() + scale * delta).to(state[target].dtype)
            merged += 1
        expected_merges = 8 * (TAP_BLOCK + 1)
        if merged != expected_merges:
            raise RuntimeError(f"merged {merged} LoRA pairs, expected {expected_merges}")
        missing = keep - set(state)
        if missing:
            raise RuntimeError(f"Wan DiT weights missing: {sorted(missing)[:8]}")
        state = {k: v.to(torch.bfloat16) for k, v in state.items()}
        dit.load_state_dict(state, strict=True, assign=True)
        dit = dit.to(device).eval().requires_grad_(False)
        dit.freqs = dit.freqs.to(device) if dit.freqs.device.type != "meta" else self._rope_freqs(dit, device)

        if self.use_structure:
            structure = load_file(str(self.structure_path), device="cpu")
            structure = {k: v.to(device=device, dtype=torch.bfloat16) for k, v in structure.items()}
        else:
            structure = None
        vae = wan_vae.Wan2_2_VAE(vae_pth=str(BASE_DIR / "Wan2.2_VAE.pth"), device=device)
        payload = torch.load(self.null_context_path, map_location="cpu", weights_only=True)
        context = payload["context"].to(device=device, dtype=torch.bfloat16)
        with torch.no_grad():
            context = dit.text_embedding(torch.cat(
                [context, context.new_zeros(dit.text_len - context.shape[0], context.shape[1])])[None])
        self._runtime = {"dit": dit, "vae": vae, "structure": structure, "context": context,
                         "sinusoidal": wan_model.sinusoidal_embedding_1d, "device": device,
                         "lora_merged_pairs": merged}
        return self._runtime

    @staticmethod
    def _rope_freqs(dit: nn.Module, device: torch.device) -> Tensor:
        from wan.modules.model import rope_params  # noqa: PLC0415

        d = dit.dim // dit.num_heads
        return torch.cat([
            rope_params(1024, d - 4 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
            rope_params(1024, 2 * (d // 6)),
        ], dim=1).to(device)

    def metadata(self) -> dict[str, Any]:
        if self._identity is None:
            identity = {
                "encoder_name": self.ENCODER_NAME,
                "release_dir": self.release_dir,
                "lora_sha256": _sha256_file(self.lora_path),
                "structure_adapter_sha256": _sha256_file(self.structure_path) if self.use_structure else None,
                "null_context_sha256": _sha256_file(self.null_context_path),
                "base_index_sha256": _sha256_file(BASE_DIR / "diffusion_pytorch_model.safetensors.index.json"),
                "vae_bytes": (BASE_DIR / "Wan2.2_VAE.pth").stat().st_size,
                "tap": f"dit.block{TAP_BLOCK}+structure_feedback@t=0,null_text",
                "native_hw": list(NATIVE_HW),
                "spatial": "resize_cover_bicubic_aa+center_crop, token grid adaptive_avg_pool to 8x8",
                "native_dim": self.output_dim,
                "num_slots": self.num_slots,
            }
            identity["weight_hash"] = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            self._identity = identity
        return dict(self._identity)

    @torch.no_grad()
    def forward(self, frames: Tensor, chunk: int = 8) -> Tensor:
        if frames.ndim != 4 or frames.shape[1] != 3:
            raise ValueError("VAM2 frames must have shape [B,3,H,W] in [0,1]")
        runtime = self._runtime or self._load(frames.device)
        if runtime["device"] != frames.device:
            raise RuntimeError("VAM2 target encoder is pinned to the device of its first call")
        return torch.cat([self._encode_chunk(runtime, frames[i:i + chunk]) for i in range(0, frames.shape[0], chunk)])

    def _encode_chunk(self, runtime: dict[str, Any], frames: Tensor) -> Tensor:
        dit, vae, structure = runtime["dit"], runtime["vae"], runtime["structure"]
        height, width = frames.shape[-2:]
        scale = max(NATIVE_HW[1] / width, NATIVE_HW[0] / height)
        resized = (round(height * scale), round(width * scale))
        frames = F.interpolate(frames.float(), size=resized, mode="bicubic", align_corners=False, antialias=True)
        top, left = (resized[0] - NATIVE_HW[0]) // 2, (resized[1] - NATIVE_HW[1]) // 2
        frames = frames[:, :, top:top + NATIVE_HW[0], left:left + NATIVE_HW[1]]
        video = frames.clamp(0, 1).mul(2).sub(1)[:, :, None]
        latents = vae.model.encode(video, vae.scale)
        batch = latents.shape[0]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = dit.patch_embedding(latents.to(torch.bfloat16))
            grid = torch.tensor(x.shape[2:], dtype=torch.long)
            x = x.flatten(2).transpose(1, 2)
            seq_len = x.shape[1]
            with torch.autocast("cuda", dtype=torch.float32):
                t = torch.zeros(batch * seq_len, device=x.device)
                e = dit.time_embedding(runtime["sinusoidal"](dit.freq_dim, t).unflatten(0, (batch, seq_len)).float())
                e0 = dit.time_projection(e).unflatten(2, (6, dit.dim))
            kwargs = dict(
                e=e0,
                seq_lens=torch.full((batch,), seq_len, dtype=torch.long),
                grid_sizes=grid[None].expand(batch, 3).contiguous(),
                freqs=dit.freqs,
                context=runtime["context"].expand(batch, -1, -1),
                context_lens=None,
            )
            for block in dit.blocks:
                x = block(x, **kwargs)
            if structure is not None:
                residual = F.linear(
                    F.silu(F.linear(F.layer_norm(x, (x.shape[-1],), structure["feedback_norm.weight"],
                                                 structure["feedback_norm.bias"]), structure["feedback_down.weight"])),
                    structure["feedback_up.weight"],
                )
                x = x + torch.tanh(structure["gate"]) * residual
        _, grid_h, grid_w = grid.tolist()
        x = x.float().transpose(1, 2).reshape(batch, -1, grid_h, grid_w)
        side = math.isqrt(self.num_slots)
        return F.adaptive_avg_pool2d(x, (side, side)).flatten(2).transpose(1, 2).contiguous()


__all__ = ["VAM2DiTSpatialEncoder", "TAP_BLOCK"]
