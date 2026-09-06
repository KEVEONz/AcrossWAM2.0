"""Shared, deterministic helpers for external AcrossVAM1-DiT experiments."""
from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import torch
from safetensors.torch import load_file, save_file


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    input_size: int = 32
    patch_size: int = 2
    in_channels: int = 4
    hidden_size: int = 384
    depth: int = 8
    num_heads: int = 6
    num_frames: int = 9
    context_frames: int = 4
    text_dim: int = 768
    canonical_dim: int = 512
    canonical_tokens: int = 64

    def validate(self) -> None:
        if self.depth % 2:
            raise ValueError("depth must be even for alternating spatial/temporal blocks")
        if not 0 < self.context_frames < self.num_frames:
            raise ValueError("context_frames must be inside the video horizon")


def add_producer_to_path(producer_root: Path) -> None:
    source = producer_root.resolve() / "src"
    if not (source / "models" / "vam1_dit.py").is_file():
        raise FileNotFoundError(f"AcrossVAM producer source not found under {source}")
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))


def load_cache(path: Path) -> tuple[torch.Tensor, torch.Tensor]:
    payload = load_file(str(path), device="cpu")
    latents = payload["latents"].float()
    text = payload["text_embeddings"].float()
    if latents.ndim != 5 or text.ndim not in (2, 3):
        raise ValueError("cache requires latents [N,T,C,H,W] and text [N,D] or [N,L,D]")
    if len(latents) != len(text):
        raise ValueError("latent/text cache row mismatch")
    return latents, text


def build_model(spec: ModelSpec, producer_root: Path, device: torch.device):
    spec.validate()
    add_producer_to_path(producer_root)
    from models.nanowm import NanoWM
    from models.vam1_dit import VAM1DiTBridge

    backbone = NanoWM(
        input_size=spec.input_size,
        patch_size=spec.patch_size,
        in_channels=spec.in_channels,
        hidden_size=spec.hidden_size,
        depth=spec.depth,
        num_heads=spec.num_heads,
        num_frames=spec.num_frames,
        extras=78,
        use_action=False,
        causal=True,
    )
    return VAM1DiTBridge(
        backbone,
        num_context_frames=spec.context_frames,
        canonical_dim=spec.canonical_dim,
        canonical_tokens=spec.canonical_tokens,
    ).to(device)


def save_model(model, path: Path, spec: ModelSpec, metadata: dict[str, str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    meta = {
        "schema_version": "across-world/2.0",
        "provider": "acrossvam1_dit",
        "model_spec": json.dumps(asdict(spec), sort_keys=True),
    }
    meta.update(metadata or {})
    save_file(
        {key: value.detach().cpu().contiguous() for key, value in model.state_dict().items()},
        str(temporary),
        metadata=meta,
    )
    temporary.replace(path)


def load_model_checkpoint(model, checkpoint: Path, device: torch.device) -> None:
    model.load_state_dict(load_file(str(checkpoint), device=str(device)), strict=True)


def condition_permutation(size: int) -> torch.Tensor:
    """Deterministic no-fixed-point permutation for a whole validation split."""
    if size < 2:
        return torch.arange(size)
    return torch.roll(torch.arange(size), 1)


def apply_text_dropout(
    text: torch.Tensor, probability: float, random_values: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace whole text conditions with the defined zero/unconditional input."""
    if not 0.0 <= probability < 1.0:
        raise ValueError("text dropout probability must be in [0,1)")
    values = torch.rand(len(text), device=text.device) if random_values is None else random_values
    if values.shape != (len(text),):
        raise ValueError("random_values must have one scalar per batch row")
    dropped = values.to(text.device) < probability
    view = dropped.view(-1, *([1] * (text.ndim - 1)))
    return torch.where(view, torch.zeros_like(text), text), dropped


@torch.inference_mode()
def evaluate_flow_conditions(
    model,
    latents: torch.Tensor,
    text: torch.Tensor,
    *,
    context_frames: int,
    batch_size: int,
    mc_repeats: int,
    seed: int,
) -> dict[str, float]:
    """Evaluate correct/shuffled/zero text using identical tau and noise."""
    from models.vam1_dit import build_context_mask, prepare_rectified_flow_batch

    device = next(model.parameters()).device
    totals = {"correct": 0.0, "shuffled": 0.0, "zero": 0.0}
    elements = 0
    permutation = condition_permutation(len(latents))
    model.eval()
    for repeat in range(mc_repeats):
        generator = torch.Generator(device=device).manual_seed(seed + repeat)
        for start in range(0, len(latents), batch_size):
            stop = min(start + batch_size, len(latents))
            clean = latents[start:stop].to(device)
            correct = text[start:stop].to(device)
            shuffled = text[permutation[start:stop]].to(device)
            b, frames = clean.shape[:2]
            context = build_context_mask(b, frames, context_frames, device=device)
            tau = torch.rand((b, frames), generator=generator, device=device)
            noise = torch.randn(clean.shape, generator=generator, device=device, dtype=clean.dtype)
            model_input, target, future = prepare_rectified_flow_batch(
                clean, context, tau, noise=noise
            )
            expanded_mask = future.expand_as(target)
            elements += int(expanded_mask.sum())
            for name, embedding in (
                ("correct", correct),
                ("shuffled", shuffled),
                ("zero", torch.zeros_like(correct)),
            ):
                prediction = model(
                    model_input, tau * 999.0, embedding, context_mask=context
                )
                totals[name] += float(((prediction - target).square() * expanded_mask).sum())
    result = {name: total / max(elements, 1) for name, total in totals.items()}
    result["correct_minus_shuffled"] = result["correct"] - result["shuffled"]
    result["correct_minus_zero"] = result["correct"] - result["zero"]
    result["text_gate_pass"] = bool(
        result["correct"] < result["shuffled"] and result["correct"] < result["zero"]
    )
    return result


def append_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
