#!/usr/bin/env python3
"""Parity of the WAM-side E3 target encoder against the native VAM2 forward.

``--mode native`` (VAM2 interpreter): full LoRA-merged Wan model with the
delivered structure-adapter hook at t=0 and the empty-prompt context; also runs
``VAM2DiTSpatialEncoder`` in the same interpreter (flash attention).
``--mode wam`` (WAM interpreter): runs ``VAM2DiTSpatialEncoder`` with the SDPA
fallback and compares all three pooled token sets.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, "/root/AcrossVAM2.0/src")


def frames_from_golden(path: Path) -> torch.Tensor:
    natives = torch.load(path, weights_only=False)
    return torch.cat([n.context_video[:, :, 0] for n in natives]).add(1).div(2).clamp(0, 1)


def encoder(device: str):
    import importlib.util  # noqa: PLC0415

    from vam2_native_runner import RELEASE_RUN, RELEASE_STEP  # noqa: PLC0415

    path = ROOT / "starVLA/model/framework/acrosswam2/vam2_target_encoder.py"
    spec = importlib.util.spec_from_file_location("vam2_target_encoder", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.VAM2DiTSpatialEncoder(str(RELEASE_RUN / "checkpoints" / RELEASE_STEP)).to(device)


def pool(tokens: torch.Tensor, grid: tuple[int, int]) -> torch.Tensor:
    batch = tokens.shape[0]
    x = tokens.float().transpose(1, 2).reshape(batch, -1, *grid)
    return F.adaptive_avg_pool2d(x, (8, 8)).flatten(2).transpose(1, 2)


def run_native(frames: torch.Tensor, out: Path) -> None:
    from vam2_native_runner import NativeVAM2  # noqa: PLC0415

    runner = NativeVAM2(0)
    pipe = runner.pipeline
    ctx = torch.load(ROOT / "artifacts/vam2_target/null_text_context_umt5xxl.pt", weights_only=True)["context"]
    ctx = ctx.to(runner.device, torch.bfloat16)
    captured = []
    with torch.no_grad():
        for frame in frames:
            z = pipe.vae.encode([frame.mul(2).sub(1)[:, None].to(runner.device)])[0]
            grid = (z.shape[2] // 2, z.shape[3] // 2)
            seq_len = grid[0] * grid[1]
            with torch.amp.autocast("cuda", dtype=pipe.param_dtype):
                pipe.model([z], t=torch.zeros(1, seq_len, device=runner.device), context=[ctx], seq_len=seq_len)
            captured.append(pool(runner.structure._captured, grid).cpu())
            runner.structure._captured = None
        runner.hook.remove()
        mine = encoder(str(runner.device))(frames.to(runner.device)).cpu()
    torch.save({"native_hook": torch.cat(captured), "encoder_flash": mine}, out)


def cosine(a: torch.Tensor, b: torch.Tensor) -> dict:
    cos = F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)
    rel = (a - b).norm(dim=(1, 2)) / b.norm(dim=(1, 2))
    return {"cosine_per_frame": cos.tolist(), "relative_l2_per_frame": rel.tolist()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("native", "wam"), required=True)
    parser.add_argument("--golden", type=Path,
                        default=ROOT / "results/vam2_golden_20261007_native480x832/golden_requests_native.pt")
    parser.add_argument("--work", type=Path, default=ROOT / "results/vam2_golden_20261007_native480x832/encoder_parity.pt")
    args = parser.parse_args()
    frames = frames_from_golden(args.golden)
    if args.mode == "native":
        run_native(frames, args.work)
        return 0
    saved = torch.load(args.work, weights_only=True)
    with torch.no_grad():
        sdpa = encoder("cuda")(frames.cuda()).cpu()
    report = {
        "frames": list(frames.shape),
        "encoder_flash_vs_native_hook": cosine(saved["encoder_flash"], saved["native_hook"]),
        "encoder_sdpa_vs_native_hook": cosine(sdpa, saved["native_hook"]),
        "encoder_sdpa_vs_encoder_flash": cosine(sdpa, saved["encoder_flash"]),
    }
    (args.work.parent / "encoder_parity.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
