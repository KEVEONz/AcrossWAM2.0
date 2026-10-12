#!/usr/bin/env python3
"""C6-REAL / G4 golden request-response check against the delivered AcrossVAM2.0 runner."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from accelerate import PartialState
from omegaconf import OmegaConf
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from starVLA.dataloader import build_dataloaders  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_native_bridge import WAMInput  # noqa: E402
from starVLA.model.framework.acrosswam2.vam2_real_bridge import (  # noqa: E402
    DEFAULT_SAMPLING,
    VAM2SubprocessRunner,
    from_native_vam_output,
    native_schema,
    native_resize_crop,
    payload_sha256,
    to_native_vam_input,
)

FPS = 20.0
FRAME_OFFSETS = (0, 4, 7)


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    mse = float((a.float() - b.float()).square().mean())
    return float("inf") if mse == 0 else 10.0 * math.log10(1.0 / mse)


def build_request(sample: dict, identity: dict, *, future_in_context: bool = False, **overrides) -> WAMInput:
    frames = sample["primary_videos"][0].float().div(255.0)
    observation = identity["step"] / FPS
    count = 2 if future_in_context else 1
    times = torch.tensor([observation + k / FPS for k in FRAME_OFFSETS[:count]])
    fields = dict(
        episode_id=f"libero:{identity['episode_id']}",
        segment_id=f"step{identity['step']}",
        observation_time_s=observation,
        context_video=frames[:count][None, None],
        context_valid_mask=torch.ones(1, 1, count, dtype=torch.bool),
        context_times_s=times[None, None],
        camera_ids=(0,),
        instructions=(sample["lang"],),
        target_times_s=torch.tensor([[observation + 0.2, observation + 0.4]], dtype=torch.float64).float(),
        attention_mode="causal",
        state=sample["state"],
        actions=sample["action"],
    )
    fields.update(overrides)
    return WAMInput(**fields)


def expect_failure(name: str, fn, expected: type[BaseException]) -> dict:
    try:
        fn()
    except expected as error:
        return {"check": name, "status": "PASS", "rejected_with": f"{type(error).__name__}: {error}"}
    except Exception as error:  # noqa: BLE001
        return {"check": name, "status": "FAIL", "rejected_with": f"unexpected {type(error).__name__}: {error}"}
    return {"check": name, "status": "FAIL", "rejected_with": None}


def save_strip(path: Path, tiles: list[torch.Tensor], labels: list[str]) -> None:
    from PIL import ImageDraw

    height, width = (d // 2 for d in tiles[0].shape[-2:])
    canvas = Image.new("RGB", (width * len(tiles), height + 22), "white")
    draw = ImageDraw.Draw(canvas)
    for k, (tile, label) in enumerate(zip(tiles, labels)):
        array = (tile.clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        canvas.paste(Image.fromarray(array).resize((width, height), Image.Resampling.BILINEAR), (k * width, 22))
        draw.text((k * width + 4, 4), label, fill="black")
    canvas.save(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "starVLA/config/training/local/acrosswam2_libero_e1_a10040.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/vam2_golden_20261007")
    parser.add_argument("--gpu", type=int, default=4)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    PartialState(cpu=True)
    cfg = OmegaConf.load(args.config)
    cfg.output_dir = str(args.output / "loader")
    cfg.framework.acrosswam2.formal_run = False
    data = cfg.datasets.vla_data
    data.per_device_batch_size, data.num_workers, data.val_num_workers = 1, 0, 0
    _, val_loader = build_dataloaders(cfg)
    dataset = val_loader.dataset
    picks, tasks = [], set()
    for index in range(0, len(dataset), 97):
        identity = dataset.sample_identity(index)
        if identity["task"] not in tasks:
            picks.append(index)
            tasks.add(identity["task"])
        if len(picks) == 2:
            break
    cases = [(dataset.sample_identity(i), dataset[i]) for i in picks]
    requests = [build_request(sample, identity) for identity, sample in cases]
    natives = [to_native_vam_input(request) for request in requests]

    schema = native_schema()
    conformance = {
        "native_schema_version": schema.SCHEMA_VERSION,
        "VAMInput_fields": [f.name for f in dataclasses.fields(schema.VAMInput)],
        "VAMOutput_fields": [f.name for f in dataclasses.fields(schema.VAMOutput)],
        "AMSTBatch_fields": [f.name for f in dataclasses.fields(schema.AMSTBatch)],
        "attention_modes": [mode.value for mode in schema.AttentionMode],
        "reserved_wam_modalities": [m.value for m in schema.Modality if m.value in {"action", "proprio", "embodiment", "value"}],
    }

    runner = VAM2SubprocessRunner(args.gpu, workdir=args.output)
    run1 = runner.run(natives, args.timeout_s)
    if run1.status != "ok":
        raise SystemExit(f"VAM2 run 1 failed: {run1.status}: {run1.message}")
    run2 = runner.run(natives, args.timeout_s)
    if run2.status != "ok":
        raise SystemExit(f"VAM2 run 2 failed: {run2.status}: {run2.message}")
    torch.save(natives, args.output / "golden_requests_native.pt")
    torch.save(run1.responses, args.output / "golden_responses_native.pt")

    case_rows = []
    for k, ((identity, sample), request, a, b) in enumerate(zip(cases, requests, run1.responses, run2.responses)):
        output, mapping = from_native_vam_output(a, request)
        deterministic = {
            name: float((getattr(a, name) - getattr(b, name)).abs().max())
            for name in ("video_latents", "rgb_video")
        }
        tap = next(iter(a.feature_taps))
        deterministic["feature_tap"] = float((a.feature_taps[tap] - b.feature_taps[tap]).abs().max())
        deterministic["amst"] = float((a.predicted_amst.tokens - b.predicted_amst.tokens).abs().max())
        frames = native_resize_crop(sample["primary_videos"][0].float().div(255.0))
        current, gt_02, gt_035 = frames[0], frames[1], frames[2]
        reconstructed_context = a.rgb_video[0, 0]
        pred_02 = output.rgb_video[0, 0]
        pred_04 = output.rgb_video[0, 1]
        context_latent_error = float((a.video_latents[0, :, 0]).abs().mean())
        save_strip(
            args.output / f"case{k}_strip.png",
            [current, pred_02, gt_02, pred_04, gt_035],
            ["context t0", "VAM2 +0.2s", "GT +0.2s", "VAM2 +0.4s", "GT +0.35s"],
        )
        case_rows.append({
            "identity": identity,
            "instruction": sample["lang"],
            "request_sha256": {"context_video": payload_sha256(natives[k].context_video),
                               "metadata": payload_sha256(natives[k].metadata)},
            "response_shapes": {
                "video_latents": list(a.video_latents.shape),
                "rgb_video": list(a.rgb_video.shape),
                tap: list(a.feature_taps[tap].shape),
                "predicted_amst.tokens": list(a.predicted_amst.tokens.shape),
            },
            "response_sha256": a.metadata["output_sha256"],
            "wam_output": {
                "video_valid_mask": output.video_valid_mask.tolist(),
                "latent_valid_mask": output.metadata["latent_valid_mask"],
                "video_latents": list(output.video_latents.shape),
                "rgb_video": list(output.rgb_video.shape),
                "amst_tokens": list(output.predicted_amst.tokens.shape),
            },
            "time_mapping": mapping,
            "cross_process_max_abs_diff": deterministic,
            "diagnostic_rgb_psnr_db": {
                "vam2_pred_vs_gt_0.2s": psnr(pred_02, gt_02),
                "persistence_vs_gt_0.2s": psnr(current, gt_02),
                "vam2_frame0_vs_context": psnr(reconstructed_context, current),
                "vam2_pred_vs_gt_0.35s_at_0.4s": psnr(pred_04, gt_035),
                "persistence_vs_gt_0.35s": psnr(current, gt_035),
                "space": "VAM2 native 480x832 (resize-cover + center crop of the 256x256 LIBERO frame)",
            },
            "context_latent_mean_abs": context_latent_error,
            "elapsed_s": a.metadata["elapsed_s"],
            "cuda_peak_allocated_gib": a.metadata["cuda_peak_allocated_bytes"] / 2**30,
        })

    identity0, sample0 = cases[0]
    good = requests[0]
    stale = dataclasses.replace(run1.responses[0], metadata={**run1.responses[0].metadata, "episode_id": "libero:other"})
    shifted = dataclasses.replace(run1.responses[0], metadata={**run1.responses[0].metadata, "target_times_s": [[0.0, 1.0]]})
    negatives = [
        expect_failure("GT future frame in context", lambda: build_request(sample0, identity0, future_in_context=True).validate(), ValueError),
        expect_failure("block_causal mode", lambda: to_native_vam_input(dataclasses.replace(good, attention_mode="block_causal")), NotImplementedError),
        expect_failure("two cameras", lambda: to_native_vam_input(dataclasses.replace(
            good, context_video=good.context_video.repeat(1, 2, 1, 1, 1, 1),
            context_valid_mask=good.context_valid_mask.repeat(1, 2, 1),
            context_times_s=good.context_times_s.repeat(1, 2, 1), camera_ids=(0, 1))), NotImplementedError),
        expect_failure("stale episode identity", lambda: from_native_vam_output(stale, good), ValueError),
        expect_failure("changed target times", lambda: from_native_vam_output(shifted, good), ValueError),
    ]
    negatives.append({
        "check": "robot state/action excluded from native request",
        "status": "PASS" if all(not hasattr(n, "state") and not hasattr(n, "actions") for n in natives)
        and "state" not in natives[0].metadata and "actions" not in natives[0].metadata else "FAIL",
        "metadata_keys": sorted(natives[0].metadata),
    })
    timeout = runner.run(natives[:1], timeout_s=5.0)
    negatives.append({"check": "enforced 5s deadline", "status": "PASS" if timeout.status == "timeout" else "FAIL",
                      "runner_status": timeout.status, "elapsed_s": timeout.elapsed_s})
    seed_changed = to_native_vam_input(good, {"seed": DEFAULT_SAMPLING["seed"] + 1})
    negatives.append({
        "check": "sampling seed changes request identity",
        "status": "PASS" if payload_sha256(seed_changed.metadata) != payload_sha256(natives[0].metadata) else "FAIL",
    })

    max_diff = max(max(row["cross_process_max_abs_diff"].values()) for row in case_rows)
    gates = {
        "native_source_import": "PASS",
        "real_checkpoint_forward": "PASS",
        "wam_output_validation": "PASS",
        "cross_process_determinism": "PASS" if max_diff == 0.0 else f"MAX_ABS_DIFF={max_diff}",
        "negative_checks": "PASS" if all(item["status"] == "PASS" for item in negatives) else "FAIL",
    }
    report = {
        "schema_version": "acrosswam2-vam2-golden/1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gpu": args.gpu,
        "capabilities": run1.capabilities,
        "sampling": DEFAULT_SAMPLING,
        "conformance": conformance,
        "cases": case_rows,
        "negative_checks": negatives,
        "gates": gates,
        "run_elapsed_s": [run1.elapsed_s, run2.elapsed_s],
        "artifacts": {
            "requests": "golden_requests_native.pt",
            "responses": "golden_responses_native.pt",
            "requests_sha256": hashlib.sha256((args.output / "golden_requests_native.pt").read_bytes()).hexdigest(),
            "responses_sha256": hashlib.sha256((args.output / "golden_responses_native.pt").read_bytes()).hexdigest(),
        },
    }
    (args.output / "golden_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"gates": gates, "cases": [r["diagnostic_rgb_psnr_db"] for r in case_rows],
                      "determinism": [r["cross_process_max_abs_diff"] for r in case_rows]}, indent=2))
    return 0 if all(value == "PASS" for value in gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
