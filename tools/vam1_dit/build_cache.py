#!/usr/bin/env python3
"""Build deterministic RGB-only VRS latent/text caches for external VAM1-DiT."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import cv2
import torch
from einops import rearrange
from safetensors.torch import save_file


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def physical_split(record: dict) -> str:
    return "train" if record.get("split") == "val" else record.get("split", "test")


def frame_paths(record: dict, vrs_root: Path) -> list[Path]:
    return sorted((vrs_root / physical_split(record) / "image" / record["clip_id"]).glob("*.jpg"))


def load_clip(record: dict, vrs_root: Path, image_size: int, num_frames: int) -> dict:
    paths = frame_paths(record, vrs_root)[:num_frames]
    if len(paths) != num_frames:
        raise RuntimeError(f"{record['clip_id']}: expected {num_frames} frames, found {len(paths)}")
    frames = []
    for path in paths:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"failed to decode {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
        frames.append(torch.from_numpy(rgb).permute(2, 0, 1).float().div_(255.0))
    return {
        "image": torch.stack(frames),
        "instruction": record["instruction"],
        "action_id": record["action_id"],
        "clip_id": record["clip_id"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--producer-root", type=Path, required=True)
    parser.add_argument("--vrs-root", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), required=True)
    parser.add_argument("--vae-model", type=Path, required=True)
    parser.add_argument("--text-pretrained", type=Path, required=True)
    parser.add_argument("--text-model", default="convnext_large_d_320")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-clips", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--num-frames", type=int, default=9)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    args = parser.parse_args()

    source = args.producer_root.resolve() / "src"
    scripts = args.producer_root.resolve() / "scripts"
    sys.path[:0] = [str(source), str(scripts)]
    from latent_codecs.base import LatentShape
    from latent_codecs.factory import load_autoencoder_kl
    from latent_codecs.sd_vae import SDVAELatentCodec
    from train_vrs_text_mvp import (
        FrozenTextEncoder,
        apply_action_merge,
        load_latest_labels,
        split_from_label_fields,
    )

    torch.manual_seed(args.seed)
    split = split_from_label_fields(apply_action_merge(load_latest_labels(args.labels)))
    records = split[args.split]
    if args.max_clips > 0:
        records = records[: args.max_clips]
    missing = [r["clip_id"] for r in records if len(frame_paths(r, args.vrs_root)) < args.num_frames]
    missing_set = set(missing)
    records = [r for r in records if r["clip_id"] not in missing_set]
    if not records:
        raise RuntimeError(f"no usable {args.split} records; missing/short={len(missing)}")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("require num_shards >= 1 and 0 <= shard_index < num_shards")
    total_usable = len(records)
    shard_start = total_usable * args.shard_index // args.num_shards
    shard_stop = total_usable * (args.shard_index + 1) // args.num_shards
    records = records[shard_start:shard_stop]
    print(
        f"[data] usable_total={total_usable} missing_or_short={len(missing)} "
        f"shard={args.shard_index}/{args.num_shards} rows=[{shard_start},{shard_stop})",
        flush=True,
    )

    device = torch.device(args.device)
    vae = load_autoencoder_kl(str(args.vae_model)).to(device).eval()
    codec = SDVAELatentCodec(vae, "fp32", LatentShape(4, 32, 32))
    text_encoder = FrozenTextEncoder(args.text_model, str(args.text_pretrained), str(device))
    latent_batches, text_batches = [], []
    clip_ids, instructions, action_ids = [], [], []
    with torch.inference_mode():
        for start in range(0, len(records), args.batch_size):
            chunk = [load_clip(r, args.vrs_root, args.image_size, args.num_frames) for r in records[start:start + args.batch_size]]
            frames = torch.stack([item["image"] for item in chunk]).to(device)
            b, t = frames.shape[:2]
            encoded = codec.encode(rearrange(frames.mul(2).sub(1), "b t c h w -> (b t) c h w"))
            encoded = rearrange(encoded, "(b t) c h w -> b t c h w", b=b, t=t)
            texts = [item["instruction"] for item in chunk]
            latent_batches.append(encoded.float().cpu())
            text_batches.append(text_encoder.encode(texts, device).float().cpu())
            clip_ids.extend(item["clip_id"] for item in chunk)
            instructions.extend(texts)
            action_ids.extend(item["action_id"] for item in chunk)
            if start == 0 or (start // args.batch_size + 1) % 20 == 0:
                print(f"[cache] {min(start + len(chunk), len(records))}/{len(records)}", flush=True)

    tensors = {
        "latents": torch.cat(latent_batches).contiguous(),
        "text_embeddings": torch.cat(text_batches).contiguous(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(args.output), metadata={"purpose": "vam1-dit-training", "protocol": "4-context-5-future"})
    manifest = {
        "cache": str(args.output),
        "cache_sha256": sha256(args.output),
        "split": args.split,
        "seed": args.seed,
        "num_clips": len(clip_ids),
        "total_usable_clips": total_usable,
        "num_shards": args.num_shards,
        "shard_index": args.shard_index,
        "shard_start": shard_start,
        "shard_stop": shard_stop,
        "missing_or_short_clip_ids": missing,
        "clip_ids": clip_ids,
        "instructions": instructions,
        "action_ids_for_analysis_only": action_ids,
        "model_input_keys": ["latents", "text_embeddings"],
        "action_or_state_used_by_model": False,
        "frames": args.num_frames,
        "context_frames": 4,
        "target_frames": args.num_frames - 4,
        "image_size": args.image_size,
        "vae_model": str(args.vae_model),
        "text_model": args.text_model,
        "text_pretrained": str(args.text_pretrained),
    }
    args.output.with_suffix(".json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "shape": list(tensors["latents"].shape), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
