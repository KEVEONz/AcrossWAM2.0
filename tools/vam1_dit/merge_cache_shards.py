#!/usr/bin/env python3
"""Merge contiguous cache shards while checking coverage and provenance."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    entries = []
    for path in args.shard:
        manifest_path = path.with_suffix(".json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("cache_sha256") != sha256(path):
            raise ValueError(f"cache hash mismatch: {path}")
        entries.append((manifest["shard_index"], path, manifest))
    entries.sort()
    expected_shards = entries[0][2]["num_shards"]
    if [x[0] for x in entries] != list(range(expected_shards)):
        raise ValueError("shards must provide every contiguous index exactly once")
    reference = entries[0][2]
    cursor = 0
    latents, text = [], []
    clip_ids, instructions, action_ids = [], [], []
    for _, path, manifest in entries:
        for key in ("split", "seed", "total_usable_clips", "vae_model", "text_model", "text_pretrained"):
            if manifest[key] != reference[key]:
                raise ValueError(f"shard provenance mismatch for {key}")
        if manifest["shard_start"] != cursor:
            raise ValueError("shard coverage is not contiguous")
        payload = load_file(str(path), device="cpu")
        if len(payload["latents"]) != manifest["num_clips"]:
            raise ValueError(f"tensor/manifest row mismatch: {path}")
        latents.append(payload["latents"])
        text.append(payload["text_embeddings"])
        clip_ids.extend(manifest["clip_ids"])
        instructions.extend(manifest["instructions"])
        action_ids.extend(manifest["action_ids_for_analysis_only"])
        cursor = manifest["shard_stop"]
    if cursor != reference["total_usable_clips"] or len(set(clip_ids)) != len(clip_ids):
        raise ValueError("merged cache has incomplete or duplicate clip coverage")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"latents": torch.cat(latents).contiguous(), "text_embeddings": torch.cat(text).contiguous()}
    save_file(tensors, str(args.output), metadata={"purpose": "vam1-dit-training", "protocol": "4-context-5-future"})
    merged = {
        **{k: v for k, v in reference.items() if k not in ("cache", "cache_sha256", "num_clips", "clip_ids", "instructions", "action_ids_for_analysis_only", "shard_index", "shard_start", "shard_stop")},
        "cache": str(args.output),
        "cache_sha256": sha256(args.output),
        "num_clips": len(clip_ids),
        "num_shards": expected_shards,
        "merged_from": [str(x[1]) for x in entries],
        "clip_ids": clip_ids,
        "instructions": instructions,
        "action_ids_for_analysis_only": action_ids,
    }
    args.output.with_suffix(".json").write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "ok", "shape": list(tensors["latents"].shape), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()

