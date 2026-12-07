#!/usr/bin/env python3
"""Build and validate the per-clip UMT5 prompt map used by VAM2 adaptation.

The latent index already stores the exact instruction associated with every
training clip.  Keeping that instruction next to a stable ``clip_id`` avoids
silently collapsing all RoboTwin examples into one domain-level condition.
The actual UMT5 encoding remains in the pinned Wan cache script; this helper
only creates its deterministic prompt input and validates the resulting cache.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def load_rows(index: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(index.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"invalid JSON at {index}:{line_number}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"latent index row {line_number} is not an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"latent index is empty: {index}")
    return rows


def build_prompt_map(rows: list[dict[str, Any]]) -> dict[str, str]:
    prompts: dict[str, str] = {"null": ""}
    for row in rows:
        clip_id = str(row.get("clip_id", "")).strip()
        task = str(row.get("task", "")).strip()
        if not clip_id or clip_id == "null":
            raise ValueError(f"invalid or reserved clip_id: {clip_id!r}")
        if not task:
            raise ValueError(f"missing task text for clip {clip_id}")
        if clip_id in prompts:
            raise ValueError(f"duplicate clip_id in latent index: {clip_id}")
        prompts[clip_id] = task
    return dict(sorted(prompts.items()))


def validate_context_cache(contexts_path: Path, prompts: dict[str, str]) -> dict[str, list[int]]:
    from safetensors import safe_open
    from safetensors.torch import load_file

    contexts = load_file(str(contexts_path), device="cpu")
    missing = sorted(set(prompts) - set(contexts))
    extra = sorted(set(contexts) - set(prompts))
    if missing or extra:
        raise ValueError(f"context cache keys differ: missing={missing[:8]} extra={extra[:8]}")
    for key, tensor in contexts.items():
        if tensor.ndim != 2 or tensor.shape[1] != 4096 or tensor.shape[0] > 512:
            raise ValueError(f"invalid UMT5 context shape for {key}: {tuple(tensor.shape)}")
    with safe_open(str(contexts_path), framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
    encoded_prompts = metadata.get("prompts")
    if encoded_prompts is None:
        raise ValueError("context cache is missing its prompt metadata")
    try:
        recorded_prompts = json.loads(encoded_prompts)
    except json.JSONDecodeError as exc:
        raise ValueError("context cache prompt metadata is not JSON") from exc
    if recorded_prompts != prompts:
        raise ValueError("context cache prompt metadata differs from the latent index")
    return {key: list(contexts[key].shape) for key in sorted(contexts)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validate-contexts", type=Path)
    args = parser.parse_args()

    prompts = build_prompt_map(load_rows(args.index))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(prompts, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    payload = {"prompt_count": len(prompts), "output": str(args.output)}
    if args.validate_contexts:
        payload["context_shapes"] = validate_context_cache(args.validate_contexts, prompts)
    print(json.dumps(payload, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
