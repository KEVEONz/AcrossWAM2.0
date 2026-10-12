#!/usr/bin/env python3
"""Export the validation-selected AcrossWAM2 checkpoint as a deployable .pt package."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

QWEN_EMBED_KEY = "policy_backend.adapter.model.model.language_model.embed_tokens.weight"
QWEN_LM_HEAD_KEY = "policy_backend.adapter.model.lm_head.weight"


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_best_checkpoint(run_dir: Path) -> tuple[Path, dict[str, Any]]:
    run_dir = run_dir.expanduser().resolve()
    pointer_path = run_dir / "checkpoints" / "best_checkpoint.json"
    if not pointer_path.is_file():
        raise FileNotFoundError(f"missing best checkpoint pointer: {pointer_path}")
    pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
    checkpoint_value = pointer.get("checkpoint_path")
    if not checkpoint_value:
        raise ValueError("best checkpoint pointer has no checkpoint_path")
    checkpoint_dir = Path(str(checkpoint_value)).expanduser().resolve()
    try:
        checkpoint_dir.relative_to(run_dir)
    except ValueError as exc:
        raise ValueError(f"best checkpoint escapes run directory: {checkpoint_dir}") from exc
    if not (checkpoint_dir / "checkpoint_complete.json").is_file():
        model_marker = checkpoint_dir / 'learning_curve_complete.json'
        metadata = checkpoint_dir / 'model_only_checkpoint.json'
        if not model_marker.is_file() or not metadata.is_file():
            raise FileNotFoundError(f"best checkpoint is incomplete: {checkpoint_dir}")
        artifact = json.loads(metadata.read_text())
        if artifact.get('schema') != 'study-model-only/1' or artifact.get('resume_supported') is not False or artifact.get('model') != 'model.safetensors':
            raise ValueError(f'Invalid model-only checkpoint metadata: {checkpoint_dir}')
        # A complete model-only artifact supports export, while the trainer
        # continues to require its separate full-state completion marker.
    source = checkpoint_dir / "model.safetensors"
    if not source.is_file():
        raise FileNotFoundError(f"missing best model weights: {source}")
    return source, pointer


def export_best_deploy(run_dir: Path, out_dir: Path, *, overwrite: bool = False) -> dict[str, Any]:
    run_dir = run_dir.expanduser().resolve()
    out_dir = out_dir.expanduser().resolve()
    source, pointer = resolve_best_checkpoint(run_dir)
    source_sha256 = sha256_file(source)
    manifest_path = out_dir / "export_manifest.json"
    if manifest_path.is_file() and not overwrite:
        existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        output = out_dir / "final_model" / "pytorch_model.pt"
        if existing.get("source_sha256") == source_sha256 and output.is_file():
            if existing.get("output_sha256") != sha256_file(output):
                raise RuntimeError("existing deploy package output hash mismatch")
            return existing
        raise FileExistsError(f"stale or different deploy package exists: {out_dir}")
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"output directory already exists without a reusable manifest: {out_dir}")
    if overwrite and out_dir.exists():
        shutil.rmtree(out_dir)

    required_metadata = ("config.json", "config.yaml", "dataset_statistics.json")
    for name in required_metadata:
        if not (run_dir / name).is_file():
            raise FileNotFoundError(f"missing immutable run metadata: {run_dir / name}")

    model_dir = out_dir / "final_model"
    model_dir.mkdir(parents=True, exist_ok=False)
    state = load_file(str(source), device="cpu")
    if not state or not any(key.startswith("policy_backend.") for key in state):
        raise RuntimeError("source does not look like an AcrossWAM2 model state")
    # safetensors intentionally stores only one name for tied tensors. The
    # production .pt loader performs a strict deploy-key audit, so restore the
    # Qwen input/output embedding alias without allocating a second storage.
    restored_aliases: dict[str, str] = {}
    if QWEN_EMBED_KEY in state and QWEN_LM_HEAD_KEY not in state:
        state[QWEN_LM_HEAD_KEY] = state[QWEN_EMBED_KEY]
        restored_aliases[QWEN_LM_HEAD_KEY] = QWEN_EMBED_KEY
    output = model_dir / "pytorch_model.pt"
    torch.save(state, output)
    del state
    for name in required_metadata:
        shutil.copy2(run_dir / name, out_dir / name)

    manifest = {
        "schema_version": "acrosswam2-best-deploy-export/1.0",
        "run_dir": str(run_dir),
        "source_checkpoint": str(source),
        "source_sha256": source_sha256,
        "output_checkpoint": str(output),
        "output_sha256": sha256_file(output),
        "selection_metric": pointer.get("selection_metric"),
        "metric": pointer.get("metric"),
        "step": pointer.get("step"),
        "restored_tied_aliases": restored_aliases,
        "status": "PASS",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    report = export_best_deploy(args.run_dir, args.out_dir, overwrite=args.overwrite)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
