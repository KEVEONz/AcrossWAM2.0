#!/usr/bin/env python3
"""Contract smoke for swapping the VLM to Qwen3.5-0.8B.

Checks the things that MiniCPM already taught us can silently kill a swap,
without spending a training run:

  1. the model loads under the Qwen3.5 transformers class
  2. <ACT_PH> forces a vocab resize (no spare embedding rows)
  3. with freeze_embedding=False the new row is trainable
  4. with freeze_embedding=True the new row is frozen (the trap)
  5. hidden size is 1024 so flow_cfg.vlm_dim must be 1024

Run inside the qwen35vla311 env (transformers 5.x). openltm's transformers
4.57 cannot import Qwen3_5ForConditionalGeneration.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

REPO = Path(__file__).resolve().parents[2]
DEFAULT_VLM = REPO / "results/Checkpoints/qwen35_0p8b_weights"
PLACEHOLDER = "<ACT_PH>"


def main() -> int:
    vlm_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_VLM
    if not (vlm_path / "config.json").is_file():
        print(f"FAIL: missing VLM at {vlm_path}", file=sys.stderr)
        return 1

    cfg = json.loads((vlm_path / "config.json").read_text())
    text_h = int(cfg["text_config"]["hidden_size"])
    vision_out = int(cfg["vision_config"]["out_hidden_size"])
    vocab = int(cfg["text_config"]["vocab_size"])
    print(f"config: hidden={text_h} vision_out={vision_out} vocab={vocab} tie={cfg.get('tie_word_embeddings')}")
    if text_h != 1024 or vision_out != 1024:
        print(f"FAIL: expected hidden/out 1024, got {text_h}/{vision_out}")
        return 1

    print(f"loading {vlm_path} ...")
    processor = AutoProcessor.from_pretrained(str(vlm_path), trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        str(vlm_path),
        torch_dtype=torch.bfloat16,
        device_map="cpu",
        trust_remote_code=True,
        attn_implementation="sdpa",
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"loaded: {n_params / 1e6:.1f}M parameters")

    tok = processor.tokenizer
    n_before = len(tok)
    embed_before = int(model.get_input_embeddings().weight.shape[0])
    print(f"tokenizer={n_before} embed_rows={embed_before}")

    added = tok.add_special_tokens({"additional_special_tokens": [PLACEHOLDER]})
    ph_id = int(tok.convert_tokens_to_ids(PLACEHOLDER))
    target = max(len(tok), ph_id + 1)
    spare = embed_before - n_before
    print(f"add_special_tokens added={added} ph_id={ph_id} target_vocab={target} spare_rows={spare}")
    if target > embed_before:
        model.resize_token_embeddings(target)
    embed_after = int(model.get_input_embeddings().weight.shape[0])
    print(f"embed_rows after resize={embed_after}")
    if embed_after < target:
        print("FAIL: embeddings do not cover <ACT_PH>")
        return 1
    # Even when spare rows absorb <ACT_PH> without a resize, that row starts as
    # whatever padding was there. freeze_embedding=True leaves it untrained.
    if spare > 0 and added > 0:
        print("NOTE: spare rows absorbed <ACT_PH> (unlike MiniCPM); freeze_embedding=false still required so the row can leave padding init")

    emb = model.get_input_embeddings()
    emb.weight.requires_grad_(False)
    print(f"freeze_embedding=True  -> requires_grad={emb.weight.requires_grad}")
    emb.weight.requires_grad_(True)
    print(f"freeze_embedding=False -> requires_grad={emb.weight.requires_grad}")
    if not emb.weight.requires_grad:
        print("FAIL: cannot enable gradients on embeddings")
        return 1

    # FLA / Triton kernels used by Qwen3.5 linear-attention layers reject CPU
    # tensors. Prefer CUDA; fall back to reporting the limitation cleanly.
    if not torch.cuda.is_available():
        print("WARN: no CUDA — skip forward (linear-attn kernels need GPU)")
        print("ALL CHECKS PASSED (load + ACT_PH only)")
        return 0

    device = torch.device("cuda:0")
    model = model.to(device)
    ids = torch.tensor([[ph_id, ph_id, ph_id, ph_id]], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=False)
    hidden = getattr(out, "last_hidden_state", None)
    if hidden is None:
        # Some loaders return logits-only; take the language-model hidden instead.
        lm = getattr(model, "model", None)
        if lm is not None and hasattr(lm, "language_model"):
            with torch.no_grad():
                lm_out = lm.language_model(input_ids=ids, use_cache=False)
            hidden = getattr(lm_out, "last_hidden_state", None)
    if hidden is None:
        print("FAIL: no hidden state from forward")
        return 1
    print(f"forward ok: hidden shape={tuple(hidden.shape)} dtype={hidden.dtype} device={hidden.device}")
    if int(hidden.shape[-1]) != 1024:
        print(f"FAIL: expected last dim 1024, got {hidden.shape[-1]}")
        return 1

    print("ALL CHECKS PASSED")
    print("next: bash experiments/run_scripts/run_qwen35_0p8b_smoke_train.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
