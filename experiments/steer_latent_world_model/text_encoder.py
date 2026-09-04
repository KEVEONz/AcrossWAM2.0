"""Frozen sentence-transformers text encoder (all-MiniLM-L6-v2).

Returns token-level features + padding mask for a list of task instructions,
exactly the signal SteerViT injects into the visual backbone.  The encoder is
frozen; its outputs are cached per unique instruction so training is fast.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

import common as C  # sets HF_HOME / offline flags on import


class FrozenTextEncoder(nn.Module):
    def __init__(self, name: str = C.TEXT_ENCODER, device: str = "cuda"):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(name)
        self.model = AutoModel.from_pretrained(name).eval().to(device)
        for p in self.model.parameters():
            p.requires_grad = False
        self.device = device
        self.dim = self.model.config.hidden_size

    @torch.no_grad()
    def encode(self, texts, max_len: int = C.MAX_TEXT_TOKENS):
        """list[str] -> (feats [B,L,D] fp32, mask [B,L] bool)."""
        d = self.tokenizer(
            list(texts), padding="max_length", truncation=True,
            max_length=max_len, return_tensors="pt",
        )
        d = {k: v.to(self.device) for k, v in d.items()}
        feats = self.model(**d).last_hidden_state          # [B,L,D]
        feats = torch.nn.functional.normalize(feats, dim=-1)
        mask = d["attention_mask"].bool()                  # [B,L]
        return feats.float().cpu(), mask.cpu()


def encode_unique(encoder: FrozenTextEncoder, texts, max_len: int = C.MAX_TEXT_TOKENS):
    """Encode a list of (possibly repeated) strings, returning per-item arrays and
    the de-duplicated table used to build them."""
    uniq = sorted(set(texts))
    lut = {t: i for i, t in enumerate(uniq)}
    feats, masks = [], []
    for i in range(0, len(uniq), 128):
        f, m = encoder.encode(uniq[i:i + 128], max_len=max_len)
        feats.append(f)
        masks.append(m)
    feats = torch.cat(feats, 0).numpy().astype(np.float16)   # [U,L,D]
    masks = torch.cat(masks, 0).numpy().astype(np.bool_)     # [U,L]
    idx = np.asarray([lut[t] for t in texts], dtype=np.int64)
    return feats, masks, uniq, idx
