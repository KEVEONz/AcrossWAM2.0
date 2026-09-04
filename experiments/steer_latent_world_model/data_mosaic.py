"""Instruction-controllable multi-object mosaics (Exp-2).

We tile four different RoboTwin episodes into one 2x2 latent mosaic (28x28 =
784 patch tokens).  The task instruction names the object in ONE quadrant; the
"future" advances ONLY that quadrant while the other three stay frozen.  Hence
the current mosaic alone cannot tell which quadrant will move -- the instruction
is the only disambiguating signal, so a good predictor MUST ground the text onto
the correct quadrant (the SteerViT / MOSAIC steering setting, turned into a
latent world-model objective).

This makes the three prediction targets directly comparable on a task where
language is *necessary*:
  * direct   : predict the absolute future mosaic  (h=1)
  * flow     : predict the single-step difference  (h=1)
  * residual : predict the horizon difference       (h~U{1..H} train, h=H infer)
"""

from __future__ import annotations

import json
import os
from typing import List, Tuple

import numpy as np
import torch

import common as C


def load_manifest() -> dict:
    with open(os.path.join(C.CACHE_DIR, "manifest.json")) as f:
        return json.load(f)


def load_text_table():
    feats = np.load(os.path.join(C.CACHE_DIR, "text_feats.npy"))
    masks = np.load(os.path.join(C.CACHE_DIR, "text_masks.npy"))
    with open(os.path.join(C.CACHE_DIR, "text_table.json")) as f:
        uniq = json.load(f)
    return feats, masks, uniq


def tile_quadrants(Q: torch.Tensor, g: int = C.GRID) -> torch.Tensor:
    """[B,4,196,768] (quadrants 0..3 = TL,TR,BL,BR) -> [B, (2g)^2, 768] spatial."""
    B, _, N, D = Q.shape
    Q = Q.view(B, 2, 2, g, g, D).permute(0, 1, 3, 2, 4, 5).reshape(B, 2 * g, 2 * g, D)
    return Q.reshape(B, (2 * g) * (2 * g), D)


class MosaicBank:
    def __init__(self, split: str, cfg: C.ExpConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        self.stride = cfg.frame_stride
        self.H = cfg.max_horizon
        manifest = load_manifest()
        self.entries = manifest[split]
        lat_dir = os.path.join(C.CACHE_DIR, "latents")

        self.text_feats, self.text_masks, self.text_table = load_text_table()
        self.text_feats_t = torch.from_numpy(self.text_feats.astype(np.float32)).to(device)
        self.text_masks_t = torch.from_numpy(self.text_masks).to(device)

        arrays, self.ep_start, self.ep_len, self.ep_text = [], [], [], []
        off = 0
        for e in self.entries:
            lat = np.load(os.path.join(lat_dir, e["latent_file"]))
            arrays.append(lat)
            self.ep_start.append(off)
            self.ep_len.append(lat.shape[0])
            self.ep_text.append(int(e["text_index"]))
            off += lat.shape[0]
        # keep latents in CPU RAM; only per-batch slices go to the GPU (robust to
        # the shared GPU's memory spikes)
        self.Lt = torch.from_numpy(np.concatenate(arrays, 0))                # [M,196,768] fp16 (CPU)
        self.ep_start = np.asarray(self.ep_start, np.int64)
        self.ep_len = np.asarray(self.ep_len, np.int64)
        self.ep_text = np.asarray(self.ep_text, np.int64)
        self.safe_len = self.ep_len - self.H * self.stride                   # horizon-safe anchors
        self.n_ep = len(self.entries)
        assert (self.safe_len > 1).all(), "some episodes too short for the horizon"

    # ------------------------------------------------------------------
    def sample_spec(self, B: int, rng: np.random.Generator):
        """Return an index spec for B mosaics (episodes, frames, active quadrant, h)."""
        E = np.empty((B, 4), np.int64)
        for j in range(4):
            E[:, j] = rng.integers(0, self.n_ep, size=B)
        # make quadrant episodes distinct per row (resample collisions a few times)
        for _ in range(4):
            for j in range(1, 4):
                dup = np.any(E[:, :j] == E[:, j:j + 1], axis=1)
                if dup.any():
                    E[dup, j] = rng.integers(0, self.n_ep, size=int(dup.sum()))
        t = np.empty((B, 4), np.int64)
        for j in range(4):
            t[:, j] = (rng.random(B) * self.safe_len[E[:, j]]).astype(np.int64)
        k = rng.integers(0, 4, size=B)
        return dict(E=E, t=t, k=k)

    def build(self, spec, variant: str, rng: np.random.Generator = None,
              text_mode: str = "matched"):
        """Assemble mosaics from a spec.  text_mode in {matched, mismatched, none}.
        Returns Z0, Zt, h, tf, tm, active_k (all torch)."""
        E, t, k = spec["E"], spec["t"], spec["k"]
        B = E.shape[0]
        gstart = self.ep_start[E]                       # [B,4]
        g = gstart + t                                  # global frame idx per quadrant
        b = np.arange(B)
        if variant == "residual":
            h = (rng.integers(1, self.H + 1, size=B) if rng is not None
                 else np.full(B, self.H, np.int64))
        else:
            h = np.ones(B, np.int64)

        Z0 = self.Lt[torch.from_numpy(g.reshape(-1))].float().to(self.device).view(
            B, 4, C.NUM_PATCH_TOKENS, C.FEATURE_DIM)
        g_fut = g[b, k] + h * self.stride
        Zfut = self.Lt[torch.from_numpy(g_fut)].float().to(self.device)      # [B,196,768]
        Zt = Z0.clone()
        Zt[b, k] = Zfut

        Z0f = tile_quadrants(Z0)
        Ztf = tile_quadrants(Zt)

        # instruction: active quadrant (matched) or a different in-scene quadrant
        if text_mode == "matched":
            ti = self.ep_text[E[b, k]]
        elif text_mode == "mismatched":
            kk = (k + 1) % 4
            ti = self.ep_text[E[b, kk]]
        else:
            ti = None

        if ti is None:
            tf = tm = None
        else:
            tii = torch.from_numpy(ti).to(self.device)
            tf, tm = self.text_feats_t[tii], self.text_masks_t[tii]

        return (Z0f, Ztf, torch.from_numpy(h),
                tf, tm, torch.from_numpy(k).to(self.device))

    def iter_epoch(self, variant, batch_size, steps, seed):
        rng = np.random.default_rng(seed)
        for _ in range(steps):
            spec = self.sample_spec(batch_size, rng)
            yield self.build(spec, variant, rng, "matched")

    def fixed_val(self, n, seed=1234):
        rng = np.random.default_rng(seed)
        return self.sample_spec(n, rng)
