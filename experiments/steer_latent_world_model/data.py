"""In-memory latent + text bank for the steerable latent world model.

Latents of a split are concatenated into one array; each anchor frame carries the
text-feature index of its episode's task instruction, so a batch yields
(anchor, future, horizon, text_index) and we gather the frozen text tokens.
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
    feats = np.load(os.path.join(C.CACHE_DIR, "text_feats.npy"))   # [U,L,D] fp16
    masks = np.load(os.path.join(C.CACHE_DIR, "text_masks.npy"))   # [U,L] bool
    with open(os.path.join(C.CACHE_DIR, "text_table.json")) as f:
        uniq = json.load(f)
    return feats, masks, uniq


class LatentBank:
    """Holds all latents of a split + per-frame text index, resident on GPU so
    training/eval batches are pure device-side gathers (no host<->device copies)."""

    def __init__(self, split: str, stride: int, max_horizon: int, device: str = "cuda"):
        self.stride = stride
        self.max_horizon = max_horizon
        self.device = device
        manifest = load_manifest()
        self.entries = manifest[split]
        lat_dir = os.path.join(C.CACHE_DIR, "latents")

        self.text_feats, self.text_masks, self.text_table = load_text_table()

        arrays: List[np.ndarray] = []
        self.ep_bounds: List[Tuple[int, int]] = []
        self.ep_text_idx: List[int] = []
        text_of_frame: List[np.ndarray] = []
        off = 0
        for e in self.entries:
            lat = np.load(os.path.join(lat_dir, e["latent_file"]))
            arrays.append(lat)
            self.ep_bounds.append((off, off + lat.shape[0]))
            self.ep_text_idx.append(int(e["text_index"]))
            text_of_frame.append(np.full(lat.shape[0], int(e["text_index"]), dtype=np.int64))
            off += lat.shape[0]
        self.L = np.concatenate(arrays, axis=0)              # [M,196,768] fp16
        self.frame_text = np.concatenate(text_of_frame, 0)   # [M]

        # GPU-resident tensors
        self.Lt = torch.from_numpy(self.L).to(device)                       # fp16 [M,196,768]
        self.frame_text_t = torch.from_numpy(self.frame_text).to(device)    # [M]
        self.text_feats_t = torch.from_numpy(self.text_feats.astype(np.float32)).to(device)  # [U,L,D]
        self.text_masks_t = torch.from_numpy(self.text_masks).to(device)    # [U,L] bool

        self.anchors_single = self._anchors(1)
        self.anchors_horizon = self._anchors(max_horizon)

    def _anchors(self, max_h: int) -> np.ndarray:
        idx = []
        for s, e in self.ep_bounds:
            last = e - max_h * self.stride
            if last > s:
                idx.extend(range(s, last))
        return np.asarray(idx, dtype=np.int64)

    def _idx(self, global_idx) -> torch.Tensor:
        if torch.is_tensor(global_idx):
            return global_idx.to(self.device).long()
        return torch.as_tensor(global_idx, device=self.device, dtype=torch.long)

    def gather(self, global_idx, device=None) -> torch.Tensor:
        return self.Lt[self._idx(global_idx)].float()

    def gather_text(self, global_idx, device=None):
        ti = self.frame_text_t[self._idx(global_idx)]
        return self.text_feats_t[ti], self.text_masks_t[ti]

    def gather_text_by_index(self, text_idx, device=None):
        ti = self._idx(text_idx)
        return self.text_feats_t[ti], self.text_masks_t[ti]

    def iter_batches(self, variant: str, batch_size: int, shuffle: bool, seed: int = 0):
        rng = np.random.default_rng(seed)
        anchors = self.anchors_horizon if variant == "residual" else self.anchors_single
        order = anchors.copy()
        if shuffle:
            rng.shuffle(order)
        cut = len(order) - (len(order) % batch_size if shuffle else 0)
        for i in range(0, cut, batch_size):
            a = order[i:i + batch_size]
            if a.size == 0:
                continue
            if variant == "residual":
                h = rng.integers(1, self.max_horizon + 1, size=a.shape[0])
            else:
                h = np.ones(a.shape[0], dtype=np.int64)
            fut = a + h * self.stride
            yield a, fut, torch.from_numpy(h)


def gather_motion_samples(cfg: C.ExpConfig, n: int):
    """Val samples (with RGB) ranked by long-horizon latent change, one/twice per
    episode, keeping the task instruction for steering visualisations."""
    manifest = load_manifest()
    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    s, H = cfg.frame_stride, cfg.max_horizon
    cands = []
    for e in manifest["val"]:
        if "rgb_file" not in e:
            continue
        lat = np.load(os.path.join(lat_dir, e["latent_file"]))
        rgb = np.load(os.path.join(rgb_dir, e["rgb_file"]))
        T = lat.shape[0]
        for t in range(0, T - H * s, max(1, s)):
            z0 = lat[t].astype(np.float32)
            zH = lat[t + H * s].astype(np.float32)
            long_motion = float(np.linalg.norm(zH - z0, axis=-1).mean())
            cands.append(dict(
                score=long_motion, ep=e["episode_index"], t=t, task=e["task"],
                text_index=e["text_index"],
                z0=z0, z1=lat[t + s].astype(np.float32), zH=zH,
                rgb0=rgb[t], rgb1=rgb[t + s], rgbH=rgb[t + H * s],
            ))
    cands.sort(key=lambda c: -c["score"])
    picked, seen = [], {}
    for c in cands:
        if seen.get(c["ep"], 0) >= 2:
            continue
        seen[c["ep"]] = seen.get(c["ep"], 0) + 1
        picked.append(c)
        if len(picked) >= n:
            break
    return picked
