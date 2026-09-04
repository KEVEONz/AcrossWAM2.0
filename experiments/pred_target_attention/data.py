"""Fast in-memory latent bank for the prediction-target experiment.

All cached DINOv3 latents of a split are concatenated into one array; anchor
frames and their futures are gathered by integer indexing (no DataLoader workers,
which were the training bottleneck).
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


class LatentBank:
    """Holds all latents of a split and yields (anchor, future, h) triples."""

    def __init__(self, split: str, stride: int, max_horizon: int):
        self.stride = stride
        self.max_horizon = max_horizon
        manifest = load_manifest()
        self.entries = manifest[split]
        lat_dir = os.path.join(C.CACHE_DIR, "latents")

        arrays: List[np.ndarray] = []
        self.ep_bounds: List[Tuple[int, int]] = []   # (global_start, global_end) per episode
        off = 0
        for e in self.entries:
            lat = np.load(os.path.join(lat_dir, e["latent_file"]))  # [T,196,768] fp16
            arrays.append(lat)
            self.ep_bounds.append((off, off + lat.shape[0]))
            off += lat.shape[0]
        self.L = np.concatenate(arrays, axis=0)       # [M,196,768] fp16

        # valid anchors so that anchor + h*stride stays in the same episode
        self.anchors_single = self._anchors(1)
        self.anchors_horizon = self._anchors(max_horizon)

    def _anchors(self, max_h: int) -> np.ndarray:
        idx = []
        for s, e in self.ep_bounds:
            last = e - max_h * self.stride
            if last > s:
                idx.extend(range(s, last))
        return np.asarray(idx, dtype=np.int64)

    def gather(self, global_idx: np.ndarray, device: str) -> torch.Tensor:
        arr = self.L[global_idx].astype(np.float32)
        return torch.from_numpy(arr).to(device, non_blocking=True)

    def iter_batches(self, variant: str, batch_size: int, shuffle: bool, seed: int = 0):
        """Yield (z0_idx, future_idx, h) index triples for one epoch."""
        rng = np.random.default_rng(seed)
        anchors = self.anchors_horizon if variant == "residual" else self.anchors_single
        order = anchors.copy()
        if shuffle:
            rng.shuffle(order)
        for i in range(0, len(order) - (len(order) % batch_size if shuffle else 0), batch_size):
            a = order[i : i + batch_size]
            if a.size == 0:
                continue
            if variant == "residual":
                h = rng.integers(1, self.max_horizon + 1, size=a.shape[0])
            else:
                h = np.ones(a.shape[0], dtype=np.int64)
            fut = a + h * self.stride
            yield a, fut, torch.from_numpy(h)


def gather_motion_samples(cfg: C.ExpConfig, n: int):
    """Val samples (with RGB) ranked so gripper approaches / contacts an object.

    For each candidate we keep the current frame t, the immediate future t+stride,
    the long-horizon future t+max_h*stride, and the two latent change maps.
    """
    manifest = load_manifest()
    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    s = cfg.frame_stride
    H = cfg.max_horizon
    cands = []
    for e in manifest["val"]:
        if "rgb_file" not in e:
            continue
        lat = np.load(os.path.join(lat_dir, e["latent_file"]))
        rgb = np.load(os.path.join(rgb_dir, e["rgb_file"]))
        T = lat.shape[0]
        for t in range(0, T - H * s, max(1, s)):
            z0 = lat[t].astype(np.float32)
            z1 = lat[t + s].astype(np.float32)
            zH = lat[t + H * s].astype(np.float32)
            long_motion = float(np.linalg.norm(zH - z0, axis=-1).mean())
            cands.append(
                dict(
                    score=long_motion, ep=e["episode_index"], t=t,
                    z0=z0, z1=z1, zH=zH,
                    rgb0=rgb[t], rgb1=rgb[t + s], rgbH=rgb[t + H * s],
                )
            )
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
