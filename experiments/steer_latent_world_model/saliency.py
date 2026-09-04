"""DINOv3 saliency for refining object-region ground truth.

Motivation
----------
The raw motion region ``top-k |z_end - z_start|`` (used by the first LIBERO cache)
is contaminated by the *arm*: the gripper descends onto the object, so the biggest
latent change is along the arm's path, not on the object itself.

DINOv3 patch tokens are strongly foreground/background separable.  For a grocery
scene the *target* object is the one that is **present at the phase start and gone
at the phase end** (it has been picked up and dropped in the basket).  So we score
each patch by its drop in "foreground-ness":

    foreground(z)[p] = || z[p] - median_p z ||            (object patches deviate
                                                            from the flat table)
    disappear(p)     = relu( foreground(z_start)[p]
                             - foreground(z_end)[p] )

The robot base is always at the top-centre of the agentview frame and it *moves*
between start and end, so the top rows also light up -> we damp the top rows with
a fixed table prior.  The result is a clean, arm-free object region.
"""

from __future__ import annotations

import numpy as np

_G = 14                       # 14x14 = 196 patches
_ROW_W = np.ones((_G, _G), np.float32)
_ROW_W[:3, :] = 0.0           # robot base / arm home (top 3 rows) -> suppressed
_ROW_W[3, :] = 0.4
_ROW_W = _ROW_W.reshape(-1)   # [196]


def foreground(z: np.ndarray) -> np.ndarray:
    """Per-patch foreground-ness of a single frame latent ``z`` [196,768]."""
    z = z.astype(np.float32)
    med = np.median(z, axis=0, keepdims=True)
    return np.linalg.norm(z - med, axis=-1)          # [196]


def disappearance(z_start: np.ndarray, z_end: np.ndarray) -> np.ndarray:
    """Score [196]: foreground at phase start that has vanished by phase end."""
    d = np.clip(foreground(z_start) - foreground(z_end), 0.0, None)
    return d * _ROW_W


def refine_region(z_start: np.ndarray, z_end: np.ndarray, topk: int,
                  min_frac: float = 0.25) -> np.ndarray:
    """Refined object region: top-k *disappearance* patches (arm suppressed).

    Falls back to raw motion when the object does not clearly disappear
    (e.g. degenerate phase window)."""
    d = disappearance(z_start, z_end)
    if d.max() < 1e-6:
        d = np.linalg.norm(z_end.astype(np.float32) - z_start.astype(np.float32),
                           axis=-1) * _ROW_W
    order = np.argsort(-d)
    thr = min_frac * float(d[order[0]] + 1e-9)
    keep = [int(i) for i in order[:topk] if d[i] >= thr]
    if len(keep) < 4:
        keep = [int(i) for i in order[:4]]
    return np.asarray(keep, dtype=np.int32)


def saliency_map(z: np.ndarray, apply_prior: bool = False) -> np.ndarray:
    """Normalised foreground map [196] for visualisation."""
    s = foreground(z)
    if apply_prior:
        s = s * _ROW_W
    s = s - s.min()
    return s / (s.max() + 1e-9)
