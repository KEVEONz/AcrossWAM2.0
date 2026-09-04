"""Prediction targets shared by training and analysis.

All three variants use ONE architecture, a horizon-conditioned predictor
``model(z_t, h)``.  They differ only in (a) how the output becomes a prediction
and (b) which horizon(s) are used:

* ``direct``   : model(z_t) -> z_{t+1}        (absolute next-frame, h fixed = 1)
* ``flow``     : model(z_t) -> (z_{t+1}-z_t)  (event/optical-flow difference, h fixed = 1)
* ``residual`` : model(z_t, h) -> (z_{t+h}-z_t), with h ~ U{1..max_horizon} during
                 training and h = max_horizon at inference (ours).

Because ``residual`` is trained to reproduce the *long-horizon* change, it must
anticipate where the scene is heading (e.g. the object the gripper will grab),
which is exactly what shows up in its attention map when queried at h = max.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def horizon_tensor(z: torch.Tensor, steps) -> torch.Tensor:
    if torch.is_tensor(steps):
        return steps.to(z.device).float()
    return torch.full((z.shape[0],), float(steps), device=z.device)


def predict(model, z: torch.Tensor, variant: str, h) -> torch.Tensor:
    """Return the absolute predicted latent z_{t+h}."""
    out = model(z, horizon_tensor(z, h))
    if variant == "direct":
        return out                # absolute target
    return z + out                # flow / residual: residual (difference) target


def compute_loss(model, z0, zt, variant: str, h) -> torch.Tensor:
    pred = predict(model, z0, variant, h)
    return F.mse_loss(pred, zt)


def token_cosine(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(a, b, dim=-1).mean()


def inference_horizon(variant: str, max_horizon: int) -> int:
    """Horizon used at inference / for attention read-out."""
    return max_horizon if variant == "residual" else 1
