"""Language-conditioned prediction targets, shared by training and analysis.

All three variants use ONE architecture, a horizon- and instruction-conditioned
predictor ``model(z_t, h, text)``.  They differ only in how the output becomes a
prediction and which horizon(s) are used:

  * ``direct``   : model(z_t, text)     -> z_{t+1}          (absolute, h=1)
  * ``flow``     : model(z_t, text)     -> (z_{t+1}-z_t)    (single-step residual)
  * ``residual`` : model(z_t, h, text)  -> (z_{t+h}-z_t)    (h~U{1..H} train, h=H infer)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def horizon_tensor(z: torch.Tensor, steps) -> torch.Tensor:
    if torch.is_tensor(steps):
        return steps.to(z.device).float()
    return torch.full((z.shape[0],), float(steps), device=z.device)


def predict(model, z, variant, h, text_feats=None, text_mask=None):
    """Return the absolute predicted latent z_{t+h}."""
    out = model(z, horizon_tensor(z, h), text_feats, text_mask)
    if variant == "direct":
        return out
    return z + out


def compute_loss(model, z0, zt, variant, h, text_feats=None, text_mask=None):
    pred = predict(model, z0, variant, h, text_feats, text_mask)
    return F.mse_loss(pred, zt)


def token_cosine(a, b):
    return F.cosine_similarity(a, b, dim=-1).mean()


def inference_horizon(variant: str, max_horizon: int) -> int:
    return max_horizon if variant == "residual" else 1


@torch.no_grad()
def autoregress(model, z0, variant, h, text_feats, text_mask, n_iters):
    """Free autoregressive rollout: z0 -> z_h -> z_2h -> ...  Returns the whole
    trajectory [B, n_iters+1, N, D] (index 0 is z0)."""
    z = z0
    traj = [z0]
    for _ in range(int(n_iters)):
        z = predict(model, z, variant, h, text_feats, text_mask)
        traj.append(z)
    return torch.stack(traj, dim=1)
