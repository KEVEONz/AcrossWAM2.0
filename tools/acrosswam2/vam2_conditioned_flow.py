"""Image-conditioned Wan TI2V objective matching the delivered inference path."""
from __future__ import annotations

import torch
from torch import Tensor


def conditioned_pair(clean: Tensor, noise: Tensor, sigmas: Tensor) -> tuple[Tensor, Tensor]:
    if clean.ndim != 5 or clean.shape != noise.shape or clean.shape[2] < 2:
        raise ValueError('Expected matching [B,C,T,H,W] latents with future frames')
    if sigmas.shape != (clean.shape[0],):
        raise ValueError('sigmas must be [B]')
    sigma = sigmas.reshape(-1, 1, 1, 1, 1)
    noisy = (1 - sigma) * clean + sigma * noise
    noisy = torch.cat((clean[:, :, :1], noisy[:, :, 1:]), dim=2)
    return noisy, noise - clean


def conditioned_timesteps(sigmas: Tensor, latent_shape: tuple, patch_size=(1, 2, 2)) -> Tensor:
    batch, _, frames, height, width = latent_shape
    if sigmas.shape != (batch,) or patch_size[0] != 1 or height % patch_size[1] or width % patch_size[2]:
        raise ValueError('Unsupported TI2V token grid')
    spatial_tokens = (height // patch_size[1]) * (width // patch_size[2])
    frame_times = torch.cat((torch.zeros(batch, 1, device=sigmas.device),
                            sigmas.float().reshape(batch, 1).expand(-1, frames - 1) * 1000), dim=1)
    return frame_times.repeat_interleave(spatial_tokens, dim=1)


def future_flow_loss(prediction: Tensor, target: Tensor) -> Tensor:
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[2] < 2:
        raise ValueError('Expected matching video predictions with a future')
    return (prediction[:, :, 1:].float() - target[:, :, 1:].float()).square().mean()
