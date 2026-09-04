"""Smooth 200+ frame full-task rollout video (no retrain).

We roll the real-dynamics world model out autoregressively at horizon=1 (the
finest, most predicted keyframes), then *interpolate in latent space* between
consecutive predicted latents and decode every interpolated latent -> a smooth
200+ frame video at 30 fps.  Each predicted next-step is genuinely different
(the arm descends / manipulates); interpolation only upsamples the display rate.

    CUDA_VISIBLE_DEVICES=0 python smooth_video_libero.py [variant] [upsample]
"""

from __future__ import annotations

import json
import os
import sys

import imageio
import numpy as np
import torch

import common as C
import libero as L
import rollout as R
from data_libero_rollout import LiberoRolloutBank
from rollout_libero import (load_model, load_decoder, decode, taskrel, up_heat,
                            overlay, _label, _title, _rgb_for_val)

DEVICE = "cuda"


def lerp_latents(traj, upf):
    """traj [S,N,D] -> [T,N,D] with (upf-1) interpolated frames between steps."""
    S = traj.shape[0]
    out = []
    for i in range(S - 1):
        for k in range(upf):
            f = k / upf
            out.append((1 - f) * traj[i] + f * traj[i + 1])
    out.append(traj[-1])
    return torch.stack(out, 0)


def lerp_rgb(rgb, upf):
    if rgb is None:
        return None
    S = rgb.shape[0]; out = []
    r = rgb.astype(np.float32)
    for i in range(S - 1):
        for k in range(upf):
            f = k / upf
            out.append((1 - f) * r[i] + f * r[i + 1])
    out.append(r[-1])
    return np.stack(out, 0).clip(0, 255).astype(np.uint8)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "residual"
    upf = int(sys.argv[2]) if len(sys.argv) > 2 else 7
    cfg = L.LiberoConfig()
    model = load_model(variant, cfg)
    dec = load_decoder()
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        val_recs = json.load(f)["val"]

    # longest single-object episode = most task content
    single = [li for li in range(len(bank.offset)) if bank.ep_single[li]]
    li = max(single, key=lambda x: int(bank.nsteps[x]))
    gt = bank.episode_latents(li); S = gt.shape[0]
    oi = bank.ep_obj_of_step[li][0]; obj = bank.objects[oi]
    tf, tm = bank.text_for([oi])
    print(f"episode local {li}: S={S} steps, target='{obj}'", flush=True)

    traj = R.autoregress(model, gt[:1], variant, 1, tf, tm, S - 1)[0]      # [S,N,D]
    traj_i = lerp_latents(traj, upf)                                        # [T,N,D]
    gt_i = lerp_latents(gt, upf)
    T = traj_i.shape[0]

    rgb = _rgb_for_val(val_recs[li])
    rgb = rgb[:S] if rgb is not None else None
    rgb_i = lerp_rgb(rgb, upf)

    pr_dec = decode(dec, traj_i)
    gt_dec = decode(dec, gt_i)
    rels = taskrel(model, traj_i, variant, cfg,
                   tf.expand(T, -1, -1), tm.expand(T, -1)).cpu().numpy()

    frames = []
    for t in range(T):
        ov = (overlay(pr_dec[t], up_heat(rels[t])) * 255).astype(np.uint8)
        real = rgb_i[t] if rgb_i is not None else gt_dec[t]
        row = np.concatenate([
            _label(real, "real"),
            _label(gt_dec[t], "GT decode"),
            _label(pr_dec[t], "pred rollout"),
            _label(ov, "|dz| steer"),
        ], axis=1)
        prog = t / (T - 1)
        frames.append(_title(row, f'"{obj}"  frame {t+1}/{T}  (t~{prog*S*6:.0f}/{S*6} real)'))

    out = os.path.join(L.LIBERO_FIG, f"rollout_smooth_{variant}.mp4")
    imageio.mimsave(out, frames, fps=30)
    print(f"saved {out}  ({T} frames @30fps, {T/30:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
