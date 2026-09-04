"""Train the latent->RGB decoder on the LIBERO val split (only split with RGB).

    CUDA_VISIBLE_DEVICES=0 python train_decoder.py

Saves checkpoints/libero_decoder.pt and a reconstruction preview.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

import common as C
import libero as L
from decoder import LatentDecoder

IMG = 224
BATCH = 64
STEPS = 4000
LR = 2e-4


def load_pairs(device):
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        man = json.load(f)
    lat_dir = os.path.join(L.LIBERO_CACHE, "latents")
    rgb_dir = os.path.join(L.LIBERO_CACHE, "rgb")
    lats, rgbs = [], []
    recs = [r for r in man["val"] if "rgb_file" in r]
    for r in recs:
        lat = np.load(os.path.join(lat_dir, r["latent_file"]))          # [S,196,768] fp16
        rgb = np.load(os.path.join(rgb_dir, r["rgb_file"]))             # [S,256,256,3] u8
        S = min(lat.shape[0], rgb.shape[0])
        lats.append(lat[:S]); rgbs.append(rgb[:S])
    lat = np.concatenate(lats, 0)
    rgb = np.concatenate(rgbs, 0)
    # hold out last 256 frames for eval
    n = lat.shape[0]
    perm = np.random.default_rng(0).permutation(n)
    tr, va = perm[:-256], perm[-256:]
    Lt = torch.from_numpy(lat).to(device)                              # fp16 on GPU
    Rt = torch.from_numpy(rgb).to(device)                             # u8 on GPU
    return Lt, Rt, tr, va


def rgb_batch(Rt, idx):
    x = Rt[idx].float().permute(0, 3, 1, 2) / 255.0                   # [B,3,256,256]
    return F.interpolate(x, size=(IMG, IMG), mode="bilinear", align_corners=False)


def main():
    C.set_seed(0)
    device = "cuda"
    Lt, Rt, tr, va = load_pairs(device)
    print(f"decoder data: {Lt.shape[0]} frames (train {len(tr)}, val {len(va)})", flush=True)
    dec = LatentDecoder().to(device)
    opt = torch.optim.AdamW(dec.parameters(), lr=LR, weight_decay=1e-4)
    rng = np.random.default_rng(0)
    t0 = time.time()
    for step in range(STEPS):
        for g in opt.param_groups:
            g["lr"] = LR * (0.5 * (1 + np.cos(np.pi * step / STEPS)))
        sel = tr[rng.integers(0, len(tr), size=BATCH)]
        z = Lt[sel].float()
        target = rgb_batch(Rt, sel)
        pred = dec(z)
        loss = F.l1_loss(pred, target) + 0.5 * F.mse_loss(pred, target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % 500 == 0:
            dec.eval()
            with torch.no_grad():
                vp = dec(Lt[va].float()); vt = rgb_batch(Rt, va)
                vmse = F.mse_loss(vp, vt).item()
            dec.train()
            print(f"step {step+1:4d} loss {loss.item():.4f} val_mse {vmse:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
    torch.save({"model": dec.state_dict()}, os.path.join(C.CKPT_DIR, "libero_decoder.pt"))

    # preview
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    dec.eval()
    with torch.no_grad():
        idx = va[:8]
        rec = dec(Lt[idx].float()).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
        gt = rgb_batch(Rt, idx).cpu().permute(0, 2, 3, 1).numpy()
    fig, ax = plt.subplots(2, 8, figsize=(24, 6))
    for i in range(8):
        ax[0, i].imshow(gt[i]); ax[0, i].axis("off")
        ax[1, i].imshow(rec[i]); ax[1, i].axis("off")
    ax[0, 0].set_ylabel("GT"); ax[1, 0].set_ylabel("recon")
    plt.tight_layout()
    out = os.path.join(L.LIBERO_FIG, "decoder_preview.png")
    plt.savefig(out, dpi=90)
    print(f"saved decoder + preview -> {out}", flush=True)


if __name__ == "__main__":
    main()
