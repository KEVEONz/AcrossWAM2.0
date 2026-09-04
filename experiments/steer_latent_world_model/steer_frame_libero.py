"""First-frame object grounding figure for the real-dynamics rollout model.

On the ambiguous scene-start frame (arm at home, task not yet visible) show the
predicted change |Delta| under the *correct* object word vs a *wrong* object word
on the same scene -> the correct word localises the named object.

    CUDA_VISIBLE_DEVICES=0 python steer_frame_libero.py [variant]
"""

from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import libero as L
from data_libero_rollout import LiberoRolloutBank
from model import SteerableLatentDynamicsPredictor
from rollout_libero import taskrel, up_heat, _rgb_for_val

DEVICE = "cuda"


def load_model(variant, cfg):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"libero_rollout_{variant}.pt"),
                    map_location=DEVICE, weights_only=False)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def region_box(ax, region, color="lime"):
    ys, xs = np.divmod(np.asarray(region), 14)
    y0, y1 = ys.min() / 14 * 224, (ys.max() + 1) / 14 * 224
    x0, x1 = xs.min() / 14 * 224, (xs.max() + 1) / 14 * 224
    ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=color, lw=2))


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "residual"
    cfg = L.LiberoConfig()
    m = load_model(variant, cfg)
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        val_recs = json.load(f)["val"]

    # choose single-object scenes with distinct target objects
    chosen, seen = [], set()
    rng = np.random.default_rng(3)
    order = rng.permutation(len(bank.ep_phases))
    for li in order:
        phs = bank.ep_phases[li]
        if len(phs) != 1:
            continue
        oi = phs[0]["obj_index"]
        if oi in seen:
            continue
        seen.add(oi); chosen.append(li)
        if len(chosen) == 4:
            break

    def up_signed(vec196):
        t = torch.from_numpy(vec196.reshape(14, 14)).float()[None, None]
        return F.interpolate(t, size=(224, 224), mode="bilinear",
                             align_corners=False)[0, 0].numpy()

    rows = len(chosen)
    fig, ax = plt.subplots(rows, 4, figsize=(12, 3 * rows))
    for r, li in enumerate(chosen):
        phs = bank.ep_phases[li]
        oi = phs[0]["obj_index"]; region = phs[0]["region"]
        wrong = int((oi + 5) % bank.n_obj)
        z0 = bank.episode_latents(li)[:1]
        rgb = _rgb_for_val(val_recs[li])
        base = rgb[0] if rgb is not None else np.zeros((224, 224, 3), np.uint8)
        tfm, tmm = bank.text_for([oi]); tfw, tmw = bank.text_for([wrong])
        relM = taskrel(m, z0, variant, cfg, tfm, tmm)[0].cpu().numpy()
        relW = taskrel(m, z0, variant, cfg, tfw, tmw)[0].cpu().numpy()
        diff = relM - relW                                  # language-driven part
        ax[r, 0].imshow(base); region_box(ax[r, 0], region)
        ax[r, 0].set_title(f"scene (target: {bank.objects[oi]})", fontsize=9)
        ax[r, 1].imshow(base); ax[r, 1].imshow(up_heat(relM), alpha=0.55, cmap="jet")
        region_box(ax[r, 1], region)
        ax[r, 1].set_title(f'"{bank.objects[oi]}" (match)', fontsize=9)
        ax[r, 2].imshow(base); ax[r, 2].imshow(up_heat(relW), alpha=0.55, cmap="jet")
        region_box(ax[r, 2], region)
        ax[r, 2].set_title(f'"{bank.objects[wrong]}" (mismatch)', fontsize=9)
        d = up_signed(diff); lim = np.abs(d).max() + 1e-9
        ax[r, 3].imshow(base)
        ax[r, 3].imshow(d, alpha=0.6, cmap="bwr", vmin=-lim, vmax=lim)
        region_box(ax[r, 3], region)
        ax[r, 3].set_title("match - mismatch (red=target)", fontsize=9)
        for c in range(4):
            ax[r, c].axis("off")
    plt.tight_layout()
    out = os.path.join(L.LIBERO_FIG, f"rollout_first_frame_steer_{variant}.png")
    plt.savefig(out, dpi=120); plt.close()
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
