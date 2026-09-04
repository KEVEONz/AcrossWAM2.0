"""Qualitative steering on the instruction-controllable mosaic (Exp-2).

Figures (results/figures/):
  * mosaic_swap.png     : for each mosaic, ours' |Δ̂| when the instruction names
                          each of the 4 in-scene objects -> the predicted change
                          jumps to the named object's quadrant (the core figure).
  * mosaic_variants.png : fixed mosaic + matched instruction, |Δ̂| for the three
                          targets (only the residual world model grounds it).
  * mosaic_video.mp4    : a mosaic where the instruction is cycled through the 4
                          objects; ours' |Δ̂| tracks the named object.
"""

from __future__ import annotations

import json
import os
import textwrap

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import rollout as R
from data_mosaic import MosaicBank, load_text_table, tile_quadrants
from model import SteerableLatentDynamicsPredictor
from train_mosaic import quadrant_scores, taskrel, N_TOKENS

G2 = 2 * C.GRID  # 28


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"mosaic_{variant}.pt"), map_location=device)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=N_TOKENS).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


def up448(vec784):
    t = torch.from_numpy(vec784.reshape(G2, G2)).float()[None, None]
    return F.interpolate(t, size=(2 * C.IMAGE_SIZE, 2 * C.IMAGE_SIZE),
                         mode="bilinear", align_corners=False)[0, 0].numpy()


def norm01(x, plo=2, phi=99):
    lo, hi = np.percentile(x, plo), np.percentile(x, phi)
    return np.zeros_like(x) if hi - lo < 1e-8 else np.clip((x - lo) / (hi - lo), 0, 1)


def overlay(rgb, heat01, alpha=0.55):
    hr = plt.get_cmap("jet")(heat01)[..., :3]
    return np.clip((1 - alpha) * (rgb.astype(np.float32) / 255.0) + alpha * hr, 0, 1)


def wrap(t, n=22):
    return "\n".join(textwrap.wrap(t, n)[:2])


def object_phrase(task):
    """Short label for a quadrant panel (first ~6 words of the instruction)."""
    return " ".join(task.split()[:7])


class Composer:
    """Composes 2x2 RGB + latent mosaics from validation episodes."""

    def __init__(self, cfg, device):
        self.cfg = cfg
        self.device = device
        with open(os.path.join(C.CACHE_DIR, "manifest.json")) as f:
            self.val = [e for e in json.load(f)["val"] if "rgb_file" in e]
        self.feats, self.masks, self.table = load_text_table()
        self.lat_dir = os.path.join(C.CACHE_DIR, "latents")
        self.rgb_dir = os.path.join(C.CACHE_DIR, "rgb")

    def get_text(self, ti, device):
        tf = torch.from_numpy(self.feats[ti].astype(np.float32))[None].to(device)
        tm = torch.from_numpy(self.masks[ti])[None].to(device)
        return tf, tm

    def sample(self, rng, active_k=None):
        H, s = self.cfg.max_horizon, self.cfg.frame_stride
        idx = rng.choice(len(self.val), size=4, replace=False)
        quads = [self.val[i] for i in idx]
        lats = [np.load(os.path.join(self.lat_dir, q["latent_file"])) for q in quads]
        rgbs = [np.load(os.path.join(self.rgb_dir, q["rgb_file"])) for q in quads]
        ts = [int(rng.integers(0, max(1, l.shape[0] - H * s))) for l in lats]
        k = int(rng.integers(0, 4)) if active_k is None else active_k

        Q0 = np.stack([lats[j][ts[j]] for j in range(4)], 0).astype(np.float32)  # [4,196,768]
        Z0 = tile_quadrants(torch.from_numpy(Q0)[None]).to(self.device)
        # GT: long-horizon change of the active quadrant only
        gt_q = np.zeros((4, C.NUM_PATCH_TOKENS), np.float32)
        zH = lats[k][ts[k] + H * s].astype(np.float32)
        gt_q[k] = np.linalg.norm(zH - Q0[k], axis=-1)
        gt784 = self._tile_scalar(gt_q)
        rgb_mosaic = np.vstack([np.hstack([rgbs[0][ts[0]], rgbs[1][ts[1]]]),
                                np.hstack([rgbs[2][ts[2]], rgbs[3][ts[3]]])])
        return dict(Z0=Z0, rgb=rgb_mosaic, gt=gt784, k=k,
                    tasks=[q["task"] for q in quads],
                    text_index=[q["text_index"] for q in quads])

    @staticmethod
    def _tile_scalar(q4):  # [4,196] -> [784]
        t = tile_quadrants(torch.from_numpy(q4[:, :, None].astype(np.float32))[None])
        return t[0, :, 0].numpy()


@torch.no_grad()
def figure_swap(model, comp, cfg, device, n_rows=5, seed=7):
    rng = np.random.default_rng(seed)
    fig, ax = plt.subplots(n_rows, 6, figsize=(2.7 * 6, 2.8 * n_rows))
    for r in range(n_rows):
        smp = comp.sample(rng)
        ax[r, 0].imshow(smp["rgb"]); ax[r, 0].set_title("2x2 mosaic" if r == 0 else "", fontsize=10)
        ax[r, 1].imshow(overlay(smp["rgb"], norm01(up448(smp["gt"]))))
        if r == 0:
            ax[r, 1].set_title("GT: moving quadrant", fontsize=10)
        for j in range(4):
            tf, tm = comp.get_text(smp["text_index"][j], device)
            rel = taskrel(model, smp["Z0"], "residual", cfg, tf, tm)[0].cpu().numpy()
            ax[r, 2 + j].imshow(overlay(smp["rgb"], norm01(up448(rel))))
            ax[r, 2 + j].set_title('instr: "' + object_phrase(smp["tasks"][j]) + '"', fontsize=6.5)
        for c in range(6):
            ax[r, c].axis("off")
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "mosaic_swap.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def figure_variants(models, comp, cfg, device, n_rows=5, seed=3):
    rng = np.random.default_rng(seed)
    variants = list(models.keys())
    cols = ["2x2 mosaic", "GT: moving\nquadrant"] + [C.VARIANT_TITLES[v] for v in variants]
    fig, ax = plt.subplots(n_rows, len(cols), figsize=(2.7 * len(cols), 2.8 * n_rows))
    for r in range(n_rows):
        smp = comp.sample(rng)
        tf, tm = comp.get_text(smp["text_index"][smp["k"]], device)   # matched instruction
        ax[r, 0].imshow(smp["rgb"])
        ax[r, 1].imshow(overlay(smp["rgb"], norm01(up448(smp["gt"]))))
        for c, v in enumerate(variants):
            rel = taskrel(models[v], smp["Z0"], v, cfg, tf, tm)[0].cpu().numpy()
            ax[r, 2 + c].imshow(overlay(smp["rgb"], norm01(up448(rel))))
        for c in range(len(cols)):
            ax[r, c].axis("off")
        ax[r, 0].set_ylabel('"' + wrap(smp["tasks"][smp["k"]], 20) + '"', rotation=0,
                            labelpad=55, fontsize=6.5, va="center")
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=9)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "mosaic_variants.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def make_video(model, comp, cfg, device, seed=11, hold=10, fps=6):
    rng = np.random.default_rng(seed)
    smp = comp.sample(rng)
    writer = imageio.get_writer(os.path.join(C.FIG_DIR, "mosaic_video.mp4"),
                                fps=fps, codec="libx264", quality=8)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.6))
    for j in range(4):
        tf, tm = comp.get_text(smp["text_index"][j], device)
        rel = taskrel(model, smp["Z0"], "residual", cfg, tf, tm)[0].cpu().numpy()
        heat = overlay(smp["rgb"], norm01(up448(rel)))
        for _ in range(hold):
            ax[0].clear(); ax[0].imshow(smp["rgb"]); ax[0].axis("off"); ax[0].set_title("2x2 mosaic", fontsize=11)
            ax[1].clear(); ax[1].imshow(heat); ax[1].axis("off")
            ax[1].set_title('instruction:\n"' + wrap(smp["tasks"][j], 40) + '"', fontsize=9)
            fig.tight_layout(); fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[..., :3]
            writer.append_data(buf)
    plt.close(fig); writer.close()
    return os.path.join(C.FIG_DIR, "mosaic_video.mp4")


def main():
    cfg = C.ExpConfig()
    cfg.gate_init = cfg.mosaic_gate_init
    device = cfg.device
    models = {v: load_model(v, cfg, device) for v in cfg.variants}
    comp = Composer(cfg, device)
    print(figure_swap(models["residual"], comp, cfg, device))
    print(figure_variants(models, comp, cfg, device))
    print(make_video(models["residual"], comp, cfg, device))


if __name__ == "__main__":
    main()
