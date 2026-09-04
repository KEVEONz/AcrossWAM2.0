"""Qualitative object-centric steering on LIBERO (SteerViT-style panels).

Figures (results_libero/figures/):
  * libero_swap.png     : one real scene frame; ours' |Δ̂| when the instruction
                          names object A vs object B -> the highlight jumps to
                          the correct object (the core, SteerViT-style figure).
  * libero_variants.png : same frame + matched instruction, |Δ̂| for the three
                          targets (only the residual world model grounds it).
  * libero_video.mp4    : a fixed scene where the object word is cycled; ours'
                          |Δ̂| tracks the named object.
"""

from __future__ import annotations

import json
import os

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import libero as L
import rollout as R
from data_libero import LiberoPhaseBank
from model import SteerableLatentDynamicsPredictor
from train_libero import taskrel


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"libero_{variant}.pt"), map_location=device)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def up(vec196, size):
    t = torch.from_numpy(vec196.reshape(C.GRID, C.GRID)).float()[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def norm01(x, plo=2, phi=99):
    lo, hi = np.percentile(x, plo), np.percentile(x, phi)
    return np.zeros_like(x) if hi - lo < 1e-8 else np.clip((x - lo) / (hi - lo), 0, 1)


def overlay(rgb, heat01, alpha=0.55):
    hr = plt.get_cmap("jet")(heat01)[..., :3]
    return np.clip((1 - alpha) * (rgb.astype(np.float32) / 255.0) + alpha * hr, 0, 1)


def region_box(ax, region, imgsz, color, lw=2):
    """Mark the object region centroid (in patch grid) as a rough box."""
    rows = region // C.GRID; cols = region % C.GRID
    cy, cx = rows.mean(), cols.mean()
    s = imgsz / C.GRID
    from matplotlib.patches import Rectangle
    ax.add_patch(Rectangle(((cx - 1.5) * s, (cy - 1.5) * s), 3 * s, 3 * s,
                           fill=False, edgecolor=color, lw=lw))


class Scenes:
    """Multi-object validation scenes with real RGB + object regions."""

    def __init__(self, cfg, device):
        self.cfg = cfg; self.device = device
        with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
            man = json.load(f)
        self.objects = man["objects"]
        self.rgb_dir = os.path.join(L.LIBERO_CACHE, "rgb")
        self.lat_dir = os.path.join(L.LIBERO_CACHE, "latents")
        self.scenes = []
        for r in man["val"]:
            phs = [p for p in r["phases"] if p["end"] > p["start"]]
            if len(phs) >= 2 and phs[0]["obj_index"] != phs[1]["obj_index"] and "rgb_file" in r:
                self.scenes.append(r)
        tf = np.load(os.path.join(L.LIBERO_CACHE, "text_feats.npy")).astype(np.float32)
        tm = np.load(os.path.join(L.LIBERO_CACHE, "text_masks.npy"))
        self.tf = torch.from_numpy(tf).to(device); self.tm = torch.from_numpy(tm).to(device)

    def get(self, i):
        r = self.scenes[i]
        phs = r["phases"]
        rgb = np.load(os.path.join(self.rgb_dir, r["rgb_file"]))
        lat = np.load(os.path.join(self.lat_dir, r["latent_file"]))
        s0 = phs[0]["start"]
        Z0 = torch.from_numpy(lat[s0].astype(np.float32))[None].to(self.device)
        return dict(rgb=rgb[s0], Z0=Z0,
                    objA=phs[0]["obj_index"], objB=phs[1]["obj_index"],
                    regA=np.asarray(phs[0]["region"]), regB=np.asarray(phs[1]["region"]),
                    task=r["task"])

    def text(self, obj_index):
        return self.tf[obj_index][None], self.tm[obj_index][None]


@torch.no_grad()
def figure_swap(model, sc, cfg, device, n_rows=6, seed=1):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sc.scenes))[:n_rows]
    imgsz = 256
    fig, ax = plt.subplots(n_rows, 3, figsize=(3 * 3.0, 3.0 * n_rows))
    for r, i in enumerate(idx):
        s = sc.get(i)
        oa, ob = sc.objects[s["objA"]], sc.objects[s["objB"]]
        ax[r, 0].imshow(s["rgb"])
        region_box(ax[r, 0], s["regA"], imgsz, "lime")
        region_box(ax[r, 0], s["regB"], imgsz, "cyan")
        ax[r, 0].set_title("scene (A=green, B=cyan)" if r == 0 else "", fontsize=9)
        for c, (obj, oi, col) in enumerate([(oa, s["objA"], "lime"), (ob, s["objB"], "cyan")]):
            tf, tm = sc.text(oi)
            rel = taskrel(model, s["Z0"], "residual", cfg, tf, tm)[0].cpu().numpy()
            ax[r, 1 + c].imshow(overlay(s["rgb"], norm01(up(rel, imgsz))))
            region_box(ax[r, 1 + c], s["regA" if c == 0 else "regB"], imgsz, col)
            ax[r, 1 + c].set_title(f'instr: "pick up the {obj}"', fontsize=8)
        for c in range(3):
            ax[r, c].axis("off")
    plt.tight_layout()
    p = os.path.join(L.LIBERO_FIG, "libero_swap.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def figure_variants(models, sc, cfg, device, n_rows=6, seed=2):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(sc.scenes))[:n_rows]
    variants = list(models.keys())
    cols = ["scene + named obj"] + [C.VARIANT_TITLES[v] for v in variants]
    imgsz = 256
    fig, ax = plt.subplots(n_rows, len(cols), figsize=(3.0 * len(cols), 3.0 * n_rows))
    for r, i in enumerate(idx):
        s = sc.get(i)
        obj = sc.objects[s["objA"]]
        tf, tm = sc.text(s["objA"])
        ax[r, 0].imshow(s["rgb"]); region_box(ax[r, 0], s["regA"], imgsz, "lime")
        ax[r, 0].set_ylabel(f'"pick up\nthe {obj}"', rotation=0, labelpad=40, fontsize=8, va="center")
        for c, v in enumerate(variants):
            rel = taskrel(models[v], s["Z0"], v, cfg, tf, tm)[0].cpu().numpy()
            ax[r, 1 + c].imshow(overlay(s["rgb"], norm01(up(rel, imgsz))))
            region_box(ax[r, 1 + c], s["regA"], imgsz, "lime")
        for c in range(len(cols)):
            ax[r, c].axis("off")
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=9)
    plt.tight_layout()
    p = os.path.join(L.LIBERO_FIG, "libero_variants.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def make_video(model, sc, cfg, device, seed=5, hold=12, fps=6):
    rng = np.random.default_rng(seed)
    s = sc.get(int(rng.integers(0, len(sc.scenes))))
    imgsz = 256
    writer = imageio.get_writer(os.path.join(L.LIBERO_FIG, "libero_video.mp4"),
                                fps=fps, codec="libx264", quality=8)
    fig, ax = plt.subplots(1, 2, figsize=(8, 4.2))
    for oi, col in [(s["objA"], "lime"), (s["objB"], "cyan")]:
        obj = sc.objects[oi]
        tf, tm = sc.text(oi)
        rel = taskrel(model, s["Z0"], "residual", cfg, tf, tm)[0].cpu().numpy()
        heat = overlay(s["rgb"], norm01(up(rel, imgsz)))
        for _ in range(hold):
            ax[0].clear(); ax[0].imshow(s["rgb"]); ax[0].axis("off"); ax[0].set_title("scene", fontsize=11)
            ax[1].clear(); ax[1].imshow(heat); ax[1].axis("off")
            ax[1].set_title(f'instruction:\n"pick up the {obj}"', fontsize=10)
            fig.tight_layout(); fig.canvas.draw()
            buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
            buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[..., :3]
            writer.append_data(buf)
    plt.close(fig); writer.close()
    return os.path.join(L.LIBERO_FIG, "libero_video.mp4")


def main():
    cfg = L.LiberoConfig()
    device = cfg.device
    sc = Scenes(cfg, device)
    print("multi-object val scenes:", len(sc.scenes))
    models = {v: load_model(v, cfg, device) for v in cfg.variants}
    print(figure_swap(models["residual"], sc, cfg, device))
    print(figure_variants(models, sc, cfg, device))
    print(make_video(models["residual"], sc, cfg, device))


if __name__ == "__main__":
    main()
