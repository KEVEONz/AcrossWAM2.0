"""Qualitative steering visualisations.

Figures (results/figures/):
  * taskrel_comparison.png  : frame t | frame t+H | GT goal residual | 3x |Δ̂|
                              (direct / flow / ours), all with the matched instruction.
  * instruction_swap.png    : ours' |Δ̂| for the SAME scene under the matched
                              instruction vs counterfactual instructions naming a
                              different object -- the core "change the task
                              instruction, the world model re-attends" figure.
  * gate_sweep.png          : ours' |Δ̂| as the SteerViT gate factor goes 0 -> 1.
  * steer_video.mp4         : matched vs counterfactual |Δ̂| over a whole episode.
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
from data import LatentBank, gather_motion_samples, load_manifest, load_text_table
from model import SteerableLatentDynamicsPredictor


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"{variant}.pt"), map_location=device)
    m = SteerableLatentDynamicsPredictor(cfg).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


class TextTable:
    def __init__(self, device):
        self.feats, self.masks, self.uniq = load_text_table()
        self.device = device

    def get(self, text_index, batch=1):
        tf = torch.from_numpy(self.feats[text_index].astype(np.float32))[None].to(self.device)
        tm = torch.from_numpy(self.masks[text_index])[None].to(self.device)
        if batch > 1:
            tf = tf.expand(batch, -1, -1)
            tm = tm.expand(batch, -1)
        return tf, tm


@torch.no_grad()
def task_relevance(model, z0, variant, cfg, tf, tm):
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(z0, R.horizon_tensor(z0, h), tf, tm)
    delta = (out - z0) if variant == "direct" else out
    return delta.norm(dim=-1)


def up(gridvec, size=C.IMAGE_SIZE):
    g = gridvec.reshape(C.GRID, C.GRID)
    t = torch.from_numpy(g).float()[None, None]
    return F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)[0, 0].numpy()


def norm01(x, plo=2, phi=98):
    lo, hi = np.percentile(x, plo), np.percentile(x, phi)
    return np.zeros_like(x) if hi - lo < 1e-8 else np.clip((x - lo) / (hi - lo), 0, 1)


def overlay(rgb, heat01, alpha=0.55):
    hr = plt.get_cmap("jet")(heat01)[..., :3]
    return np.clip((1 - alpha) * (rgb.astype(np.float32) / 255.0) + alpha * hr, 0, 1)


def wrap(t, n=34):
    return "\n".join(textwrap.wrap(t, n)[:2])


# ---------------------------------------------------------------------------
@torch.no_grad()
def figure_comparison(models, tt, cfg, device, n_rows=6):
    samples = gather_motion_samples(cfg, n_rows)
    variants = list(models.keys())
    cols = ["Frame $t$", "Frame $t{+}H$", "GT goal residual\n$\\|z_{t+H}-z_t\\|$"] + \
           [f"{C.VARIANT_TITLES[v]}\n$|\\hat\\Delta|$" for v in variants]
    n_cols = len(cols)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.6 * n_rows))
    for r, s in enumerate(samples):
        z0 = torch.from_numpy(s["z0"])[None].to(device)
        tf, tm = tt.get(s["text_index"])
        gt = np.linalg.norm(s["zH"] - s["z0"], axis=-1)
        ax[r, 0].imshow(s["rgb0"]); ax[r, 1].imshow(s["rgbH"])
        ax[r, 2].imshow(overlay(s["rgb0"], norm01(up(gt))))
        for c, v in enumerate(variants):
            rel = task_relevance(models[v], z0, v, cfg, tf, tm)[0].cpu().numpy()
            ax[r, 3 + c].imshow(overlay(s["rgb0"], norm01(up(rel))))
        for c in range(n_cols):
            ax[r, c].axis("off")
        ax[r, 0].set_ylabel(wrap(s["task"], 22), rotation=0, labelpad=60, fontsize=6.5, va="center")
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "taskrel_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def figure_instruction_swap(models, tt, cfg, device, n_rows=6):
    """Ours' |Δ̂| for one scene under matched vs counterfactual instructions."""
    m = models["residual"]
    samples = gather_motion_samples(cfg, n_rows)
    # counterfactual pool = distinct instructions across samples (different episodes)
    pool = []
    seen = set()
    for s in samples:
        if s["text_index"] not in seen:
            seen.add(s["text_index"]); pool.append((s["ep"], s["text_index"], s["task"]))

    fig, ax = plt.subplots(n_rows, 5, figsize=(2.6 * 5, 2.9 * n_rows))
    for r, s in enumerate(samples):
        z0 = torch.from_numpy(s["z0"])[None].to(device)
        gt = np.linalg.norm(s["zH"] - s["z0"], axis=-1)
        # two counterfactuals = instructions from the episodes farthest away
        others = sorted([p for p in pool if p[1] != s["text_index"]],
                        key=lambda p: -abs(p[0] - s["ep"]))[:2]
        tf_m, tm_m = tt.get(s["text_index"])
        rel_m = task_relevance(m, z0, "residual", cfg, tf_m, tm_m)[0].cpu().numpy()
        ax[r, 0].imshow(s["rgb0"])
        ax[r, 1].imshow(overlay(s["rgb0"], norm01(up(gt))))
        ax[r, 2].imshow(overlay(s["rgb0"], norm01(up(rel_m))))
        ax[r, 2].set_title("matched:\n" + wrap(s["task"], 26), fontsize=6.5)
        for c, (ep_o, ti_o, task_o) in enumerate(others):
            tf_x, tm_x = tt.get(ti_o)
            rel_x = task_relevance(m, z0, "residual", cfg, tf_x, tm_x)[0].cpu().numpy()
            ax[r, 3 + c].imshow(overlay(s["rgb0"], norm01(up(rel_x))))
            ax[r, 3 + c].set_title("counterfactual:\n" + wrap(task_o, 26), fontsize=6.5)
        for c in range(5):
            ax[r, c].axis("off")
    for c, t in enumerate(["Frame $t$", "GT goal residual", "Ours $|\\hat\\Delta|$"]):
        ax[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "instruction_swap.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def figure_gate_sweep(models, tt, cfg, device, n_rows=5, gates=(0.0, 0.25, 0.5, 1.0)):
    m = models["residual"]
    samples = gather_motion_samples(cfg, n_rows)
    n_cols = 2 + len(gates)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.8 * n_rows))
    for r, s in enumerate(samples):
        z0 = torch.from_numpy(s["z0"])[None].to(device)
        gt = np.linalg.norm(s["zH"] - s["z0"], axis=-1)
        tf, tm = tt.get(s["text_index"])
        ax[r, 0].imshow(s["rgb0"])
        ax[r, 1].imshow(overlay(s["rgb0"], norm01(up(gt))))
        for c, gf in enumerate(gates):
            m.set_gate_factor(gf)
            rel = task_relevance(m, z0, "residual", cfg, tf, tm)[0].cpu().numpy()
            ax[r, 2 + c].imshow(overlay(s["rgb0"], norm01(up(rel))))
        for c in range(n_cols):
            ax[r, c].axis("off")
        ax[r, 0].set_ylabel(wrap(s["task"], 22), rotation=0, labelpad=60, fontsize=6.5, va="center")
    m.set_gate_factor(1.0)
    titles = ["Frame $t$", "GT goal residual"] + [f"gate={g}" for g in gates]
    for c, t in enumerate(titles):
        ax[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "gate_sweep.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


@torch.no_grad()
def make_video(models, tt, cfg, device, episode_slot=0, fps=12):
    m = models["residual"]
    manifest = load_manifest()
    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    vals = [e for e in manifest["val"] if "rgb_file" in e]
    ent = vals[episode_slot]
    lat = np.load(os.path.join(lat_dir, ent["latent_file"]))
    rgb = np.load(os.path.join(rgb_dir, ent["rgb_file"]))
    T = lat.shape[0]
    s, H = cfg.frame_stride, cfg.max_horizon
    # counterfactual = a different episode's instruction
    other = next(e for e in vals if e["text_index"] != ent["text_index"])
    tf_m, tm_m = tt.get(ent["text_index"])
    tf_x, tm_x = tt.get(other["text_index"])

    writer = imageio.get_writer(os.path.join(C.FIG_DIR, "steer_video.mp4"),
                                fps=fps, codec="libx264", quality=8)
    fig, ax = plt.subplots(2, 2, figsize=(8, 8))
    for t in range(0, T - 1, 1):
        goal = min(t + H * s, T - 1)
        z0 = torch.from_numpy(lat[t].astype(np.float32))[None].to(device)
        gt = np.linalg.norm(lat[goal].astype(np.float32) - lat[t].astype(np.float32), axis=-1)
        rel_m = task_relevance(m, z0, "residual", cfg, tf_m, tm_m)[0].cpu().numpy()
        rel_x = task_relevance(m, z0, "residual", cfg, tf_x, tm_x)[0].cpu().numpy()
        panels = [
            (rgb[t] / 255.0, f"Current  t={t}/{T-1}"),
            (overlay(rgb[t], norm01(up(gt))), "GT goal residual"),
            (overlay(rgb[t], norm01(up(rel_m))), "Ours |Δ̂| — matched:\n" + wrap(ent["task"], 40)),
            (overlay(rgb[t], norm01(up(rel_x))), "Ours |Δ̂| — counterfactual:\n" + wrap(other["task"], 40)),
        ]
        for a, (img, title) in zip(ax.ravel(), panels):
            a.clear(); a.imshow(img); a.set_title(title, fontsize=9); a.axis("off")
        fig.tight_layout(); fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[..., :3]
        writer.append_data(buf)
    plt.close(fig); writer.close()
    return os.path.join(C.FIG_DIR, "steer_video.mp4")


def main():
    cfg = C.ExpConfig()
    device = cfg.device
    models = {v: load_model(v, cfg, device) for v in cfg.variants}
    tt = TextTable(device)
    print(figure_comparison(models, tt, cfg, device))
    print(figure_instruction_swap(models, tt, cfg, device))
    print(figure_gate_sweep(models, tt, cfg, device))
    print(make_video(models, tt, cfg, device, episode_slot=0))


if __name__ == "__main__":
    main()
