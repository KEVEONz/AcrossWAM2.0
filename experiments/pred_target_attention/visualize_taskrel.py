"""Task-relevance visualisation that matches the reference video.

Instead of the (diffuse) attention-rollout map, we visualise the model's
**predicted residual magnitude** per patch token -- the "predicted task
relevance" |Δ̂| -- which is sharp and lands directly on the task-relevant
objects.  For each variant:

    direct   : Δ̂ = model(z_t)       - z_t   (predicted next-frame change)
    flow     : Δ̂ = model(z_t)               (predicted immediate difference)
    residual : Δ̂ = model(z_t, h=H)          (predicted long-horizon change, ours)

and the ground-truth "goal residual" is |z_{t+H} - z_t| per patch.

Outputs (results/figures/):
  * taskrel_comparison.png   : frame t | frame t+H | GT goal residual | 3x |Δ̂|
  * taskrel_t_vs_tH.png      : ours |Δ̂| overlaid on frame t vs frame t+H
  * taskrel_video.mp4        : reference-style panel evolving over an episode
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
import rollout as R
from data import LatentBank, gather_motion_samples, load_manifest
from model import LatentDynamicsPredictor


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"{variant}.pt"), map_location=device)
    m = LatentDynamicsPredictor(cfg).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def task_relevance(model, z0, variant, cfg):
    """Per-patch predicted residual magnitude |Δ̂|  -> [B,196]."""
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(z0, R.horizon_tensor(z0, h))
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


# ---------------------------------------------------------------------------
@torch.no_grad()
def figure_comparison(models, cfg, device, n_rows=6):
    samples = gather_motion_samples(cfg, n_rows)
    variants = list(models.keys())
    cols = ["Frame $t$", "Frame $t{+}H$", "GT goal residual\n$\\|z_{t+H}-z_t\\|$"] + \
           [f"{C.VARIANT_TITLES[v]}\n$|\\hat\\Delta|$" for v in variants]
    n_cols = len(cols)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        ax = ax[None, :]
    for r, s in enumerate(samples):
        z0 = torch.from_numpy(s["z0"])[None].to(device)
        gt = np.linalg.norm(s["zH"] - s["z0"], axis=-1)
        ax[r, 0].imshow(s["rgb0"])
        ax[r, 1].imshow(s["rgbH"])
        ax[r, 2].imshow(overlay(s["rgb0"], norm01(up(gt))))
        for c, v in enumerate(variants):
            rel = task_relevance(models[v], z0, v, cfg)[0].cpu().numpy()
            ax[r, 3 + c].imshow(overlay(s["rgb0"], norm01(up(rel))))
        for c in range(n_cols):
            ax[r, c].axis("off")
        ax[r, 0].set_ylabel(f"ep{s['ep']}·t{s['t']}", rotation=0, labelpad=26, fontsize=8, va="center")
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "taskrel_comparison.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


@torch.no_grad()
def figure_t_vs_tH(models, cfg, device, n_rows=6):
    """Ours' task-relevance overlaid on frame t and on frame t+H."""
    samples = gather_motion_samples(cfg, n_rows)
    m = models["residual"]
    cols = ["Frame $t$", "Ours $|\\hat\\Delta|$ @ $t$",
            "GT goal residual", "Frame $t{+}H$", "Ours $|\\hat\\Delta|$ @ $t{+}H$"]
    n_cols = len(cols)
    fig, ax = plt.subplots(n_rows, n_cols, figsize=(2.5 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        ax = ax[None, :]
    for r, s in enumerate(samples):
        z0 = torch.from_numpy(s["z0"])[None].to(device)
        zH = torch.from_numpy(s["zH"])[None].to(device)
        rel_t = task_relevance(m, z0, "residual", cfg)[0].cpu().numpy()
        rel_tH = task_relevance(m, zH, "residual", cfg)[0].cpu().numpy()
        gt = np.linalg.norm(s["zH"] - s["z0"], axis=-1)
        ax[r, 0].imshow(s["rgb0"])
        ax[r, 1].imshow(overlay(s["rgb0"], norm01(up(rel_t))))
        ax[r, 2].imshow(overlay(s["rgb0"], norm01(up(gt))))
        ax[r, 3].imshow(s["rgbH"])
        ax[r, 4].imshow(overlay(s["rgbH"], norm01(up(rel_tH))))
        for c in range(n_cols):
            ax[r, c].axis("off")
        ax[r, 0].set_ylabel(f"ep{s['ep']}·t{s['t']}", rotation=0, labelpad=26, fontsize=8, va="center")
    for c, t in enumerate(cols):
        ax[0, c].set_title(t, fontsize=10)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "taskrel_t_vs_tH.png")
    plt.savefig(p, dpi=150, bbox_inches="tight")
    plt.close()
    return p


# ---------------------------------------------------------------------------
def _panel(rgb, heat=None, title=""):
    img = rgb.astype(np.float32) / 255.0 if heat is None else overlay(rgb, heat)
    return img, title


@torch.no_grad()
def make_video(models, cfg, device, episode_slot=0, fps=12):
    """Reference-style 2x3 panel over an episode (uses a val episode with RGB)."""
    manifest = load_manifest()
    lat_dir = os.path.join(C.CACHE_DIR, "latents")
    rgb_dir = os.path.join(C.CACHE_DIR, "rgb")
    ent = [e for e in manifest["val"] if "rgb_file" in e][episode_slot]
    lat = np.load(os.path.join(lat_dir, ent["latent_file"]))
    rgb = np.load(os.path.join(rgb_dir, ent["rgb_file"]))
    T = lat.shape[0]
    s, H = cfg.frame_stride, cfg.max_horizon

    variants = list(models.keys())
    writer = imageio.get_writer(os.path.join(C.FIG_DIR, "taskrel_video.mp4"),
                                fps=fps, codec="libx264", quality=8)
    fig, ax = plt.subplots(2, 3, figsize=(11, 7))
    for t in range(0, T - 1, 1):
        goal = min(t + H * s, T - 1)
        z0 = torch.from_numpy(lat[t].astype(np.float32))[None].to(device)
        gt = np.linalg.norm(lat[goal].astype(np.float32) - lat[t].astype(np.float32), axis=-1)
        rels = {v: task_relevance(models[v], z0, v, cfg)[0].cpu().numpy() for v in variants}

        panels = [
            (rgb[t] / 255.0, f"Current  t={t}/{T-1}"),
            (overlay(rgb[t], norm01(up(gt))), "GT goal residual  $\\|z_{t+H}-z_t\\|$"),
            (rgb[goal] / 255.0, f"Goal frame  t+H={goal}"),
            (overlay(rgb[t], norm01(up(rels["direct"]))), "Direct next-frame  $|\\hat\\Delta|$"),
            (overlay(rgb[t], norm01(up(rels["flow"]))), "Frame-difference (flow)  $|\\hat\\Delta|$"),
            (overlay(rgb[t], norm01(up(rels["residual"]))), "Horizon residual (ours)  $|\\hat\\Delta|$"),
        ]
        for a, (img, title) in zip(ax.ravel(), panels):
            a.clear(); a.imshow(img); a.set_title(title, fontsize=10); a.axis("off")
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.buffer_rgba(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (4,))[..., :3]
        writer.append_data(buf)
    plt.close(fig)
    writer.close()
    return os.path.join(C.FIG_DIR, "taskrel_video.mp4")


@torch.no_grad()
def taskrel_metrics(models, cfg, device):
    """How well each predicted |Δ̂| task-relevance map matches the GT goal residual
    (long-horizon, task target) vs the immediate change."""
    bank = LatentBank("val", cfg.frame_stride, cfg.max_horizon)
    s, H = cfg.frame_stride, cfg.max_horizon
    anch = bank.anchors_horizon

    def pear(a, b):
        a = a - a.mean(-1, keepdim=True); b = b - b.mean(-1, keepdim=True)
        return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)

    acc = {v: {"goal": [], "imm": []} for v in models}
    for i in range(0, len(anch), 256):
        a = anch[i : i + 256]
        z0 = bank.gather(a, device)
        c1 = (bank.gather(a + s, device) - z0).norm(dim=-1)
        cH = (bank.gather(a + H * s, device) - z0).norm(dim=-1)
        for v, m in models.items():
            rel = task_relevance(m, z0, v, cfg)
            acc[v]["goal"].append(pear(rel, cH).cpu())
            acc[v]["imm"].append(pear(rel, c1).cpu())
    out = {v: {"relevance_vs_goalresidual": float(torch.cat(acc[v]["goal"]).mean()),
               "relevance_vs_immediate": float(torch.cat(acc[v]["imm"]).mean())}
           for v in models}
    # bar chart
    variants = list(models.keys())
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    labels = [C.VARIANT_TITLES[v].split(" (")[0] for v in variants]
    colors = [C.VARIANT_COLORS[v] for v in variants]
    for a_, key, title in [
        (ax[0], "relevance_vs_goalresidual", "$|\\hat\\Delta|$ vs GT goal residual ↑\n(anticipates task target)"),
        (ax[1], "relevance_vs_immediate", "$|\\hat\\Delta|$ vs immediate change\n(tracks current motion)"),
    ]:
        vals = [out[v][key] for v in variants]
        bars = a_.bar(labels, vals, color=colors)
        a_.set_title(title, fontsize=11); a_.tick_params(axis="x", rotation=20, labelsize=9)
        for b, val in zip(bars, vals):
            a_.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{val:.3f}",
                    ha="center", va="bottom", fontsize=9)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "taskrel_metrics.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    with open(os.path.join(C.RESULTS_DIR, "taskrel_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    return p, out


def main():
    cfg = C.ExpConfig()
    device = cfg.device
    models = {v: load_model(v, cfg, device) for v in cfg.variants}
    print(figure_comparison(models, cfg, device))
    print(figure_t_vs_tH(models, cfg, device))
    p, out = taskrel_metrics(models, cfg, device)
    print(p, json.dumps(out, indent=2))
    print(make_video(models, cfg, device, episode_slot=0))


if __name__ == "__main__":
    main()
