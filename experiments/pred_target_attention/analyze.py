"""Analyse trained variants: attention maps + metrics + figures.

    python analyze.py

Story we quantify:
  * direct   -> diffuse attention, mis-aligned with scene dynamics
  * flow      -> attends to the *currently moving* region (aligns with immediate change)
  * residual  -> attends to *task-relevant* region and anticipates the target the
                 gripper will reach (aligns with the long-horizon change)
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import rollout as R
from data import LatentBank, gather_motion_samples
from model import LatentDynamicsPredictor


def load_model(variant, cfg, device):
    ckpt = torch.load(os.path.join(C.CKPT_DIR, f"{variant}.pt"), map_location=device)
    model = LatentDynamicsPredictor(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def upsample_map(grid_map, size=C.IMAGE_SIZE):
    t = torch.from_numpy(grid_map).float()[None, None]
    up = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return up[0, 0].numpy()


def norm01(x, plo=2, phi=98):
    lo, hi = np.percentile(x, plo), np.percentile(x, phi)
    if hi - lo < 1e-8:
        return np.zeros_like(x)
    return np.clip((x - lo) / (hi - lo), 0, 1)


def overlay(rgb_uint8, heat01, alpha=0.55):
    heat_rgb = plt.get_cmap("jet")(heat01)[..., :3]
    base = rgb_uint8.astype(np.float32) / 255.0
    return np.clip((1 - alpha) * base + alpha * heat_rgb, 0, 1)


def token_entropy(p):
    p = p / (p.sum(-1, keepdim=True) + 1e-8)
    ent = -(p * (p + 1e-8).log()).sum(-1)
    return ent / np.log(p.shape[-1])


def pearson(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)


def minmax_tokens(x):
    mn = x.min(-1, keepdim=True).values
    mx = x.max(-1, keepdim=True).values
    return (x - mn) / (mx - mn + 1e-8)


def topk_overlap(attn, change, frac=0.25):
    k = max(1, int(frac * attn.shape[-1]))
    at, ct = attn.topk(k, -1).indices, change.topk(k, -1).indices
    out = [len(set(at[i].tolist()) & set(ct[i].tolist())) / k for i in range(attn.shape[0])]
    return torch.tensor(out)


@torch.no_grad()
def attention_metrics(models, cfg, device):
    bank = LatentBank("val", cfg.frame_stride, cfg.max_horizon)
    s, H = cfg.frame_stride, cfg.max_horizon
    anchors = bank.anchors_horizon
    keys = ["ent", "corr1", "corrH", "ov1", "ovH", "antic_corr", "antic_ov"]
    acc = {v: {k: [] for k in keys} for v in models}
    for i in range(0, len(anchors), 256):
        a = anchors[i : i + 256]
        z0 = bank.gather(a, device)
        c1 = (bank.gather(a + s, device) - z0).norm(dim=-1)       # immediate change
        cH = (bank.gather(a + H * s, device) - z0).norm(dim=-1)   # long-horizon change
        # "anticipation" target: high future change but NOT yet moving now
        antic = torch.relu(minmax_tokens(cH) - minmax_tokens(c1))
        for v, m in models.items():
            hz = R.inference_horizon(v, cfg.max_horizon)
            attn = m.attention_rollout(z0, R.horizon_tensor(z0, hz))
            acc[v]["ent"].append(token_entropy(attn).cpu())
            acc[v]["corr1"].append(pearson(attn, c1).cpu())
            acc[v]["corrH"].append(pearson(attn, cH).cpu())
            acc[v]["antic_corr"].append(pearson(attn, antic).cpu())
            acc[v]["ov1"].append(topk_overlap(attn.cpu(), c1.cpu()))
            acc[v]["ovH"].append(topk_overlap(attn.cpu(), cH.cpu()))
            acc[v]["antic_ov"].append(topk_overlap(attn.cpu(), antic.cpu()))
    out = {}
    for v in models:
        out[v] = {
            "attn_entropy": float(torch.cat(acc[v]["ent"]).mean()),
            "attn_corr_immediate": float(torch.cat(acc[v]["corr1"]).mean()),
            "attn_corr_longhorizon": float(torch.cat(acc[v]["corrH"]).mean()),
            "attn_corr_anticipation": float(torch.cat(acc[v]["antic_corr"]).mean()),
            "attn_overlap_immediate": float(torch.cat(acc[v]["ov1"]).mean()),
            "attn_overlap_longhorizon": float(torch.cat(acc[v]["ovH"]).mean()),
            "attn_overlap_anticipation": float(torch.cat(acc[v]["antic_ov"]).mean()),
        }
    return out


@torch.no_grad()
def make_qualitative_figure(models, cfg, device, n_rows=6):
    samples = gather_motion_samples(cfg, n_rows)
    variants = list(models.keys())
    n_cols = 5 + len(variants)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]
    col_titles = ["Frame $t$", "Frame $t{+}H$", "Immediate\n$\\|z_{t+1}-z_t\\|$",
                  "Long-horizon\n$\\|z_{t+H}-z_t\\|$"] + [C.VARIANT_TITLES[v] for v in variants]
    n_cols = 4 + len(variants)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.4 * n_cols, 2.5 * n_rows))
    if n_rows == 1:
        axes = axes[None, :]

    for r, smp in enumerate(samples):
        z0 = torch.from_numpy(smp["z0"])[None].to(device)
        c1 = np.linalg.norm(smp["z1"] - smp["z0"], axis=-1).reshape(C.GRID, C.GRID)
        cH = np.linalg.norm(smp["zH"] - smp["z0"], axis=-1).reshape(C.GRID, C.GRID)
        axes[r, 0].imshow(smp["rgb0"])
        axes[r, 1].imshow(smp["rgbH"])
        axes[r, 2].imshow(overlay(smp["rgb0"], norm01(upsample_map(c1))))
        axes[r, 3].imshow(overlay(smp["rgb0"], norm01(upsample_map(cH))))
        for c, v in enumerate(variants):
            hz = R.inference_horizon(v, cfg.max_horizon)
            attn = models[v].attention_rollout(z0, R.horizon_tensor(z0, hz))[0].cpu().numpy()
            axes[r, 4 + c].imshow(overlay(smp["rgb0"], norm01(upsample_map(attn.reshape(C.GRID, C.GRID)))))
        for c in range(n_cols):
            axes[r, c].axis("off")
        axes[r, 0].set_ylabel(f"ep{smp['ep']}·t{smp['t']}", rotation=0,
                              labelpad=26, fontsize=8, va="center")
    for c, title in enumerate(col_titles):
        axes[0, c].set_title(title, fontsize=10)
    plt.tight_layout()
    path = os.path.join(C.FIG_DIR, "qualitative_attention.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def make_metric_bars(summary):
    variants = list(summary["prediction"].keys())
    defs = [
        ("prediction", "mse_1step", "1-step latent MSE ↓"),
        ("prediction", "mse_Hstep", "Long-horizon MSE ↓\n(h=H)"),
        ("attention", "attn_corr_immediate", "Attn ~ immediate\nchange corr\n(track motion)"),
        ("attention", "attn_corr_anticipation", "Attn ~ anticipation\ncorr\n(future, not-yet-moving)"),
        ("attention", "attn_overlap_anticipation", "Top-25% overlap w/\nanticipation ↑"),
    ]
    fig, axes = plt.subplots(1, len(defs), figsize=(3.7 * len(defs), 3.6))
    labels = [C.VARIANT_TITLES[v].split(" (")[0] for v in variants]
    colors = [C.VARIANT_COLORS[v] for v in variants]
    for ax, (grp, key, title) in zip(axes, defs):
        vals = [summary[grp][v][key] for v in variants]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_title(title, fontsize=11)
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.axhline(0, color="k", lw=0.6)
        for b, val in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2,
                    b.get_height() + (0.005 if val >= 0 else -0.02),
                    f"{val:.3f}", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=8)
    plt.tight_layout()
    path = os.path.join(C.FIG_DIR, "metrics_bars.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def make_training_curves(records):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for v, rec in records.items():
        ep = [h["epoch"] for h in rec["history"]["val"]]
        axes[0].plot(ep, [h["mse_1step"] for h in rec["history"]["val"]],
                     "-o", color=C.VARIANT_COLORS[v], label=C.VARIANT_TITLES[v])
        axes[1].plot(ep, [h["mse_Hstep"] for h in rec["history"]["val"]],
                     "-o", color=C.VARIANT_COLORS[v], label=C.VARIANT_TITLES[v])
    axes[0].set_title("Val 1-step latent MSE")
    axes[1].set_title("Val long-horizon latent MSE (h=H)")
    for ax in axes:
        ax.set_xlabel("epoch"); ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    path = os.path.join(C.FIG_DIR, "training_curves.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def main():
    cfg = C.ExpConfig()
    device = cfg.device
    with open(os.path.join(C.RESULTS_DIR, "train_records.json")) as f:
        records = json.load(f)
    models = {v: load_model(v, cfg, device) for v in cfg.variants}

    print("Computing attention metrics ...")
    attn = attention_metrics(models, cfg, device)
    pred = {v: records[v]["final_val"] for v in cfg.variants}
    summary = {"prediction": pred, "attention": attn,
               "n_params": {v: records[v]["n_params"] for v in cfg.variants},
               "config": cfg.__dict__}
    with open(os.path.join(C.RESULTS_DIR, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("Rendering figures ...")
    print(make_qualitative_figure(models, cfg, device))
    print(make_metric_bars(summary))
    print(make_training_curves(records))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
