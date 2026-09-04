"""Quantitative analysis of the three steerable-world-model variants.

Two families of metrics:

  (A) Prediction & self-attention (as in pred_target_attention, but with the
      matched instruction): 1-step / long-horizon accuracy, attention entropy and
      correlation of the self-attention rollout with immediate / anticipation
      dynamics.

  (B) *Steering* metrics -- the core new question.  For every validation anchor
      we compute the model's predicted task-relevance map |Δ̂| under the MATCHED
      instruction vs a MISMATCHED instruction (naming a different object) and
      measure:
        * alignment with the ground-truth task region ||z_{t+H}-z_t||,
        * the steering gap  = align(matched) - align(mismatched),
        * the map shift     = 1 - cos(|Δ̂|_matched, |Δ̂|_mismatched)
      and repeat while sweeping the SteerViT gate factor (0 -> unconditioned).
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
from data import LatentBank
from model import SteerableLatentDynamicsPredictor


def load_model(variant, cfg, device):
    ckpt = torch.load(os.path.join(C.CKPT_DIR, f"{variant}.pt"), map_location=device)
    model = SteerableLatentDynamicsPredictor(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model


def pearson(a, b):
    a = a - a.mean(-1, keepdim=True)
    b = b - b.mean(-1, keepdim=True)
    return (a * b).sum(-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)


def token_entropy(p):
    p = p / (p.sum(-1, keepdim=True) + 1e-8)
    ent = -(p * (p + 1e-8).log()).sum(-1)
    return ent / np.log(p.shape[-1])


def minmax_tokens(x):
    mn = x.min(-1, keepdim=True).values
    mx = x.max(-1, keepdim=True).values
    return (x - mn) / (mx - mn + 1e-8)


def topk_overlap(a, b, frac=0.25):
    k = max(1, int(frac * a.shape[-1]))
    ai, bi = a.topk(k, -1).indices, b.topk(k, -1).indices
    return torch.tensor([len(set(ai[i].tolist()) & set(bi[i].tolist())) / k
                         for i in range(a.shape[0])])


@torch.no_grad()
def task_relevance(model, z0, variant, cfg, tf, tm):
    """Per-patch predicted residual magnitude |Δ̂| under given instruction -> [B,196]."""
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(z0, R.horizon_tensor(z0, h), tf, tm)
    delta = (out - z0) if variant == "direct" else out
    return delta.norm(dim=-1)


def mismatch_indices(text_idx: np.ndarray, seed=0):
    """Derange the per-frame text indices so each anchor gets a *different-object*
    instruction (shift by a large offset in the unique-instruction id space)."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(text_idx)
    perm = uniq.copy()
    rng.shuffle(perm)
    # ensure no fixed points where possible
    if len(perm) > 1:
        for i in range(len(perm)):
            if perm[i] == uniq[i]:
                perm[i], perm[(i + 1) % len(perm)] = perm[(i + 1) % len(perm)], perm[i]
    remap = {int(u): int(p) for u, p in zip(uniq, perm)}
    return np.asarray([remap[int(t)] for t in text_idx], dtype=np.int64)


@torch.no_grad()
def prediction_and_selfattn(models, cfg, device):
    bank = LatentBank("val", cfg.frame_stride, cfg.max_horizon, device)
    s, H = cfg.frame_stride, cfg.max_horizon
    anchors = bank.anchors_horizon
    keys = ["ent", "corr1", "corrH", "antic_corr", "antic_ov"]
    acc = {v: {k: [] for k in keys} for v in models}
    for i in range(0, len(anchors), 256):
        a = anchors[i:i + 256]
        z0 = bank.gather(a, device)
        tf, tm = bank.gather_text(a, device)
        c1 = (bank.gather(a + s, device) - z0).norm(dim=-1)
        cH = (bank.gather(a + H * s, device) - z0).norm(dim=-1)
        antic = torch.relu(minmax_tokens(cH) - minmax_tokens(c1))
        for v, m in models.items():
            hz = R.inference_horizon(v, cfg.max_horizon)
            attn = m.attention_rollout(z0, R.horizon_tensor(z0, hz), tf, tm)
            acc[v]["ent"].append(token_entropy(attn).cpu())
            acc[v]["corr1"].append(pearson(attn, c1).cpu())
            acc[v]["corrH"].append(pearson(attn, cH).cpu())
            acc[v]["antic_corr"].append(pearson(attn, antic).cpu())
            acc[v]["antic_ov"].append(topk_overlap(attn.cpu(), antic.cpu()))
    out = {}
    for v in models:
        out[v] = {
            "attn_entropy": float(torch.cat(acc[v]["ent"]).mean()),
            "attn_corr_immediate": float(torch.cat(acc[v]["corr1"]).mean()),
            "attn_corr_longhorizon": float(torch.cat(acc[v]["corrH"]).mean()),
            "attn_corr_anticipation": float(torch.cat(acc[v]["antic_corr"]).mean()),
            "attn_overlap_anticipation": float(torch.cat(acc[v]["antic_ov"]).mean()),
        }
    return out


@torch.no_grad()
def steering_metrics(models, cfg, device, gate_factors=(0.0, 0.5, 1.0)):
    bank = LatentBank("val", cfg.frame_stride, cfg.max_horizon, device)
    s, H = cfg.frame_stride, cfg.max_horizon
    anchors = bank.anchors_horizon
    mism = mismatch_indices(bank.frame_text, seed=0)

    result = {v: {} for v in models}
    for gf in gate_factors:
        for m in models.values():
            m.set_gate_factor(gf)
        acc = {v: {"amatch": [], "amis": [], "shift": []} for v in models}
        for i in range(0, len(anchors), 256):
            a = anchors[i:i + 256]
            z0 = bank.gather(a, device)
            cH = (bank.gather(a + H * s, device) - z0).norm(dim=-1)
            tf_m, tm_m = bank.gather_text(a, device)
            tf_x, tm_x = bank.gather_text_by_index(mism[a], device)
            for v, model in models.items():
                rel_m = task_relevance(model, z0, v, cfg, tf_m, tm_m)
                rel_x = task_relevance(model, z0, v, cfg, tf_x, tm_x)
                acc[v]["amatch"].append(pearson(rel_m, cH).cpu())
                acc[v]["amis"].append(pearson(rel_x, cH).cpu())
                acc[v]["shift"].append((1 - F.cosine_similarity(rel_m, rel_x, dim=-1)).cpu())
        for v in models:
            am = float(torch.cat(acc[v]["amatch"]).mean())
            ax = float(torch.cat(acc[v]["amis"]).mean())
            result[v][f"gate{gf}"] = {
                "align_matched": am,
                "align_mismatched": ax,
                "steering_gap": am - ax,
                "map_shift": float(torch.cat(acc[v]["shift"]).mean()),
            }
    for m in models.values():
        m.set_gate_factor(1.0)
    return result


def make_prediction_bars(summary):
    variants = list(summary["prediction"].keys())
    defs = [
        ("prediction", "mse_1step", "1-step latent MSE ↓"),
        ("prediction", "mse_Hstep", "Long-horizon MSE ↓\n(h=H)"),
        ("selfattn", "attn_corr_anticipation", "Self-attn ~ anticipation\ncorr ↑"),
        ("selfattn", "attn_overlap_anticipation", "Top-25% overlap w/\nanticipation ↑"),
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
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                    f"{val:.3f}", ha="center",
                    va="bottom" if val >= 0 else "top", fontsize=8)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "metrics_bars.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


def make_steering_bars(steer):
    variants = list(steer.keys())
    labels = [C.VARIANT_TITLES[v].split(" (")[0] for v in variants]
    colors = [C.VARIANT_COLORS[v] for v in variants]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    # (1) matched vs mismatched alignment at gate 1
    x = np.arange(len(variants)); w = 0.38
    am = [steer[v]["gate1.0"]["align_matched"] for v in variants]
    ax_ = [steer[v]["gate1.0"]["align_mismatched"] for v in variants]
    axes[0].bar(x - w / 2, am, w, label="matched instr.", color=colors)
    axes[0].bar(x + w / 2, ax_, w, label="mismatched instr.", color=colors, alpha=0.45)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=20, fontsize=8)
    axes[0].set_title("$|\\hat\\Delta|$ vs GT task region ↑\n(gate=1.0)", fontsize=11)
    axes[0].legend(fontsize=8)
    # (2) steering gap vs gate factor
    gates = sorted(float(k[4:]) for k in next(iter(steer.values())).keys())
    for v in variants:
        axes[1].plot(gates, [steer[v][f"gate{g}"]["steering_gap"] for g in gates],
                     "-o", color=C.VARIANT_COLORS[v], label=labels[variants.index(v)])
    axes[1].set_title("Steering gap ↑\n(align matched − mismatched)", fontsize=11)
    axes[1].set_xlabel("SteerViT gate factor"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    # (3) map shift vs gate factor
    for v in variants:
        axes[2].plot(gates, [steer[v][f"gate{g}"]["map_shift"] for g in gates],
                     "-o", color=C.VARIANT_COLORS[v], label=labels[variants.index(v)])
    axes[2].set_title("Map shift when instruction changes ↑\n$1-\\cos(|\\hat\\Delta|_{match},|\\hat\\Delta|_{mis})$", fontsize=11)
    axes[2].set_xlabel("SteerViT gate factor"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "steering_metrics.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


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
    p = os.path.join(C.FIG_DIR, "training_curves.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


def main():
    cfg = C.ExpConfig()
    device = cfg.device
    with open(os.path.join(C.RESULTS_DIR, "train_records.json")) as f:
        records = json.load(f)
    models = {v: load_model(v, cfg, device) for v in cfg.variants}

    print("Prediction + self-attention metrics ...")
    sa = prediction_and_selfattn(models, cfg, device)
    print("Steering metrics (matched vs mismatched, gate sweep) ...")
    steer = steering_metrics(models, cfg, device)

    pred = {v: records[v]["final_val"] for v in cfg.variants}
    summary = {"prediction": pred, "selfattn": sa, "steering": steer,
               "n_params": {v: records[v]["n_params"] for v in cfg.variants},
               "config": cfg.__dict__}
    with open(os.path.join(C.RESULTS_DIR, "metrics_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(make_prediction_bars(summary))
    print(make_steering_bars(steer))
    print(make_training_curves(records))
    print(json.dumps({"prediction": pred, "selfattn": sa, "steering": steer}, indent=2))


if __name__ == "__main__":
    main()
