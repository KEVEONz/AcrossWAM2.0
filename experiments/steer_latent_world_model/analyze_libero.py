"""Quantitative analysis of object-centric steering on LIBERO.

Core question: on a real scene frame with two objects, does the instruction's
object word steer the predicted change |Δ̂| onto the *correct* object?

Metrics (fixed val object-swap set; chance = 0.5):
  * loc_acc         : P(region of named object hotter than the other object's region)
  * swap_consistency: P(switching the object word raises the newly-named region)
  * gate sweep      : loc_acc as the SteerViT gate factor 0->1 (0 = unconditioned)
  * phase mse       : within-phase prediction error
"""

from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import common as C
import libero as L
from data_libero import LiberoPhaseBank
from model import SteerableLatentDynamicsPredictor
from train_libero import object_loc_acc, phase_mse


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"libero_{variant}.pt"), map_location=device)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def make_bars(res, mses):
    variants = list(res.keys())
    labels = [C.VARIANT_TITLES[v].split(" (")[0] for v in variants]
    colors = [C.VARIANT_COLORS[v] for v in variants]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(variants)); w = 0.38
    loc = [res[v]["gate1.0"]["loc_acc"] for v in variants]
    swap = [res[v]["gate1.0"]["swap_consistency"] for v in variants]
    axes[0].bar(x - w / 2, loc, w, label="loc_acc (named obj hotter)", color=colors)
    axes[0].bar(x + w / 2, swap, w, label="swap consistency", color=colors, alpha=0.45)
    axes[0].axhline(0.5, color="k", ls="--", lw=1, label="chance (1/2)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15, fontsize=9)
    axes[0].set_title("Object grounding on real scenes ↑\n(|Δ̂| on the named object's region)", fontsize=11)
    axes[0].set_ylim(0, 1); axes[0].legend(fontsize=8)
    for xi, (a, bb) in enumerate(zip(loc, swap)):
        axes[0].text(xi - w / 2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + w / 2, bb, f"{bb:.2f}", ha="center", va="bottom", fontsize=8)
    bars = axes[1].bar(labels, [mses[v] for v in variants], color=colors)
    axes[1].set_title("Phase prediction MSE ↓", fontsize=11)
    axes[1].tick_params(axis="x", rotation=15, labelsize=9)
    for b, v in zip(bars, variants):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{mses[v]:.3f}",
                     ha="center", va="bottom", fontsize=8)
    gates = sorted(float(k[4:]) for k in next(iter(res.values())).keys())
    for v in variants:
        axes[2].plot(gates, [res[v][f"gate{g}"]["loc_acc"] for g in gates], "-o",
                     color=C.VARIANT_COLORS[v], label=labels[variants.index(v)])
    axes[2].axhline(0.5, color="k", ls="--", lw=1, label="chance")
    axes[2].set_title("Grounding vs SteerViT gate factor ↑", fontsize=11)
    axes[2].set_xlabel("gate factor (0 = unconditioned)")
    axes[2].set_ylim(0, 1); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(L.LIBERO_FIG, "libero_metrics.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


def main():
    cfg = L.LiberoConfig()
    device = cfg.device
    val_bank = LiberoPhaseBank("val", cfg, device)
    ev = val_bank.multi_object_eval()
    print("object-swap eval examples:", ev["Z0"].shape[0])
    models = {v: load_model(v, cfg, device) for v in cfg.variants}

    res = {v: {} for v in cfg.variants}
    mses = {}
    for v in cfg.variants:
        mses[v] = phase_mse(models[v], val_bank, v, cfg, n_batches=16)
        for gf in (0.0, 0.25, 0.5, 1.0):
            res[v][f"gate{gf}"] = object_loc_acc(models[v], val_bank, ev, v, cfg, gate_factor=gf)

    with open(os.path.join(L.LIBERO_RESULTS, "libero_summary.json"), "w") as f:
        json.dump({"grounding": res, "phase_mse": mses,
                   "n_examples": int(ev["Z0"].shape[0])}, f, indent=2)
    print(make_bars(res, mses))
    print(json.dumps({v: res[v]["gate1.0"] for v in cfg.variants}, indent=2))
    print("phase_mse:", mses)


if __name__ == "__main__":
    main()
