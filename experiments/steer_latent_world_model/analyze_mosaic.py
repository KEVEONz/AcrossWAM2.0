"""Quantitative analysis of the instruction-controllable mosaic (Exp-2).

Core question: does changing the task instruction steer the world model's
predicted change onto the correct object's quadrant?

Metrics (fixed validation mosaics):
  * mse (matched instruction)
  * loc_acc_matched : P(argmax quadrant of |Δ̂| == the quadrant that truly moves),
                      i.e. the model grounds the instruction onto the right object.
  * follow_acc      : when we swap to an instruction naming a DIFFERENT in-scene
                      object, P(argmax quadrant == the named quadrant) -- direct
                      evidence the prediction *follows the instruction*.
  * gate sweep      : loc_acc as the SteerViT gate factor goes 0 -> 1 (0 = the
                      unconditioned predictor); shows steering is carried by the
                      gated cross-attention.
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
import rollout as R
from data_mosaic import MosaicBank
from model import SteerableLatentDynamicsPredictor
from train_mosaic import quadrant_scores, taskrel, N_TOKENS


def load_model(variant, cfg, device):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"mosaic_{variant}.pt"), map_location=device)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=N_TOKENS).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def metrics(models, bank, spec, cfg, gate_factors=(0.0, 0.25, 0.5, 1.0)):
    device = cfg.device
    B = spec["E"].shape[0]
    out = {v: {} for v in models}
    for gf in gate_factors:
        for m in models.values():
            m.set_gate_factor(gf)
        acc = {v: {"mse": 0.0, "loc": 0.0, "follow": 0.0, "chance": 0.0} for v in models}
        for i in range(0, B, 512):
            sub = {k: v[i:i + 512] for k, v in spec.items()}
            Z0, Zt, h, tf, tm, k = bank.build(sub, "residual", None, "matched")
            _, _, _, tfx, tmx, _ = bank.build(sub, "residual", None, "mismatched")
            follow_q = (k + 1) % 4
            n = Z0.shape[0]
            for v, model in models.items():
                pred = R.predict(model, Z0, v, h.to(device), tf, tm)
                acc[v]["mse"] += torch.nn.functional.mse_loss(pred, Zt).item() * n
                rel = taskrel(model, Z0, v, cfg, tf, tm)
                acc[v]["loc"] += (quadrant_scores(rel).argmax(1) == k).float().sum().item()
                relx = taskrel(model, Z0, v, cfg, tfx, tmx)
                acc[v]["follow"] += (quadrant_scores(relx).argmax(1) == follow_q).float().sum().item()
        for v in models:
            out[v][f"gate{gf}"] = {
                "mse": acc[v]["mse"] / B,
                "loc_acc_matched": acc[v]["loc"] / B,
                "follow_acc_mismatched": acc[v]["follow"] / B,
            }
    for m in models.values():
        m.set_gate_factor(1.0)
    return out


def make_bars(res):
    variants = list(res.keys())
    labels = [C.VARIANT_TITLES[v].split(" (")[0] for v in variants]
    colors = [C.VARIANT_COLORS[v] for v in variants]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.arange(len(variants)); w = 0.38
    loc = [res[v]["gate1.0"]["loc_acc_matched"] for v in variants]
    fol = [res[v]["gate1.0"]["follow_acc_mismatched"] for v in variants]
    axes[0].bar(x - w / 2, loc, w, label="matched instr. (→ moving quadrant)", color=colors)
    axes[0].bar(x + w / 2, fol, w, label="swapped instr. (→ named quadrant)", color=colors, alpha=0.45)
    axes[0].axhline(0.25, color="k", ls="--", lw=1, label="chance (1/4)")
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels, rotation=15, fontsize=9)
    axes[0].set_title("Instruction grounding accuracy ↑\n(argmax quadrant of $|\\hat\\Delta|$)", fontsize=11)
    axes[0].set_ylim(0, 1); axes[0].legend(fontsize=8)
    for xi, (a, bb) in enumerate(zip(loc, fol)):
        axes[0].text(xi - w / 2, a, f"{a:.2f}", ha="center", va="bottom", fontsize=8)
        axes[0].text(xi + w / 2, bb, f"{bb:.2f}", ha="center", va="bottom", fontsize=8)
    # prediction mse
    mse = [res[v]["gate1.0"]["mse"] for v in variants]
    bars = axes[1].bar(labels, mse, color=colors)
    axes[1].set_title("Mosaic prediction MSE ↓", fontsize=11)
    axes[1].tick_params(axis="x", rotation=15, labelsize=9)
    for b, m in zip(bars, mse):
        axes[1].text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m:.3f}", ha="center", va="bottom", fontsize=8)
    # gate sweep loc acc
    gates = sorted(float(k[4:]) for k in next(iter(res.values())).keys())
    for v in variants:
        axes[2].plot(gates, [res[v][f"gate{g}"]["loc_acc_matched"] for g in gates],
                     "-o", color=C.VARIANT_COLORS[v], label=labels[variants.index(v)])
    axes[2].axhline(0.25, color="k", ls="--", lw=1, label="chance")
    axes[2].set_title("Grounding vs SteerViT gate factor ↑", fontsize=11)
    axes[2].set_xlabel("gate factor (0 = unconditioned)")
    axes[2].set_ylim(0, 1); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)
    plt.tight_layout()
    p = os.path.join(C.FIG_DIR, "mosaic_metrics.png")
    plt.savefig(p, dpi=150, bbox_inches="tight"); plt.close()
    return p


def main():
    cfg = C.ExpConfig()
    cfg.gate_init = cfg.mosaic_gate_init
    device = cfg.device
    with open(os.path.join(C.RESULTS_DIR, "mosaic_records.json")) as f:
        records = json.load(f)
    models = {v: load_model(v, cfg, device) for v in cfg.variants}
    val_bank = MosaicBank("val", cfg, device)
    spec = val_bank.fixed_val(cfg.mosaic_val_examples)

    res = metrics(models, val_bank, spec, cfg)
    summary = {"mosaic": res,
               "final_val": {v: records[v]["final_val"] for v in cfg.variants},
               "n_params": {v: records[v]["n_params"] for v in cfg.variants}}
    with open(os.path.join(C.RESULTS_DIR, "mosaic_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(make_bars(res))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
