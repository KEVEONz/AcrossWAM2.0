"""Quantitative analysis of the LIBERO real-dynamics (rollout) models.

Metrics (val):
  * rollout_mse          : free autoregressive latent MSE vs GT (lower better).
  * single_obj_acc       : matched vs mismatched instruction lights the target's
                           region more (the fair grounding test; chance 0.5).
  * single_obj_gap       : mean (matched - mismatched) region |dz| (>0 = grounded).
  * gate sweep           : single_obj_acc with the language gate scaled 0 / 0.5 / 1
                           -> shows the grounding is carried by SteerViT gating.

    CUDA_VISIBLE_DEVICES=0 python analyze_libero_rollout.py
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
from data_libero_rollout import LiberoRolloutBank
from model import SteerableLatentDynamicsPredictor
from rollout_libero import taskrel
from train_libero import region_mean, object_loc_acc
from train_libero_rollout import rollout_mse

DEVICE = "cuda"


def load_model(variant, cfg):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"libero_rollout_{variant}.pt"),
                    map_location=DEVICE, weights_only=False)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


@torch.no_grad()
def single_obj_acc(model, bank, ev, variant, cfg, gate_factor=1.0):
    model.set_gate_factor(gate_factor)
    Z0 = ev["Z0"]; n = Z0.shape[0]
    acc = 0.0; gap = 0.0
    for i in range(0, n, 256):
        z = Z0[i:i + 256].to(DEVICE)
        reg = [torch.as_tensor(r, device=DEVICE) for r in ev["region"][i:i + 256]]
        tfm, tmm = bank.text_for(ev["mover"][i:i + 256])
        tfx, tmx = bank.text_for(ev["mismatch"][i:i + 256])
        relM = taskrel(model, z, variant, cfg, tfm, tmm)
        relX = taskrel(model, z, variant, cfg, tfx, tmx)
        sM = region_mean(relM, reg); sX = region_mean(relX, reg)
        acc += (sM > sX).float().sum().item()
        gap += (sM - sX).sum().item()
    model.set_gate_factor(1.0)
    return {"single_obj_acc": acc / n, "single_obj_gap": gap / n}


def main():
    cfg = L.LiberoConfig()
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    ev_multi = bank.multi_object_eval()
    ev_single = bank.single_object_eval()
    print(f"eval: multi={ev_multi['Z0'].shape[0]} single={ev_single['Z0'].shape[0]}", flush=True)

    summary = {}
    for v in cfg.variants:
        path = os.path.join(C.CKPT_DIR, f"libero_rollout_{v}.pt")
        if not os.path.exists(path):
            print(f"skip {v} (no checkpoint)"); continue
        m = load_model(v, cfg)
        rmse = rollout_mse(m, bank, v, cfg, n_ep=40)
        loc = object_loc_acc(m, bank, ev_multi, v, cfg)
        sng = single_obj_acc(m, bank, ev_single, v, cfg)
        sweep = {str(g): single_obj_acc(m, bank, ev_single, v, cfg, gate_factor=g)["single_obj_acc"]
                 for g in (0.0, 0.5, 1.0)}
        summary[v] = {"rollout_mse": rmse, **loc, **sng, "gate_sweep": sweep}
        print(f"[{v}] rollout_mse {rmse:.4f} single_acc {sng['single_obj_acc']:.3f} "
              f"gap {sng['single_obj_gap']:.4f} multi_loc {loc['loc_acc']:.3f} "
              f"gate_sweep {sweep}", flush=True)

    with open(os.path.join(L.LIBERO_RESULTS, "libero_rollout_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # bar chart: single-object grounding acc + gate sweep
    variants = list(summary.keys())
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    x = np.arange(len(variants))
    ax[0].bar(x, [summary[v]["single_obj_acc"] for v in variants], color="#3b7dd8")
    ax[0].axhline(0.5, ls="--", c="gray", label="chance")
    ax[0].set_xticks(x); ax[0].set_xticklabels(variants)
    ax[0].set_ylim(0, 1); ax[0].set_ylabel("single-object grounding acc")
    ax[0].set_title("Matched vs mismatched instruction"); ax[0].legend()
    for v in variants:
        gs = summary[v]["gate_sweep"]
        ax[1].plot([0, 0.5, 1.0], [gs["0.0"], gs["0.5"], gs["1.0"]], "o-", label=v)
    ax[1].axhline(0.5, ls="--", c="gray")
    ax[1].set_xlabel("language gate factor"); ax[1].set_ylabel("grounding acc")
    ax[1].set_title("Grounding vanishes when the gate is closed"); ax[1].legend()
    plt.tight_layout()
    out = os.path.join(L.LIBERO_FIG, "libero_rollout_metrics.png")
    plt.savefig(out, dpi=120); plt.close()
    print(f"saved {out}", flush=True)


if __name__ == "__main__":
    main()
