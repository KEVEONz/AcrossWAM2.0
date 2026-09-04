"""Train a *real-dynamics* language-steered world model on LIBERO.

Difference from ``train_libero.py``: the target is the **real** future latent
``z_{t+h}`` (whole scene), and training oversamples the ambiguous early frames so
the model must read the instruction to pick the right object (user's 9:1 idea).
Such a model can be rolled out autoregressively into a full task video.

    CUDA_VISIBLE_DEVICES=0 python train_libero_rollout.py [variant]
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import numpy as np
import torch

import common as C
import libero as L
import rollout as R
from data_libero_rollout import LiberoRolloutBank
from model import SteerableLatentDynamicsPredictor
from train_libero import object_loc_acc, cosine_warmup


@torch.no_grad()
def rollout_mse(model, bank, variant, cfg, n_ep=12):
    """Free autoregressive rollout from t=0 vs the real trajectory (latent MSE)."""
    model.eval()
    h = R.inference_horizon(variant, cfg.max_horizon)
    ids = bank.rollout_eval_episodes(single_only=True, max_examples=n_ep)
    tot, cnt = 0.0, 0
    for li in ids:
        gt = bank.episode_latents(li)                    # [S,196,768]
        S = gt.shape[0]
        oi = bank.ep_obj_of_step[li][0]
        tf, tm = bank.text_for([oi])
        z = gt[:1]                                       # z0
        err = 0.0; k = 0
        step = 0
        while step + h < S:
            z = R.predict(model, z, variant, h, tf, tm)
            step += h
            err += torch.nn.functional.mse_loss(z[0], gt[min(step, S - 1)]).item()
            k += 1
        if k:
            tot += err / k; cnt += 1
    return tot / max(1, cnt)


def train_variant(variant, cfg, bank, val_bank, ev):
    C.set_seed(cfg.seed)
    device = cfg.device
    model = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps = cfg.steps_per_epoch
    total = cfg.epochs * steps
    warmup = int(cfg.warmup_frac * total)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = {"val": []}
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        ep_loss = 0.0
        for z0, zt, h, tf, tm in bank.iter_epoch(variant, cfg.batch_size, steps, cfg.seed + epoch):
            for g in opt.param_groups:
                g["lr"] = cosine_warmup(step, total, warmup, cfg.lr)
            loss = R.compute_loss(model, z0, zt, variant, h, tf, tm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); step += 1
        if (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
            model.eval()
            rmse = rollout_mse(model, val_bank, variant, cfg)
            loc = object_loc_acc(model, val_bank, ev, variant, cfg)
            rec = {"epoch": epoch + 1, "rollout_mse": rmse, **loc}
            history["val"].append(rec)
            print(f"[{variant}] ep{epoch+1:3d} loss {ep_loss/steps:.4f} rollout_mse {rmse:.4f} "
                  f"loc_acc {loc['loc_acc']:.3f} (A {loc['loc_acc_A']:.3f}/B {loc['loc_acc_B']:.3f}) "
                  f"swap {loc['swap_consistency']:.3f}", flush=True)
    dt = time.time() - t0
    final_rmse = rollout_mse(model, val_bank, variant, cfg)
    final_loc = object_loc_acc(model, val_bank, ev, variant, cfg)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "variant": variant},
               os.path.join(C.CKPT_DIR, f"libero_rollout_{variant}.pt"))
    print(f"[{variant}] done {dt:.1f}s rollout_mse {final_rmse:.4f} loc {final_loc}", flush=True)
    return {"variant": variant, "n_params": n_params, "train_time_s": dt,
            "history": history, "final_val": {"rollout_mse": final_rmse, **final_loc}}


def main():
    cfg = L.LiberoConfig()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    variants = [only] if only else cfg.variants
    print("Loading LIBERO rollout banks ...", flush=True)
    bank = LiberoRolloutBank("train", cfg, cfg.device)
    val_bank = LiberoRolloutBank("val", cfg, cfg.device)
    ev = val_bank.multi_object_eval()
    print(f"object-swap eval examples: {ev['Z0'].shape[0]}", flush=True)

    records = {}
    for v in variants:
        print(f"\n==== LIBERO rollout training {v} ({C.VARIANT_TITLES[v]}) ====", flush=True)
        records[v] = train_variant(v, cfg, bank, val_bank, ev)
    suffix = f"_{only}" if only else ""
    with open(os.path.join(L.LIBERO_RESULTS, f"libero_rollout_records{suffix}.json"), "w") as f:
        json.dump(records, f, indent=2)
    print("Saved rollout records.", flush=True)


if __name__ == "__main__":
    main()
