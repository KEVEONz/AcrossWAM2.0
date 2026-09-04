"""Train the three targets on LIBERO per-object phases (object-centric steering).

    CUDA_VISIBLE_DEVICES=0 python train_libero.py [variant]

Eval question: on a *real scene frame* containing two objects, does the
instruction's object word steer the predicted change |Δ̂| onto the correct
object's region?  (loc_acc: chance = 0.5)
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
from data_libero import LiberoPhaseBank
from model import SteerableLatentDynamicsPredictor


def cosine_warmup(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def taskrel(model, Z0, variant, cfg, tf, tm):
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(Z0, R.horizon_tensor(Z0, h), tf, tm)
    delta = (out - Z0) if variant == "direct" else out
    return delta.norm(dim=-1)          # [B,196]


def region_mean(rel, regions):
    """rel [B,196]; regions list of index arrays -> [B] mean over each region."""
    return torch.stack([rel[i, regions[i]].mean() for i in range(rel.shape[0])])


@torch.no_grad()
def object_loc_acc(model, bank, ev, variant, cfg, gate_factor=1.0):
    model.set_gate_factor(gate_factor)
    device = cfg.device
    Z0 = ev["Z0"]
    n = Z0.shape[0]
    accA = accB = swap = 0.0
    for i in range(0, n, 256):
        z = Z0[i:i + 256].to(device)
        oa = ev["objA"][i:i + 256]; ob = ev["objB"][i:i + 256]
        rA = [torch.as_tensor(r, device=device) for r in ev["regA"][i:i + 256]]
        rB = [torch.as_tensor(r, device=device) for r in ev["regB"][i:i + 256]]
        tfa, tma = bank.text_for(oa)
        tfb, tmb = bank.text_for(ob)
        relA = taskrel(model, z, variant, cfg, tfa, tma)     # instr = objA
        relB = taskrel(model, z, variant, cfg, tfb, tmb)     # instr = objB
        # under instr A: region A should be hotter than region B
        sAA = region_mean(relA, rA); sAB = region_mean(relA, rB)
        sBB = region_mean(relB, rB); sBA = region_mean(relB, rA)
        accA += (sAA > sAB).float().sum().item()
        accB += (sBB > sBA).float().sum().item()
        # swap consistency: switching A->B raises region B relative to A
        swap += (((sBB - sBA) - (sAB - sAA)) > 0).float().sum().item()
    model.set_gate_factor(1.0)
    return {"loc_acc": (accA + accB) / (2 * n), "loc_acc_A": accA / n,
            "loc_acc_B": accB / n, "swap_consistency": swap / n}


@torch.no_grad()
def phase_mse(model, bank, variant, cfg, n_batches=8):
    model.eval()
    tot = 0.0; cnt = 0
    for z0, zt, h, tf, tm in bank.iter_epoch(variant, 256, n_batches, seed=12345):
        pred = R.predict(model, z0, variant, h, tf, tm)
        tot += torch.nn.functional.mse_loss(pred, zt).item(); cnt += 1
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
            mse = phase_mse(model, val_bank, variant, cfg)
            loc = object_loc_acc(model, val_bank, ev, variant, cfg)
            rec = {"epoch": epoch + 1, "mse": mse, **loc}
            history["val"].append(rec)
            print(f"[{variant}] ep{epoch+1:3d} loss {ep_loss/steps:.4f} mse {mse:.4f} "
                  f"loc_acc {loc['loc_acc']:.3f} (A {loc['loc_acc_A']:.3f}/B {loc['loc_acc_B']:.3f}) "
                  f"swap {loc['swap_consistency']:.3f}", flush=True)
    dt = time.time() - t0
    final_mse = phase_mse(model, val_bank, variant, cfg)
    final_loc = object_loc_acc(model, val_bank, ev, variant, cfg)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "variant": variant},
               os.path.join(C.CKPT_DIR, f"libero_{variant}.pt"))
    print(f"[{variant}] done {dt:.1f}s final mse {final_mse:.4f} loc {final_loc}", flush=True)
    return {"variant": variant, "n_params": n_params, "train_time_s": dt,
            "history": history, "final_val": {"mse": final_mse, **final_loc}}


def main():
    cfg = L.LiberoConfig()
    only = sys.argv[1] if len(sys.argv) > 1 else None
    variants = [only] if only else cfg.variants
    print("Loading LIBERO banks ...", flush=True)
    bank = LiberoPhaseBank("train", cfg, cfg.device)
    val_bank = LiberoPhaseBank("val", cfg, cfg.device)
    ev = val_bank.multi_object_eval()
    print(f"object-swap eval examples: {ev['Z0'].shape[0]}", flush=True)

    records = {}
    for v in variants:
        print(f"\n==== LIBERO training {v} ({C.VARIANT_TITLES[v]}) ====", flush=True)
        records[v] = train_variant(v, cfg, bank, val_bank, ev)
    suffix = f"_{only}" if only else ""
    with open(os.path.join(L.LIBERO_RESULTS, f"libero_records{suffix}.json"), "w") as f:
        json.dump(records, f, indent=2)
    print("Saved records.", flush=True)


if __name__ == "__main__":
    main()
