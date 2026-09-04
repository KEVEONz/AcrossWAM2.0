"""Train the three targets on the instruction-controllable mosaic (Exp-2).

    CUDA_VISIBLE_DEVICES=0 python train_mosaic.py [variant]

Here language is *necessary*: only the instruction-named quadrant moves, so the
model must ground the text onto the correct quadrant to predict the future.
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
import rollout as R
from data_mosaic import MosaicBank
from model import SteerableLatentDynamicsPredictor

N_TOKENS = (2 * C.GRID) ** 2      # 784


def cosine_warmup(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * prog))


def quadrant_scores(m: torch.Tensor, g: int = C.GRID) -> torch.Tensor:
    """[B, (2g)^2] -> [B,4] mean magnitude per quadrant (slot order TL,TR,BL,BR)."""
    B = m.shape[0]
    m = m.view(B, 2 * g, 2 * g)
    qs = [m[:, R * g:(R + 1) * g, Cc * g:(Cc + 1) * g].mean(dim=(1, 2))
          for R in range(2) for Cc in range(2)]
    return torch.stack(qs, 1)


@torch.no_grad()
def taskrel(model, Z0, variant, cfg, tf, tm):
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(Z0, R.horizon_tensor(Z0, h), tf, tm)
    delta = (out - Z0) if variant == "direct" else out
    return delta.norm(dim=-1)


@torch.no_grad()
def evaluate(model, bank: MosaicBank, spec, variant, cfg):
    model.eval()
    B = spec["E"].shape[0]
    mse = loc_acc = follow_acc = 0.0
    for i in range(0, B, 512):
        sub = {k: v[i:i + 512] for k, v in spec.items()}
        Z0, Zt, h, tf, tm, k = bank.build(sub, variant, None, "matched")
        pred = R.predict(model, Z0, variant, h.to(cfg.device), tf, tm)
        mse += torch.nn.functional.mse_loss(pred, Zt).item() * Z0.shape[0]
        rel = taskrel(model, Z0, variant, cfg, tf, tm)
        loc_acc += (quadrant_scores(rel).argmax(1) == k).float().sum().item()
        # mismatched (in-scene) instruction -> does the predicted change follow it?
        _, _, _, tfx, tmx, _ = bank.build(sub, variant, None, "mismatched")
        relx = taskrel(model, Z0, variant, cfg, tfx, tmx)
        follow = ((k + 1) % 4)
        follow_acc += (quadrant_scores(relx).argmax(1) == follow).float().sum().item()
    return {"mse": mse / B, "loc_acc_matched": loc_acc / B,
            "follow_acc_mismatched": follow_acc / B}


def train_variant(variant, cfg, bank, val_bank, val_spec):
    C.set_seed(cfg.seed)
    device = cfg.device
    model = SteerableLatentDynamicsPredictor(cfg, num_tokens=N_TOKENS).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    steps = cfg.mosaic_train_steps
    total = cfg.epochs * steps
    warmup = int(cfg.warmup_frac * total)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = {"val": []}
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        ep_loss = 0.0
        for Z0, Zt, h, tf, tm, k in bank.iter_epoch(variant, cfg.batch_size, steps, cfg.seed + epoch):
            for g in opt.param_groups:
                g["lr"] = cosine_warmup(step, total, warmup, cfg.lr)
            loss = R.compute_loss(model, Z0, Zt, variant, h.to(device), tf, tm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); step += 1
        if (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
            val = evaluate(model, val_bank, val_spec, variant, cfg)
            val["epoch"] = epoch + 1
            history["val"].append(val)
            print(f"[{variant}] ep{epoch+1:3d} loss {ep_loss/steps:.4f} "
                  f"mse {val['mse']:.4f} loc_acc {val['loc_acc_matched']:.3f} "
                  f"follow {val['follow_acc_mismatched']:.3f}", flush=True)
    dt = time.time() - t0
    final = evaluate(model, val_bank, val_spec, variant, cfg)
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "variant": variant},
               os.path.join(C.CKPT_DIR, f"mosaic_{variant}.pt"))
    print(f"[{variant}] done {dt:.1f}s final {final}", flush=True)
    return {"variant": variant, "n_params": n_params, "train_time_s": dt,
            "history": history, "final_val": final,
            "gate_init": cfg.gate_init}


def main():
    cfg = C.ExpConfig()
    cfg.gate_init = cfg.mosaic_gate_init      # open the gate so text is used
    cfg.batch_size = 128                       # 784-token mosaics: keep activations modest
    only = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STEER_ONLY")
    variants = [only] if only else cfg.variants

    print("Loading mosaic banks ...", flush=True)
    bank = MosaicBank("train", cfg, cfg.device)
    val_bank = MosaicBank("val", cfg, cfg.device)
    val_spec = val_bank.fixed_val(cfg.mosaic_val_examples)
    print(f"train episodes={bank.n_ep} val episodes={val_bank.n_ep} tokens={N_TOKENS}", flush=True)

    records = {}
    for v in variants:
        print(f"\n==== mosaic training {v} ({C.VARIANT_TITLES[v]}) ====", flush=True)
        records[v] = train_variant(v, cfg, bank, val_bank, val_spec)
    suffix = f"_{only}" if only else ""
    out = os.path.join(C.RESULTS_DIR, f"mosaic_records{suffix}.json")
    with open(out, "w") as f:
        json.dump(records, f, indent=2)
    print("Saved ->", out, flush=True)


def merge_records():
    cfg = C.ExpConfig()
    merged = {}
    for v in cfg.variants:
        p = os.path.join(C.RESULTS_DIR, f"mosaic_records_{v}.json")
        if os.path.exists(p):
            with open(p) as f:
                merged.update(json.load(f))
    with open(os.path.join(C.RESULTS_DIR, "mosaic_records.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print("merged ->", list(merged.keys()))


if __name__ == "__main__":
    main()
