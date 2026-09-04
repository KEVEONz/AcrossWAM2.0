"""Train the three prediction-target variants of the steerable latent world model
with an identical architecture, seed and optimiser.

    CUDA_VISIBLE_DEVICES=0 python train.py

Targets (see rollout.py): direct / flow / residual (ours).  All three are
instruction-conditioned through the SteerViT-style gated cross-attention.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time

import torch

import common as C
import rollout as R
from data import LatentBank
from model import SteerableLatentDynamicsPredictor


def cosine_warmup(step, total, warmup, base_lr):
    if step < warmup:
        return base_lr * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    return 0.5 * base_lr * (1 + math.cos(math.pi * prog))


@torch.no_grad()
def evaluate(model, bank: LatentBank, variant, cfg, device) -> dict:
    model.eval()
    n = mse1 = cos1 = mseH = cosH = 0.0
    s = cfg.frame_stride
    H = cfg.max_horizon
    anchors = bank.anchors_horizon
    for i in range(0, len(anchors), 512):
        a = anchors[i:i + 512]
        z0 = bank.gather(a, device)
        z1 = bank.gather(a + s, device)
        zH = bank.gather(a + H * s, device)
        tf, tm = bank.gather_text(a, device)
        b = z0.shape[0]
        p1 = R.predict(model, z0, variant, 1, tf, tm)
        mse1 += torch.nn.functional.mse_loss(p1, z1).item() * b
        cos1 += R.token_cosine(p1, z1).item() * b
        pH = R.predict(model, z0, variant, H if variant == "residual" else 1, tf, tm)
        mseH += torch.nn.functional.mse_loss(pH, zH).item() * b
        cosH += R.token_cosine(pH, zH).item() * b
        n += b
    return {"mse_1step": mse1 / n, "cos_1step": cos1 / n,
            "mse_Hstep": mseH / n, "cos_Hstep": cosH / n}


def train_variant(variant, cfg, train_bank, val_bank) -> dict:
    C.set_seed(cfg.seed)
    device = cfg.device
    model = SteerableLatentDynamicsPredictor(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    n_anchors = len(train_bank.anchors_horizon if variant == "residual"
                    else train_bank.anchors_single)
    steps_per_epoch = max(1, n_anchors // cfg.batch_size)
    total_steps = cfg.epochs * steps_per_epoch
    warmup = int(cfg.warmup_frac * total_steps)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    history = {"train_loss": [], "val": []}
    step = 0
    t0 = time.time()
    for epoch in range(cfg.epochs):
        model.train()
        ep_loss, nb = 0.0, 0
        for a, fut, h in train_bank.iter_batches(variant, cfg.batch_size, True, seed=cfg.seed + epoch):
            z0 = train_bank.gather(a, device)
            zt = train_bank.gather(fut, device)
            tf, tm = train_bank.gather_text(a, device)
            for g in opt.param_groups:
                g["lr"] = cosine_warmup(step, total_steps, warmup, cfg.lr)
            loss = R.compute_loss(model, z0, zt, variant, h, tf, tm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            ep_loss += loss.item(); nb += 1; step += 1
        history["train_loss"].append(ep_loss / max(1, nb))
        if (epoch + 1) % 5 == 0 or epoch == cfg.epochs - 1:
            val = evaluate(model, val_bank, variant, cfg, device)
            val["epoch"] = epoch + 1
            history["val"].append(val)
            print(f"[{variant}] ep{epoch+1:3d} loss {ep_loss/max(1,nb):.4f} "
                  f"mse1 {val['mse_1step']:.4f} cos1 {val['cos_1step']:.4f} "
                  f"mseH {val['mse_Hstep']:.4f} cosH {val['cos_Hstep']:.4f}")
    dt = time.time() - t0
    final_val = evaluate(model, val_bank, variant, cfg, device)
    print(f"[{variant}] done in {dt:.1f}s  final {final_val}")

    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__, "variant": variant},
               os.path.join(C.CKPT_DIR, f"{variant}.pt"))
    return {"variant": variant, "n_params": n_params, "train_time_s": dt,
            "history": history, "final_val": final_val}


def main() -> None:
    cfg = C.ExpConfig()
    # optional single-variant mode (for parallel training): `python train.py residual`
    only = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("STEER_ONLY")
    variants = [only] if only else cfg.variants

    print("Loading latent banks ...")
    train_bank = LatentBank("train", cfg.frame_stride, cfg.max_horizon, cfg.device)
    val_bank = LatentBank("val", cfg.frame_stride, cfg.max_horizon, cfg.device)
    print(f"train anchors: single={len(train_bank.anchors_single)} "
          f"horizon={len(train_bank.anchors_horizon)}  "
          f"val horizon={len(val_bank.anchors_horizon)}  "
          f"unique instructions (train)={len(set(train_bank.ep_text_idx))}")

    records = {}
    for variant in variants:
        print(f"\n==== training {variant} ({C.VARIANT_TITLES[variant]}) ====")
        records[variant] = train_variant(variant, cfg, train_bank, val_bank)

    suffix = f"_{only}" if only else ""
    out = os.path.join(C.RESULTS_DIR, f"train_records{suffix}.json")
    with open(out, "w") as f:
        json.dump(records, f, indent=2)
    print("\nSaved ->", out)


def merge_records() -> None:
    """Combine per-variant record files into train_records.json."""
    cfg = C.ExpConfig()
    merged = {}
    for v in cfg.variants:
        p = os.path.join(C.RESULTS_DIR, f"train_records_{v}.json")
        if os.path.exists(p):
            with open(p) as f:
                merged.update(json.load(f))
    with open(os.path.join(C.RESULTS_DIR, "train_records.json"), "w") as f:
        json.dump(merged, f, indent=2)
    print("merged ->", os.path.join(C.RESULTS_DIR, "train_records.json"), list(merged.keys()))


if __name__ == "__main__":
    main()
