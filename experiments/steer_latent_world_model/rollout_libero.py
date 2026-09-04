"""Autoregressive rollout, horizon sweep and full prediction videos for the
LIBERO real-dynamics world model.

Outputs (results_libero/figures/):
  * rollout_full_<variant>.mp4      : real RGB | GT-decoded | predicted | |Delta| overlay,
                                      rolled out from frame 0 over the whole task.
  * rollout_horizons_<variant>.mp4  : same episode predicted with horizon 1/2/4/8/max.
  * rollout_swap.mp4                : one scene, two instructions -> two divergent rollouts.
  * horizon_sweep.png / .json       : rollout latent-MSE vs horizon.

    CUDA_VISIBLE_DEVICES=0 python rollout_libero.py [variant]   # default residual
"""

from __future__ import annotations

import json
import os
import sys

import imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

import common as C
import libero as L
import rollout as R
from data_libero_rollout import LiberoRolloutBank
from decoder import LatentDecoder
from model import SteerableLatentDynamicsPredictor

DEVICE = "cuda"
IMG = 224
HORIZONS = [1, 2, 4, 8]                      # + max_horizon added at runtime


def load_model(variant, cfg):
    ck = torch.load(os.path.join(C.CKPT_DIR, f"libero_rollout_{variant}.pt"),
                    map_location=DEVICE, weights_only=False)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def load_decoder():
    ck = torch.load(os.path.join(C.CKPT_DIR, "libero_decoder.pt"),
                    map_location=DEVICE, weights_only=False)
    d = LatentDecoder().to(DEVICE); d.load_state_dict(ck["model"]); d.eval()
    return d


@torch.no_grad()
def decode(dec, z):
    """z [B,196,768] -> uint8 [B,IMG,IMG,3]."""
    img = dec(z).clamp(0, 1).cpu().permute(0, 2, 3, 1).numpy()
    return (img * 255).astype(np.uint8)


def up_heat(vec196):
    t = torch.from_numpy(vec196.reshape(14, 14)).float()[None, None]
    h = F.interpolate(t, size=(IMG, IMG), mode="bilinear", align_corners=False)[0, 0].numpy()
    h = h - h.min()
    return h / (h.max() + 1e-9)


def overlay(rgb, heat01, alpha=0.5):
    cm = plt.get_cmap("jet")(heat01)[..., :3]
    return (rgb.astype(np.float32) / 255 * (1 - alpha) + cm * alpha).clip(0, 1)


@torch.no_grad()
def taskrel(model, z, variant, cfg, tf, tm):
    h = R.inference_horizon(variant, cfg.max_horizon)
    out = model(z, R.horizon_tensor(z, h), tf, tm)
    delta = (out - z) if variant == "direct" else out
    return delta.norm(dim=-1)          # [B,196]


# ---------------------------------------------------------------------------
def horizon_sweep(model, bank, dec, variant, cfg):
    """Rollout latent MSE vs GT trajectory for each horizon (single-obj eps)."""
    horizons = HORIZONS + [cfg.max_horizon]
    ids = bank.rollout_eval_episodes(single_only=True, max_examples=40)
    res = {}
    for h in horizons:
        tot, cnt = 0.0, 0
        for li in ids:
            gt = bank.episode_latents(li); S = gt.shape[0]
            if S <= h:
                continue
            oi = bank.ep_obj_of_step[li][0]
            tf, tm = bank.text_for([oi])
            n_iters = (S - 1) // h
            traj = R.autoregress(model, gt[:1], variant, h, tf, tm, n_iters)[0]  # [n+1,N,D]
            err = 0.0
            for k in range(1, traj.shape[0]):
                err += F.mse_loss(traj[k], gt[min(k * h, S - 1)]).item()
            tot += err / (traj.shape[0] - 1); cnt += 1
        res[str(h)] = tot / max(1, cnt)
        print(f"  horizon {h:2d}: rollout MSE {res[str(h)]:.4f} over {cnt} eps", flush=True)
    with open(os.path.join(L.LIBERO_RESULTS, f"horizon_sweep_{variant}.json"), "w") as f:
        json.dump(res, f, indent=2)
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [int(k) for k in res]; ys = [res[str(k)] for k in xs]
    ax.plot(xs, ys, "o-")
    ax.set_xlabel("inference horizon (latent steps, 1 step = 6 frames)")
    ax.set_ylabel("free-rollout latent MSE vs GT")
    ax.set_title(f"LIBERO {variant}: rollout error vs horizon")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    out = os.path.join(L.LIBERO_FIG, f"horizon_sweep_{variant}.png")
    plt.savefig(out, dpi=110); plt.close()
    print(f"saved {out}", flush=True)
    return res


def full_rollout_video(model, bank, dec, variant, cfg, li, rgb_fn):
    """real RGB | GT-decoded | predicted-decoded | |Delta| overlay, over the task."""
    gt = bank.episode_latents(li); S = gt.shape[0]
    oi = bank.ep_obj_of_step[li][0]
    obj = bank.objects[oi]
    tf, tm = bank.text_for([oi])
    # roll out at horizon 1 for the smoothest full-task video
    n_iters = S - 1
    traj = R.autoregress(model, gt[:1], variant, 1, tf, tm, n_iters)[0]     # [S,N,D]
    # real RGB (val has rgb)
    rgb = rgb_fn(li, S)
    gt_dec = decode(dec, gt)
    pr_dec = decode(dec, traj)
    frames = []
    for t in range(S):
        rel = taskrel(model, traj[t:t + 1], variant, cfg, tf, tm)[0].cpu().numpy()
        ov = overlay(pr_dec[t], up_heat(rel))
        real = rgb[t] if rgb is not None else np.zeros((IMG, IMG, 3), np.uint8)
        row = np.concatenate([
            _label(real, "real"),
            _label(gt_dec[t], "GT decode"),
            _label(pr_dec[t], "pred rollout"),
            _label((ov * 255).astype(np.uint8), "|dz| steer"),
        ], axis=1)
        frames.append(_title(row, f'"{obj}"  step {t}/{S-1}'))
    out = os.path.join(L.LIBERO_FIG, f"rollout_full_{variant}.mp4")
    imageio.mimsave(out, frames, fps=6)
    print(f"saved {out}", flush=True)


def horizon_video(model, bank, dec, variant, cfg, li, rgb_fn):
    """Same episode predicted with several horizons, side by side."""
    horizons = HORIZONS + [cfg.max_horizon]
    gt = bank.episode_latents(li); S = gt.shape[0]
    oi = bank.ep_obj_of_step[li][0]; obj = bank.objects[oi]
    tf, tm = bank.text_for([oi])
    rgb = rgb_fn(li, S)
    # for each horizon, produce a per-latent-step trajectory aligned to real steps
    per_h = {}
    for h in horizons:
        n_iters = (S - 1) // h
        traj = R.autoregress(model, gt[:1], variant, h, tf, tm, n_iters)[0]   # [n+1,N,D]
        aligned = torch.zeros((S, traj.shape[1], traj.shape[2]), device=traj.device)
        for t in range(S):
            aligned[t] = traj[min(t // h, traj.shape[0] - 1)]                 # hold last
        per_h[h] = decode(dec, aligned)
    gt_dec = decode(dec, gt)
    frames = []
    for t in range(S):
        cells = [_label(rgb[t] if rgb is not None else gt_dec[t], "real"),
                 _label(gt_dec[t], "GT")]
        for h in horizons:
            cells.append(_label(per_h[h][t], f"h={h}"))
        frames.append(_title(np.concatenate(cells, 1), f'"{obj}"  step {t}/{S-1}'))
    out = os.path.join(L.LIBERO_FIG, f"rollout_horizons_{variant}.mp4")
    imageio.mimsave(out, frames, fps=6)
    print(f"saved {out}", flush=True)


def swap_video(model, bank, dec, variant, cfg, rgb_fn):
    """One 2-object scene, two instructions -> two divergent rollouts (steering)."""
    # pick a 2-object val episode
    cand = [li for li, phs in enumerate(bank.ep_phases)
            if len(phs) >= 2 and phs[0]["obj_index"] != phs[1]["obj_index"]]
    if not cand:
        print("no 2-object episode for swap video"); return
    li = cand[0]
    gt = bank.episode_latents(li); S = gt.shape[0]
    oa = bank.ep_phases[li][0]["obj_index"]; ob = bank.ep_phases[li][1]["obj_index"]
    rgb = rgb_fn(li, S)
    n_iters = S - 1
    frames = []
    outs = {}
    for oi in (oa, ob):
        tf, tm = bank.text_for([oi])
        traj = R.autoregress(model, gt[:1], variant, 1, tf, tm, n_iters)[0]
        dec_traj = decode(dec, traj)
        rels = [taskrel(model, traj[t:t + 1], variant, cfg, tf, tm)[0].cpu().numpy()
                for t in range(S)]
        outs[oi] = (dec_traj, rels)
    for t in range(S):
        cells = [_label(rgb[t] if rgb is not None else decode(dec, gt[t:t+1])[0], "real")]
        for oi in (oa, ob):
            dec_traj, rels = outs[oi]
            ov = (overlay(dec_traj[t], up_heat(rels[t])) * 255).astype(np.uint8)
            cells.append(_label(ov, f'"{bank.objects[oi]}"'))
        frames.append(_title(np.concatenate(cells, 1), f"same scene, step {t}/{S-1}"))
    out = os.path.join(L.LIBERO_FIG, f"rollout_swap_{variant}.mp4")
    imageio.mimsave(out, frames, fps=6)
    print(f"saved {out}", flush=True)


# ---------------------------------------------------------------------------
def _rgb_for_val(li_record):
    rgb_dir = os.path.join(L.LIBERO_CACHE, "rgb")
    p = os.path.join(rgb_dir, li_record["rgb_file"])
    if not os.path.exists(p):
        return None
    arr = np.load(p)                                          # [S,256,256,3]
    t = torch.from_numpy(arr).float().permute(0, 3, 1, 2) / 255
    t = F.interpolate(t, size=(IMG, IMG), mode="bilinear", align_corners=False)
    return (t.permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)


def _label(img, text):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img.copy())
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, len(text) * 7 + 6, 16], fill=(0, 0, 0))
    d.text((3, 2), text, fill=(255, 255, 255))
    return np.array(im)


def _title(row, text):
    from PIL import Image, ImageDraw
    W = row.shape[1]
    bar = np.zeros((22, W, 3), np.uint8)
    im = Image.fromarray(bar); d = ImageDraw.Draw(im)
    d.text((6, 4), text, fill=(255, 255, 255))
    return np.concatenate([np.array(im), row], 0)


def main():
    variant = sys.argv[1] if len(sys.argv) > 1 else "residual"
    cfg = L.LiberoConfig()
    model = load_model(variant, cfg)
    dec = load_decoder()
    bank = LiberoRolloutBank("val", cfg, DEVICE)

    # attach real RGB loader using the manifest val order
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        man = json.load(f)
    val_recs = man["val"]
    rgb_cache = {}

    def episode_rgb(li, S):
        if li not in rgb_cache:
            rgb_cache[li] = _rgb_for_val(val_recs[li])
        r = rgb_cache[li]
        return r[:S] if r is not None else None

    print("== horizon sweep ==", flush=True)
    horizon_sweep(model, bank, dec, variant, cfg)

    # choose a clean single-object episode for the full/horizon videos
    single_ids = [li for li in range(len(bank.offset)) if bank.ep_single[li]
                  and bank.nsteps[li] >= 12]
    li = single_ids[0]
    print(f"== full rollout video (ep local {li}) ==", flush=True)
    full_rollout_video(model, bank, dec, variant, cfg, li, episode_rgb)
    print("== horizon comparison video ==", flush=True)
    horizon_video(model, bank, dec, variant, cfg, li, episode_rgb)
    print("== object-swap rollout video ==", flush=True)
    swap_video(model, bank, dec, variant, cfg, episode_rgb)
    print("done.", flush=True)


if __name__ == "__main__":
    main()
