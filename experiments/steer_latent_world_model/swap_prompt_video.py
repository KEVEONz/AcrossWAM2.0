"""Same scene, swap the object word -> different predicted future video.

Two models, two honest stories:

  * object-centric model (Part 1, libero_<v>.pt, loc_acc 0.96): for a FIXED scene
    z0 we sweep the horizon h (continuous) and decode z0 + model(z0,h,word).  With
    word="A" only object A advances toward its picked-up state; with word="B" only
    B advances.  -> the *named* object is the one that changes.  (mode=objcentric)

  * real-dynamics model (Part 2, libero_rollout_<v>.pt): free autoregressive
    rollout; the arm trajectory is physics-pinned, but the |dz| focus follows the
    word.  (mode=realdyn)

    CUDA_VISIBLE_DEVICES=0 python swap_prompt_video.py [objcentric|realdyn]
"""

from __future__ import annotations

import json
import os
import sys

import imageio
import numpy as np
import torch

import common as C
import libero as L
import rollout as R
from data_libero_rollout import LiberoRolloutBank
from decoder import LatentDecoder
from model import SteerableLatentDynamicsPredictor
from rollout_libero import decode, up_heat, overlay, _label, _title, _rgb_for_val

DEVICE = "cuda"


def load(ckpt, cfg):
    ck = torch.load(os.path.join(C.CKPT_DIR, ckpt), map_location=DEVICE, weights_only=False)
    m = SteerableLatentDynamicsPredictor(cfg, num_tokens=C.NUM_PATCH_TOKENS).to(DEVICE)
    m.load_state_dict(ck["model"]); m.eval()
    return m


def load_decoder():
    ck = torch.load(os.path.join(C.CKPT_DIR, "libero_decoder.pt"), map_location=DEVICE, weights_only=False)
    d = LatentDecoder().to(DEVICE); d.load_state_dict(ck["model"]); d.eval()
    return d


def region_box(img, region, color=(60, 255, 60)):
    """Box around the region's *main cluster* (median-trimmed to drop arm/outlier
    patches), so the marker sits on the object, not on empty table."""
    from PIL import Image, ImageDraw
    ys, xs = np.divmod(np.asarray(region), 14)
    my, mx = np.median(ys), np.median(xs)
    keep = (np.abs(ys - my) <= 2) & (np.abs(xs - mx) <= 2)
    ys, xs = ys[keep], xs[keep]
    s = 224 / 14
    x0, y0 = int(xs.min() * s), int(ys.min() * s)
    x1, y1 = int((xs.max() + 1) * s), int((ys.max() + 1) * s)
    im = Image.fromarray(img.copy()); d = ImageDraw.Draw(im)
    d.rectangle([x0, y0, x1, y1], outline=color, width=3)
    return np.array(im)


def norm01(x, plo=2, phi=99):
    lo, hi = np.percentile(x, plo), np.percentile(x, phi)
    return np.zeros_like(x) if hi - lo < 1e-8 else np.clip((x - lo) / (hi - lo), 0, 1)


def _centroid(region):
    ys, xs = np.divmod(np.asarray(region), 14)
    return np.array([ys.mean(), xs.mean()]), ys, xs


def candidate_scenes(bank):
    """2-object val scenes with compact, lower-table, horizontally separated
    regions (so a swap could be visible and is not on the arm)."""
    out = []
    for li, phs in enumerate(bank.ep_phases):
        if len(phs) < 2 or phs[0]["obj_index"] == phs[1]["obj_index"]:
            continue
        rA, rB = phs[0]["region"], phs[1]["region"]
        if len(rA) > 18 or len(rB) > 18:
            continue
        ca, ya, xa = _centroid(rA); cb, yb, xb = _centroid(rB)
        if ca[0] < 5 or cb[0] < 5 or abs(ca[1] - cb[1]) < 3:
            continue
        if ya.std() > 3 or yb.std() > 3 or xa.std() > 3 or xb.std() > 3:
            continue
        out.append(li)
    return out


@torch.no_grad()
def rmean(rel, region):
    return float(rel[0, np.asarray(region)].mean().item())


@torch.no_grad()
def pick_best_swap_scene(model, bank, cfg):
    """Among geometric candidates, pick the scene where the model *actually*
    separates A vs B best (word A hotter on regA, word B hotter on regB)."""
    cand = candidate_scenes(bank)
    best, bestscore = None, -1e9
    H = cfg.max_horizon
    for li in cand:
        phs = bank.ep_phases[li]
        oa, ob = phs[0]["obj_index"], phs[1]["obj_index"]
        rA, rB = phs[0]["region"], phs[1]["region"]
        z0 = bank.episode_latents(li)[:1]
        ht = torch.full((1,), float(H), device=DEVICE)
        relA = model(z0, ht, *bank.text_for([oa])).norm(dim=-1).cpu().numpy()
        relB = model(z0, ht, *bank.text_for([ob])).norm(dim=-1).cpu().numpy()
        score = (rmean(relA, rA) - rmean(relA, rB)) + (rmean(relB, rB) - rmean(relB, rA))
        if score > bestscore:
            bestscore, best = score, li
    print(f"picked scene {best} (separation score {bestscore:.3f}) from {len(cand)} candidates",
          flush=True)
    return best


@torch.no_grad()
def objcentric_video(cfg):
    m = load("libero_residual.pt", cfg)
    dec = load_decoder()
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        val_recs = json.load(f)["val"]
    li = pick_best_swap_scene(m, bank, cfg)
    phs = bank.ep_phases[li]
    oa, ob = phs[0]["obj_index"], phs[1]["obj_index"]
    rA, rB = phs[0]["region"], phs[1]["region"]
    z0 = bank.episode_latents(li)[:1]
    rgb = _rgb_for_val(val_recs[li]); base = rgb[0] if rgb is not None else decode(dec, z0)[0]
    H = cfg.max_horizon
    hs = np.linspace(0.0, H, 90)                          # continuous horizon sweep
    print(f"scene {li}: A='{bank.objects[oa]}' B='{bank.objects[ob]}'", flush=True)

    def up_full(vec):
        import torch.nn.functional as F
        t = torch.from_numpy(vec.reshape(14, 14)).float()[None, None]
        return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()

    frames = []
    for h in hs:
        cells = [_label(region_box(region_box(base, rA, (60, 255, 60)), rB, (60, 200, 255)),
                        "scene  A=green B=cyan")]
        for (oi, reg, col) in ((oa, rA, (60, 255, 60)), (ob, rB, (60, 200, 255))):
            tf, tm = bank.text_for([oi])
            ht = torch.full((1,), float(h), device=DEVICE)
            delta = m(z0, ht, tf, tm)                     # residual output
            img = decode(dec, z0 + delta)[0]
            rel = delta.norm(dim=-1)[0].cpu().numpy()
            heat = norm01(up_full(rel))
            ov = (overlay(img, heat) * 255).astype(np.uint8)
            cells.append(_label(region_box(ov, reg, col), f'word="{bank.objects[oi]}"'))
        frames.append(_title(np.concatenate(cells, 1), f"same scene  horizon={h:4.1f}/{H}"))
    frames = frames + frames[::-1]                        # ping-pong
    out = os.path.join(L.LIBERO_FIG, "swap_prompt_objcentric.mp4")
    imageio.mimsave(out, frames, fps=20)
    print(f"saved {out}  ({len(frames)} frames)", flush=True)


@torch.no_grad()
def objcentric_cycle_video(cfg):
    """Single-panel SteerViT-style demo: one fixed scene, the object word cycles,
    the predicted target |dz| (and decoded future) jumps to the named object."""
    from PIL import Image, ImageDraw
    m = load("libero_residual.pt", cfg)
    dec = load_decoder()
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        val_recs = json.load(f)["val"]
    li = pick_best_swap_scene(m, bank, cfg)
    phs = bank.ep_phases[li]
    oa, ob = phs[0]["obj_index"], phs[1]["obj_index"]
    rA, rB = phs[0]["region"], phs[1]["region"]
    z0 = bank.episode_latents(li)[:1]
    rgb = _rgb_for_val(val_recs[li]); base = rgb[0] if rgb is not None else decode(dec, z0)[0]
    H = cfg.max_horizon
    print(f"scene {li}: cycling A='{bank.objects[oa]}' B='{bank.objects[ob]}'", flush=True)

    def up_full(vec):
        import torch.nn.functional as F
        t = torch.from_numpy(vec.reshape(14, 14)).float()[None, None]
        return F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)[0, 0].numpy()

    def panel(oi, reg, col, h):
        tf, tm = bank.text_for([oi])
        delta = m(z0, torch.full((1,), float(h), device=DEVICE), tf, tm)
        img = decode(dec, z0 + delta)[0]
        heat = norm01(up_full(delta.norm(dim=-1)[0].cpu().numpy()))
        ov = (overlay(img, heat) * 255).astype(np.uint8)
        ov = region_box(ov, reg, col)
        big = np.array(Image.fromarray(ov).resize((448, 448), Image.BICUBIC))
        im = Image.fromarray(big); d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 448, 34], fill=(0, 0, 0))
        d.text((10, 8), f'instruction:  "pick up the {bank.objects[oi]}"', fill=(120, 255, 120))
        return np.array(im)

    frames = []
    for _ in range(2):                                    # two full A->B cycles
        for oi, reg, col in ((oa, rA, (80, 255, 80)), (ob, rB, (80, 200, 255))):
            for h in np.linspace(0.0, H, 34):             # object progressively advances
                frames.append(panel(oi, reg, col, h))
            for _ in range(10):                           # hold at full horizon
                frames.append(panel(oi, reg, col, H))
    out = os.path.join(L.LIBERO_FIG, "swap_prompt_cycle.mp4")
    imageio.mimsave(out, frames, fps=20)
    print(f"saved {out}  ({len(frames)} frames, {len(frames)/20:.1f}s)", flush=True)


@torch.no_grad()
def realdyn_video(cfg):
    m = load("libero_rollout_residual.pt", cfg)
    m.set_gate_factor(3.0)                                # amplify language at inference
    dec = load_decoder()
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
        val_recs = json.load(f)["val"]
    li = pick_scene(bank)
    phs = bank.ep_phases[li]
    oa, ob = phs[0]["obj_index"], phs[1]["obj_index"]
    rA, rB = phs[0]["region"], phs[1]["region"]
    gt = bank.episode_latents(li); S = gt.shape[0]; z0 = gt[:1]
    rgb = _rgb_for_val(val_recs[li]); rgb = rgb[:S] if rgb is not None else None
    outs = {}
    for oi in (oa, ob):
        tf, tm = bank.text_for([oi])
        traj = R.autoregress(m, z0, "residual", 1, tf, tm, S - 1)[0]
        outs[oi] = (decode(dec, traj),
                    [m(traj[t:t+1], torch.full((1,), float(cfg.max_horizon), device=DEVICE), tf, tm)
                     .norm(dim=-1)[0].cpu().numpy() for t in range(S)])
    frames = []
    for t in range(S):
        cells = [_label(rgb[t] if rgb is not None else decode(dec, gt[t:t+1])[0], "real")]
        for oi, reg, col in ((oa, rA, (60, 255, 60)), (ob, rB, (60, 200, 255))):
            d, rels = outs[oi]
            ov = (overlay(d[t], up_heat(rels[t])) * 255).astype(np.uint8)
            cells.append(_label(region_box(ov, reg, col), f'word="{bank.objects[oi]}"'))
        frames.append(_title(np.concatenate(cells, 1), f"real-dyn rollout  step {t}/{S-1}"))
    out = os.path.join(L.LIBERO_FIG, "swap_prompt_realdyn.mp4")
    imageio.mimsave(out, frames, fps=6)
    print(f"saved {out}", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "objcentric"
    cfg = L.LiberoConfig()
    if mode == "objcentric":
        objcentric_video(cfg)
    elif mode == "cycle":
        objcentric_cycle_video(cfg)
    else:
        realdyn_video(cfg)


if __name__ == "__main__":
    main()
