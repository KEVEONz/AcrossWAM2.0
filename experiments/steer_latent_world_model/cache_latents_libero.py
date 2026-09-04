"""Cache DINOv3 latents + per-object *phase* segmentation for LIBERO.

For every selected episode we:
  * encode agentview frames (stride) into frozen DINOv3 patch latents,
  * split the episode into per-object manipulation phases using the gripper
    signal (a grasp = a contiguous 'gripper-closed' run),
  * for each phase record its object word, its step window [start,end], and a
    ground-truth object region (top-k patches of the real latent change from the
    phase start to the grasp, i.e. where that object sits / is lifted),
  * cache RGB for the val split (for SteerViT-style figures).

Run once:
    CUDA_VISIBLE_DEVICES=0 python cache_latents_libero.py
"""

from __future__ import annotations

import json
import os
from collections import defaultdict

import common as C          # import first (offline HF env) then transformers
import libero as L

import imageio
import numpy as np
import pandas as pd
import torch
from transformers import AutoModel

from text_encoder import FrozenTextEncoder


# ---------------------------------------------------------------------------
def load_meta():
    ep = pd.read_parquet(os.path.join(L.LIBERO_ROOT, "meta/episodes/chunk-000/file-000.parquet"))
    data = pd.read_parquet(os.path.join(L.LIBERO_ROOT, "data/chunk-000/file-000.parquet"),
                           columns=["observation.state", "episode_index", "frame_index"])
    return ep, data


def video_path(chunk_index, file_index):
    return os.path.join(L.LIBERO_ROOT, "videos", L.LIBERO_CAMERA,
                        f"chunk-{int(chunk_index):03d}", f"file-{int(file_index):03d}.mp4")


def grasp_runs(grip: np.ndarray):
    """Contiguous runs where the gripper is 'closed' (normalised value > 0.5)."""
    if grip.max() - grip.min() < 1e-5:
        return []
    g = (grip - grip.min()) / (grip.max() - grip.min())
    closed = g > 0.5
    runs, i, n = [], 0, len(closed)
    while i < n:
        if closed[i]:
            j = i
            while j < n and closed[j]:
                j += 1
            runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return runs


def phase_windows(grip: np.ndarray, count: int, K: int):
    """Return K (frame_start, frame_end, grasp_center) windows, one per object."""
    runs = grasp_runs(grip[:count])
    if len(runs) >= K:
        runs = sorted(sorted(runs, key=lambda r: r[1] - r[0], reverse=True)[:K])
        wins, prev_end = [], 0
        for (s, e) in runs:
            wins.append((prev_end, e, (s + e) // 2))
            prev_end = e
        wins[-1] = (wins[-1][0], count - 1, wins[-1][2])   # last phase runs to the end
        return wins
    # fallback: even temporal split
    bounds = np.linspace(0, count - 1, K + 1).astype(int)
    return [(int(bounds[p]), int(bounds[p + 1]), int((bounds[p] + bounds[p + 1]) // 2))
            for p in range(K)]


@torch.no_grad()
def encode_frames(model, frames_uint8, device, bs=64):
    x = C.imagenet_normalise(frames_uint8)
    outs = []
    for i in range(0, x.shape[0], bs):
        hs = model(pixel_values=x[i:i + bs].to(device)).last_hidden_state
        outs.append(hs[:, C.NUM_PREFIX_TOKENS:, :].float().cpu().half())
    return torch.cat(outs, 0).numpy()


def region_topk(lat, s0, s1, topk):
    """Top-k patch indices of |z_{s1} - z_{s0}| (object location / motion)."""
    d = np.linalg.norm(lat[s1].astype(np.float32) - lat[s0].astype(np.float32), axis=-1)  # [196]
    return np.argsort(-d)[:topk].astype(np.int32)


def main():
    C.set_seed(0)
    cfg = L.LiberoConfig()
    device = cfg.device
    ep_meta, data = load_meta()
    ep_meta = ep_meta.copy()
    ep_meta["task"] = ep_meta["tasks"].apply(lambda x: str(np.asarray(x).reshape(-1)[0]))
    # per-episode gripper (dim 7 of state)
    grip_by_ep = {}
    for ep_idx, sub in data.groupby("episode_index"):
        st = np.stack(sub.sort_values("frame_index")["observation.state"].values)
        grip_by_ep[int(ep_idx)] = st[:, 7].astype(np.float32)

    # ---- select episodes: the grocery-basket scene family, grouped by task ----
    selected = []   # (ep_idx, is_val)
    basket_tasks = sorted(t for t in ep_meta["task"].unique() if L.is_basket_task(t))
    for t in basket_tasks:
        eps = ep_meta[ep_meta["task"] == t].sort_values("episode_index")["episode_index"].tolist()
        n_va = cfg.per_task_val
        for e in eps[:-n_va] if len(eps) > n_va else []:
            selected.append((int(e), False))
        for e in eps[-n_va:]:
            selected.append((int(e), True))
        print(f"  task ({len(eps)}) objs={L.parse_objects(t)} | {t[:55]}")
    val_set = {e for e, v in selected if v}
    print(f"selected {len(selected)} episodes across {len(basket_tasks)} basket tasks "
          f"(val {len(val_set)})")

    lat_dir = os.path.join(L.LIBERO_CACHE, "latents")
    rgb_dir = os.path.join(L.LIBERO_CACHE, "rgb")
    os.makedirs(lat_dir, exist_ok=True)
    os.makedirs(rgb_dir, exist_ok=True)

    model = None

    def get_model():
        nonlocal model
        if model is None:
            print("Loading frozen DINOv3 ...")
            model = AutoModel.from_pretrained(C.DINOV3_PATH, dtype=torch.float32).eval().to(device)
            for p in model.parameters():
                p.requires_grad = False
        return model

    vf = f"videos/{L.LIBERO_CAMERA}/file_index"
    vc = f"videos/{L.LIBERO_CAMERA}/chunk_index"
    fts = f"videos/{L.LIBERO_CAMERA}/from_timestamp"

    by_file = defaultdict(list)
    for ep_idx, is_val in selected:
        row = ep_meta[ep_meta["episode_index"] == ep_idx].iloc[0]
        by_file[(int(row[vc]), int(row[vf]))].append((ep_idx, is_val))

    entries = {}
    for (chunk_index, file_index), eps in sorted(by_file.items()):
        path = video_path(chunk_index, file_index)
        reader = None
        for ep_idx, is_val in eps:
            row = ep_meta[ep_meta["episode_index"] == ep_idx].iloc[0]
            start = int(round(float(row[fts]) * L.LIBERO_FPS))
            length = int(row["length"])
            count = min(length, cfg.max_frames_per_episode)
            task = str(np.asarray(row["tasks"]).reshape(-1)[0])
            objs = L.parse_objects(task)
            if not objs:
                continue

            lat_path = os.path.join(lat_dir, f"ep{ep_idx:05d}.npy")
            rgb_path = os.path.join(rgb_dir, f"ep{ep_idx:05d}.npy")
            need_lat = not os.path.exists(lat_path)
            need_rgb = is_val and not os.path.exists(rgb_path)
            if need_lat or need_rgb:
                if reader is None:
                    reader = imageio.get_reader(path, "ffmpeg")
                frames = []
                for k in range(count):
                    try:
                        frames.append(reader.get_data(start + k))
                    except (IndexError, RuntimeError):
                        break
                frames = np.stack(frames, 0)
                count = frames.shape[0]
                # subsample to steps
                step_idx = np.arange(0, count, cfg.frame_stride)
                if need_lat:
                    lat = encode_frames(get_model(), frames[step_idx], device)
                    np.save(lat_path, lat)
                if need_rgb:
                    np.save(rgb_path, frames[step_idx])

            lat = np.load(lat_path, mmap_mode="r")
            S = int(lat.shape[0])
            if S < 4:
                continue
            grip = grip_by_ep.get(ep_idx, np.zeros(count))
            wins = phase_windows(grip, min(count, len(grip)), len(objs))

            lat_full = np.load(lat_path)
            phases = []
            for p, (fs, fe, fc) in enumerate(wins):
                s0 = min(fs // cfg.frame_stride, S - 2)
                s1 = min(max(fe // cfg.frame_stride, s0 + 1), S - 1)
                sc = min(max(fc // cfg.frame_stride, s0 + 1), s1)
                region = region_topk(lat_full, s0, sc, cfg.region_topk)
                phases.append({"obj": objs[p], "start": int(s0), "end": int(s1),
                               "region": region.tolist()})
            entry = {"episode_index": ep_idx, "task": task,
                     "num_steps": S, "latent_file": f"ep{ep_idx:05d}.npy", "phases": phases}
            if is_val:
                entry["rgb_file"] = f"ep{ep_idx:05d}.npy"
            entries[ep_idx] = entry
            print(f"  ep{ep_idx} S={S} objs={objs}")
        if reader is not None:
            reader.close()

    # ---- text features: one single-object instruction per object word ----
    print("Encoding single-object instructions ...")
    txt = FrozenTextEncoder(device=device)
    obj_table = L.OBJECT_CANON
    instructions = [L.single_object_instruction(o) for o in obj_table]
    feats, masks = txt.encode(instructions)
    np.save(os.path.join(L.LIBERO_CACHE, "text_feats.npy"), feats.numpy().astype(np.float16))
    np.save(os.path.join(L.LIBERO_CACHE, "text_masks.npy"), masks.numpy())
    with open(os.path.join(L.LIBERO_CACHE, "text_table.json"), "w") as f:
        json.dump({"objects": obj_table, "instructions": instructions}, f, indent=2)
    obj2idx = {o: i for i, o in enumerate(obj_table)}
    for e in entries:
        for ph in entries[e]["phases"]:
            ph["obj_index"] = obj2idx[ph["obj"]]

    manifest = {"train": [], "val": [], "objects": obj_table, "config": cfg.__dict__.copy()}
    for e in sorted(entries):
        manifest["val" if "rgb_file" in entries[e] else "train"].append(entries[e])
    with open(os.path.join(L.LIBERO_CACHE, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done. train={len(manifest['train'])} val={len(manifest['val'])} "
          f"objects={len(obj_table)} -> {L.LIBERO_CACHE}")


if __name__ == "__main__":
    main()
