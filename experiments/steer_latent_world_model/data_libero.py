"""LIBERO per-object phase bank.

A *sample* is one manipulation phase: a scene latent z_t (from the phase), a
future latent z_{t+h}, a horizon h, and the phase's single-object instruction
("pick up the {object}").  Because the same scene appears across episodes with
*different* objects moving, the instruction is necessary and object-specific.

Latents live in CPU RAM (GPU is shared); only per-batch slices are moved to GPU.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import common as C
import libero as L


class LiberoPhaseBank:
    def __init__(self, split: str, cfg: L.LiberoConfig, device: str = "cuda"):
        self.cfg = cfg
        self.device = device
        with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
            man = json.load(f)
        self.objects = man["objects"]
        recs = man[split]
        lat_dir = os.path.join(L.LIBERO_CACHE, "latents")

        # GPU-resident latent store: one big [M,196,768] tensor + per-episode offset
        arrays, self.offset, self.ep_phases = [], [], []
        self.samples = []      # (ep_local, start, end, obj_index)
        sample_masks = []      # [N,196] object-region indicator per sample
        off = 0
        NT = C.NUM_PATCH_TOKENS
        for r in recs:
            arr = np.load(os.path.join(lat_dir, r["latent_file"]))
            li = len(self.offset)
            self.offset.append(off)
            arrays.append(arr)
            off += arr.shape[0]
            # z0 is always the *episode start* (all objects present) so the SAME
            # scene frame gets paired with different objects -> text is required.
            s0 = min(int(ph0["start"]) for ph0 in r["phases"]) if r["phases"] else 0
            phdicts = []
            for ph in r["phases"]:
                s, e = int(ph["start"]), int(ph["end"])
                if e <= s:
                    continue
                region = np.asarray(ph["region"], dtype=np.int64)
                self.samples.append((li, s0, e, int(ph["obj_index"])))
                m = np.zeros(NT, np.float32); m[region] = 1.0
                sample_masks.append(m)
                phdicts.append({"obj_index": int(ph["obj_index"]), "start": s0, "end": e,
                                "region": region})
            self.ep_phases.append(phdicts)
        self.offset = np.asarray(self.offset, dtype=np.int64)
        self.Lt = torch.from_numpy(np.concatenate(arrays, 0)).to(device)   # fp16 [M,196,768]
        self.samples = np.array(self.samples, dtype=np.int64) if self.samples else np.zeros((0, 4), np.int64)
        self.sample_masks = (torch.from_numpy(np.stack(sample_masks, 0)).to(device)
                             if sample_masks else torch.zeros((0, NT), device=device))

        # text features on GPU (small)
        tf = np.load(os.path.join(L.LIBERO_CACHE, "text_feats.npy"))
        tm = np.load(os.path.join(L.LIBERO_CACHE, "text_masks.npy"))
        self.text_feats = torch.from_numpy(tf.astype(np.float32)).to(device)   # [O,Lt,D]
        self.text_masks = torch.from_numpy(tm).to(device)                      # [O,Lt] bool
        self.n_obj = self.text_feats.shape[0]
        print(f"[LiberoPhaseBank/{split}] episodes={len(self.offset)} "
              f"phase-samples={len(self.samples)} objects={self.n_obj}")

    # ------------------------------------------------------------------
    def _gather(self, ep_ids, steps):
        """Gather latents [B,196,768] float on device (GPU-indexed)."""
        g = torch.from_numpy((self.offset[ep_ids] + steps).astype(np.int64)).to(self.device)
        return self.Lt[g].float()

    def _gather_start(self, ep_locals, steps):
        """CPU fp32 gather of specific (ep_local, step) pairs, for eval sets."""
        g = torch.tensor([self.offset[li] + st for li, st in zip(ep_locals, steps)],
                         dtype=torch.long, device=self.device)
        return self.Lt[g].float().cpu()

    def iter_epoch(self, variant, batch, steps, seed):
        """Object-centric target: from the episode-start scene z0, advance ONLY
        the named object's region toward its manipulated (removed) state, the rest
        of the scene held fixed.  The same z0 is paired with different objects, so
        the object word is *necessary* to know which region should change.

        Horizon fraction frac=h/H interpolates the object region between z0 and
        its end state: residual (h~U{1..H}) sees the full displacement at h=H;
        flow/direct (h=1) see only frac=1/H -> weak, as intended."""
        rng = np.random.default_rng(seed)
        H = self.cfg.max_horizon
        N = len(self.samples)
        for _ in range(steps):
            sel = rng.integers(0, N, size=batch)
            li = self.samples[sel, 0]
            s = self.samples[sel, 1]
            e = self.samples[sel, 2]
            oi = self.samples[sel, 3]
            if variant == "residual":
                h = 1 + rng.integers(0, H, size=batch)          # {1..H}
            else:
                h = np.ones(batch, dtype=np.int64)
            frac = torch.from_numpy((h / H).astype(np.float32)).to(self.device)[:, None, None]
            z0 = self._gather(li, s)                             # episode-start scene
            zend = self._gather(li, e)                           # object manipulated/removed
            mask = self.sample_masks[torch.from_numpy(sel).to(self.device)][:, :, None]
            zt = z0 + frac * mask * (zend - z0)                  # only object region advances
            tf = self.text_feats[oi]
            tm = self.text_masks[oi]
            yield z0, zt, torch.from_numpy(h).to(self.device), tf, tm

    # ------------------------------------------------------------------
    def multi_object_eval(self, max_examples=1500):
        """Fixed eval set of *scene-start* frames from multi-object episodes.

        For each example: z0 = latent at phase-1 start (both objects present),
        objA = first-moved object (+ its region), objB = second-moved object
        (+ its region).  Used to test object-swap localisation on a real frame.
        """
        locs, starts, oa, ob, ra, rb = [], [], [], [], [], []
        for li, phs in enumerate(self.ep_phases):
            if len(phs) < 2:
                continue
            p1, p2 = phs[0], phs[1]
            if p1["obj_index"] == p2["obj_index"]:
                continue
            locs.append(li); starts.append(p1["start"])
            oa.append(p1["obj_index"]); ob.append(p2["obj_index"])
            ra.append(p1["region"]); rb.append(p2["region"])
        n = min(len(locs), max_examples)
        idx = np.random.default_rng(0).permutation(len(locs))[:n]
        Z0 = self._gather_start([locs[i] for i in idx], [starts[i] for i in idx])
        return {
            "Z0": Z0,                                             # CPU fp32 [n,196,768]
            "objA": np.array([oa[i] for i in idx]),
            "objB": np.array([ob[i] for i in idx]),
            "regA": [ra[i] for i in idx],
            "regB": [rb[i] for i in idx],
        }

    def single_object_eval(self, max_examples=1500):
        """Scene-start frames from *single-object* basket episodes.

        Each example: z0, the mover object + its region, and a random *different*
        object as the mismatched instruction.  Tests whether the matched object
        word lights the mover region more than a mismatched word does."""
        locs, starts, mover, reg, mism = [], [], [], [], []
        rng = np.random.default_rng(0)
        for li, phs in enumerate(self.ep_phases):
            if len(phs) != 1:
                continue
            p = phs[0]
            locs.append(li); starts.append(p["start"])
            mover.append(p["obj_index"]); reg.append(p["region"])
            other = rng.integers(0, self.n_obj)
            while other == p["obj_index"]:
                other = rng.integers(0, self.n_obj)
            mism.append(int(other))
        n = min(len(locs), max_examples)
        idx = rng.permutation(len(locs))[:n]
        Z0 = self._gather_start([locs[i] for i in idx], [starts[i] for i in idx])
        return {"Z0": Z0,
                "mover": np.array([mover[i] for i in idx]),
                "mismatch": np.array([mism[i] for i in idx]),
                "region": [reg[i] for i in idx]}

    def text_for(self, obj_indices):
        oi = torch.as_tensor(obj_indices, device=self.device)
        return self.text_feats[oi], self.text_masks[oi]
