"""LIBERO *real-dynamics* bank for autoregressive rollout + object steering.

Unlike ``LiberoPhaseBank`` (which builds a synthetic object-masked target so only
the named region moves), this bank supervises the **real** future latent
``z_{t+h}`` of the scene -- the arm, the grasped object, everything.  Rolling such
a model out from frame 0 reproduces a whole task video.

The catch (the user's observation): after the first few frames the task is
visually obvious (the arm is already on an object), so a real-dynamics model can
ignore the instruction.  We counter this by **oversampling early frames**: with
probability ``early_weight`` we draw ``t`` from the ambiguous pre-grasp window
(the first ``early_cut_frac`` of the episode), forcing the model to read the
prompt to know *which* object to go for.

Per-step object label: step ``t`` is labelled with the object of the first phase
whose window still lies ahead / contains ``t`` (i.e. the object being pursued),
so early frames carry the *first* target object -> language disambiguates order.
"""

from __future__ import annotations

import json
import os

import numpy as np
import torch

import common as C
import libero as L


class LiberoRolloutBank:
    def __init__(self, split: str, cfg: L.LiberoConfig, device: str = "cuda",
                 early_cut_frac: float = 0.3, early_weight: float = 0.9):
        self.cfg = cfg
        self.device = device
        self.early_cut_frac = early_cut_frac
        self.early_weight = early_weight
        with open(os.path.join(L.LIBERO_CACHE, "manifest.json")) as f:
            man = json.load(f)
        self.objects = man["objects"]
        recs = man[split]
        lat_dir = os.path.join(L.LIBERO_CACHE, "latents")

        arrays, self.offset, self.nsteps = [], [], []
        self.ep_obj_of_step = []     # per-episode [S] object index for each step
        self.ep_phases = []          # per-episode list of {obj_index,start,end,region}
        self.ep_single = []          # bool: single-object episode
        off = 0
        for r in recs:
            arr = np.load(os.path.join(lat_dir, r["latent_file"]))
            S = arr.shape[0]
            self.offset.append(off); self.nsteps.append(S); arrays.append(arr); off += S
            phs = sorted(r["phases"], key=lambda p: p["start"])
            obj_of = np.zeros(S, np.int64)
            for t in range(S):
                oi = phs[-1]["obj_index"] if phs else 0
                for ph in phs:
                    if t <= int(ph["end"]):
                        oi = int(ph["obj_index"]); break
                obj_of[t] = oi
            self.ep_obj_of_step.append(obj_of)
            self.ep_phases.append([{"obj_index": int(p["obj_index"]),
                                    "start": int(p["start"]), "end": int(p["end"]),
                                    "region": np.asarray(p["region"], np.int64)} for p in phs])
            self.ep_single.append(len(phs) == 1)

        self.offset = np.asarray(self.offset, np.int64)
        self.nsteps = np.asarray(self.nsteps, np.int64)
        self.Lt = torch.from_numpy(np.concatenate(arrays, 0)).to(device)   # fp16 [M,196,768]

        tf = np.load(os.path.join(L.LIBERO_CACHE, "text_feats.npy"))
        tm = np.load(os.path.join(L.LIBERO_CACHE, "text_masks.npy"))
        self.text_feats = torch.from_numpy(tf.astype(np.float32)).to(device)
        self.text_masks = torch.from_numpy(tm).to(device)
        self.n_obj = self.text_feats.shape[0]

        # flat list of (ep_local, step) start positions with an early/late tag
        self.early_pos, self.late_pos = [], []
        for li, S in enumerate(self.nsteps):
            cut = max(2, int(round(self.early_cut_frac * S)))
            for t in range(S - 1):
                (self.early_pos if t < cut else self.late_pos).append((li, t))
        self.early_pos = np.asarray(self.early_pos, np.int64)
        self.late_pos = np.asarray(self.late_pos, np.int64)
        print(f"[LiberoRolloutBank/{split}] episodes={len(self.offset)} "
              f"early-pos={len(self.early_pos)} late-pos={len(self.late_pos)} "
              f"single={int(np.sum(self.ep_single))} objects={self.n_obj}", flush=True)

    # ------------------------------------------------------------------
    def _gather_flat(self, flat_idx):
        return self.Lt[torch.from_numpy(flat_idx.astype(np.int64)).to(self.device)].float()

    def iter_epoch(self, variant, batch, steps, seed):
        rng = np.random.default_rng(seed)
        H = self.cfg.max_horizon
        for _ in range(steps):
            # early-frame oversampling (9:1 by default)
            use_early = rng.random(batch) < self.early_weight
            pos = np.empty((batch, 2), np.int64)
            ne = int(use_early.sum())
            if ne:
                pos[use_early] = self.early_pos[rng.integers(0, len(self.early_pos), ne)]
            nl = batch - ne
            if nl:
                src = self.late_pos if len(self.late_pos) else self.early_pos
                pos[~use_early] = src[rng.integers(0, len(src), nl)]
            li = pos[:, 0]; t = pos[:, 1]
            S = self.nsteps[li]
            if variant == "residual":
                h = 1 + rng.integers(0, H, size=batch)
            else:
                h = np.ones(batch, dtype=np.int64)
            t2 = np.minimum(t + h, S - 1)
            h_eff = (t2 - t).astype(np.int64)
            z0 = self._gather_flat(self.offset[li] + t)
            zt = self._gather_flat(self.offset[li] + t2)
            oi = np.array([self.ep_obj_of_step[li[b]][t[b]] for b in range(batch)])
            tf = self.text_feats[torch.from_numpy(oi).to(self.device)]
            tm = self.text_masks[torch.from_numpy(oi).to(self.device)]
            yield (z0, zt, torch.from_numpy(np.maximum(h_eff, 1)).to(self.device), tf, tm)

    # ------------------------------------------------------------------
    def text_for(self, obj_indices):
        oi = torch.as_tensor(obj_indices, device=self.device)
        return self.text_feats[oi], self.text_masks[oi]

    def episode_latents(self, li):
        """Full GT latent trajectory [S,196,768] (fp32, GPU) of episode local li."""
        o = int(self.offset[li]); S = int(self.nsteps[li])
        return self.Lt[o:o + S].float()

    def multi_object_eval(self, max_examples=1500):
        """Object-swap eval on real scene-start frames (2-object episodes)."""
        locs, oa, ob, ra, rb = [], [], [], [], []
        for li, phs in enumerate(self.ep_phases):
            if len(phs) < 2 or phs[0]["obj_index"] == phs[1]["obj_index"]:
                continue
            locs.append(li)
            oa.append(phs[0]["obj_index"]); ob.append(phs[1]["obj_index"])
            ra.append(phs[0]["region"]); rb.append(phs[1]["region"])
        n = min(len(locs), max_examples)
        idx = np.random.default_rng(0).permutation(len(locs))[:n]
        flat = np.array([self.offset[locs[i]] + 0 for i in idx])          # scene start (t=0)
        Z0 = self.Lt[torch.from_numpy(flat.astype(np.int64)).to(self.device)].float().cpu()
        return {"Z0": Z0,
                "objA": np.array([oa[i] for i in idx]),
                "objB": np.array([ob[i] for i in idx]),
                "regA": [ra[i] for i in idx],
                "regB": [rb[i] for i in idx]}

    def single_object_eval(self, max_examples=1500):
        """Matched vs mismatched instruction on single-object scenes (the fair
        real-dynamics grounding test): does naming the true target light its
        region more than naming a random other object?  Uses scene-start (t=0)."""
        locs, mover, reg, mism = [], [], [], []
        rng = np.random.default_rng(0)
        for li, phs in enumerate(self.ep_phases):
            if len(phs) != 1:
                continue
            p = phs[0]
            locs.append(li); mover.append(p["obj_index"]); reg.append(p["region"])
            other = int(rng.integers(0, self.n_obj))
            while other == p["obj_index"]:
                other = int(rng.integers(0, self.n_obj))
            mism.append(other)
        n = min(len(locs), max_examples)
        idx = rng.permutation(len(locs))[:n]
        flat = np.array([self.offset[locs[i]] + 0 for i in idx])
        Z0 = self.Lt[torch.from_numpy(flat.astype(np.int64)).to(self.device)].float().cpu()
        return {"Z0": Z0,
                "mover": np.array([mover[i] for i in idx]),
                "mismatch": np.array([mism[i] for i in idx]),
                "region": [reg[i] for i in idx]}

    def rollout_eval_episodes(self, single_only=True, max_examples=60):
        """Return local ids of episodes to roll out (single-object = clean demo)."""
        ids = [li for li in range(len(self.offset))
               if (self.ep_single[li] or not single_only)]
        rng = np.random.default_rng(1)
        rng.shuffle(ids)
        return ids[:max_examples]
