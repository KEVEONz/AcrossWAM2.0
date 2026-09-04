"""Probe: does swapping the object word actually redirect the *rollout* (not just
the first-frame |dz|)?  Measure, over 2-object val scenes, the accumulated
predicted latent change in region A vs region B under prompt=A vs prompt=B, at
several inference gate factors.

steer_score(prompt, region) = mean_t || traj_prompt[t] - z0 ||_region

Rollout is steerable if  S(A,regA)-S(A,regB) > 0  and  S(B,regB)-S(B,regA) > 0.
"""

from __future__ import annotations

import numpy as np
import torch

import common as C
import libero as L
import rollout as R
from data_libero_rollout import LiberoRolloutBank
from rollout_libero import load_model

DEVICE = "cuda"


def region_change(traj, z0, region):
    """mean over steps of ||traj[t]-z0|| averaged over region patches."""
    reg = torch.as_tensor(region, device=traj.device)
    d = (traj - z0[None]).norm(dim=-1)          # [T,196]
    return d[:, reg].mean().item()


def main():
    cfg = L.LiberoConfig()
    model = load_model("residual", cfg)
    bank = LiberoRolloutBank("val", cfg, DEVICE)
    cand = [li for li, phs in enumerate(bank.ep_phases)
            if len(phs) >= 2 and phs[0]["obj_index"] != phs[1]["obj_index"]]
    print(f"{len(cand)} two-object scenes", flush=True)

    for gf in (1.0, 2.0, 3.0, 5.0):
        model.set_gate_factor(gf)
        accA = accB = 0.0; gapA = gapB = 0.0
        for li in cand:
            phs = bank.ep_phases[li]
            oa, ob = phs[0]["obj_index"], phs[1]["obj_index"]
            rA, rB = phs[0]["region"], phs[1]["region"]
            gt = bank.episode_latents(li); S = gt.shape[0]; z0 = gt[:1]
            tfa, tma = bank.text_for([oa]); tfb, tmb = bank.text_for([ob])
            trajA = R.autoregress(model, z0, "residual", 1, tfa, tma, S - 1)[0]
            trajB = R.autoregress(model, z0, "residual", 1, tfb, tmb, S - 1)[0]
            # under prompt A: change in regA vs regB
            sAA = region_change(trajA, z0[0], rA); sAB = region_change(trajA, z0[0], rB)
            sBB = region_change(trajB, z0[0], rB); sBA = region_change(trajB, z0[0], rA)
            accA += (sAA > sAB); accB += (sBB > sBA)
            gapA += (sAA - sAB); gapB += (sBB - sBA)
        n = len(cand)
        model.set_gate_factor(1.0)
        print(f"gate x{gf:>3}:  promptA->regA>regB {accA/n:.2f} (gap {gapA/n:+.3f}) | "
              f"promptB->regB>regA {accB/n:.2f} (gap {gapB/n:+.3f})", flush=True)


if __name__ == "__main__":
    main()
