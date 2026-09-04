"""Recompute every phase's ground-truth object region with DINOv3 saliency.

Reads the existing cache (latents only), replaces each ``phase['region']`` by the
arm-suppressed *disappearance* region (see ``saliency.refine_region``) and writes
the manifest back (a timestamped backup of the old manifest is kept).

    python refine_regions_libero.py
"""

from __future__ import annotations

import json
import os
import shutil
import time

import numpy as np

import libero as L
import saliency as S


def main():
    man_path = os.path.join(L.LIBERO_CACHE, "manifest.json")
    with open(man_path) as f:
        man = json.load(f)
    backup = man_path.replace(".json", f".motion_backup_{int(time.time())}.json")
    shutil.copy(man_path, backup)

    lat_dir = os.path.join(L.LIBERO_CACHE, "latents")
    topk = man["config"].get("region_topk", 40)
    lat_cache = {}

    def get_lat(fn):
        if fn not in lat_cache:
            lat_cache[fn] = np.load(os.path.join(lat_dir, fn)).astype(np.float32)
        return lat_cache[fn]

    n_phase = 0
    for split in ("train", "val"):
        for rec in man[split]:
            lat = get_lat(rec["latent_file"])
            S_ = lat.shape[0]
            for ph in rec["phases"]:
                s = min(int(ph["start"]), S_ - 2)
                e = min(max(int(ph["end"]), s + 1), S_ - 1)
                region = S.refine_region(lat[s], lat[e], topk)
                ph["region"] = region.tolist()
                n_phase += 1

    man["config"]["region_source"] = "dinov3_saliency_disappearance"
    with open(man_path, "w") as f:
        json.dump(man, f, indent=2)
    print(f"Refined {n_phase} phase regions with DINOv3 saliency.")
    print(f"  manifest: {man_path}")
    print(f"  backup:   {backup}")


if __name__ == "__main__":
    main()
