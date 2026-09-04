"""LIBERO object-steering experiment: config, object vocabulary and the
ordered-object instruction parser.

Key idea (object-centric steering on *real* scenes):
  LIBERO-Long tasks name >=1 target object and the robot manipulates them
  **sequentially** (object A, then object B).  Using the per-frame gripper signal
  we split each episode into per-object *phases*.  Each phase gives a training
  sample ``(scene frame, single-object instruction "pick up the {object}",
  future = only that object's region moves)``.

  The same scene is therefore paired with *different object words*, so language
  becomes necessary **and object-specific** -- exactly the SteerViT setting, but
  supervised by the future of a real robot scene rather than segmentation.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from typing import List

import common as C   # DINOv3 constants + offline HF env; import first

# ---------------------------------------------------------------------------
# Dataset (LIBERO, LeRobot v3, 20 fps, single-arm Franka, agentview camera)
# ---------------------------------------------------------------------------
LIBERO_ROOT = os.path.join(C.REPO_ROOT, "LaWAM/dataset/libero_merged_no_noops_20hz")
LIBERO_CAMERA = "observation.images.image"
LIBERO_FPS = 20

LIBERO_CACHE = os.path.join(C.EXP_ROOT, "cache_libero")
LIBERO_RESULTS = os.path.join(C.EXP_ROOT, "results_libero")
LIBERO_FIG = os.path.join(LIBERO_RESULTS, "figures")
for _d in (LIBERO_CACHE, LIBERO_RESULTS, LIBERO_FIG):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# Object vocabulary for the grocery-basket scene family.  The same scene contains
# all these objects and the instruction ("pick up the {X} and place it in the
# basket") names *which one* to move -- the SteerViT cup/plate setup on a real
# robot scene.  Longer aliases match first ("cream cheese box" before "cream
# cheese").
# ---------------------------------------------------------------------------
OBJECTS = [
    ("alphabet soup",     ["alphabet soup"]),
    ("cream cheese",      ["cream cheese box", "cream cheese"]),
    ("tomato sauce",      ["tomato sauce"]),
    ("butter",            ["butter"]),
    ("chocolate pudding", ["chocolate pudding"]),
    ("orange juice",      ["orange juice"]),
    ("bbq sauce",         ["bbq sauce"]),
    ("milk",              ["milk"]),
    ("ketchup",           ["ketchup"]),
    ("salad dressing",    ["salad dressing"]),
]
OBJECT_CANON = [o[0] for o in OBJECTS]

# The scene family we train on: every task that places object(s) "in the basket".
BASKET_MARKER = "in the basket"


def parse_objects(instruction: str) -> List[str]:
    """Return the ordered list of *distinct* target objects named in the task,
    in the order they appear (== the manipulation order in LIBERO).

    Aliases are matched longest-first and matches nested inside a longer match
    are discarded, so "yellow and white mug" does not also fire "white mug"."""
    text = instruction.lower()
    spans = []   # (start, end, canon)
    for canon, aliases in OBJECTS:
        for al in aliases:
            pos = text.find(al)
            if pos >= 0:
                spans.append((pos, pos + len(al), canon))
                break
    # drop a span if it is contained within another (longer) span
    kept = []
    for s, e, c in spans:
        if any(s2 <= s and e <= e2 and (e2 - s2) > (e - s) for s2, e2, _ in spans):
            continue
        kept.append((s, e, c))
    kept.sort()
    ordered, seen = [], set()
    for _, _, c in kept:
        if c not in seen:
            seen.add(c)
            ordered.append(c)
    return ordered


def single_object_instruction(obj: str) -> str:
    """Uniform, object-centric single-object instruction: the *only* thing that
    changes across phases of one scene is the object word -> forces grounding."""
    return f"pick up the {obj}"


def is_basket_task(instruction: str) -> bool:
    return BASKET_MARKER in instruction.lower() and len(parse_objects(instruction)) > 0


@dataclass
class LiberoConfig:
    # ---- episode selection ----
    # All grocery-basket tasks: 10 single-object ("pick up the {X} ... basket")
    # + 3 two-object ("put both {X} and {Y} ... basket").  ONE shared scene, the
    # instruction selects the object -> language is necessary & object-specific.
    per_task_train: int = 999            # use all episodes of each basket task
    per_task_val: int = 15               # held out per task string
    max_frames_per_episode: int = 200
    frame_stride: int = 6                 # one step (~0.3 s @20fps)
    max_horizon: int = 16                 # residual: h~U{1..H} train, h=H infer (~4.8s)

    # ---- object localisation (GT region from real motion) ----
    region_topk: int = 40                 # patches (of 196) marking an object's region

    # ---- predictor (same backbone as the RoboTwin experiment) ----
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    xattn_heads: int = 6
    xattn_head_dim: int = 64
    gate_init: float = 0.5                # open the gate: language is necessary here

    # ---- optimisation ----
    epochs: int = 60
    steps_per_epoch: int = 80
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    seed: int = 0
    device: str = "cuda"

    variants: List[str] = field(default_factory=lambda: ["direct", "flow", "residual"])
