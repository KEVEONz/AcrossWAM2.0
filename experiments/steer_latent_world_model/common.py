"""Shared configuration and utilities for the *steerable* latent world model.

This experiment adapts the SteerViT idea (inject natural-language into a frozen
vision backbone through lightweight, zero-initialised gated cross-attention) to a
**latent-space world model**.  On top of a *frozen* DINOv3 encoder we train a
small latent-dynamics predictor whose every block is followed by a SteerViT-style
gated cross-attention to the (frozen) text tokens of the *task instruction*.

We compare the three prediction targets from ``pred_target_attention``:

  1. ``direct``   : predict the next-frame latent directly       (absolute target)
  2. ``flow``     : predict the inter-frame latent difference     (single-step residual)
  3. ``residual`` : predict the horizon residual z_{t+h}-z_t,     (ours; h~U{1..H})

All three share architecture / data / seed / optimiser, so any difference in the
learned (self- and cross-) attention is attributable to the prediction target.

The added instruction conditioning lets us test the *core new question*: does
changing the task instruction re-route the world model's attention onto the
task-relevant object mentioned in the instruction?  This is the RoboTwin analogue
of SteerViT's prompt-conditioned steering, but the supervision is the future of
the scene (a world model) rather than referential segmentation.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Offline HF cache (both DINOv3 and the text encoder live locally)
# ---------------------------------------------------------------------------
REPO_ROOT = "/9950backfile/zhangyafei"
os.environ.setdefault("HF_HOME", os.path.join(REPO_ROOT, "huggingface"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DINOV3_PATH = os.path.join(REPO_ROOT, "dinov3-vitb16-pretrain-lvd1689m")
TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"     # frozen, 384-d tokens
EXP_ROOT = os.path.join(REPO_ROOT, "LaWAM/experiments/steer_latent_world_model")

# ---------------------------------------------------------------------------
# Dataset (RoboTwin, LeRobot v3, dual-arm aloha, 30 fps)
# ---------------------------------------------------------------------------
DATASET_ROOT = os.path.join(REPO_ROOT, "LaWAM/dataset/robotwin_merged")
CAMERA_KEY = "observation.images.cam_high"
FPS = 30

CACHE_DIR = os.path.join(EXP_ROOT, "cache")
CKPT_DIR = os.path.join(EXP_ROOT, "checkpoints")
RESULTS_DIR = os.path.join(EXP_ROOT, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

for _d in (CACHE_DIR, CKPT_DIR, RESULTS_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------
# DINOv3 constants
# ---------------------------------------------------------------------------
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224
PATCH_SIZE = 16
GRID = IMAGE_SIZE // PATCH_SIZE          # 14
NUM_PATCH_TOKENS = GRID * GRID           # 196
NUM_PREFIX_TOKENS = 5                    # 1 CLS + 4 register tokens
FEATURE_DIM = 768
TEXT_DIM = 384                           # all-MiniLM-L6-v2 hidden size
MAX_TEXT_TOKENS = 32                     # instructions are short


@dataclass
class ExpConfig:
    # ---- episode selection (diverse object clusters spread over the dataset) ----
    # RoboTwin episodes are ordered so that consecutive episodes share an object
    # category; we sample `n_clusters` categories evenly across the dataset and
    # take `per_cluster` consecutive episodes from each (last `val_per_cluster`
    # of them go to the validation split so val spans every object type).
    n_clusters: int = 24
    per_cluster: int = 9
    val_per_cluster: int = 2
    dataset_span: int = 27000            # episode index range to sample clusters from
    max_frames_per_episode: int = 130
    frame_stride: int = 6                # one prediction "step" (~0.2 s)
    max_horizon: int = 10                # residual: h~U{1..H} train, h=H infer (~2 s)

    # ---- predictor ----
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    # cross-attention (SteerViT-style text injection)
    xattn_heads: int = 6
    xattn_head_dim: int = 64
    gate_init: float = 0.0               # pre-tanh init of the cross-attention gate

    # ---- instruction-controllable mosaic (Exp-2) ----
    mosaic_blocks: int = 2               # 2x2 = 4 quadrants
    mosaic_train_steps: int = 60         # composites/epoch = steps * batch
    mosaic_val_examples: int = 2000
    mosaic_gate_init: float = 0.5        # open the gate so text is used from the start

    # ---- optimisation ----
    epochs: int = 40
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    seed: int = 0
    device: str = "cuda"

    variants: List[str] = field(default_factory=lambda: ["direct", "flow", "residual"])


VARIANT_TITLES = {
    "direct": "Direct next-frame",
    "flow": "Frame-difference (flow)",
    "residual": "Horizon residual (ours)",
}
VARIANT_COLORS = {
    "direct": "#4C72B0",
    "flow": "#DD8452",
    "residual": "#C44E52",
}


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def select_episodes(cfg: "ExpConfig"):
    """Deterministic diverse episode list.

    Returns two lists of (episode_index) for train / val, choosing evenly-spaced
    object clusters and holding out the tail of each cluster for validation.
    """
    starts = np.linspace(0, cfg.dataset_span - cfg.per_cluster,
                         cfg.n_clusters).astype(int)
    train, val = [], []
    for s in starts:
        block = list(range(int(s), int(s) + cfg.per_cluster))
        train.extend(block[: cfg.per_cluster - cfg.val_per_cluster])
        val.extend(block[cfg.per_cluster - cfg.val_per_cluster:])
    return train, val


def imagenet_normalise(frames_uint8: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,224,224) float, resized + ImageNet normalised."""
    x = torch.from_numpy(frames_uint8).float().div_(255.0).permute(0, 3, 1, 2)
    x = torch.nn.functional.interpolate(
        x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std
