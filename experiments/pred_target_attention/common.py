"""Shared configuration and utilities for the prediction-target toy experiment.

We compare three latent-space prediction targets on top of a *frozen* DINOv3
encoder and study how the choice of target reshapes the attention maps learned by
a small latent dynamics predictor:

  1. ``direct``   : predict the next-frame latent directly (absolute target).
  2. ``flow``     : predict the inter-frame latent difference (event/optical-flow
                    style residual, single step).
  3. ``residual`` : our residual target trained with the self-forced 2-frame loss
                    (residual parameterisation + intermediate anchor + rollout
                    anchor), i.e. the ``self_forced_2f_loss`` from the paper.

Everything (dataset, backbone, predictor architecture, optimisation) is held
fixed across the three variants so that any difference in the attention maps is
attributable purely to the prediction target.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Paths & dataset selection
# ---------------------------------------------------------------------------
REPO_ROOT = "/9950backfile/zhangyafei"
DINOV3_PATH = os.path.join(REPO_ROOT, "dinov3-vitb16-pretrain-lvd1689m")
EXP_ROOT = os.path.join(REPO_ROOT, "LaWAM/experiments/pred_target_attention")

# choose active dataset with env var PTA_DATASET (default: robotwin)
DATASET_CONFIGS = {
    "robotwin": dict(
        root=os.path.join(REPO_ROOT, "LaWAM/dataset/robotwin_merged"),
        camera="observation.images.cam_high",
        fps=30, suffix="", frame_stride=6, max_horizon=10, max_frames=130,
    ),
    "libero": dict(
        root=os.path.join(REPO_ROOT, "LaWAM/dataset/libero_merged_no_noops_20hz"),
        camera="observation.images.image",
        fps=20, suffix="_libero", frame_stride=4, max_horizon=12, max_frames=180,
    ),
}
ACTIVE_DATASET = os.environ.get("PTA_DATASET", "robotwin")
_DS = DATASET_CONFIGS[ACTIVE_DATASET]

DATASET_ROOT = _DS["root"]
CAMERA_KEY = _DS["camera"]
FPS = _DS["fps"]
_SUFFIX = _DS["suffix"]

CACHE_DIR = os.path.join(EXP_ROOT, "cache" + _SUFFIX)
CKPT_DIR = os.path.join(EXP_ROOT, "checkpoints" + _SUFFIX)
RESULTS_DIR = os.path.join(EXP_ROOT, "results" + _SUFFIX)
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


@dataclass
class ExpConfig:
    # data (defaults come from the active dataset config)
    dataset: str = ACTIVE_DATASET
    num_train_episodes: int = 40
    num_val_episodes: int = 8
    max_frames_per_episode: int = _DS["max_frames"]
    frame_stride: int = _DS["frame_stride"]   # gap (in frames) of one prediction "step"
    max_horizon: int = _DS["max_horizon"]     # residual: h ~ U{1..max_horizon} train, h=max infer
    # predictor
    d_model: int = 384
    n_layers: int = 4
    n_heads: int = 6
    mlp_ratio: float = 4.0
    dropout: float = 0.0
    # optimisation
    epochs: int = 40
    batch_size: int = 128
    lr: float = 3e-4
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    seed: int = 0
    device: str = "cuda"
    # targets to train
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


def imagenet_normalise(frames_uint8: np.ndarray) -> torch.Tensor:
    """(N,H,W,3) uint8 -> (N,3,224,224) float, resized + ImageNet normalised."""
    x = torch.from_numpy(frames_uint8).float().div_(255.0).permute(0, 3, 1, 2)
    x = torch.nn.functional.interpolate(
        x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False
    )
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return (x - mean) / std
