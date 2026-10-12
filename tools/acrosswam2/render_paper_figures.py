#!/usr/bin/env python3
"""Render reproducible figures from the verified AcrossWAM2 seed aggregation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

METHODS = ("e1", "e2d", "e2r", "e2w")
LABELS = ("No world", "Direct", "Residual", "Capacity control")
COLORS = ("#4C78A8", "#F58518", "#54A24B", "#9D755D")


def load_verified(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("status") != "PASS" or data.get("training_seeds") != [0, 1, 2]:
        raise ValueError("input must be a PASS aggregation for exactly training seeds [0, 1, 2]")
    rows = data.get("per_training_seed")
    if not isinstance(rows, list) or [row.get("training_seed") for row in rows] != [0, 1, 2]:
        raise ValueError("per_training_seed rows must be ordered as [0, 1, 2]")
    for row in rows:
        methods = row.get("methods", {})
        if any(methods.get(name, {}).get("episodes") != 100 for name in METHODS):
            raise ValueError("each arm and training seed must contain exactly 100 episodes")
    if data.get("episode_pairing") != "exact within every training seed and common keys across seeds":
        raise ValueError("the input does not attest exact paired episode keys")
    return data


def _box(ax, xy: tuple[float, float], wh: tuple[float, float], title: str, body: str,
         *, face: str = "#F4F7FB", edge: str = "#365A7A", dashed: bool = False,
         title_size: float = 10.5, body_size: float = 8.0) -> None:
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.025,rounding_size=0.12",
        linewidth=1.5,
        edgecolor=edge,
        facecolor=face,
        linestyle="--" if dashed else "-",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
            fontsize=title_size, fontweight="bold", color="#162B3A")
    ax.text(x + w / 2, y + h * 0.34, body, ha="center", va="center",
            fontsize=body_size, color="#34495E", linespacing=1.25)


def _arrow(ax, start: tuple[float, float], end: tuple[float, float], *, color: str = "#345B7E",
           dashed: bool = False, rad: float = 0.0, lw: float = 1.6) -> None:
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13, linewidth=lw,
        color=color, linestyle="--" if dashed else "-",
        connectionstyle=f"arc3,rad={rad}", shrinkA=3, shrinkB=3,
    ))


def render_architecture(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(15, 7.0), dpi=180)
    ax.set_xlim(0, 15.7)
    ax.set_ylim(0, 7.0)
    ax.axis("off")
    ax.text(7.85, 6.68, "AcrossWAM2: compact predictive policy interface",
            ha="center", va="center", fontsize=20, fontweight="bold", color="#17324D")
    ax.text(7.85, 6.30, "Measured policy path (solid)  |  training-only feature supervision (dashed)",
            ha="center", va="center", fontsize=10, color="#506273")

    top_y = 4.72
    top_h = 1.15
    _box(ax, (0.25, top_y), (1.85, top_h), "Current inputs", "multi-view images\n+ language instruction",
         face="#EEF5FB")
    _box(ax, (2.38, top_y), (2.35, top_h), "VLM family adapter", "Qwen3.5-0.8B in main runs\nfamily-specific encoding",
         face="#E8F1FA")
    _box(ax, (5.02, top_y), (2.35, top_h), "PolicyContext", "64 tokens × 512-D\ncanonical interface",
         face="#E6F3F2", edge="#2E7772")
    _box(ax, (8.02, top_y), (2.0, top_h), "Gated fusion", "context + predicted future\nexact no-world bypass",
         face="#FFF3E8", edge="#C46A28")
    _box(ax, (10.68, top_y), (2.25, top_h), "Action expert", "optional state + masked Smooth-L1\n50-step output horizon",
         face="#EDF5EA", edge="#4F7C3B")
    _box(ax, (13.62, top_y + 0.12), (1.72, top_h - 0.24), "Output", "normalized\naction chunk",
         face="#F1F7EE", edge="#4F7C3B", title_size=11, body_size=8.5)
    _arrow(ax, (2.1, 5.22), (2.38, 5.22))
    _arrow(ax, (4.73, 5.22), (5.02, 5.22))
    _arrow(ax, (7.37, 5.22), (8.02, 5.22))
    _arrow(ax, (10.02, 5.22), (10.68, 5.22))
    _arrow(ax, (12.93, 5.22), (13.62, 5.22), color="#4F7C3B")

    bottom_y = 1.78
    bottom_h = 1.12
    _box(ax, (0.38, bottom_y), (2.2, bottom_h), "Train-time frames", "current + future at\nphysical target times",
         face="#F9F7FD", edge="#7757A6", dashed=True)
    _box(ax, (3.02, bottom_y), (2.35, bottom_h), "Frozen target encoder", "OpenCLIP ConvNeXt-L\nspatial feature targets",
         face="#F1EEFA", edge="#7757A6", dashed=True)
    _box(ax, (5.83, bottom_y), (2.7, bottom_h), "Predictive world student", "learned current anchor + 4 blocks\n64 slots at 0.2 s / 0.4 s",
         face="#E8F6F4", edge="#2E7772")
    _box(ax, (9.08, bottom_y), (2.35, bottom_h), "Predicted features", "Direct: predict future\nResidual: anchor + ΔF",
         face="#F0F7F6", edge="#2E7772")
    _box(ax, (12.02, bottom_y), (3.14, bottom_h), "Optional VAM2 provider", "versioned bridge / fallback\nfixture-tested; not used in reported runs",
         face="#FFF9ED", edge="#B99035", dashed=True, body_size=7.8)
    # Dashed target path connects box edges and does not cross their labels.
    mid_y = bottom_y + bottom_h / 2
    _arrow(ax, (2.58, mid_y), (3.02, mid_y), color="#7757A6", dashed=True)
    _arrow(ax, (5.37, mid_y), (5.83, mid_y), color="#7757A6", dashed=True)
    _arrow(ax, (6.19, top_y), (6.63, bottom_y + bottom_h), color="#25857D", rad=0.0)
    _arrow(ax, (8.53, mid_y), (9.08, mid_y), color="#25857D")
    _arrow(ax, (10.2, bottom_y + bottom_h), (9.28, top_y), color="#25857D", rad=-0.12)
    ax.text(10.95, 3.71, "optional world route", ha="center", va="center", fontsize=8.1, color="#25736B")
    ax.text(7.85, 0.72,
            "Teacher targets are training-only; the frozen encoder is absent from deployment. Main closed-loop runs use masked L1 action heads.",
            ha="center", va="center", fontsize=9, color="#475B6D")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def render_multiseed(data: dict[str, Any], path: Path) -> None:
    rows = data["per_training_seed"]
    values = {method: [100 * row["methods"][method]["micro_success_rate"] for row in rows]
              for method in METHODS}
    means = [100 * data["equal_weighted_seed_summary"][method]["mean_training_seed_success_rate"]
             for method in METHODS]
    sds = [100 * data["equal_weighted_seed_summary"][method]["sample_sd_across_training_seeds"]
           for method in METHODS]

    fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=180)
    for idx, (method, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
        offset = (-0.11, 0.0, 0.11)
        points = values[method]
        for seed, (value, shift) in enumerate(zip(points, offset)):
            ax.scatter(idx + shift, value, s=56, color=color, edgecolor="white", linewidth=0.7,
                       zorder=3)
        ax.errorbar(idx, means[idx], yerr=sds[idx], fmt="D", markersize=7,
                    color="#172B3A", ecolor=color, elinewidth=2.4, capsize=5, zorder=4,
                    label="Mean ± sample SD" if idx == 0 else None)
    ax.set_xticks(range(len(LABELS)), LABELS)
    ax.set_ylabel("LIBERO-10 success rate (%)")
    ax.set_ylim(0, 100)
    ax.set_yticks(range(0, 101, 20))
    ax.grid(axis="y", color="#DCE3E8", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_title("Three-seed paired evaluation (100 episodes per arm and seed)",
                 loc="left", fontsize=12, fontweight="bold", color="#17324D")
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    ax.text(0.99, 0.02, "Colored points: individual training seeds; diamond/error bar: mean ± SD.",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=7.5, color="#566675")
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-json", type=Path, default=Path(
        "docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("docs/manuscripts/figures"))
    args = parser.parse_args()
    data = load_verified(args.verified_json)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    render_architecture(args.output_dir / "acrosswam2_architecture_v1.png")
    render_multiseed(data, args.output_dir / "libero10_multiseed_v1.png")
    print(json.dumps({
        "input": str(args.verified_json.resolve()),
        "output_dir": str(args.output_dir.resolve()),
        "status": "PASS",
        "figures": ["acrosswam2_architecture_v1.png", "libero10_multiseed_v1.png"],
    }, indent=2))


if __name__ == "__main__":
    main()
