#!/usr/bin/env python3
"""Render evidence-grounded CVPR figures from the frozen AcrossWAM2 protocol.

The architecture is a schematic of implemented Qwen-backed LIBERO policies.
The outcome map uses every exact-paired E1/E2D LIBERO-10 episode in the
hash-verified three-seed archive. It contains no simulated or selected data.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import zipfile

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np

SKILL = Path('/root/.codex/skills/nature-figure/scripts')
sys.path.insert(0, str(SKILL))
from audit_panel_alignment import require_matplotlib_panel_alignment

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / 'figures'
ARCHIVE = ROOT / 'libero10_3seed_4arm_raw_episodes.zip'
FROZEN = ROOT / 'docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json'

INK = '#183047'
BLUE = '#315e8b'
BLUE_BG = '#e8f2fa'
PURPLE = '#684c99'
PURPLE_BG = '#f0ebf8'
GREEN = '#397153'
GREEN_BG = '#e6f3e9'
ORANGE = '#a55d29'
ORANGE_BG = '#fbf0e4'
GREY = '#66727e'
GREY_BG = '#f0f2f4'

mpl.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7.2,
    'pdf.fonttype': 42, 'svg.fonttype': 'none',
    'savefig.facecolor': 'white',
})


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.canvas.draw()
    require_matplotlib_panel_alignment(
        fig, json_out=OUT / f'{name}.alignment.json',
        overlay_svg=OUT / f'{name}.alignment.svg', strict=True,
        tolerance_pt=1.5, gutter_tolerance_pt=1.5,
        row_groups=[['a', 'b', 'c']] if len(fig.axes) == 3 else None)
    fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight', pad_inches=.035)
    fig.savefig(OUT / f'{name}.svg', bbox_inches='tight', pad_inches=.035)
    fig.savefig(OUT / f'{name}.png', dpi=320, bbox_inches='tight', pad_inches=.035)
    fig.savefig(OUT / f'{name}.tiff', dpi=600, bbox_inches='tight', pad_inches=.035)
    plt.close(fig)


def box(ax, x, y, w, h, title, subtitle='', edge=BLUE, face=BLUE_BG, fs=7.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.005,rounding_size=1.4',
                       linewidth=.8, edgecolor=edge, facecolor=face)
    ax.add_patch(p)
    ax.text(x+w/2, y+h*(.59 if subtitle else .5), title,
            ha='center', va='center', color=INK, fontsize=fs, fontweight='bold')
    if subtitle:
        ax.text(x+w/2, y+h*.25, subtitle, ha='center', va='center',
                color=GREY, fontsize=6.1)


def arrow(ax, x1, y1, x2, y2, color=BLUE, dashed=False, label=None, dy=1.0):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=8,
                        linewidth=.95, color=color, linestyle='--' if dashed else '-')
    ax.add_patch(a)
    if label:
        ax.text((x1+x2)/2, (y1+y2)/2+dy, label, color=color,
                fontsize=6.0, ha='center', va='bottom')


def render_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 4.35))
    ax.set_xlim(0, 100); ax.set_ylim(0, 62); ax.axis('off')
    ax.add_patch(FancyBboxPatch((.5, 34), 99, 27, boxstyle='round,pad=.005,rounding_size=2',
                                edgecolor='#9aa9b7', facecolor='#fcfdfe', linewidth=.9))
    ax.add_patch(FancyBboxPatch((.5, 2), 99, 29.5, boxstyle='round,pad=.005,rounding_size=2',
                                edgecolor='#9aa9b7', facecolor='#fcfdfe', linewidth=.9))
    ax.text(2, 58.5, 'TRAINING  |  joint policy + predictive-feature supervision',
            fontsize=8.5, weight='bold', color=INK)
    ax.text(2, 29, 'INFERENCE  |  receding-horizon action chunks',
            fontsize=8.5, weight='bold', color=INK)

    # Supervision route: the frozen image encoder is a target supplier only.
    box(ax, 2, 40.5, 13, 11, 'RGB frames', 'current + future', GREY, GREY_BG, fs=6.6)
    box(ax, 19, 40.5, 17, 11, 'OpenCLIP\nConvNeXt', 'frozen target trunk', BLUE, BLUE_BG, fs=6.6)
    box(ax, 40, 40.5, 13, 11, 'Feature\ntargets', 'current + future', BLUE, BLUE_BG, fs=6.2)
    box(ax, 58, 40.5, 17, 11, 'Predicted\nfeatures', 'direct or residual', PURPLE, PURPLE_BG, fs=6.4)
    box(ax, 80, 40.5, 17, 11, 'Masked losses', 'action + feature', ORANGE, ORANGE_BG, fs=6.5)
    for x1, x2 in [(15, 19), (36, 40), (75, 80)]:
        arrow(ax, x1, 46, x2, 46, color=BLUE if x1 < 53 else PURPLE)
    ax.plot([46.5, 46.5, 87], [51.5, 54.2, 54.2], color=BLUE, lw=.9)
    arrow(ax, 87, 54.2, 87, 51.5, color=BLUE)
    ax.text(76, 54.8, 'frozen feature targets', color=BLUE, fontsize=6.0, ha='center')
    ax.text(49.1, 38.4, 'tau = 0.2 / 0.4 s; 64 spatial slots x 512',
            ha='center', color=GREY, fontsize=6.4)
    arrow(ax, 66.5, 34, 66.5, 40.5, PURPLE, dashed=True)
    arrow(ax, 95, 23, 95, 40.5, ORANGE, dashed=True)

    # Online route: all components that affect the deployed policy are shown.
    box(ax, 2, 13, 13, 10, 'Multi-view RGB', '+ instruction', BLUE, BLUE_BG, fs=5.8)
    box(ax, 18, 13, 14, 10, 'Qwen3.5 VLM', 'native tokens', BLUE, BLUE_BG, fs=6.0)
    box(ax, 35, 13, 16, 10, 'Family adapter', '64 x 512 context', BLUE, BLUE_BG, fs=6.2)
    box(ax, 55, 17, 17, 8, 'World student', '2 future horizons', PURPLE, PURPLE_BG, fs=6.6)
    box(ax, 55, 6, 17, 8, 'Exact bypass', 'E1 / E2W: gate = 0', GREY, GREY_BG, fs=6.6)
    box(ax, 76, 13, 12, 10, 'Gated\nfusion', 'cross-attn.', GREEN, GREEN_BG, fs=6.2)
    box(ax, 91, 13, 8, 10, 'Action', 'expert', GREEN, GREEN_BG, fs=6.6)
    for x1, x2 in [(15, 18), (32, 35), (51, 55), (72, 76), (88, 91)]:
        arrow(ax, x1, 20, x2, 20, color=PURPLE if x1 in (51, 72) else BLUE)
    arrow(ax, 51, 17, 55, 10, GREY)
    arrow(ax, 72, 10, 76, 16, GREY)
    ax.text(87.5, 8.0, '50-step action chunk', color=GREEN, fontsize=6.7, ha='center')
    ax.text(4, 4.0, 'Optional state, embodiment and action frequency enter action expert; frozen target encoder is absent at inference.',
            color=GREY, fontsize=6.4)
    save(fig, 'acrosswam2_pipeline_cvpr')


def load_outcomes():
    frozen = json.loads(FROZEN.read_text())
    if frozen['status'] != 'PASS' or frozen['training_seeds'] != [0, 1, 2]:
        raise ValueError('Frozen protocol does not match figure contract')
    data = {}
    receipt = {'archive_sha256': sha(ARCHIVE.read_bytes()), 'frozen_sha256': sha(FROZEN.read_bytes()),
               'arms': ['E1', 'E2D'], 'seeds': [0, 1, 2], 'tasks': 10, 'episodes_per_task': 10}
    with zipfile.ZipFile(ARCHIVE) as z:
        for row in frozen['per_training_seed']:
            seed = row['training_seed']
            keys = None
            for arm in ('e1', 'e2d'):
                member = f'libero10_3seed_4arm_raw_episodes/{arm.upper()}/seed_{seed}/episodes.jsonl'
                raw = z.read(member)
                if sha(raw) != row['episode_sha256'][arm]:
                    raise ValueError(f'Historical episode hash mismatch: {arm} seed {seed}')
                records = [json.loads(s) for s in raw.splitlines()]
                d = {(r['task_id'], r['episode_idx']): bool(r['success']) for r in records}
                if len(d) != 100 or set(d) != {(t, e) for t in range(10) for e in range(10)}:
                    raise ValueError(f'Incomplete episodes: {arm} seed {seed}')
                if sum(d.values()) != row['methods'][arm]['successes']:
                    raise ValueError(f'Success total mismatch: {arm} seed {seed}')
                if keys is not None and keys != set(d):
                    raise ValueError(f'Unpaired keys: seed {seed}')
                keys = set(d)
                data[seed, arm] = d
    return data, receipt


def render_outcomes() -> None:
    data, receipt = load_outcomes()
    # 0 both fail, 1 E1-only, 2 E2D-only, 3 both succeed.
    palette = ['#e4e7e9', '#da9c69', '#669cb7', '#569477']
    fig = plt.figure(figsize=(7.15, 3.58))
    axes = [fig.add_axes([.065 + i*.315, .22, .272, .65]) for i in range(3)]
    totals = np.zeros(4, dtype=int)
    by_task = np.zeros(10, dtype=int)
    for seed, ax in enumerate(axes):
        counts = np.zeros(4, dtype=int)
        for t in range(10):
            for e in range(10):
                a = data[seed, 'e1'][t, e]
                b = data[seed, 'e2d'][t, e]
                code = 3 if a and b else 1 if a else 2 if b else 0
                counts[code] += 1
                totals[code] += 1
                by_task[t] += int(b) - int(a)
                ax.add_patch(Rectangle((t, 9-e), 1, 1, facecolor=palette[code],
                                       edgecolor='white', linewidth=.7))
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect('equal')
        ax.set_xticks(np.arange(10)+.5, [str(i) for i in range(10)], fontsize=6.3)
        ax.set_yticks(np.arange(10)+.5, [str(i) for i in range(9,-1,-1)], fontsize=6.3)
        if seed > 0: ax.set_yticklabels([])
        ax.tick_params(length=0, pad=2)
        for spine in ax.spines.values(): spine.set_visible(False)
        ax.set_title(f'Seed {seed}   E1 {sum(data[seed,"e1"].values())}/100   '
                     f'E2D {sum(data[seed,"e2d"].values())}/100',
                     loc='left', color=INK, fontsize=7.2, weight='bold', pad=4)
    fig.text(.065, .92, 'Exact-paired LIBERO-10 episode outcomes', fontsize=8.3,
             weight='bold', color=INK)
    fig.text(.5, .15, 'Task ID (10 fixed episode keys in each seed)',
             ha='center', fontsize=6.8, color=INK)
    legend = [('Both fail', 0), ('E1 only', 1), ('E2D only', 2), ('Both succeed', 3)]
    x = .07
    for label, code in legend:
        fig.patches.append(Rectangle((x, .043), .018, .031, transform=fig.transFigure,
                                     facecolor=palette[code], edgecolor='white'))
        fig.text(x+.024, .058, f'{label} ({totals[code]})', va='center', fontsize=6.8, color=INK)
        x += .227
    if totals.sum() != 300 or int(by_task.sum()) != 12:
        raise ValueError('Paired outcome total or E2D-E1 difference does not match frozen result')
    receipt.update({'joint_counts': dict(zip(['both_fail','e1_only','e2d_only','both_success'],
                                             map(int, totals))),
                    'net_e2d_minus_e1_by_task': by_task.tolist(),
                    'net_e2d_minus_e1_all_300': int(by_task.sum())})
    (OUT / 'libero10_paired_outcomes_receipt.json').write_text(json.dumps(receipt, indent=2)+'\n')
    save(fig, 'libero10_paired_outcomes_cvpr')


if __name__ == '__main__':
    render_architecture()
    render_outcomes()
