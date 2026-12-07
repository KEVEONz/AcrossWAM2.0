#!/usr/bin/env python3
"""Render the paired LIBERO result from the frozen verified aggregation."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib as mpl
import matplotlib.pyplot as plt

sys.path.insert(0, '/root/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment


METHODS = ('e1', 'e2d', 'e2r', 'e2w')
METHOD_LABELS = ('No world', 'Direct', 'Residual', 'Capacity')
COMPARISONS = (
    ('e1', 'e2d', 'Direct − no world'),
    ('e1', 'e2r', 'Residual − no world'),
    ('e2d', 'e2r', 'Residual − Direct'),
    ('e2w', 'e2r', 'Residual − capacity'),
)
SEED_COLORS = ('#355C7D', '#CC7A35', '#3D8170')


def load(path: Path) -> dict:
    data = json.loads(path.read_text())
    if data.get('status') != 'PASS' or data.get('training_seeds') != [0, 1, 2]:
        raise ValueError('Expected the frozen, verified three-seed aggregation')
    rows = data['per_training_seed']
    if [row['training_seed'] for row in rows] != [0, 1, 2]:
        raise ValueError('Training-seed order changed')
    for row in rows:
        for method in METHODS:
            if row['methods'][method]['episodes'] != 100:
                raise ValueError('Every method and training seed needs 100 episodes')
    if data['episode_pairing'] != 'exact within every training seed and common keys across seeds':
        raise ValueError('The source does not attest paired evaluation keys')
    lookup = {(item['label_a'], item['label_b'])
              for item in data['hierarchical_bootstrap']['comparisons']}
    if any((a, b) not in lookup and (b, a) not in lookup for a, b, _ in COMPARISONS):
        raise ValueError('Required pairwise comparison missing')
    return data


def oriented_pair(data: dict, a: str, b: str) -> tuple[list[float], float, float]:
    lookup = {(item['label_a'], item['label_b']): item
              for item in data['hierarchical_bootstrap']['comparisons']}
    if (a, b) in lookup:
        item = lookup[(a, b)]
        points = [100 * value for value in item['training_seed_deltas']]
        low, high = [100 * value for value in item['delta_b_minus_a_hierarchical_bootstrap_95ci']]
    else:
        item = lookup[(b, a)]
        points = [-100 * value for value in item['training_seed_deltas']]
        reverse_low, reverse_high = item['delta_b_minus_a_hierarchical_bootstrap_95ci']
        low, high = -100 * reverse_high, -100 * reverse_low
    return points, low, high


def export_source_rows(data: dict, out_dir: Path) -> None:
    with (out_dir / 'libero10_paired_figure_rates.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('training_seed', 'method', 'successes', 'episodes', 'success_percent'))
        for row in data['per_training_seed']:
            for method in METHODS:
                result = row['methods'][method]
                writer.writerow((row['training_seed'], method, result['successes'],
                                 result['episodes'], 100 * result['micro_success_rate']))
    with (out_dir / 'libero10_paired_figure_deltas.csv').open('w', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('comparison', 'seed0_pp', 'seed1_pp', 'seed2_pp',
                         'equal_weighted_mean_pp', 'hierarchical_95ci_low_pp',
                         'hierarchical_95ci_high_pp'))
        for a, b, label in COMPARISONS:
            values, low, high = oriented_pair(data, a, b)
            writer.writerow((label, *values, sum(values) / 3, low, high))


def render(data: dict, out_dir: Path) -> None:
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['DejaVu Sans', 'Arial', 'Helvetica'],
        'font.size': 7,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': 0.7,
        'pdf.fonttype': 42,
        'svg.fonttype': 'none',
        'legend.frameon': False,
    })
    fig = plt.figure(figsize=(7.2, 2.8), facecolor='white')
    left = fig.add_axes((0.085, 0.26, 0.34, 0.60), label='a')
    right = fig.add_axes((0.625, 0.26, 0.34, 0.60), label='b')

    rows = data['per_training_seed']
    x = list(range(len(METHODS)))
    for seed, color in enumerate(SEED_COLORS):
        values = [100 * rows[seed]['methods'][method]['micro_success_rate']
                  for method in METHODS]
        left.plot(x, values, '-o', color=color, linewidth=1.2, markersize=4.1,
                  label=f'Seed {seed}', zorder=3)
    means = [100 * data['equal_weighted_seed_summary'][method]['mean_training_seed_success_rate']
             for method in METHODS]
    sds = [100 * data['equal_weighted_seed_summary'][method]['sample_sd_across_training_seeds']
           for method in METHODS]
    left.errorbar(x, means, yerr=sds, fmt='D', color='#222B35', ecolor='#222B35',
                  elinewidth=0.8, capsize=2.2, markersize=4.3,
                  label='Mean', zorder=5)
    left.set_xticks(x, METHOD_LABELS)
    left.tick_params(axis='x', labelsize=7, length=0, pad=5)
    left.set_xlim(-0.28, 3.28)
    left.set_ylim(0, 101)
    left.set_yticks((0, 25, 50, 75, 100))
    left.set_ylabel('Success (%)', fontsize=8)
    left.grid(axis='y', color='#D8E0E5', linewidth=0.5)
    left.set_axisbelow(True)
    left.text(-0.15, 1.08, 'a', transform=left.transAxes,
              fontsize=8.5, fontweight='bold', va='bottom')
    left.text(0.0, 1.08, 'Absolute success', transform=left.transAxes,
              fontsize=8, va='bottom')

    y_positions = (3, 2, 1, 0)
    for (a, b, _), y in zip(COMPARISONS, y_positions):
        points, low, high = oriented_pair(data, a, b)
        mean = sum(points) / 3
        right.plot((low, high), (y, y), color='#A8B1B9', linewidth=3.4,
                   solid_capstyle='round', zorder=1)
        for seed, (point, color, dy) in enumerate(zip(points, SEED_COLORS,
                                                     (-0.13, 0.0, 0.13))):
            right.scatter(point, y + dy, marker='o', s=21, facecolor=color,
                          edgecolor='white', linewidth=0.4, zorder=4)
        right.scatter(mean, y, marker='D', s=29, facecolor='#222B35',
                      edgecolor='white', linewidth=0.4, zorder=5)
    right.axvline(0, color='#687782', linewidth=0.7, linestyle='--', zorder=0)
    right.set_xlim(-16, 18)
    right.set_xticks((-15, -10, -5, 0, 5, 10, 15))
    right.set_xlabel('Paired success difference (percentage points)', fontsize=7.5)
    right.set_ylim(-0.48, 3.48)
    right.set_yticks(y_positions, [label for _, _, label in COMPARISONS])
    right.tick_params(axis='y', labelsize=7, length=0, pad=4)
    right.grid(axis='x', color='#E3E8EC', linewidth=0.45)
    right.set_axisbelow(True)
    right.text(-0.15, 1.08, 'b', transform=right.transAxes,
               fontsize=8.5, fontweight='bold', va='bottom')
    right.text(0.0, 1.08, 'Within-seed contrasts', transform=right.transAxes,
               fontsize=8, va='bottom')

    handles, labels = left.get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', bbox_to_anchor=(0.5, 0.005),
               ncol=4, fontsize=7, handlelength=1.4, columnspacing=2.2)
    base = out_dir / 'libero10_paired_comparison_v2'
    require_matplotlib_panel_alignment(
        fig, json_out=str(base) + '.alignment.json',
        overlay_svg=str(base) + '.alignment.svg',
        tolerance_pt=1.5, gutter_tolerance_pt=1.5,
        require_panel_labels=True, strict=True,
        row_groups=[{'id': 'paired-result-row', 'panels': ['a', 'b']}],
    )
    fig.savefig(str(base) + '.pdf', facecolor='white')
    fig.savefig(str(base) + '.svg', facecolor='white')
    fig.savefig(str(base) + '.png', dpi=600, facecolor='white')
    fig.savefig(str(base) + '.tiff', dpi=600, facecolor='white')
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verified-json', type=Path, default=Path(
        'docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('docs/manuscripts/figures'))
    args = parser.parse_args()
    data = load(args.verified_json)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    export_source_rows(data, args.output_dir)
    render(data, args.output_dir)
    print(json.dumps({'status': 'PASS', 'source': str(args.verified_json),
                      'figure': str(args.output_dir / 'libero10_paired_comparison_v2.pdf')}))


if __name__ == '__main__':
    main()
