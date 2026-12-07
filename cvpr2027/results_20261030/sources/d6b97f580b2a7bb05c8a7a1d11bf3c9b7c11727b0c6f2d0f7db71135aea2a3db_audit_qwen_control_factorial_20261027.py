#!/usr/bin/env python3
"""Audit first-ten deterministic-flow 12/24-step × action-ensemble trials."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

BASE = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
DIAG = BASE / 'diagnostics'
DIRECT = BASE / 'eval_runs/raster_v4_20261024/formal_runs/qwen_flow36_direct_75k_best__demo_randomized/formal_full50n50_raster_v4_20261024/tasks'
ROOTS = {
    'beat_block_hammer': {
        'baseline12': 'qwen_deterministic_ensemble_20261027',
        'ensemble12': 'qwen_deterministic_ensemble_20261027',
        'baseline24': 'qwen_deterministic_replan24_beat_20261027',
        'ensemble24': 'qwen_deterministic_ensemble_replan24_beat_20261027',
    },
    'press_stapler': {
        'baseline12': 'qwen_deterministic_ensemble_holdout_20261027',
        'ensemble12': 'qwen_deterministic_ensemble_holdout_20261027',
        'baseline24': 'qwen_deterministic_replan24_holdout_20261027',
        'ensemble24': 'qwen_deterministic_ensemble_replan24_20261027',
    },
    'move_stapler_pad': {
        'baseline12': 'qwen_deterministic_ensemble_holdout2_20261027',
        'ensemble12': 'qwen_deterministic_ensemble_holdout2_20261027',
        'baseline24': 'qwen_deterministic_replan24_move_20261027',
        'ensemble24': 'qwen_deterministic_ensemble_replan24_move_20261027',
    },
}


def locate(task: str, variant: str, folder: str) -> Path | None:
    root = DIAG / folder / 'eval_runs'
    steps = 12 if variant.endswith('12') else 24
    ensemble = variant.startswith('ensemble')
    candidates = [p for p in root.rglob('summary.json')
                  if p.parent.name == task
                  and ('ensemble' in p.parts[-5]) == ensemble
                  and p.parent.parent.name == 'tasks']
    # The group alias and metadata below provide the definitive arm identity.
    valid = []
    for path in candidates:
        meta = path.parent / 'meta.json'
        if not meta.is_file():
            continue
        args = json.loads(meta.read_text())['usr_args']
        if args['resolved_replan_steps'] == steps and args['resolved_action_ensemble'] == ensemble:
            valid.append(path)
    if len(valid) > 1:
        raise ValueError(f'{task}:{variant}: duplicate summaries')
    return valid[0] if valid else None


def main() -> int:
    tasks = []
    pending = []
    for task, folders in ROOTS.items():
        direct = json.loads((DIRECT / task / 'summary.json').read_text())
        seeds = [int(row['seed']) for row in direct['episodes'][:10]]
        variants = {}
        checkpoints = set()
        for variant, folder in folders.items():
            path = locate(task, variant, folder)
            if path is None:
                pending.append(f'{task}:{variant}')
                continue
            summary = json.loads(path.read_text())
            meta = json.loads((path.parent / 'meta.json').read_text())
            episodes = summary['episodes']
            if (summary['n_episodes'] != 10 or len(episodes) != 10
                    or [int(row['seed']) for row in episodes] != seeds
                    or summary['successes'] != sum(bool(row['success']) for row in episodes)
                    or meta['flow_sampling'] != 'episode_seed_query_index_v1'
                    or summary['flow_sampling'] != 'episode_seed_query_index_v1'):
                raise ValueError(f'{task}:{variant}: outcome or protocol mismatch')
            checkpoints.add(meta['policy_ckpt_path'])
            variants[variant] = {'successes': summary['successes'],
                                 'outcomes': [bool(row['success']) for row in episodes],
                                 'summary_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        if len(checkpoints) > 1:
            raise ValueError(f'{task}: checkpoint mismatch')
        tasks.append({'task': task, 'seeds': seeds, 'variants': variants})
    totals = {variant: sum(row['variants'][variant]['successes'] for row in tasks if variant in row['variants'])
              for variant in ('baseline12', 'ensemble12', 'baseline24', 'ensemble24')}
    report = {'status': 'PASS' if not pending else 'PENDING', 'pending': pending,
              'tasks': tasks, 'partial_totals': totals,
              'scope': 'Three selected/held-out tasks × ten accepted seeds; exploratory, not formal 50x50.'}
    out = DIAG / 'qwen_control_factorial_audit_20261027.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': report['status'], 'pending': pending,
                      'partial_totals': totals}, ensure_ascii=False))
    return 0 if not pending else 2


if __name__ == '__main__':
    raise SystemExit(main())
