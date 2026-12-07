#!/usr/bin/env python3
"""Freeze completed RoboTwin 50x2 coverage outcomes without calling them formal rates."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path


EVAL_ROOT = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs')
RUNS = {
    'qwen_direct': EVAL_ROOT / 'robotwin_qwen_flow36_full50x2_20261022'
        / 'qwen_flow36_direct_75k_best__demo_randomized/coverage_full50x2_20261022',
    'qwen_none': EVAL_ROOT / 'robotwin_qwen_flow36_full50x2_20261022'
        / 'qwen_flow36_none_75k_best__demo_randomized/coverage_full50x2_20261022',
    'vam2_l1': EVAL_ROOT / 'robotwin_vam2_full50x2_20261022'
        / 'vam2_multiview_full75k_s0_best__demo_randomized/coverage_full50x2_20261022',
    'vam2_selected10': EVAL_ROOT / 'robotwin_vam2_full75k_screen_20261021'
        / 'vam2_multiview_full75k_s0_best__demo_randomized/screen_sys10x2_20261021',
}


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            value.update(block)
    return value.hexdigest()


def load_run(name: str, run: Path) -> dict:
    meta_path = run / 'run_meta.json'
    scheduler_path = run / '.task_scheduler.json'
    meta = json.loads(meta_path.read_text())
    scheduler = json.loads(scheduler_path.read_text())
    expected_tasks = 10 if name == 'vam2_selected10' else 50
    if (meta['task_config'] != 'demo_randomized'
            or meta['expected_test_num'] != 2
            or meta['total_tasks'] != expected_tasks
            or meta['robotwin_num_slots'] != 1
            or meta['render_device_isolation_requested'] is not True):
        raise ValueError(f'Run contract drift: {name}')
    partitions = {key: len(scheduler[key]) for key in
                  ('completed', 'in_progress', 'pending', 'failed')}
    if sum(partitions.values()) != expected_tasks or partitions['failed']:
        raise ValueError(f'Scheduler partition failed: {name}: {partitions}')
    rows = {}
    for task in scheduler['completed']:
        summary_path = run / 'tasks' / task / 'summary.json'
        task_meta_path = run / 'tasks' / task / 'meta.json'
        summary = json.loads(summary_path.read_text())
        task_meta = json.loads(task_meta_path.read_text())
        controls = task_meta['usr_args']
        episodes = summary['episodes']
        if (summary['task_name'] != task or summary['n_episodes'] != 2
                or len(episodes) != 2 or len({int(ep['seed']) for ep in episodes}) != 2
                or summary['successes'] != sum(bool(ep['success']) for ep in episodes)
                or Path(task_meta['policy_ckpt_path']).resolve()
                != Path(meta['checkpoint_path']).resolve()
                or task_meta['render_device_isolated'] is not True
                or controls['resolved_replan_steps'] != 12
                or controls['resolved_action_ensemble'] is not False
                or controls['skip_get_obs_within_replan'] is not True):
            raise ValueError(f'Completed task contract failed: {name}/{task}')
        rows[task] = {
            'successes': summary['successes'],
            'episodes': [{'seed': int(ep['seed']), 'success': bool(ep['success']),
                          'steps': int(ep['steps'])} for ep in episodes],
            'summary_path': str(summary_path),
            'summary_sha256': digest(summary_path),
            'meta_sha256': digest(task_meta_path),
        }
    return {
        'run_dir': str(run), 'run_meta_sha256': digest(meta_path),
        'scheduler_sha256_at_snapshot': digest(scheduler_path),
        'checkpoint_path': meta['checkpoint_path'],
        'gpu_ids': meta['gpu_ids'], 'partition': partitions,
        'completed_episodes': 2 * len(rows),
        'completed_successes': sum(row['successes'] for row in rows.values()),
        'completed_tasks': dict(sorted(rows.items())),
    }


def compare(a: dict, b: dict) -> dict:
    tasks_a = a['completed_tasks']
    tasks_b = b['completed_tasks']
    common = sorted(set(tasks_a) & set(tasks_b))
    exact_seed_tasks = []
    mismatched_seed_tasks = []
    outcome_disagreements = []
    matched_seed_episode_pairs = 0
    first_successes_on_matched_seeds = 0
    second_successes_on_matched_seeds = 0
    first_only_successes = 0
    second_only_successes = 0
    for task in common:
        episodes_a = {ep['seed']: ep['success'] for ep in tasks_a[task]['episodes']}
        episodes_b = {ep['seed']: ep['success'] for ep in tasks_b[task]['episodes']}
        for seed in set(episodes_a) & set(episodes_b):
            first, second = episodes_a[seed], episodes_b[seed]
            matched_seed_episode_pairs += 1
            first_successes_on_matched_seeds += int(first)
            second_successes_on_matched_seeds += int(second)
            first_only_successes += int(first and not second)
            second_only_successes += int(second and not first)
        if set(episodes_a) == set(episodes_b):
            exact_seed_tasks.append(task)
            for seed in sorted(episodes_a):
                if episodes_a[seed] != episodes_b[seed]:
                    outcome_disagreements.append({'task': task, 'seed': seed,
                                                  'first_success': episodes_a[seed],
                                                  'second_success': episodes_b[seed]})
        else:
            mismatched_seed_tasks.append(task)
    return {'common_tasks': common,
            'first_successes_on_common': sum(tasks_a[task]['successes'] for task in common),
            'second_successes_on_common': sum(tasks_b[task]['successes'] for task in common),
            'episodes_per_arm_on_common': 2 * len(common),
            'matched_seed_episode_pairs': matched_seed_episode_pairs,
            'first_successes_on_matched_seeds': first_successes_on_matched_seeds,
            'second_successes_on_matched_seeds': second_successes_on_matched_seeds,
            'first_only_successes': first_only_successes,
            'second_only_successes': second_only_successes,
            'exact_seed_tasks': exact_seed_tasks,
            'mismatched_seed_tasks': mismatched_seed_tasks,
            'exact_seed_outcome_disagreements': outcome_disagreements}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    runs = {name: load_run(name, path) for name, path in RUNS.items()}
    common_all = sorted(set.intersection(*(set(runs[name]['completed_tasks']) for name in
                                          ('qwen_direct', 'qwen_none', 'vam2_l1'))))
    payload = {
        'schema': 'robotwin-coverage-prefix-outcomes/1',
        'status': 'DESCRIPTIVE_PREFIX_NOT_FORMAL',
        'snapshot_time': datetime.now().astimezone().isoformat(),
        'runs': runs,
        'comparisons': {
            'qwen_direct_vs_none': compare(runs['qwen_direct'], runs['qwen_none']),
            'qwen_direct_vs_vam2_l1': compare(runs['qwen_direct'], runs['vam2_l1']),
            'qwen_none_vs_vam2_l1': compare(runs['qwen_none'], runs['vam2_l1']),
            'vam2_selected10_vs_coverage': compare(runs['vam2_selected10'], runs['vam2_l1']),
            'all_three_coverage_common_tasks': {
                'tasks': common_all, 'episodes_per_arm': 2 * len(common_all),
                'successes': {name: sum(runs[name]['completed_tasks'][task]['successes']
                                        for task in common_all)
                              for name in ('qwen_direct', 'qwen_none', 'vam2_l1')},
            },
        },
        'limitations': [
            'Coverage prefixes are task-order selected and have only two episodes per task.',
            'Independent accepted seeds do not pair across runs unless exact seed sets match.',
            'Selected10 and coverage runs did not freeze evaluation-source hashes at launch; an outcome difference cannot be attributed to GPU or model alone.',
            'The old coverage instruction generator was not deterministic per accepted seed; equal task and seed do not prove equal language instruction.',
            'No result here substitutes for the registered paired 50x50 postflight.',
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': payload['status'],
                      'completed': {name: row['partition']['completed'] for name, row in runs.items()},
                      'successes': {name: row['completed_successes'] for name, row in runs.items()},
                      'all_three_common': len(common_all),
                      'selected_coverage_disagreements': len(payload['comparisons']['vam2_selected10_vs_coverage']['exact_seed_outcome_disagreements'])},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
