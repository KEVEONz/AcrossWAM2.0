#!/usr/bin/env python3
"""Freeze descriptive timing for completed tasks in the live Qwen formal run.

The action-step rate here is simulator throughput per task worker. It is not
the policy's physical-robot control frequency or a formal success-rate result.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path


RUN = Path(
    '/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/'
    'robotwin_qwen_flow36_full50n50_20261022/'
    'qwen_flow36_direct_75k_best__demo_randomized/formal_full50n50_20261022'
)
MANIFEST = Path(
    '/data/vam2_backbone_swap_20261018/experiments/manifests/'
    'qwen_flow36_full50n50_20261022_v2.json'
)
PHASES = ('seeking', 'starting', 'waiting_obs', 'running')
TIMING_SCOPE = 'current attempt only; legacy episodes and interrupted attempts may lack phase timing'


def read_hashed(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def finite_nonnegative(value: object, label: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number < 0:
        raise ValueError(f'Invalid nonnegative timing {label}: {value!r}')
    return number


def audit() -> dict:
    manifest, manifest_sha = read_hashed(MANIFEST)
    if (manifest['status'] != 'FROZEN'
            or manifest['run_tag'] != RUN.name
            or manifest['arms']['direct']['alias'] not in str(RUN)
            or manifest['gpu_plan']['direct'] != [0, 4, 6]):
        raise ValueError('Formal direct run does not match its frozen manifest')

    scheduler_path = RUN / '.task_scheduler.json'
    scheduler, scheduler_sha = read_hashed(scheduler_path)
    run_meta_path = RUN / 'run_meta.json'
    run_meta, run_meta_sha = read_hashed(run_meta_path)
    partition = {key: len(scheduler[key]) for key in
                 ('completed', 'in_progress', 'pending', 'failed')}
    task_sets = {key: set(scheduler[key]) for key in partition}
    expected_tasks = run_meta['requested_tasks']
    if (sum(partition.values()) != 50 or len(expected_tasks) != 50
            or set(expected_tasks) != set.union(*task_sets.values())
            or sum(len(names) for names in task_sets.values()) != len(set.union(*task_sets.values()))
            or run_meta['gpu_ids'] != ['0', '4', '6'] or run_meta['num_workers'] != 3
            or run_meta['expected_test_num'] != 50):
        raise ValueError(f'Formal task partition is invalid: {partition}')
    completed = sorted(scheduler['completed'])
    if not completed:
        raise ValueError('No completed formal tasks to audit')

    totals = {name: 0.0 for name in ('elapsed_sec', 'obs_wait_sec', 'infer_wait_sec')}
    totals.update({'action_steps': 0, 'model_queries': 0, 'cached_action_hits': 0,
                   'obs_fetch_count': 0, 'obs_skip_count': 0})
    phase_seconds = {name: 0.0 for name in PHASES}
    task_rows = []
    for task in completed:
        info = scheduler['completed'][task]
        if info['status'] != 'ok' or info['exit_code'] != 0:
            raise ValueError(f'Completed scheduler task was not successful: {task}')
        summary_path = RUN / 'tasks' / task / 'summary.json'
        summary, summary_sha = read_hashed(summary_path)
        episodes = summary['episodes']
        if (summary['task_name'] != task or summary['task_config'] != 'demo_randomized'
                or summary['n_episodes'] != 50 or len(episodes) != 50
                or {int(row['episode_id']) for row in episodes} != set(range(50))
                or summary['num_slots'] != 1
                or not summary['skip_get_obs_within_replan']):
            raise ValueError(f'Completed task violates 50-episode single-slot contract: {task}')
        if summary['successes'] != sum(bool(row['success']) for row in episodes):
            raise ValueError(f'Success counter disagrees with episode rows: {task}')
        recovery = summary['recovery']
        if (recovery['preserved_episodes'] or recovery['legacy_perf_incomplete']
                or summary['phase_seconds_scope'] != TIMING_SCOPE):
            raise ValueError(f'Task timing excludes earlier recovery attempts: {task}')
        steps = sum(int(row['steps']) for row in episodes)
        if (any(int(row['steps']) < 1 for row in episodes)
                or steps != summary['model_queries'] + summary['cached_action_hits']
                or summary['model_queries'] != summary['obs_fetch_count']
                or summary['cached_action_hits'] != summary['obs_skip_count']):
            raise ValueError(f'Action-step/query counters disagree: {task}')

        elapsed = finite_nonnegative(summary['elapsed_sec'], f'{task}/elapsed')
        if elapsed <= 0:
            raise ValueError(f'Zero task elapsed time: {task}')
        infer = finite_nonnegative(summary['infer_wait_sec'], f'{task}/infer')
        for name in ('elapsed_sec', 'obs_wait_sec', 'infer_wait_sec'):
            totals[name] += finite_nonnegative(summary[name], f'{task}/{name}')
        for name in PHASES:
            phase_seconds[name] += finite_nonnegative(
                summary['phase_seconds'].get(name, 0.0), f'{task}/{name}')
        for name in ('model_queries', 'cached_action_hits', 'obs_fetch_count', 'obs_skip_count'):
            totals[name] += int(summary[name])
        totals['action_steps'] += steps
        task_rows.append({
            'task': task, 'summary_path': str(summary_path), 'summary_sha256': summary_sha,
            'action_steps': steps, 'elapsed_sec': elapsed,
            'simulator_steps_per_worker_task_wall_second': steps / elapsed,
            'policy_query_wait_fraction_of_task_wall': infer / elapsed,
        })

    elapsed = totals['elapsed_sec']
    active = phase_seconds['running'] + phase_seconds['waiting_obs'] + totals['infer_wait_sec']
    if active <= 0:
        raise ValueError('No measured rollout time')
    return {
        'schema': 'robotwin-formal-direct-timing-prefix/1',
        'status': 'PARTIAL_FORMAL_RUN_TIMING_NOT_CONTROL_HZ',
        'snapshot_time': datetime.now().astimezone().isoformat(),
        'scope': ('Completed 50-episode direct-arm tasks only, with complete current-attempt '
                  'timing. Task-order-biased prefix; timing is per simulator worker, not physical '
                  'control Hz, model latency, or a formal aggregate success rate.'),
        'run': str(RUN), 'frozen_manifest_path': str(MANIFEST),
        'frozen_manifest_sha256': manifest_sha,
        'scheduler_path': str(scheduler_path), 'scheduler_sha256_at_audit': scheduler_sha,
        'run_meta_path': str(run_meta_path), 'run_meta_sha256': run_meta_sha,
        'partition_at_audit': partition,
        'failed_task_names_at_audit': sorted(scheduler['failed']),
        'completed_episodes': 50 * len(completed),
        'totals': totals, 'phase_seconds': phase_seconds,
        'phase_fraction_of_completed_task_wall': {
            name: seconds / elapsed for name, seconds in phase_seconds.items()
        },
        'policy_query_wait_fraction_of_completed_task_wall': totals['infer_wait_sec'] / elapsed,
        'measured_active_rollout_phase_fraction': {
            'running': phase_seconds['running'] / active,
            'waiting_obs': phase_seconds['waiting_obs'] / active,
            'policy_query_wait': totals['infer_wait_sec'] / active,
        },
        'simulator_steps_per_worker_task_wall_second': totals['action_steps'] / elapsed,
        'simulator_steps_per_measured_active_rollout_second': totals['action_steps'] / active,
        'completed_task_summaries': task_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in (
        'status', 'partition_at_audit', 'completed_episodes',
        'simulator_steps_per_worker_task_wall_second',
        'policy_query_wait_fraction_of_completed_task_wall',
        'measured_active_rollout_phase_fraction')}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
