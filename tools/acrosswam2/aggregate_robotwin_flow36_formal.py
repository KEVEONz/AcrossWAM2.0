#!/usr/bin/env python3
"""Aggregate audited Flow36 full50 RoboTwin runs on identical accepted seeds."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from tools.acrosswam2.aggregate_robotwin_paired_eval import (
    _hierarchical_bootstrap_ci,
    _paired_exact_mcnemar,
    canonical_sha256,
    file_sha256,
)


ROOT = Path('/data/models/AcrossWAM2.0')
OVERLAY = Path('/data/vam2_backbone_swap_20261018')
TARGET = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
PROTOCOL = ROOT / 'manifests/robotwin_randomized_full50_seed0_protocol_v1.json'
QWEN = OVERLAY / 'logs/qwen_flow36_full50n50_20261022'
QWEN_MANIFEST = OVERLAY / 'experiments/manifests/qwen_flow36_full50n50_20261022_v2.json'
VAM = TARGET / 'vam2_flow36_paired_full50n50_20261022/queue'
SEED1 = OVERLAY / 'logs/qwen_flow36_seed1_paired_full50n50_20261022'
TASKS = 50
EPISODES = 50


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def checked_manifest(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    recorded = payload.pop('manifest_sha256')
    if recorded != canonical_sha256(payload):
        raise ValueError(f'Manifest checksum mismatch: {path}')
    payload['manifest_sha256'] = recorded
    return payload


def require_terminal(path: Path) -> None:
    state = read_json(path)
    if state.get('status') != 'COMPLETE':
        raise ValueError(f'Formal evaluation is not COMPLETE: {path}')


def load_protocol() -> dict[str, Any]:
    protocol = checked_manifest(PROTOCOL)
    benchmark = protocol['benchmark']
    if (len(benchmark['tasks']) != TASKS or benchmark['episodes_per_task'] != EPISODES
            or benchmark['task_config'] != 'demo_randomized'):
        raise ValueError('Frozen full50 protocol shape changed')
    formal = checked_manifest(QWEN_MANIFEST)
    if (file_sha256(PROTOCOL) != formal['protocol_file_sha256']
            or formal['protocol_path'] != str(PROTOCOL.relative_to(ROOT))):
        raise ValueError('Qwen formal manifest does not bind this protocol')
    return protocol


def load_schedule(protocol: dict[str, Any]) -> dict[str, Any]:
    schedule = checked_manifest(QWEN / 'direct_accepted_seed_schedule.json')
    if (schedule['schema'] != 'robotwin-paired-accepted-seeds/1'
            or schedule['protocol_id'] != protocol['protocol_id']
            or schedule['episodes_per_task'] != EPISODES
            or set(schedule['tasks']) != set(protocol['benchmark']['tasks'])):
        raise ValueError('Accepted-seed schedule differs from full50 protocol')
    for task in protocol['benchmark']['tasks']:
        seeds = schedule['tasks'][task]
        if (len(seeds) != EPISODES or len(set(seeds)) != EPISODES
                or any(type(seed) is not int or seed < 100000 for seed in seeds)):
            raise ValueError(f'Invalid accepted seeds: {task}')
    if file_sha256(QWEN / 'direct_audit.json') != schedule['source_audit_sha256']:
        raise ValueError('Direct audit changed after accepted-seed freeze')
    return schedule


def validated_arm(path: Path, *, method: str, tasks: list[str],
                  schedule: dict[str, Any], expected_gpus: list[int],
                  expected_checkpoint_sha256: str, paired_replay: bool,
                  per_task_key: str = 'tasks') -> tuple[dict, dict]:
    audit = read_json(path)
    if (audit.get('status') != 'PASS' or audit.get('episodes') != TASKS * EPISODES
            or len(audit.get(per_task_key, [])) != TASKS):
        raise ValueError(f'{method}: audit is not a complete 2500-episode PASS')
    rows = audit[per_task_key]
    if [row.get('task') for row in rows] != tasks:
        raise ValueError(f'{method}: task order differs from formal protocol')
    run = Path(audit['run_dir'])
    run_meta_path = run / 'run_meta.json'
    run_meta = read_json(run_meta_path)
    if (run_meta.get('requested_tasks') != tasks
            or run_meta.get('task_config') != 'demo_randomized'
            or run_meta.get('expected_test_num') != EPISODES
            or run_meta.get('num_workers') != len(expected_gpus)
            or [int(value) for value in run_meta.get('gpu_ids', [])] != expected_gpus
            or run_meta.get('robotwin_num_slots') != 1
            or run_meta.get('save_video') is not False
            or run_meta.get('render_device_isolation_requested') is not True):
        raise ValueError(f'{method}: run metadata differs from formal execution contract')
    checkpoint = Path(run_meta['checkpoint_path'])
    checkpoint_sha = file_sha256(checkpoint)
    if checkpoint_sha != expected_checkpoint_sha256:
        raise ValueError(f'{method}: deployed checkpoint changed after formal postflight')
    scheduler = read_json(run / '.task_scheduler.json')
    if (len(scheduler.get('completed', [])) != TASKS
            or scheduler.get('failed') or scheduler.get('pending') or scheduler.get('in_progress')):
        raise ValueError(f'{method}: task scheduler has incomplete or failed work')
    maps = {}
    task_meta_hashes = {}
    successes = 0
    for row in rows:
        task = row['task']
        values = row.get('accepted_seed_results')
        if (row.get('episodes') != EPISODES or not isinstance(values, dict)
                or len(values) != EPISODES
                or set(values) != {str(seed) for seed in schedule['tasks'][task]}
                or any(type(value) is not bool for value in values.values())):
            raise ValueError(f'{method}/{task}: accepted-seed map is not exact')
        count = sum(values.values())
        if row.get('successes') != count:
            raise ValueError(f'{method}/{task}: success count differs from accepted-seed map')
        summary = run / 'tasks' / task / 'summary.json'
        task_meta_path = run / 'tasks' / task / 'meta.json'
        task_meta = read_json(task_meta_path)
        summary_data = read_json(summary)
        if file_sha256(summary) != row.get('summary_sha256'):
            raise ValueError(f'{method}/{task}: raw summary changed after postflight')
        if row.get('meta_sha256') and file_sha256(task_meta_path) != row['meta_sha256']:
            raise ValueError(f'{method}/{task}: raw task metadata changed after postflight')
        controls = task_meta['usr_args']
        episodes = summary_data.get('episodes', [])
        observed = [int(item['seed']) for item in episodes]
        if (summary_data.get('task_name') != task or summary_data.get('n_episodes') != EPISODES
                or len(episodes) != EPISODES or task_meta.get('task_config') != 'demo_randomized'
                or task_meta.get('render_device_isolated') is not True
                or controls.get('resolved_replan_steps') != 12
                or controls.get('resolved_action_ensemble') is not False
                or controls.get('resolved_env_action_type') != 'ee'
                or Path(task_meta['policy_ckpt_path']).resolve() != checkpoint.resolve()
                or summary_data.get('successes') != count
                or set(observed) != set(schedule['tasks'][task])
                or any(type(item.get('success')) is not bool
                       or values.get(str(item['seed'])) is not item['success'] for item in episodes)):
            raise ValueError(f'{method}/{task}: raw task protocol or accepted outcomes changed')
        if paired_replay and (observed != schedule['tasks'][task]
                              or task_meta.get('paired_seed_manifest_sha256') != schedule['manifest_sha256']
                              or summary_data.get('paired_seed_manifest_sha256') != schedule['manifest_sha256']):
            raise ValueError(f'{method}/{task}: exact accepted-seed replay identity missing')
        maps[task] = values
        task_meta_hashes[task] = file_sha256(task_meta_path)
        successes += count
    if (audit.get('successes') != successes
            or not math.isclose(float(audit.get('success_rate', -1)), successes / (TASKS * EPISODES),
                                abs_tol=1e-12, rel_tol=0)):
        raise ValueError(f'{method}: audited aggregate success count/rate is inconsistent')
    return maps, {'audit_path': str(path), 'audit_sha256': file_sha256(path),
                  'run_meta_sha256': file_sha256(run_meta_path),
                  'checkpoint_sha256': checkpoint_sha,
                  'physical_gpu_ids': expected_gpus,
                  'task_meta_sha256': task_meta_hashes,
                  'infrastructure_retry_epoch': scheduler.get('infrastructure_retry_epoch', 0),
                  'run_dir': str(run), 'successes': successes, 'episodes': TASKS * EPISODES,
                  'success_rate': successes / (TASKS * EPISODES),
                  'per_task': {task: {'successes': sum(maps[task].values()), 'episodes': EPISODES}
                               for task in tasks}}


def load_inputs(*, include_vam: bool, include_seed1: bool) -> tuple[list[str], dict, dict, dict]:
    require_terminal(QWEN / 'state.json')
    protocol = load_protocol()
    tasks = protocol['benchmark']['tasks']
    schedule = load_schedule(protocol)
    pair = read_json(QWEN / 'paired_summary.json')
    formal = checked_manifest(QWEN_MANIFEST)
    if (pair.get('status') != 'PASS' or pair.get('exact_accepted_seed_pairing') is not True
            or pair.get('manifest_sha256') != formal['manifest_sha256']
            or pair.get('direct_accepted_seed_schedule_sha256') != schedule['manifest_sha256']
            or pair.get('tasks') != TASKS or pair.get('episodes_per_arm') != TASKS * EPISODES):
        raise ValueError('Qwen seed-0 formal paired postflight is incomplete')
    maps = {}
    sources = {}
    for name, arm in (('qwen_s0_direct', 'direct'), ('qwen_s0_none', 'none')):
        maps[name], sources[name] = validated_arm(QWEN / f'{arm}_audit.json', method=name,
                                                  tasks=tasks, schedule=schedule,
                                                  expected_gpus=formal['gpu_plan'][arm],
                                                  expected_checkpoint_sha256=formal['arms'][arm]['checkpoint_sha256'],
                                                  paired_replay=arm == 'none')
        if pair[f'{arm}_successes'] != sources[name]['successes']:
            raise ValueError(f'Qwen seed-0 {arm} paired summary count changed')
    if include_vam:
        require_terminal(VAM / 'state.json')
        vam_audit = VAM / 'formal_audit.json'
        raw = read_json(vam_audit)
        vam_manifest = checked_manifest(VAM / 'execution_manifest.json')
        if raw.get('manifest_sha256') != vam_manifest['manifest_sha256']:
            raise ValueError('VAM2 formal audit differs from frozen execution manifest')
        maps['vam_flow36_s0'], sources['vam_flow36_s0'] = validated_arm(
            vam_audit, method='vam_flow36_s0', tasks=tasks,
            schedule=schedule, expected_gpus=[0, 4, 6, 7],
            expected_checkpoint_sha256=raw['policy_sha256'],
            paired_replay=True, per_task_key='per_task')
        if (raw.get('seed_manifest_sha256') != schedule['manifest_sha256']
                or vam_manifest['qwen_seed_schedule_sha256'] != schedule['manifest_sha256']):
            raise ValueError('VAM2 formal audit uses a different seed schedule')
    if include_seed1:
        require_terminal(SEED1 / 'state.json')
        seed1_pair = read_json(SEED1 / 'paired_summary.json')
        if (seed1_pair.get('status') != 'PASS' or seed1_pair.get('exact_accepted_seed_pairing') is not True
                or seed1_pair.get('source_seed0_schedule_sha256') != schedule['manifest_sha256']
                or seed1_pair.get('episodes_per_arm') != TASKS * EPISODES):
            raise ValueError('Qwen seed-1 formal paired postflight is incomplete')
        seed1_manifest = checked_manifest(SEED1 / 'execution_manifest.json')
        if seed1_manifest['seed0_seed_schedule_sha256'] != schedule['manifest_sha256']:
            raise ValueError('Qwen seed-1 execution manifest uses a different accepted-seed schedule')
        for name, arm in (('qwen_s1_direct', 'direct'), ('qwen_s1_none', 'none')):
            maps[name], sources[name] = validated_arm(SEED1 / f'{arm}_audit.json', method=name,
                                                      tasks=tasks, schedule=schedule,
                                                      expected_gpus=seed1_manifest['gpu_plan'][arm],
                                                      expected_checkpoint_sha256=seed1_manifest['arms'][arm]['checkpoint_sha256'],
                                                      paired_replay=True)
            if seed1_pair[f'{arm}_successes'] != sources[name]['successes']:
                raise ValueError(f'Qwen seed-1 {arm} paired summary count changed')
    sources['protocol_sha256'] = file_sha256(PROTOCOL)
    sources['qwen_formal_manifest_sha256'] = file_sha256(QWEN_MANIFEST)
    sources['seed_schedule_file_sha256'] = file_sha256(QWEN / 'direct_accepted_seed_schedule.json')
    sources['seed_schedule_manifest_sha256'] = schedule['manifest_sha256']
    sources['qwen_s0_pair_audit_sha256'] = file_sha256(QWEN / 'paired_summary.json')
    if include_vam:
        sources['vam_pair_audit_sha256'] = file_sha256(VAM / 'formal_audit.json')
        sources['vam_execution_manifest_sha256'] = file_sha256(VAM / 'execution_manifest.json')
    if include_seed1:
        sources['qwen_s1_pair_audit_sha256'] = file_sha256(SEED1 / 'paired_summary.json')
        sources['qwen_s1_execution_manifest_sha256'] = file_sha256(SEED1 / 'execution_manifest.json')
    return tasks, schedule, maps, sources


def aggregate_maps(tasks: list[str], schedule: dict[str, Any],
                   maps: dict[str, dict[str, dict[str, bool]]], *,
                   bootstrap_seed: int = 20261022, replicates: int = 10_000) -> dict:
    if not maps:
        raise ValueError('No audited methods to aggregate')
    arrays = {}
    for name, method in maps.items():
        if set(method) != set(tasks):
            raise ValueError(f'{name}: task set differs from frozen protocol')
        rows = []
        for task in tasks:
            seeds = schedule['tasks'][task]
            values = method[task]
            if set(values) != {str(seed) for seed in seeds} or any(type(x) is not bool for x in values.values()):
                raise ValueError(f'{name}/{task}: accepted-seed map differs from schedule')
            rows.append([int(values[str(seed)]) for seed in seeds])
        arrays[name] = np.asarray(rows, dtype=np.int8)
    shape = next(iter(arrays.values())).shape
    if any(array.shape != shape for array in arrays.values()):
        raise ValueError('Methods have different task/episode shapes')
    keys = [[task, int(seed)] for task in tasks for seed in schedule['tasks'][task]]
    key_sha = hashlib.sha256(json.dumps(keys, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    rates = {name: {'successes': int(array.sum()), 'episodes': int(array.size),
                    'success_rate': float(array.mean()),
                    'per_task_successes': {task: int(array[index].sum())
                                           for index, task in enumerate(tasks)}}
             for name, array in arrays.items()}
    pairwise = {}
    names = list(arrays)
    for left_index, left_name in enumerate(names):
        for right_name in names[left_index + 1:]:
            left, right = arrays[left_name], arrays[right_name]
            delta = right.astype(np.float64) - left.astype(np.float64)
            ci_low, ci_high = _hierarchical_bootstrap_ci(
                delta, bootstrap_seed=bootstrap_seed, replicates=replicates)
            pairwise[f'{right_name}_minus_{left_name}'] = {
                'left_method': left_name, 'right_method': right_name,
                'success_rate_difference': float(delta.mean()),
                'task_cluster_episode_bootstrap_ci95': [ci_low, ci_high],
                **_paired_exact_mcnemar(left.ravel(), right.ravel()),
            }
    ordered = sorted(pairwise, key=lambda key: pairwise[key]['two_sided_exact_mcnemar_p'])
    running = 0.0
    count = len(ordered)
    for rank, key in enumerate(ordered):
        unadjusted = pairwise[key]['two_sided_exact_mcnemar_p']
        running = max(running, min(1.0, (count - rank) * unadjusted))
        pairwise[key]['holm_adjusted_p_across_reported_pairs'] = running
    return {'tasks': len(tasks), 'episodes_per_task': shape[1],
            'exact_paired_keys_sha256': key_sha, 'methods': rates, 'pairwise': pairwise,
            'statistics_scope': ('Within these evaluated checkpoints and task/accepted-seed keys. '
                                 'Task-cluster/episode bootstrap does not resample training seeds; '
                                 'two training seeds do not establish population-level stability. '
                                 'Holm adjustment covers all pairwise comparisons in this report.')}


def build(*, include_vam: bool, include_seed1: bool,
          bootstrap_seed: int = 20261022, replicates: int = 10_000) -> dict:
    tasks, schedule, maps, sources = load_inputs(include_vam=include_vam,
                                                 include_seed1=include_seed1)
    results = aggregate_maps(tasks, schedule, maps,
                             bootstrap_seed=bootstrap_seed, replicates=replicates)
    return {'schema': 'robotwin-flow36-full50-formal-aggregation/1',
            'status': 'PASS', 'time': datetime.now().astimezone().isoformat(),
            'protocol_id': load_protocol()['protocol_id'],
            'source_files': sources, 'bootstrap_seed': bootstrap_seed,
            'bootstrap_replicates': replicates, **results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--include-vam', action='store_true')
    parser.add_argument('--include-seed1', action='store_true')
    parser.add_argument('--bootstrap-seed', type=int, default=20261022)
    parser.add_argument('--replicates', type=int, default=10_000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.replicates < 100:
        raise ValueError('At least 100 bootstrap replicates are required')
    report = build(include_vam=args.include_vam, include_seed1=args.include_seed1,
                   bootstrap_seed=args.bootstrap_seed, replicates=args.replicates)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': report['status'], 'methods': list(report['methods']),
                      'tasks': report['tasks'], 'episodes_per_task': report['episodes_per_task'],
                      'output': str(args.output)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
