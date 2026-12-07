#!/usr/bin/env python3
"""Postflight audit and paired statistics for all raster v6 Qwen arms."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random

BASE = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
DIAG = BASE / 'diagnostics'
MANIFEST = DIAG / 'qwen_detflow_raster_v6_formal_manifest_20261028.json'
SEEDS = DIAG / 'qwen_detflow_raster_v6_paired_v4_seeds_20261028.json'
V4_AUDIT = BASE / 'eval_runs/raster_v4_20261024/queue/direct_audit.json'
OUT = BASE / 'eval_runs/qwen_detflow_raster_v6_20261028/formal_audit.json'


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verified(path: Path) -> tuple[dict, str]:
    data = json.loads(path.read_text())
    recorded = data.pop('manifest_sha256')
    encoded = json.dumps(data, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    if hashlib.sha256(encoded).hexdigest() != recorded:
        raise ValueError(f'Manifest checksum mismatch: {path}')
    return data, recorded


def write(payload: dict) -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix('.json.tmp')
    temp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    temp.replace(OUT)


def pct(rows: list[float], q: float) -> float:
    ordered = sorted(rows)
    point = (len(ordered) - 1) * q
    lo = int(point)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] * (hi - point) + ordered[hi] * (point - lo)


def paired_bootstrap(outcomes: dict[str, dict[str, list[bool]]], tasks: list[str]) -> dict:
    rng = random.Random(20261028)
    arms = list(outcomes)
    baseline = 'baseline12'
    observed = {arm: sum(sum(outcomes[arm][task]) for task in tasks) / 2500 for arm in arms}
    observed_delta = {arm: observed[arm] - observed[baseline] for arm in arms if arm != baseline}
    draws = {arm: [] for arm in arms}
    differences = {arm: [] for arm in arms if arm != baseline}
    for _ in range(5000):
        totals = {arm: 0 for arm in arms}
        for _task in range(50):
            task = tasks[rng.randrange(50)]
            for _seed in range(50):
                index = rng.randrange(50)
                for arm in arms:
                    totals[arm] += int(outcomes[arm][task][index])
        for arm in arms:
            draws[arm].append(totals[arm] / 2500)
        for arm in differences:
            differences[arm].append((totals[arm] - totals[baseline]) / 2500)
    return {'method': 'paired task-and-within-task seed bootstrap', 'resamples': 5000,
            'random_seed': 20261028, 'success_rate': {
                arm: {'observed': observed[arm], 'ci95': [pct(draws[arm], .025), pct(draws[arm], .975)]}
                for arm in arms}, 'delta_vs_baseline': {
                arm: {'observed': observed_delta[arm],
                      'ci95': [pct(differences[arm], .025), pct(differences[arm], .975)]}
                for arm in differences}}


def main() -> int:
    try:
        manifest, manifest_sha = verified(MANIFEST)
        seeds, seed_sha = verified(SEEDS)
        if (manifest['schema'] != 'qwen-detflow-raster-v6-formal50x50/1'
                or manifest['episodes_per_task'] != 50
                or len(manifest['tasks']) != 50
                or manifest['renderer'] != {'camera_shader': 'default', 'rt_samples': None, 'rt_path_depth': None}
                or manifest['accepted_seed_manifest_sha256'] != seed_sha
                or set(manifest['tasks']) != set(seeds['tasks'])
                or seeds['source_audit_sha256'] != sha(V4_AUDIT)
                or manifest['source_v4_audit_sha256'] != sha(V4_AUDIT)):
            raise ValueError('Formal raster v6 manifest protocol mismatch')
        v4 = json.loads(V4_AUDIT.read_text())
        if v4.get('status') != 'PASS' or v4.get('episodes') != 2500:
            raise ValueError('Source v4 audit is not complete')
        if sha(Path(manifest['checkpoint'])) != manifest['checkpoint_sha256']:
            raise ValueError('Checkpoint SHA drift')
        for path, expected in manifest['source_sha256'].items():
            if sha(Path(path)) != expected:
                raise ValueError(f'Frozen source SHA drift: {path}')
        result = {'schema': 'qwen-detflow-raster-v6-postflight/1',
                  'updated_at_utc': now(), 'formal_manifest_sha256': manifest_sha,
                  'paired_seed_manifest_sha256': seed_sha,
                  'checkpoint_sha256': manifest['checkpoint_sha256'],
                  'status': 'PENDING', 'arms': {}, 'errors': []}
        outcomes: dict[str, dict[str, list[bool]]] = {}
        for arm, spec in manifest['arms'].items():
            run = Path(manifest['eval_root']) / f'{spec["alias"]}__demo_randomized' / manifest['run_tag']
            row = {'run_dir': str(run), 'completed_tasks': 0, 'episodes': 0,
                   'successes': 0, 'failed_tasks': [], 'summary_sha256': {}}
            result['arms'][arm] = row
            if not run.is_dir():
                continue
            scheduler_path = run / '.task_scheduler.json'
            meta_path = run / 'run_meta.json'
            if not scheduler_path.is_file() or not meta_path.is_file():
                continue
            scheduler = json.loads(scheduler_path.read_text())
            row['failed_tasks'] = sorted(scheduler.get('failed', {}))
            if row['failed_tasks']:
                result['errors'].append(f'{arm}: scheduler failed tasks {row["failed_tasks"]}')
            meta = json.loads(meta_path.read_text())
            if (meta.get('checkpoint_alias') != spec['alias']
                    or meta.get('checkpoint_path') != manifest['checkpoint']
                    or meta.get('task_config') != manifest['task_config']
                    or int(meta.get('expected_test_num', -1)) != 50
                    or int(meta.get('total_tasks', -1)) != 50
                    or int(meta.get('robotwin_num_slots', -1)) != 1):
                result['errors'].append(f'{arm}: run_meta protocol mismatch')
            arm_outcomes: dict[str, list[bool]] = {}
            for task in manifest['tasks']:
                summary = run / 'tasks' / task / 'summary.json'
                task_meta = run / 'tasks' / task / 'meta.json'
                if not summary.is_file():
                    continue
                data = json.loads(summary.read_text())
                if not task_meta.is_file():
                    result['errors'].append(f'{arm}/{task}: task meta missing')
                    continue
                task_info = json.loads(task_meta.read_text())
                args = task_info.get('usr_args', {})
                episode_seeds = [e.get('seed') for e in data.get('episodes', [])]
                successes = [bool(e.get('success')) for e in data.get('episodes', [])]
                if (data.get('n_episodes') != 50 or len(successes) != 50
                        or [e.get('episode_id') for e in data.get('episodes', [])] != list(range(50))
                        or any(type(e.get('success')) is not bool for e in data.get('episodes', []))
                        or episode_seeds != seeds['tasks'][task]
                        or data.get('successes') != sum(successes)
                        or abs(float(data.get('success_rate', -1)) - sum(successes) / 50) > 1e-9
                        or data.get('task_name') != task
                        or data.get('paired_seed_manifest_sha256') != seed_sha
                        or task_info.get('paired_seed_manifest_sha256') != seed_sha
                        or task_info.get('flow_sampling') != manifest['flow_sampling']
                        or task_info.get('task_config') != manifest['task_config']
                        or args.get('policy_ckpt_path') != manifest['checkpoint']
                        or int(args.get('replan_steps', -1)) != spec['replan_steps']
                        or int(args.get('action_ensemble', -1)) != int(spec['action_ensemble'])
                        or float(args.get('action_ensemble_alpha', -1)) != spec['action_ensemble_alpha']
                        or args.get('skip_get_obs_within_replan') is not True):
                    result['errors'].append(f'{arm}/{task}: summary/seed/control mismatch')
                    continue
                row['completed_tasks'] += 1
                row['episodes'] += 50
                row['successes'] += sum(successes)
                row['summary_sha256'][task] = sha(summary)
                arm_outcomes[task] = successes
            outcomes[arm] = arm_outcomes
            if len(scheduler.get('completed', {})) != row['completed_tasks'] and row['completed_tasks'] == 50:
                result['errors'].append(f'{arm}: scheduler and summaries disagree')
        if result['errors']:
            result['status'] = 'FAIL'
        elif all(row['completed_tasks'] == 50 and row['episodes'] == 2500
                 for row in result['arms'].values()):
            result['paired_statistics'] = paired_bootstrap(outcomes, manifest['tasks'])
            result['status'] = 'PASS'
        write(result)
        print(json.dumps({'status': result['status'], 'arms': {
            arm: {'completed_tasks': row['completed_tasks'], 'episodes': row['episodes'],
                  'successes': row['successes'], 'failed_tasks': row['failed_tasks']}
            for arm, row in result['arms'].items()}, 'errors': result['errors']}, ensure_ascii=False))
        return 0 if result['status'] == 'PASS' else (2 if result['status'] == 'PENDING' else 1)
    except Exception as exc:
        write({'schema': 'qwen-detflow-raster-v6-postflight/1', 'status': 'ERROR',
               'updated_at_utc': now(), 'error': str(exc)})
        raise


if __name__ == '__main__':
    raise SystemExit(main())
