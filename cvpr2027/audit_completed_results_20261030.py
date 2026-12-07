#!/usr/bin/env python3
"""Recompute completed result additions from raw episodes and frozen receipts.

This is a read-only audit of the experiment tree. It writes only manuscript
tables and a small, hash-bound evidence bundle inside this source directory.
Historical LIBERO checkpoint hashes are retained as metadata. The full
RoboTwin control checkpoint and frozen sources are revalidated by this audit.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
DIAG = BASE / 'diagnostics'
EVIDENCE = HERE / 'results_20261030'
SOURCES: dict[str, dict] = {}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def capture(path: Path) -> bytes:
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    archive = f'results_20261030/sources/{digest}_{path.name}'
    target = HERE / archive
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    SOURCES[str(path)] = {'sha256': digest, 'bytes': len(data), 'archive': archive}
    return data


def read(path: Path):
    return json.loads(capture(path))


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def audit_full_raster() -> dict:
    manifest = read(DIAG / 'qwen_detflow_raster_v6_formal_manifest_20261028.json')
    seeds = read(DIAG / 'qwen_detflow_raster_v6_paired_v4_seeds_20261028.json')
    for payload in (manifest, seeds):
        unsigned = {k: v for k, v in payload.items() if k != 'manifest_sha256'}
        encoded = json.dumps(unsigned, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
        require(hashlib.sha256(encoded).hexdigest() == payload['manifest_sha256'],
                'Full raster manifest checksum mismatch')
    audit = read(BASE / 'eval_runs/qwen_detflow_raster_v6_20261028/formal_audit.json')
    capture(DIAG / 'audit_qwen_detflow_raster_v6_20261028.py')
    require(audit['status'] == 'PASS' and not audit['errors'], 'Full raster postflight incomplete')
    require(audit['formal_manifest_sha256'] == manifest['manifest_sha256']
            and audit['paired_seed_manifest_sha256'] == seeds['manifest_sha256'],
            'Full raster postflight manifest mismatch')
    require(len(manifest['tasks']) == 50 and set(manifest['tasks']) == set(seeds['tasks'])
            and manifest['episodes_per_task'] == 50, 'Full raster task population mismatch')
    require(manifest['renderer'] == {'camera_shader': 'default', 'rt_samples': None, 'rt_path_depth': None},
            'Full raster renderer mismatch')
    require(sha(Path(manifest['checkpoint'])) == manifest['checkpoint_sha256'],
            'Full raster checkpoint SHA mismatch')
    for path, expected in manifest['source_sha256'].items():
        require(sha(Path(path)) == expected, f'Full raster frozen source changed: {path}')
    rows = {}
    for arm, spec in manifest['arms'].items():
        frozen = audit['arms'][arm]
        require(frozen['completed_tasks'] == 50 and frozen['episodes'] == 2500
                and not frozen['failed_tasks'], 'Full raster arm incomplete')
        run = Path(frozen['run_dir'])
        scheduler = read(run / '.task_scheduler.json')
        capture(run / 'run_meta.json')
        require(len(scheduler['completed']) == 50 and not scheduler['failed']
                and not scheduler['pending'] and not scheduler['in_progress'], 'Full raster scheduler incomplete')
        outcomes = {}
        for task in manifest['tasks']:
            path = run / 'tasks' / task / 'summary.json'
            summary, meta = read(path), read(path.parent / 'meta.json')
            require(sha(path) == frozen['summary_sha256'][task], 'Full raster summary SHA mismatch')
            episodes = summary['episodes']
            args = meta['usr_args']
            require(summary['n_episodes'] == len(episodes) == 50
                    and [e['seed'] for e in episodes] == seeds['tasks'][task]
                    and len(set(seeds['tasks'][task])) == 50
                    and [e['episode_id'] for e in episodes] == list(range(50)), 'Full raster pairing mismatch')
            require(all(type(e['success']) is bool and not e.get('error') and e['steps'] > 0
                        for e in episodes), 'Full raster invalid episode')
            require(summary['successes'] == sum(e['success'] for e in episodes)
                    and meta['flow_sampling'] == 'episode_seed_query_index_v1'
                    and meta['paired_seed_manifest_sha256'] == seeds['manifest_sha256']
                    and args['policy_ckpt_path'] == manifest['checkpoint']
                    and args['resolved_replan_steps'] == spec['replan_steps']
                    and args['resolved_action_ensemble'] == spec['action_ensemble']
                    and args['skip_get_obs_within_replan'] is True, 'Full raster control mismatch')
            outcomes[task] = [e['success'] for e in episodes]
        successes = sum(sum(v) for v in outcomes.values())
        require(successes == frozen['successes'], 'Full raster aggregate mismatch')
        require(abs(audit['paired_statistics']['success_rate'][arm]['observed'] - successes / 2500) < 1e-12,
                'Full raster statistic mismatch')
        rows[arm] = {'successes': successes, 'episodes': 2500,
                     'replan_steps': spec['replan_steps'], 'ensemble': spec['action_ensemble'],
                     'per_task_successes': {k: sum(v) for k, v in outcomes.items()}}
    for arm in ('ensemble12', 'replan24'):
        delta = (rows[arm]['successes'] - rows['baseline12']['successes']) / 2500
        require(abs(audit['paired_statistics']['delta_vs_baseline'][arm]['observed'] - delta) < 1e-12,
                'Full raster paired effect mismatch')
    require([rows[x]['successes'] for x in ('baseline12', 'ensemble12', 'replan24')] == [496, 994, 1000],
            'Unexpected full raster result; inspect revised manuscript cells')
    return {'arms': rows, 'paired_statistics': audit['paired_statistics'],
            'scope': 'One fixed Qwen Direct checkpoint; 50 tasks x 50 identical accepted seeds per arm. Bootstrap resamples tasks and seeds, not training runs.',
            'checkpoint_sha256_revalidated': manifest['checkpoint_sha256']}


def audit_vam2() -> list[dict]:
    base = BASE / 'libero_vam2_20261026'
    rows = []
    for route, expected in [('higher_rate_restart', [0, 0, 9, 5]),
                            ('lower_rate_continuation', [0, 1, 8, 10])]:
        low = route.startswith('lower')
        config_paths = list((base / 'runs').glob(
            '*100000_lowlr*/config.json' if low else '*100000_s0*/config.json'))
        require(len(config_paths) == 1, f'{route}: ambiguous configuration')
        config = read(config_paths[0])
        settings = config['framework']['acrosswam2']
        require(settings['vlm']['freeze_vision'] and settings['vlm']['freeze_text'],
                'VAM2 native backbone must remain frozen')
        require(settings['world']['mode'] == 'none' and settings['action']['kind'] == 'l1',
                'VAM2 branch is no-world/L1')
        trainer = config['trainer']
        require(config['seed'] == 0 and trainer['max_train_steps'] == 100000,
                'VAM2 training seed/budget mismatch')
        counts = []
        for step, successes in zip((30000, 50000, 75000, 100000), expected):
            run = (f'libero10_vam2_long_budget_lowlr_step{step}_s0_20261027'
                   if low else f'libero10_vam2_long_budget_step{step}_s0_20261026')
            suite = base / 'eval_runs' / run / 'benchmark_t10e10_chunk8/suites/libero_10'
            summary = read(suite / 'summary.json')
            audit = read(suite / 'postflight_audit.json')
            episodes = [json.loads(line) for line in capture(suite / 'episodes.jsonl').splitlines() if line]
            keys = [(int(e['task_id']), int(e['episode_idx'])) for e in episodes]
            require(len(keys) == len(set(keys)) == 100 and set(keys) == {
                (t, e) for t in range(10) for e in range(10)}, f'{run}: incomplete keys')
            count = sum(bool(e['success']) for e in episodes)
            require(count == summary['total_successes'] == audit['successes'] == successes,
                    f'{run}: success count mismatch')
            require(audit['status'] == 'PASS' and not audit['failures'] and audit['episode_errors'] == 0,
                    f'{run}: postflight failed')
            require(all(not e.get('error') and e['num_actions'] > 0 for e in episodes),
                    f'{run}: invalid episode')
            require(summary['seed'] == 0 and summary['num_trials_per_task'] == 10
                    and summary['task_suite_name'] == 'libero_10'
                    and summary['total_episodes'] == 100, f'{run}: protocol mismatch')
            require(sha(suite / 'summary.json') == audit['summary_sha256']
                    and sha(suite / 'episodes.jsonl') == audit['episodes_sha256'],
                    f'{run}: historical receipt hash mismatch')
            log = capture(suite / 'eval.log').decode(errors='replace')
            require('eval_action_chunk_len: 8' in log, f'{run}: chunk protocol missing')
            counts.append(count)
        rows.append({'route': route, 'base_learning_rate': trainer['learning_rate']['base'],
                     'resume_step': int(Path(trainer['resume_from_checkpoint']).name.split('_')[-1]),
                     'steps': [30000, 50000, 75000, 100000], 'successes_out_of_100': counts})
    return rows


def audit_factorial() -> list[dict]:
    script = DIAG / 'audit_qwen_control_factorial_20261027.py'
    capture(script)
    spec = importlib.util.spec_from_file_location('historical_factorial', script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    frozen = read(DIAG / 'qwen_control_factorial_audit_20261027.json')
    require(frozen['status'] == 'PASS' and not frozen['pending'], 'Incomplete factorial')
    rows = []
    checkpoints = set()
    for task in frozen['tasks']:
        variants = {}
        for arm, folder in module.ROOTS[task['task']].items():
            path = module.locate(task['task'], arm, folder)
            require(path is not None, f'Missing factorial source: {task["task"]}/{arm}')
            summary, meta = read(path), read(path.parent / 'meta.json')
            episodes = summary['episodes']
            expected = task['variants'][arm]
            require(sha(path) == expected['summary_sha256'], 'Factorial source hash mismatch')
            require(summary['n_episodes'] == len(episodes) == 10
                    and [int(e['seed']) for e in episodes] == task['seeds']
                    and len(set(task['seeds'])) == 10, 'Factorial pairing mismatch')
            outcomes = [bool(e['success']) for e in episodes]
            require(outcomes == expected['outcomes']
                    and sum(outcomes) == expected['successes'] == summary['successes'],
                    'Factorial raw outcome mismatch')
            args = meta['usr_args']
            require(args['resolved_replan_steps'] == (12 if arm.endswith('12') else 24)
                    and args['resolved_action_ensemble'] == arm.startswith('ensemble'),
                    'Factorial control identity mismatch')
            require(meta['flow_sampling'] == summary['flow_sampling'] == 'episode_seed_query_index_v1'
                    and meta['task_config'] == 'demo_randomized'
                    and args['resolved_robotwin_mode'] == 'eef', 'Factorial protocol mismatch')
            require(all(not e.get('error') and e['steps'] > 0 for e in episodes),
                    'Factorial invalid episode')
            checkpoints.add(meta['policy_ckpt_path'])
            variants[arm] = sum(outcomes)
        rows.append({'task': task['task'], 'seeds': task['seeds'], 'successes_out_of_10': variants})
    require(len(checkpoints) == 1, 'Factorial checkpoint mismatch')
    require({arm: sum(r['successes_out_of_10'][arm] for r in rows)
             for arm in frozen['partial_totals']} == frozen['partial_totals'], 'Factorial total mismatch')
    return rows


def audit_replanning() -> dict:
    pilot = read(DIAG / 'qwen_replan4_pilot_20261027/paired_first10_audit.json')
    holdout = read(DIAG / 'qwen_replan4_holdout_20261027/holdout_paired_audit.json')
    require(pilot['status'] == holdout['status'] == 'PASS', 'Replanning audit incomplete')
    # Resolve the exact historical summaries by digest, including the old 50-episode runs.
    candidates = list(DIAG.glob('qwen_replan*20261027/**/summary.json'))
    reference = BASE / 'eval_runs/raster_v4_20261024/formal_runs'
    candidates += list(reference.glob('**/tasks/*/summary.json'))
    by_hash = {sha(p): p for p in candidates}
    checkpoints = set()
    def verify(digest, seeds, expected_outcomes, steps):
        require(digest in by_hash, f'Replanning raw summary missing: {digest}')
        path = by_hash[digest]
        summary = read(path)
        meta = read(path.parent / 'meta.json')
        raw = summary['episodes'][:10]
        require([int(e['seed']) for e in raw] == seeds
                and [bool(e['success']) for e in raw] == expected_outcomes,
                'Replanning raw pairing/outcomes mismatch')
        require(meta['usr_args']['resolved_replan_steps'] == steps
                and meta['task_config'] == 'demo_randomized', 'Replanning metadata mismatch')
        require(all(not e.get('error') and e['steps'] > 0 for e in raw),
                'Replanning invalid episode')
        checkpoints.add(meta['policy_ckpt_path'])
    for row in pilot['tasks']:
        for prefix, outcome_key in [('original', 'original_replan12'),
                                    ('repeat', 'repeat_replan12'), ('pilot', 'replan4')]:
            verify(row[prefix + '_summary_sha256'], row['seeds'],
                   [e[outcome_key] for e in row['paired_outcomes']],
                   4 if prefix == 'pilot' else 12)
    seeds = [e['seed'] for e in holdout['paired_outcomes']]
    for arm in ('replan4', 'replan12'):
        verify(holdout[arm + '_summary_sha256'], seeds,
               [e[arm] for e in holdout['paired_outcomes']], 4 if arm == 'replan4' else 12)
    require(len(checkpoints) == 1, 'Replanning checkpoint mismatch')
    totals = {
        'four_step_40': sum(r['pilot_replan4_successes'] for r in pilot['tasks']) + holdout['replan4_successes'],
        'contemporary_twelve_step_40': sum(r['repeat_replan12_successes'] for r in pilot['tasks']) + holdout['replan12_successes'],
        'historical_twelve_step_30': sum(r['original_replan12_successes'] for r in pilot['tasks']),
        'repeat_twelve_step_30': sum(r['repeat_replan12_successes'] for r in pilot['tasks']),
    }
    require(list(totals.values()) == [13, 26, 7, 22], 'Replanning totals mismatch')
    return totals


def main() -> None:
    full_raster = audit_full_raster()
    vam2 = audit_vam2()
    factorial = audit_factorial()
    replanning = audit_replanning()
    # Cross-check the authored LaTeX cells against the independently recomputed counts.
    tables = HERE / 'tables'
    full_tex = (tables / 'robotwin_full_controls_cvpr.tex').read_text()
    for arm, label in [('baseline12', '12-step, no ensemble'),
                       ('ensemble12', '12-step, ensemble'), ('replan24', '24-step, no ensemble')]:
        row = full_raster['arms'][arm]
        expected = [f"{row['successes']:,}", f"{row['successes'] / 25:.2f}"]
        require(any(line.startswith(label + ' &')
                    and re.findall(r'&\s*([\d,.]+)', line) == expected for line in full_tex.splitlines()),
                'Full raster LaTeX rates disagree')
    for arm, label in [('ensemble12', '12-step, ensemble'), ('replan24', '24-step, no ensemble')]:
        stat = full_raster['paired_statistics']['delta_vs_baseline'][arm]
        require(any(line.startswith(label + ' &')
                    and f"+{stat['observed'] * 100:.2f}" in line
                    and f"[+{stat['ci95'][0] * 100:.2f}, +{stat['ci95'][1] * 100:.2f}]" in line
                    for line in full_tex.splitlines()), 'Full raster LaTeX interval disagrees')
    factorial_tex = (tables / 'robotwin_control_factorial_cvpr.tex').read_text()
    for row in factorial:
        label = row['task'].replace('_', r'\_')
        cells = [str(row['successes_out_of_10'][a])
                 for a in ('baseline12', 'ensemble12', 'baseline24', 'ensemble24')]
        require(any(label in line and re.findall(r'&\s*(\d+)', line) == cells
                    for line in factorial_tex.splitlines()), 'Factorial LaTeX cells disagree')
    vam2_tex = (tables / 'vam2_libero_long_budget_cvpr.tex').read_text()
    for row, label in zip(vam2, ('Higher-rate restart', 'Lower-rate continuation')):
        require(any(label in line and re.findall(r'&\s*(\d+)', line)
                    == [str(x) for x in row['successes_out_of_100']]
                    for line in vam2_tex.splitlines()), 'VAM2 LaTeX cells disagree')
    EVIDENCE.mkdir(exist_ok=True)
    with (EVIDENCE / 'robotwin_full_controls_per_task.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['task', 'baseline12', 'ensemble12', 'replan24', 'episodes_per_arm'])
        for task in full_raster['arms']['baseline12']['per_task_successes']:
            writer.writerow([task, *[full_raster['arms'][a]['per_task_successes'][task]
                                     for a in ('baseline12', 'ensemble12', 'replan24')], 50])
    with (EVIDENCE / 'vam2_libero_learning_curves.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['route', 'base_learning_rate', 'resume_step', 'step', 'successes', 'episodes'])
        for row in vam2:
            writer.writerows([row['route'], row['base_learning_rate'], row['resume_step'], step, count, 100]
                             for step, count in zip(row['steps'], row['successes_out_of_100']))
    with (EVIDENCE / 'robotwin_control_factorial.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        arms = ['baseline12', 'ensemble12', 'baseline24', 'ensemble24']
        writer.writerow(['task', *arms, 'episodes_per_arm'])
        for row in factorial:
            writer.writerow([row['task'], *[row['successes_out_of_10'][arm] for arm in arms], 10])
    (EVIDENCE / 'receipt.json').write_text(json.dumps({
        'schema': 'acrosswam2-completed-main-results/1', 'status': 'PASS',
        'vam2_libero': vam2, 'robotwin_full_raster': full_raster,
        'robotwin_factorial': factorial, 'replanning': replanning,
        'source_files': SOURCES,
        'limits': [
            'VAM2 schedules share seed 0 and earlier training history; not independent replicates or an isolated LR effect.',
            'VAM2 LIBERO checkpoint hashes are historical postflight metadata, not revalidated checkpoint bytes; the full RoboTwin control checkpoint is revalidated.',
            'RoboTwin selected-task diagnostics and full raster-v6 are separate protocols; their episodes are not pooled.',
            'Four-step replanning diagnostic and deterministic-flow factorial are separate experiments.',
        ]}, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'vam2_completed_evaluations': 8,
                      'robotwin_full_raster_successes': {k: v['successes'] for k, v in full_raster['arms'].items()},
                      'vam2_raw_episodes': 800, 'factorial_raw_episodes': 120,
                      'replanning': replanning, 'source_files': len(SOURCES)}))


if __name__ == '__main__':
    main()
