from __future__ import annotations

import json
from pathlib import Path

import pytest

from tools.acrosswam2 import aggregate_robotwin_flow36_formal as aggregate


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data) + '\n')


def test_exact_seed_pair_statistics_and_mismatch_rejection() -> None:
    tasks = ['a', 'b']
    schedule = {'tasks': {'a': [100000, 100001, 100002],
                          'b': [100003, 100004, 100005]}}
    left = {task: {str(seed): False for seed in schedule['tasks'][task]} for task in tasks}
    right = {task: {str(seed): True for seed in schedule['tasks'][task]} for task in tasks}
    result = aggregate.aggregate_maps(tasks, schedule, {'left': left, 'right': right},
                                      bootstrap_seed=42, replicates=200)
    pair = result['pairwise']['right_minus_left']
    assert result['methods']['left']['successes'] == 0
    assert result['methods']['right']['successes'] == 6
    assert pair['success_rate_difference'] == 1.0
    assert pair['task_cluster_episode_bootstrap_ci95'] == [1.0, 1.0]
    assert pair['left_success_right_failure'] == 0
    assert pair['left_failure_right_success'] == 6
    assert pair['two_sided_exact_mcnemar_p'] == 0.03125
    assert pair['holm_adjusted_p_across_reported_pairs'] == 0.03125
    right['a']['100000'] = False
    right['a']['100099'] = True
    with pytest.raises(ValueError, match='accepted-seed map'):
        aggregate.aggregate_maps(tasks, schedule, {'left': left, 'right': right},
                                 bootstrap_seed=42, replicates=200)


def test_raw_summary_must_match_audited_seed_outcomes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(aggregate, 'TASKS', 2)
    monkeypatch.setattr(aggregate, 'EPISODES', 3)
    tasks = ['a', 'b']
    schedule = {'manifest_sha256': 'seed-contract',
                'tasks': {'a': [100000, 100001, 100002],
                          'b': [100003, 100004, 100005]}}
    run = tmp_path / 'run'
    weight = tmp_path / 'weights.pt'
    weight.write_bytes(b'fixture-policy')
    _write(run / 'run_meta.json', {'requested_tasks': tasks,
                                  'task_config': 'demo_randomized',
                                  'expected_test_num': 3, 'num_workers': 1,
                                  'gpu_ids': ['7'], 'robotwin_num_slots': 1,
                                  'save_video': False,
                                  'render_device_isolation_requested': True,
                                  'checkpoint_path': str(weight)})
    _write(run / '.task_scheduler.json', {'completed': tasks, 'failed': {},
                                           'pending': [], 'in_progress': {},
                                           'infrastructure_retry_epoch': 0})
    rows = []
    for task in tasks:
        seeds = schedule['tasks'][task]
        outcomes = [True, False, True]
        summary = {'task_name': task, 'n_episodes': 3, 'successes': 2,
                   'paired_seed_manifest_sha256': 'seed-contract',
                   'episodes': [{'seed': seed, 'success': outcome}
                                for seed, outcome in zip(seeds, outcomes)]}
        summary_path = run / 'tasks' / task / 'summary.json'
        _write(summary_path, summary)
        _write(run / 'tasks' / task / 'meta.json', {
            'task_config': 'demo_randomized', 'render_device_isolated': True,
            'paired_seed_manifest_sha256': 'seed-contract',
            'policy_ckpt_path': str(weight),
            'usr_args': {'resolved_replan_steps': 12,
                         'resolved_action_ensemble': False,
                         'resolved_env_action_type': 'ee'}})
        rows.append({'task': task, 'episodes': 3, 'successes': 2,
                     'accepted_seed_results': {str(seed): outcome
                                               for seed, outcome in zip(seeds, outcomes)},
                     'summary_sha256': aggregate.file_sha256(summary_path)})
    audit_path = tmp_path / 'audit.json'
    audit = {'status': 'PASS', 'episodes': 6, 'successes': 4,
             'success_rate': 4 / 6, 'run_dir': str(run), 'tasks': rows}
    _write(audit_path, audit)
    maps, info = aggregate.validated_arm(audit_path, method='fixture', tasks=tasks,
                                          schedule=schedule, expected_gpus=[7],
                                          expected_checkpoint_sha256=aggregate.file_sha256(weight),
                                          paired_replay=True)
    assert info['successes'] == 4
    assert maps['a']['100000'] is True

    # Preserve each task's total successes while corrupting which accepted seed succeeded.
    audit['tasks'][0]['accepted_seed_results']['100000'] = False
    audit['tasks'][0]['accepted_seed_results']['100001'] = True
    _write(audit_path, audit)
    with pytest.raises(ValueError, match='raw task protocol or accepted outcomes changed'):
        aggregate.validated_arm(audit_path, method='fixture', tasks=tasks,
                                schedule=schedule, expected_gpus=[7],
                                expected_checkpoint_sha256=aggregate.file_sha256(weight),
                                paired_replay=True)
