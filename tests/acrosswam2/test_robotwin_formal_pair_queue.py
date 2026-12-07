from __future__ import annotations

import importlib.util
import json
from pathlib import Path

from examples.Robotwin.eval_files.robotwin_batch_bridge import load_paired_seed_schedule


DRIVER = Path('/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_qwen_flow36_full50n50_after_coverage_20261022.py')


def _driver():
    spec = importlib.util.spec_from_file_location('qwen_flow36_formal_pair_driver_test', DRIVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coverage_records_seed_mismatch_without_blocking_formal(monkeypatch, tmp_path):
    driver = _driver()
    monkeypatch.setattr(driver, 'OVERLAY', tmp_path)
    monkeypatch.setattr(driver, 'LOGDIR', tmp_path / 'formal')
    tasks = [f'task_{i:02d}' for i in range(50)]
    for arm in ('direct', 'none'):
        path = tmp_path / f'logs/qwen_flow36_full50x2_20261022_{arm}'
        path.mkdir(parents=True)
        (path / 'queue.status').write_text('COMPLETE\n')
        rows = []
        for task in tasks:
            seeds = [100000, 100001]
            if arm == 'none' and task == tasks[7]:
                seeds = [100000, 100002]
            rows.append({'task': task, 'episodes': [{'seed': seed, 'success': False} for seed in seeds]})
        (path / 'summary.json').write_text(json.dumps({
            'status': 'DESCRIPTIVE_COVERAGE_COMPLETE', 'episodes': 100, 'tasks': rows,
        }))
    queue = driver.Queue({'protocol': {'benchmark': {'tasks': tasks}}})
    queue.wait_coverage()
    state = json.loads((driver.LOGDIR / 'state.json').read_text())
    assert state['status'] == 'COVERAGE_GATE_PASS'
    assert state['coverage_seed_mismatch_tasks'] == [tasks[7]]
    assert state['formal_pairing_method'] == 'direct_frozen_accepted_seeds_replayed_in_none'


def test_direct_formal_seeds_freeze_in_episode_order(monkeypatch, tmp_path):
    driver = _driver()
    monkeypatch.setattr(driver, 'EVAL_ROOT', tmp_path / 'eval')
    monkeypatch.setattr(driver, 'LOGDIR', tmp_path / 'formal')
    driver.LOGDIR.mkdir(parents=True)
    (driver.LOGDIR / 'direct_audit.json').write_text('{}')
    tasks = [f'task_{i:02d}' for i in range(50)]
    manifest = {
        'protocol': {'benchmark': {'tasks': tasks}, 'protocol_id': 'fixture'},
        'arms': {'direct': {'alias': 'direct_fixture', 'checkpoint_sha256': 'a' * 64}},
    }
    queue = driver.Queue(manifest)
    run = queue.run_path('direct')
    for task in tasks:
        path = run / 'tasks' / task
        path.mkdir(parents=True)
        (path / 'summary.json').write_text(json.dumps({
            'episodes': [{'episode_id': i, 'seed': 100000 + i, 'success': False}
                         for i in reversed(range(50))],
        }))
    frozen = queue.freeze_paired_seeds({'status': 'PASS', 'episodes': 2500})
    monkeypatch.setenv('ROBOTWIN_PAIRED_SEED_MANIFEST', str(frozen))
    seeds, sha = load_paired_seed_schedule(tasks[0], 50)
    assert seeds == list(range(100000, 100050))
    assert sha == json.loads(frozen.read_text())['manifest_sha256']
