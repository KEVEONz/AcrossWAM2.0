#!/usr/bin/env python3
"""Audit all task files independently of the original master's worker PIDs."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.Robotwin.eval_files.robotwin_recovery import atomic_json, validate_episode_records


def snapshot(run: Path) -> dict:
    meta = json.loads((run / 'run_meta.json').read_text())
    expected = int(meta['expected_test_num'])
    tasks = meta['requested_tasks']
    completed, incomplete, outcomes = {}, {}, Counter()
    total_records = 0
    for task in tasks:
        directory = run / 'tasks' / task
        final = directory / 'summary.json'
        partial = directory / 'partial_episodes.json'
        path = final if final.exists() else partial
        if not path.exists():
            incomplete[task] = {'completed_episodes': 0}
            continue
        d = json.loads(path.read_text())
        records = validate_episode_records(d['episodes'], expected)
        total_records += len(records)
        successes = sum(row['success'] for row in records)
        if successes != int(d['successes']):
            raise ValueError(f'Inconsistent success count: {task}')
        for row in records:
            outcomes['success' if row['success'] else ('environment_exception' if row.get('error') else 'unsuccessful_without_recorded_error')] += 1
        if final.exists():
            if len(records) != expected or int(d['n_episodes']) != expected:
                raise ValueError(f'Incomplete task mislabeled final: {task}')
            completed[task] = {'successes': successes, 'episodes': expected,
                               'summary_sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
        else:
            info = {'completed_episodes': len(records), 'last_episode_age_seconds': round(time.time() - partial.stat().st_mtime)}
            journal = directory / 'recovery_state.json'
            if journal.exists():
                progress = json.loads(journal.read_text())
                info.update(last_phase_age_seconds=round(time.time() - float(progress['updated_at_unix'])), slots=progress['slots'])
            incomplete[task] = info
    with (run / '.task_scheduler.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        state = json.loads((run / '.task_scheduler.json').read_text())
    events = run / 'infrastructure_events.jsonl'
    infra = [json.loads(line) for line in events.read_text().splitlines() if line] if events.exists() else []
    report = {'schema': 'robotwin-recovery-audit/1', 'updated_at': datetime.now().astimezone().isoformat(),
              'status': 'COMPLETE' if len(completed) == len(tasks) else 'INCOMPLETE',
              'completed_tasks': len(completed), 'expected_tasks': len(tasks), 'completed_episodes': total_records,
              'expected_episodes': len(tasks) * expected, 'tasks': completed, 'incomplete_tasks': incomplete,
              'infrastructure_event_count': len(infra), 'scheduler_failed_tasks': list(state['failed']),
              'active_claims_count': len(state['in_progress']), 'pending_tasks_count': len(state['pending']),
              'outcome_taxonomy': dict(outcomes),
              'interpretation': 'No complete benchmark score until every task has the expected number of valid episodes. Binary outcomes cannot identify grasp versus placement versus long-horizon failures.'}
    if report['status'] == 'COMPLETE':
        report['successes'] = sum(row['successes'] for row in completed.values())
        report['success_rate'] = report['successes'] / report['expected_episodes']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    previous = None
    while True:
        report = snapshot(args.run_dir)
        atomic_json(args.run_dir / 'recovery_audit.json', report)
        brief = {k: report[k] for k in ('status', 'completed_tasks', 'expected_tasks', 'completed_episodes', 'infrastructure_event_count', 'scheduler_failed_tasks')}
        if brief != previous:
            print(json.dumps(brief, sort_keys=True), flush=True)
        previous = brief
        if not args.watch or report['status'] == 'COMPLETE':
            return
        if report['active_claims_count'] == 0 and report['pending_tasks_count'] == 0:
            raise SystemExit(2)
        time.sleep(30)


if __name__ == '__main__':
    main()
