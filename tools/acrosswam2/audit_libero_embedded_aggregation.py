#!/usr/bin/env python3
"""Check arithmetic preserved in the frozen LIBERO aggregate, without raw episodes.

This checks derived quantities from embedded task and discordance counts. It cannot
verify episode keys, checkpoint identity, or the paired hierarchical bootstrap.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path

from summarize_closed_loop import exact_mcnemar_p, task_bootstrap_interval, wilson_interval


LABELS = ('e1', 'e2d', 'e2r', 'e2w')


def close(actual: float, expected: float, where: str) -> None:
    if not math.isclose(float(actual), float(expected), rel_tol=0, abs_tol=1e-12):
        raise ValueError(f'{where}: {actual} != {expected}')


def check(data: dict) -> dict:
    if data.get('status') != 'PASS' or data.get('training_seeds') != [0, 1, 2]:
        raise ValueError('Unexpected aggregation status or training seeds')
    rows = data['per_training_seed']
    if len(rows) != 3 or [row['training_seed'] for row in rows] != [0, 1, 2]:
        raise ValueError('Expected exactly three ordered seed records')
    seed_rates: dict[str, list[float]] = {name: [] for name in LABELS}
    per_seed_checks = []
    common_tasks = None
    for row in rows:
        if set(row['methods']) != set(LABELS):
            raise ValueError('Four methods required in every seed')
        rates = {}
        for label in LABELS:
            method = row['methods'][label]
            tasks = method['per_task']
            task_keys = [(task['task_id'], task['task_name']) for task in tasks]
            if len(tasks) != 10 or len(set(task_keys)) != 10:
                raise ValueError(f"seed {row['training_seed']}/{label}: task coverage")
            if common_tasks is None:
                common_tasks = task_keys
            elif task_keys != common_tasks:
                raise ValueError(f"seed {row['training_seed']}/{label}: task list differs")
            for task in tasks:
                if task['episodes'] != 10 or not 0 <= task['successes'] <= 10:
                    raise ValueError(f"seed {row['training_seed']}/{label}: bad task count")
                close(task['success_rate'], task['successes'] / 10, 'task success rate')
            total = sum(task['episodes'] for task in tasks)
            successes = sum(task['successes'] for task in tasks)
            if total != 100 or method['episodes'] != total or method['tasks'] != 10:
                raise ValueError(f"seed {row['training_seed']}/{label}: denominator")
            if method['successes'] != successes:
                raise ValueError(f"seed {row['training_seed']}/{label}: successes")
            rate = successes / total
            close(method['micro_success_rate'], rate, 'micro rate')
            close(method['macro_success_rate'], sum(task['success_rate'] for task in tasks) / 10,
                  'macro rate')
            for actual, expected in zip(method['micro_wilson_95ci'], wilson_interval(successes, total)):
                close(actual, expected, 'Wilson interval')
            task_ci = task_bootstrap_interval([task['success_rate'] for task in tasks],
                                              draws=10000, seed=20261004)
            for actual, expected in zip(method['task_bootstrap_95ci'], task_ci):
                close(actual, expected, 'task bootstrap interval')
            seed_rates[label].append(rate)
            rates[label] = rate
        pairs = row['pairwise']
        expected_pairs = {(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:]}
        if {(p['label_a'], p['label_b']) for p in pairs} != expected_pairs or len(pairs) != 6:
            raise ValueError('Pairwise method coverage')
        for pair in pairs:
            a, b = pair['label_a'], pair['label_b']
            if pair['paired_episodes'] != 100:
                raise ValueError('Paired episode denominator')
            for label, key in ((a, 'success_a'), (b, 'success_b')):
                if pair[key] != round(100 * rates[label]):
                    raise ValueError(f'Pairwise success count: {label}')
            if pair['b_only'] - pair['a_only'] != pair['success_b'] - pair['success_a']:
                raise ValueError('Discordance identity')
            if min(pair['a_only'], pair['b_only']) < 0 or pair['a_only'] + pair['b_only'] > 100:
                raise ValueError('Discordant count range')
            close(pair['rate_a'], rates[a], 'pairwise rate a')
            close(pair['rate_b'], rates[b], 'pairwise rate b')
            close(pair['delta_b_minus_a'], rates[b] - rates[a], 'pairwise delta')
            close(pair['exact_mcnemar_p'], exact_mcnemar_p(pair['a_only'], pair['b_only']),
                  'exact McNemar p')
        per_seed_checks.append({'training_seed': row['training_seed'], 'rates': rates,
                                'tasks_per_method': 10, 'episodes_per_method': 100,
                                'pairwise_comparisons': 6})
    for label, values in seed_rates.items():
        item = data['equal_weighted_seed_summary'][label]
        if len(item['per_training_seed_success_rate']) != 3:
            raise ValueError('Missing seed rate')
        for actual, expected in zip(item['per_training_seed_success_rate'], values):
            close(actual, expected, 'per-seed rate')
        close(item['mean_training_seed_success_rate'], statistics.mean(values), 'mean seed rate')
        close(item['sample_sd_across_training_seeds'], statistics.stdev(values), 'seed SD')
        for actual, expected in zip(item['range'], (min(values), max(values))):
            close(actual, expected, 'seed rate range')
    expected_pairs = {(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:]}
    summary = data['paired_seed_delta_summary']
    comparison = data['hierarchical_bootstrap']['comparisons']
    for name, items in [('paired delta summary', summary), ('bootstrap comparison', comparison)]:
        if len(items) != 6 or {(x['label_a'], x['label_b']) for x in items} != expected_pairs:
            raise ValueError(f'{name}: pair coverage')
    for item in summary:
        a, b = item['label_a'], item['label_b']
        deltas = [right - left for left, right in zip(seed_rates[a], seed_rates[b])]
        for actual, expected in zip(item['per_training_seed_delta_b_minus_a'], deltas):
            close(actual, expected, 'per-seed delta')
        close(item['mean_delta_equal_weighted_over_seeds'], statistics.mean(deltas), 'mean delta')
        if (item['seeds_positive'], item['seeds_negative'], item['seeds_tied']) != (
                sum(x > 0 for x in deltas), sum(x < 0 for x in deltas), sum(x == 0 for x in deltas)):
            raise ValueError('Delta sign counts')
    for item in comparison:
        a, b = item['label_a'], item['label_b']
        deltas = [right - left for left, right in zip(seed_rates[a], seed_rates[b])]
        for actual, expected in zip(item['training_seed_deltas'], deltas):
            close(actual, expected, 'bootstrap recorded seed delta')
    return {'status': 'PASS_DERIVED_COUNTS_ONLY', 'checked_training_seeds': [0, 1, 2],
            'checked_methods_per_seed': 4, 'checked_tasks_per_method': 10,
            'checked_episodes_per_method': 100, 'checked_pairwise_comparisons_per_seed': 6,
            'per_seed': per_seed_checks,
            'verified_from_embedded_counts': ['task and method rates', 'Wilson intervals',
                'task bootstrap intervals', 'seed means and sample SD', 'paired delta arithmetic',
                'discordance identities', 'exact McNemar p-values'],
            'not_verified_without_raw_episodes': ['episode keys and exact pairing',
                'checkpoint/protocol provenance', 'hierarchical paired bootstrap intervals']}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    raw = args.input.read_bytes()
    result = check(json.loads(raw))
    result['source_path'] = str(args.input.resolve())
    result['source_sha256'] = hashlib.sha256(raw).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'output': str(args.output)}))


if __name__ == '__main__':
    main()
