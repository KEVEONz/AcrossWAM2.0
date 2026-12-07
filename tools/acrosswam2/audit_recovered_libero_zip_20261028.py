#!/usr/bin/env python3
"""Verify recovered LIBERO episode bytes and recompute the frozen paired statistics."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import zipfile

from summarize_closed_loop import EpisodeKey, load_episodes
from summarize_multiseed_closed_loop import LABELS, aggregate


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def match(actual: object, frozen: object, where: str) -> None:
    """Require exact structure and counts; tolerate last-bit Python float drift."""
    if isinstance(actual, bool) or isinstance(frozen, bool):
        if actual is not frozen:
            raise ValueError(f'{where}: boolean differs')
    elif isinstance(actual, (int, float)) and isinstance(frozen, (int, float)):
        if not math.isclose(float(actual), float(frozen), rel_tol=0, abs_tol=1e-12):
            raise ValueError(f'{where}: numeric value differs: {actual} vs {frozen}')
    elif isinstance(actual, dict) and isinstance(frozen, dict):
        if set(actual) != set(frozen):
            raise ValueError(f'{where}: keys differ')
        for key in actual:
            match(actual[key], frozen[key], f'{where}.{key}')
    elif isinstance(actual, list) and isinstance(frozen, list):
        if len(actual) != len(frozen):
            raise ValueError(f'{where}: list length differs')
        for index, (left, right) in enumerate(zip(actual, frozen)):
            match(left, right, f'{where}[{index}]')
    elif actual != frozen:
        raise ValueError(f'{where}: value differs')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--frozen', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    frozen_path = args.frozen.resolve()
    output = args.output_dir.resolve()
    frozen_raw = frozen_path.read_bytes()
    frozen = json.loads(frozen_raw)
    if frozen.get('status') != 'PASS' or frozen.get('training_seeds') != [0, 1, 2]:
        raise ValueError('Unexpected frozen LIBERO aggregation')
    if [row['training_seed'] for row in frozen['per_training_seed']] != [0, 1, 2]:
        raise ValueError('Unexpected seed order')
    rate_cfg = frozen['hierarchical_bootstrap']['rates']['e1']
    draws = int(rate_cfg['bootstrap_draws'])
    rng_seed = int(rate_cfg['bootstrap_seed'])
    if draws != 10000 or rng_seed != 20261004:
        raise ValueError('Unexpected frozen bootstrap contract')

    names = {
        f'libero10_3seed_4arm_raw_episodes/{label.upper()}/seed_{seed}/episodes.jsonl'
        for seed in [0, 1, 2] for label in LABELS
    }
    expected_archive_names = names | {'libero10_3seed_4arm_raw_episodes/README.txt'}
    output.mkdir(parents=True, exist_ok=True)
    seed_data = []
    file_rows = []
    all_keys: set[EpisodeKey] | None = None
    with zipfile.ZipFile(archive) as packed:
        members = packed.namelist()
        if len(members) != len(expected_archive_names) or set(members) != expected_archive_names:
            raise ValueError('Archive has unexpected, duplicate, or missing members')
        for historic in frozen['per_training_seed']:
            seed = historic['training_seed']
            loaded = {}
            paths = {}
            for label in LABELS:
                name = f'libero10_3seed_4arm_raw_episodes/{label.upper()}/seed_{seed}/episodes.jsonl'
                info = packed.getinfo(name)
                if not 0 < info.file_size < 1_000_000:
                    raise ValueError(f'Unexpected episode file size: {name}')
                raw = packed.read(name)
                actual_sha = sha(raw)
                if actual_sha != historic['episode_sha256'][label]:
                    raise ValueError(f'Historical SHA mismatch: {name}')
                run = output / f'seed_{seed}' / label
                path = run / 'suites/libero_10/episodes.jsonl'
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and sha(path.read_bytes()) != actual_sha:
                    raise ValueError(f'Existing extracted file differs: {path}')
                path.write_bytes(raw)
                rows = load_episodes(run, 'libero_10')
                if len(rows) != 100:
                    raise ValueError(f'Expected 100 episodes: {name}')
                task_ids = {key.task_id for key in rows}
                if task_ids != set(range(10)) or any(
                    {key.episode_idx for key in rows if key.task_id == task_id} != set(range(10))
                    or len({key.task_name for key in rows if key.task_id == task_id}) != 1
                    for task_id in task_ids
                ):
                    raise ValueError(f'Expected ten tasks x ten episode indices: {name}')
                keys = set(rows)
                if all_keys is None:
                    all_keys = keys
                elif keys != all_keys:
                    raise ValueError(f'Episode keys differ from the exact paired cohort: {name}')
                successes = sum(row['success'] for row in rows.values())
                if successes != historic['methods'][label]['successes']:
                    raise ValueError(f'Historical success count mismatch: {name}')
                loaded[label] = rows
                paths[label] = str(path)
                file_rows.append({'training_seed': seed, 'arm': label, 'path': str(path),
                                  'sha256': actual_sha, 'episodes': 100, 'successes': successes})
            seed_data.append({'seed': seed, 'paired_summary_path': historic['paired_summary'],
                              'paired_summary_sha256': historic['paired_summary_sha256'],
                              'episodes': loaded, 'episode_paths': paths,
                              'episode_sha256': historic['episode_sha256']})

    recomputed = aggregate(seed_data, suite='libero_10', draws=draws, rng_seed=rng_seed)
    for recent, historic in zip(recomputed['per_training_seed'], frozen['per_training_seed']):
        for key in ('methods', 'pairwise', 'episode_sha256', 'paired_summary_sha256'):
            match(recent[key], historic[key], f"seed {historic['training_seed']}.{key}")
    for key in ('equal_weighted_seed_summary', 'paired_seed_delta_summary', 'hierarchical_bootstrap'):
        match(recomputed[key], frozen[key], key)
    report = {
        'status': 'PASS_RAW_EPISODES_AND_RECOMPUTED_STATISTICS',
        'archive': str(archive), 'archive_sha256': sha(archive.read_bytes()),
        'frozen_aggregation': str(frozen_path), 'frozen_aggregation_sha256': sha(frozen_raw),
        'audit_source_sha256': sha(Path(__file__).read_bytes()),
        'scope': '12 byte-identical episode files; 1200 records; exact keys and counts, with numeric values checked to absolute 1e-12 across Python runtimes; seed means and 10000-draw hierarchical bootstrap recomputed from raw episodes. Historical checkpoint and simulator asset bytes are not revalidated by this archive.',
        'training_seeds': [0, 1, 2], 'arms': list(LABELS),
        'episode_files': file_rows,
        'recomputed_successes': {str(row['training_seed']): {
            label: row['methods'][label]['successes'] for label in LABELS
        } for row in recomputed['per_training_seed']},
    }
    receipt = output / 'audit.json'
    receipt.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'output': str(receipt),
                      'files': len(file_rows), 'episodes': 100 * len(file_rows)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
