#!/usr/bin/env python3
"""Audit dated RoboTwin, VAM2 and raw-LIBERO provenance claims in the draft."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


ROOT = Path('/data/models/AcrossWAM2.0')
DATA = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
EN = ROOT / 'iclr2027/acrosswam2_v1.tex'
ZH = ROOT / 'docs/manuscripts/acrosswam2_v1_zh.md'
AGG = ROOT / 'docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json'
SOURCES = {
    'direct': DATA / 'eval_runs/raster_v4_20261024/queue/direct_audit.json',
    'pilot': DATA / 'eval_runs/vam2_flow36_seed1_raster_v4_20261025/pilot_48_paired_snapshot_20261026.json',
    'grasp': DATA / 'diagnostics/vam2_same_scene_grasp_contact_audit_20261028.json',
    'oracle': DATA / 'diagnostics/vam2_oracle_grasp_replay_audit_20261028.json',
    'capacity': DATA / 'diagnostics/vam2_qwen_trainability_capacity_audit_20261028.json',
}
V6_AUDIT = DATA / 'eval_runs/qwen_detflow_raster_v6_20261028/formal_audit.json'
RAW_AUDIT = DATA / 'diagnostics/libero10_raw_episodes_verified_20261028/audit.json'
RAW_ARCHIVE = ROOT / 'libero10_3seed_4arm_raw_episodes.zip'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for part in iter(lambda: stream.read(8 << 20), b''):
            digest.update(part)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def audit() -> dict:
    en, zh = EN.read_text(), ZH.read_text()
    direct, pilot, grasp = (read(SOURCES[key]) for key in ('direct', 'pilot', 'grasp'))
    oracle, capacity = read(SOURCES['oracle']), read(SOURCES['capacity'])
    aggregation, v6, raw_audit = read(AGG), read(V6_AUDIT), read(RAW_AUDIT)
    if (direct.get('status') != 'PASS' or direct.get('episodes') != 2500
            or direct.get('successes') != 511
            or pilot.get('status') != 'EXPLORATORY_ONLY'
            or pilot.get('episodes_per_arm') != 48
            or pilot.get('vam2_successes') != 0 or pilot.get('qwen_direct_successes') != 16
            or grasp.get('status') != 'PASS_DIAGNOSTIC'
            or grasp.get('task') != 'adjust_bottle' or grasp.get('seed') != 100000
            or round(100 * grasp['closure_position_distance_m'], 1) != 23.5
            or round(grasp['closure_orientation_distance_deg'], 1) != 81.8
            or oracle.get('status') != 'PASS_DIAGNOSTIC'
            or oracle.get('first_success_step') != [None, 140]
            or capacity.get('status') != 'PASS'
            or capacity['runs']['vam2_flow36_seed1']['stored_student_parameters'] != 41097233
            or capacity['runs']['qwen_flow36_direct_seed0']['stored_student_parameters'] != 1154249297
            or aggregation.get('status') != 'PASS'
            or v6.get('status') not in ('PENDING', 'FAIL')):
        raise ValueError('Completed source evidence or current v6 status changed')
    english = ('511 successes (20.44\\%)', '0/48 episodes versus 16/48',
               '23.5\\,cm and 81.8$^\\circ$', '41.1M stored student parameters',
               '1.154B stored student parameters', '12 raw LIBERO rollout files',
               'have since been recovered', '10,000-draw hierarchical-bootstrap intervals',
               'none has passed full postflight')
    chinese = ('成功511次（20.44%）', 'VAM2为0/48', 'Qwen Direct-world为16/48',
               '23.5厘米、81.8度', '41.1M', '1.154B', '12份LIBERO原始回合JSONL',
               '已从', '1万次层次bootstrap区间')
    missing = [f'English: {item}' for item in english if item not in en]
    missing += [f'Chinese: {item}' for item in chinese if item not in zh]
    if missing:
        raise ValueError(f'Manuscript claim text missing: {missing}')
    expected = {row['episode_sha256'][arm]: (row['training_seed'], arm)
                for row in aggregation['per_training_seed'] for arm in row['episode_sha256']}
    if len(expected) != 12:
        raise ValueError('Aggregation does not identify twelve distinct raw rollout hashes')
    old_paths = [Path(path) for row in aggregation['per_training_seed']
                 for path in row['episode_paths'].values()]
    if any(path.is_file() for path in old_paths):
        raise ValueError('A historical raw rollout path is available; update the provenance wording')
    if (raw_audit.get('status') != 'PASS_RAW_EPISODES_AND_RECOMPUTED_STATISTICS'
            or raw_audit.get('frozen_aggregation_sha256') != sha(AGG)
            or raw_audit.get('archive_sha256') != sha(RAW_ARCHIVE)
            or raw_audit.get('archive') != str(RAW_ARCHIVE)
            or len(raw_audit.get('episode_files', [])) != 12):
        raise ValueError('Recovered raw-LIBERO audit identity changed')
    matching = []
    for row in raw_audit['episode_files']:
        path = Path(row['path'])
        digest = sha(path)
        if (digest != row['sha256'] or expected.get(digest) != (row['training_seed'], row['arm'])
                or row['episodes'] != 100):
            raise ValueError(f'Recovered episode identity changed: {path}')
        matching.append({'training_seed': row['training_seed'], 'arm': row['arm'], 'path': str(path)})
    if len({(row['training_seed'], row['arm']) for row in matching}) != 12:
        raise ValueError('Recovered episode cohort is incomplete')
    return {
        'schema': 'acrosswam2-paper-extended-claims-audit/20261028',
        'status': 'PASS',
        'audited_at_utc': datetime.now(timezone.utc).isoformat(),
        'scope': 'Dated numerical/source-to-bilingual-text spot checks and recovered raw-rollout identity. Not semantic peer review.',
        'english_sha256': sha(EN), 'chinese_sha256': sha(ZH),
        'completed_source_sha256': {str(path): sha(path) for path in [AGG, *SOURCES.values()]},
        'v6_status_at_audit': v6['status'],
        'raw_libero_rollouts': {'expected_sha256_count': 12,
                               'historical_paths_available': sum(path.is_file() for path in old_paths),
                               'local_episode_files_scanned': 12,
                               'matching_local_files': 12,
                               'archive_sha256': sha(RAW_ARCHIVE),
                               'reanalysis_audit_sha256': sha(RAW_AUDIT)},
        'checks': ['Qwen direct 511/2500 audited result',
                   'VAM2 selected-paired 0/48 versus Qwen 16/48',
                   'one-scene grasp distance and oracle boundary',
                   'VAM2/Qwen stored-parameter comparison',
                   'v6 full postflight has not passed',
                   'recovered LIBERO episode identities and reanalysis stated in both languages'],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + '.tmp')
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(args.output)
    print(json.dumps({'status': result['status'], 'raw_files_scanned': result['raw_libero_rollouts']['local_episode_files_scanned']}))


if __name__ == '__main__':
    main()
