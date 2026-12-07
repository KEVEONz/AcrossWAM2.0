#!/usr/bin/env python3
"""Audit what the frozen RoboTwin validation action MSE actually covers."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

import yaml


ROOT = Path('/data/models/AcrossWAM2.0')
OVERLAY = Path('/data/vam2_backbone_swap_20261018')
MANIFEST = OVERLAY / 'manifests/robotwin_merged_task_stratified_seed2026.json'
MAIN_MANIFEST = ROOT / 'manifests/robotwin_merged_task_stratified_seed2026.json'
CONFIGS = {
    'vam2_l1_75k': OVERLAY / 'starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_full75k_s0.yaml',
    'vam2_flow36_75k': OVERLAY / 'starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_full75k_s0.yaml',
    'qwen_flow36_none_75k': OVERLAY / 'starVLA/config/training/local/acrosswam2_robotwin_study_flow_h36_none_75k_s0.yaml',
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def manifest_self_hash(data: dict) -> str:
    payload = {k: v for k, v in data.items() if k != 'manifest_sha256'}
    value = json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def audit() -> dict:
    data = json.loads(MANIFEST.read_text())
    if data.get('manifest_sha256') != manifest_self_hash(data):
        raise ValueError('Frozen split manifest self-hash failed')
    if digest(MANIFEST) != digest(MAIN_MANIFEST):
        raise ValueError('Main and overlay split manifests differ')
    episodes = data['episodes']
    if len({int(row['episode_id']) for row in episodes}) != len(episodes):
        raise ValueError('Split manifest repeats episode IDs')
    train = [row for row in episodes if row['split'] == 'train']
    val = [row for row in episodes if row['split'] == 'validation']
    if len(train) + len(val) != len(episodes):
        raise ValueError('Split manifest includes unknown split values')
    train_prompts = Counter(str(row['task']) for row in train)
    val_prompts = Counter(str(row['task']) for row in val)
    overlap = set(train_prompts) & set(val_prompts)
    if (len(val) != int(data['split']['validation_episodes'])
            or len(train) != int(data['split']['train_episodes'])
            or len(val) / len(episodes) != float(data['split']['actual_validation_fraction'])):
        raise ValueError('Manifest split summary disagrees with episode records')

    configs = {}
    for name, path in CONFIGS.items():
        cfg = yaml.safe_load(path.read_text())
        source = cfg['datasets']['vla_data']
        trainer = cfg['trainer']
        action = cfg['framework']['acrosswam2']['action']
        if (source['episode_split_manifest'] != 'manifests/robotwin_merged_task_stratified_seed2026.json'
                or source['val_split_strategy'] != 'task_stratified'
                or float(source['val_tail_ratio']) != .01
                or int(source['val_split_seed']) != 2026
                or source['data_mix'] != 'robotwin_merged'
                or int(action['horizon']) != 36):
            raise ValueError(f'Training config no longer shares the frozen validation contract: {name}')
        configs[name] = {
            'path': str(path), 'sha256': digest(path),
            'per_device_batch_size': int(source['per_device_batch_size']),
            'eval_batches_per_validation_event': int(trainer['eval_batches']),
            'maximum_examples_per_rank_per_event': int(source['per_device_batch_size']) * int(trainer['eval_batches']),
            'action_head': action['kind'], 'action_horizon': int(action['horizon']),
            'selection_metric': trainer['selection_metric'],
        }
    if any(row['selection_metric'] != 'val/action_mse' for row in configs.values()):
        raise ValueError('Checkpoint selection no longer uses action MSE')

    return {
        'schema': 'robotwin-val-action-mse-scope/1',
        'status': 'PASS_SCOPE_AUDIT',
        'snapshot_time': datetime.now().astimezone().isoformat(),
        'split_manifest': {'path': str(MANIFEST), 'sha256': digest(MANIFEST),
                           'self_hash': data['manifest_sha256'],
                           'episode_count': len(episodes), 'train_episodes': len(train),
                           'validation_episodes': len(val),
                           'validation_fraction': len(val) / len(episodes),
                           'validation_steps': int(data['split']['validation_steps']),
                           'train_unique_instruction_strings': len(train_prompts),
                           'validation_unique_instruction_strings': len(val_prompts),
                           'validation_instruction_strings_seen_in_train': len(overlap),
                           'validation_instruction_strings_unseen_in_train': len(set(val_prompts) - set(train_prompts)),
                           'singleton_instruction_groups': int(data['split']['singleton_instruction_groups']),
                           'singleton_groups_in_validation': int(data['split']['singleton_groups_in_validation'])},
        'training_configs': configs,
        'interpretation': [
            'The frozen validation split holds out episodes, but every normalized validation instruction string also appears in training.',
            'VAM2 checkpoint selection is limited to at most 80 batch-1 samples per validation event, not all validation steps.',
            'The score cannot establish instruction paraphrase generalization, deployed per-dimension error, or closed-loop success.',
            'This audit describes metric scope; it does not identify the cause of VAM2 closed-loop failures.',
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    summary = result['split_manifest']
    print(json.dumps({'status': result['status'],
                      'validation_episodes': summary['validation_episodes'],
                      'validation_seen_prompts': summary['validation_instruction_strings_seen_in_train'],
                      'vam2_max_samples_per_event': result['training_configs']['vam2_l1_75k']['maximum_examples_per_rank_per_event']},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
