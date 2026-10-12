"""Model-only learning-curve retention, restricted to the new study cohort."""
from __future__ import annotations

import json
import os
from pathlib import Path

from examples.Robotwin.eval_files.robotwin_recovery import atomic_json


def compact_study_checkpoints(run: Path, *, study_root: Path, finished: bool = False) -> list[dict]:
    run, study_root = run.resolve(), study_root.resolve()
    if run.parent != study_root or not run.name.startswith(('formal_study_', 'smoke_study_')):
        raise ValueError('Checkpoint policy is restricted to explicitly named new study runs')
    checkpoints = run / 'checkpoints'
    if not checkpoints.exists():
        return []
    finals = list(checkpoints.glob('final_step_*/checkpoint_complete.json'))
    if finished and not finals:
        raise ValueError('Final full checkpoint is required before compacting best state')
    periodic = sorted((p for p in checkpoints.glob('steps_*') if (p / 'checkpoint_complete.json').is_file()),
                      key=lambda p: int(p.name.split('_')[-1]))
    candidates = periodic if finished else periodic[:-1]
    if finished:
        candidates += [p.parent for p in checkpoints.glob('best_step_*/checkpoint_complete.json')]
    candidates += [p.parent for p in checkpoints.glob('*/model_only_checkpoint.json')]
    records = []
    for directory in dict.fromkeys(candidates):
        model = directory / 'model.safetensors'
        if not model.is_file() or model.is_symlink() or directory.is_symlink():
            raise ValueError(f'Missing regular model artifact: {directory}')
        marker = directory / 'checkpoint_complete.json'
        archived_marker = directory / 'learning_curve_complete.json'
        optimizer = directory / 'optimizer.bin'
        metadata = directory / 'model_only_checkpoint.json'
        if not metadata.exists():
            if not marker.is_file():
                continue
            record = {'schema': 'study-model-only/1', 'resume_supported': False,
                      'model': 'model.safetensors', 'reason': 'Predeclared new-cohort retention policy',
                      'removed_optimizer_bytes': optimizer.stat().st_size if optimizer.exists() else 0}
            atomic_json(metadata, record, durable=True)
        if marker.exists():
            os.replace(marker, archived_marker)
        if not archived_marker.exists():
            raise ValueError(f'Missing completed learning-curve marker: {directory}')
        if optimizer.is_symlink():
            raise ValueError('Refusing symlinked optimizer state')
        optimizer.unlink(missing_ok=True)
        records.append({'checkpoint': str(directory), **json.loads(metadata.read_text())})
    return records
