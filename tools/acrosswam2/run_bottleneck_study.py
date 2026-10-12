#!/usr/bin/env python3
"""Durable, gated follow-up cohort after the already running matched pair."""
from __future__ import annotations

import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from examples.Robotwin.eval_files.robotwin_recovery import atomic_json
from tools.acrosswam2.deduplicate_checkpoints import deduplicate, digest
from tools.acrosswam2.export_best_deploy import export_best_deploy
from tools.acrosswam2.study_checkpoint_policy import compact_study_checkpoints


def verify_manifest(path: Path) -> dict:
    manifest = json.loads(path.read_text())
    recorded = manifest.pop('manifest_sha256')
    actual = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest()
    if actual != recorded:
        raise ValueError('Study manifest hash mismatch')
    for group in ('source_sha256', 'tool_sha256', 'asset_sha256'):
        for name, expected in manifest.get(group, {}).items():
            if digest(ROOT / name) != expected:
                raise ValueError(f'Frozen source changed: {name}')
    for arm in manifest['configs'].values():
        if hashlib.sha256((ROOT / arm['path']).read_bytes()).hexdigest() != arm['sha256']:
            raise ValueError(f'Frozen config changed: {arm["path"]}')
    return manifest


def validation_gate(run: Path, *, world: bool) -> dict:
    rows = [json.loads(line) for line in (run / 'summary.jsonl').read_text().splitlines() if line]
    vals = [row['metrics'] for row in rows if 'val/action_mse' in row.get('metrics', {})]
    if not vals or any(not math.isfinite(float(row['val/action_mse'])) for row in vals):
        raise ValueError(f'No finite validation metrics: {run}')
    if world and not any(float(row.get('val/future_mse', 0)) > 0 for row in vals):
        raise ValueError(f'World supervision is absent: {run}')
    return {'status': 'PASS', 'validation_events': len(vals), 'best_action_mse': min(float(v['val/action_mse']) for v in vals)}


class Queue:
    def __init__(self, manifest_path: Path, logdir: Path):
        self.manifest_path, self.logdir = manifest_path, logdir
        self.manifest = verify_manifest(manifest_path)
        self.python = self.manifest['runtime_python']
        self.last_status = None
        self.child = None
        self.study_root = ROOT / 'results/acrosswam2_robotwin/study_20261012'

    def state(self, status: str, **details):
        record = {'status': status, 'time': datetime.now().astimezone().isoformat(), **details}
        atomic_json(self.logdir / 'state.json', record)
        if (status, details) != self.last_status:
            with (self.logdir / 'events.jsonl').open('a') as f:
                f.write(json.dumps(record, sort_keys=True) + '\n')
            print(json.dumps(record, sort_keys=True), flush=True)
        self.last_status = (status, details)

    def wait_prerequisites(self):
        status_file = ROOT / self.manifest['prerequisite_queue_status']
        while 'All timing-fix training stages completed' not in status_file.read_text():
            exit_file = status_file.parent / 'exit_code'
            if exit_file.exists() and int(exit_file.read_text()) != 0:
                raise RuntimeError('Original matched-pair queue failed; follow-up remains stopped')
            self.state('WAIT_CURRENT_MATCHED_PAIR')
            time.sleep(30)
        gate_path = ROOT / 'logs/local_a100/fastpath_20261012/runtime_gate.json'
        if hashlib.sha256(gate_path.read_bytes()).hexdigest() != self.manifest['runtime_gate_sha256']:
            raise RuntimeError('Validated runtime gate artifact changed')
        gate = json.loads(gate_path.read_text())
        if gate['status'] != 'PASS':
            raise RuntimeError('Fast runtime gate has not passed')
        for arm in ('e2dflow', 'e1flow'):
            previous = ROOT / f'results/acrosswam2_robotwin/timefix_20261012/formal_{arm}_timefix_20261012_s0+acrosswam2_robotwin_{arm}_h36_timefix_s0/checkpoints/final_step_25000/checkpoint_complete.json'
            if not previous.exists():
                raise RuntimeError(f'Previous arm has no final checkpoint: {arm}')
        check = subprocess.check_output([self.python, '-c',
            'import importlib.metadata as m,json; print(json.dumps({n:m.version(n) for n in '+repr(list(gate['packages']))+'}))'], text=True)
        if json.loads(check) != gate['packages']:
            raise RuntimeError('Validated runtime packages changed')

    def admit(self):
        while True:
            free = shutil.disk_usage(ROOT).free
            rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                '--format=csv,noheader,nounits', '-i', ','.join(map(str, self.manifest['gpu_ids']))], text=True)
            gpus = {int(row.split(',')[0]): int(row.split(',')[1]) for row in rows.strip().splitlines()}
            if free >= 60 * 1024**3 and set(gpus) == set(self.manifest['gpu_ids']) and min(gpus.values()) >= 28672:
                return
            self.state('WAIT_RESOURCES', disk_free_gib=round(free / 1024**3, 1), gpu_free_mib=gpus)
            time.sleep(30)

    def current_world_probe(self):
        output = self.logdir / 'current_pair_world_causal.json'
        if output.exists() and json.loads(output.read_text()).get('status') == 'PASS':
            return
        self.admit()
        run = ROOT / 'results/acrosswam2_robotwin/timefix_20261012/formal_e2dflow_timefix_20261012_s0+acrosswam2_robotwin_e2dflow_h36_timefix_s0'
        best = json.loads((run / 'checkpoints/best_checkpoint.json').read_text())
        checkpoint = Path(best['checkpoint_path']) / 'model.safetensors'
        self.state('RUN_CURRENT_WORLD_PROBE', checkpoint=str(checkpoint))
        command = ['/root/miniforge3/envs/acrosswam2/bin/python', str(ROOT / 'tools/acrosswam2/evaluate_world_causal_gates.py'),
                   '--config', str(ROOT / 'starVLA/config/training/local/acrosswam2_robotwin_e2dflow_h36_timefix_a10040_s0.yaml'),
                   '--checkpoint', str(checkpoint), '--output', str(output), '--num-samples', '128', '--batch-size', '8']
        env = {**self.environment('world_probe'), 'CUDA_VISIBLE_DEVICES': '1'}
        with (self.logdir / 'current_pair_world_causal.log').open('a') as log:
            self.child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            code = self.child.wait()
            self.child = None
        if code:
            raise RuntimeError(f'Offline world probe failed: exit={code}')

    def environment(self, timestamp: str) -> dict:
        return {**os.environ, 'CUDA_VISIBLE_DEVICES': ','.join(map(str, self.manifest['gpu_ids'])),
            'LAWAM_RUN_TIMESTAMP': timestamp, 'HF_HOME': str(ROOT / '.cache/huggingface'),
            'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false',
            'WANDB_MODE': 'disabled', 'NO_ALBUMENTATIONS_UPDATE': '1', 'PYTHONUNBUFFERED': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
            'STARVLA_WORKER_OMP_THREADS': '1', 'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
            'TRITON_CACHE_DIR': str(ROOT / 'logs/local_a100/fastpath_20261012/triton'),
            'MPLCONFIGDIR': '/tmp/matplotlib-acrosswam2-study'}

    def train(self, arm: str, *, smoke: bool):
        verify_manifest(self.manifest_path)
        record = self.manifest['configs'][arm]
        config = ROOT / record['path']
        cfg = yaml.safe_load(config.read_text())
        timestamp = ('smoke' if smoke else 'formal') + '_study_' + arm + '_20261012_s0'
        run = self.study_root / (timestamp + '+' + cfg['run_id'])
        steps = 200 if smoke else 75000
        final = run / f'checkpoints/final_step_{steps}/checkpoint_complete.json'
        if final.exists():
            validation_gate(run, world=record['world'] != 'none')
            export_best_deploy(run, run / 'deploy_best')
            compact_study_checkpoints(run, study_root=self.study_root, finished=True)
            return
        self.admit()
        command = [self.python, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node', '4',
            '-m', 'starVLA.training.train_starvla', '--config_yaml', str(config)]
        if smoke:
            command += ['--trainer.max_train_steps', '200', '--trainer.num_warmup_steps', '20',
                '--trainer.eval_interval', '100', '--trainer.eval_batches', '4',
                '--trainer.save_interval', '100000', '--trainer.logging_frequency', '10']
        if run.exists():
            checkpoints = [p.parent for p in (run / 'checkpoints').glob('*/checkpoint_complete.json')
                           if (p.parent / 'optimizer.bin').is_file()]
            if not checkpoints:
                raise RuntimeError(f'Incomplete run has no full recovery checkpoint: {run}')
            latest = max(checkpoints, key=lambda p: int(json.loads((p / 'trainer_state.json').read_text())['completed_steps']))
            command += ['--trainer.resume_from_checkpoint', str(latest)]
        self.state('RUN_SMOKE' if smoke else 'RUN_FORMAL', arm=arm, run=str(run), steps=steps)
        with (self.logdir / f'{timestamp}.log').open('a') as output:
            self.child = subprocess.Popen(command, cwd=ROOT, env=self.environment(timestamp), stdout=output,
                                          stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
            while self.child.poll() is None:
                compact_study_checkpoints(run, study_root=self.study_root)
                time.sleep(30)
            if self.child.returncode:
                raise RuntimeError(f'Training failed: {arm}, exit={self.child.returncode}')
            self.child = None
        if not final.exists():
            raise RuntimeError(f'Missing final full checkpoint: {run}')
        metrics = validation_gate(run, world=record['world'] != 'none')
        atomic_json(self.logdir / f'{timestamp}_gate.json', metrics)
        export_best_deploy(run, run / 'deploy_best')
        dedup = deduplicate(run, apply=True)
        compact_study_checkpoints(run, study_root=self.study_root, finished=True)
        self.state('STAGE_COMPLETE', arm=arm, smoke=smoke, validation=metrics, dedup_saved_bytes=dedup['saved_bytes'])

    def stop_child(self):
        if self.child is not None:
            try:
                os.killpg(self.child.pid, signal.SIGTERM)
                self.child.wait(timeout=10)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(self.child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', type=Path, default=ROOT / 'manifests/robotwin_bottleneck_study_20261012_s0.json')
    p.add_argument('--logdir', type=Path, default=ROOT / 'logs/local_a100/robotwin_bottleneck_study_20261012_s0')
    p.add_argument('--verify-only', action='store_true')
    args = p.parse_args()
    args.logdir.mkdir(parents=True, exist_ok=True)
    with (args.logdir / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue = Queue(args.manifest, args.logdir)
        if args.verify_only:
            print('Manifest/config/source verification PASS')
            return
        def interrupted(*_):
            raise KeyboardInterrupt()
        signal.signal(signal.SIGTERM, interrupted)
        try:
            queue.wait_prerequisites()
            queue.current_world_probe()
            for arm in queue.manifest['arm_order']:
                queue.train(arm, smoke=True)
            for arm in queue.manifest['arm_order']:
                queue.train(arm, smoke=False)
            queue.state('COMPLETE')
        except BaseException as exc:
            queue.stop_child()
            queue.state('STOPPED', error=str(exc), error_type=type(exc).__name__)
            raise


if __name__ == '__main__':
    main()
