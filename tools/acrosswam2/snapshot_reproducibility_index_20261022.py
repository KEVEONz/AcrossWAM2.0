#!/usr/bin/env python3
"""Snapshot verified paper/config/result identities and open monthly gates."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess


ROOT = Path('/data/models/AcrossWAM2.0')
OVERLAY = Path('/data/vam2_backbone_swap_20261018')
TARGET = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
WAM1 = Path('/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/deploy/'
            'libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt')

ARTIFACTS = {
    'manuscript_runbook': ROOT / 'docs/manuscripts/README.md',
    'paper_source': ROOT / 'iclr2027/acrosswam2_v1.tex',
    'paper_pdf': ROOT / 'docs/manuscripts/builds/20261022/acrosswam2_v1.pdf',
    'paper_build_manifest': ROOT / 'docs/manuscripts/builds/20261022/build_manifest.json',
    'paper_static_audit': ROOT / 'docs/reports/frozen_indices/acrosswam2_paper_v1_static_audit_l1_alignment_20261022.json',
    'paper_libero_claim_audit': ROOT / 'docs/reports/frozen_indices/acrosswam2_paper_claim_audit_l1_alignment_20261022.json',
    'libero_three_seed_aggregation': ROOT / 'docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json',
    'robotwin_protocol': ROOT / 'manifests/robotwin_randomized_full50_seed0_protocol_v1.json',
    'robotwin_qwen_study_manifest': ROOT / 'manifests/robotwin_bottleneck_study_20261012_s0.json',
    'robotwin_qwen_formal_manifest': OVERLAY / 'experiments/manifests/qwen_flow36_full50n50_20261022_v2.json',
    'robotwin_qwen_flow36_seed1_training_manifest': OVERLAY / 'experiments/manifests/flow36_seed1_pair_20261022.json',
    'robotwin_qwen_flow36_seed1_paired_eval_driver': OVERLAY / 'experiments/run_scripts/run_qwen_flow36_seed1_paired_full50n50_after_training_20261022.py',
    'robotwin_qwen_flow36_seed1_early_eval_gate_report': ROOT / 'docs/reports/ROBOTWIN_QWEN_SEED1_EARLY_EVAL_GATE_20261022.md',
    'robotwin_qwen_flow36_seed1_early_eval_gate_test': OVERLAY / 'tests/acrosswam2/test_qwen_seed1_early_eval_gate.py',
    'vam2_l1_75k_config': OVERLAY / 'starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_full75k_s0.yaml',
    'vam2_flow36_75k_config': OVERLAY / 'starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_full75k_s0.yaml',
    'vam2_l1_selected_screen': OVERLAY / 'logs/vam2_full75k_closedloop_screen_20261021/summary.json',
    'qwen_flow36_selected_screen': OVERLAY / 'logs/flow75k_closedloop_screen_20261018/summary.json',
    'qwen_vam2_l1_screen_alignment': ROOT / 'docs/reports/frozen_indices/robotwin_qwen_vam2_l1_screen_alignment_20261022.json',
    'robotwin_fixed_request_efficiency_audit': ROOT / 'docs/reports/frozen_indices/robotwin_deployment_efficiency_audit_20261022.json',
    'vam2_flow36_pilot_step2000_audit': ROOT / 'docs/reports/frozen_indices/vam2_flow36_pilot_step2000_20261022.json',
    'robotwin_coverage_prefix_throughput': ROOT / 'docs/reports/frozen_indices/robotwin_coverage_throughput_20261022_0234.json',
    'robotwin_coverage_prefix_outcomes_0325': ROOT / 'docs/reports/frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0325.json',
    'robotwin_coverage_complete_outcomes': ROOT / 'docs/reports/frozen_indices/robotwin_coverage_complete_outcomes_20261022_1308.json',
    'robotwin_coverage_complete_paired_seeds': ROOT / 'docs/reports/frozen_indices/robotwin_coverage_complete_paired_seeds_20261022_1320.json',
    'robotwin_coverage_pairwise_audit_code': ROOT / 'tools/acrosswam2/audit_robotwin_prefix_outcomes.py',
    'robotwin_val_mse_scope_audit': ROOT / 'docs/reports/frozen_indices/robotwin_val_mse_scope_20261022.json',
    'vam2_l1_deploy_parity_diagnostic': TARGET / 'diagnostics/vam2_l1_deploy_parity_20261022/result.json',
    'flow12_75k_selected_screen': OVERLAY / 'logs/flow12_75k_closedloop_screen_after_training_20261022/summary.json',
    'vam2_flow36_75k_queue_driver': OVERLAY / 'experiments/run_scripts/run_vam2_flow36_full75k_after_formal_20261022.py',
    'vam2_flow36_75k_queue_preflight': TARGET / 'vam2_flow36_full75k_20261022/queue/preflight.json',
    'vam2_flow36_75k_step500_audit': ROOT / 'docs/reports/frozen_indices/vam2_flow36_full75k_step500_20261022.json',
    'vam2_flow36_75k_step500_audit_code': OVERLAY / 'experiments/run_scripts/audit_vam2_flow36_full75k_step500_20261022.py',
    'vam2_flow36_75k_step500_archive_manifest': TARGET / 'diagnostics/vam2_flow36_full75k_step500_20261022/manifest.json',
    'vam2_flow36_75k_step1000_audit': ROOT / 'docs/reports/frozen_indices/vam2_flow36_full75k_step1000_20261022.json',
    'vam2_flow36_75k_step1000_audit_code': OVERLAY / 'experiments/run_scripts/audit_vam2_flow36_validation_best_20261022.py',
    'vam2_flow36_75k_step2000_audit': TARGET / 'diagnostics/vam2_flow36_full75k_step2000_20261022.json',
    'robotwin_flow36_formal_aggregator': ROOT / 'tools/acrosswam2/aggregate_robotwin_flow36_formal.py',
    'robotwin_flow36_formal_aggregator_test': ROOT / 'tests/acrosswam2/test_aggregate_robotwin_flow36_formal.py',
    'robotwin_flow36_formal_statistics_queue_driver': OVERLAY / 'experiments/run_scripts/run_flow36_formal_stats_after_evals_20261022.py',
    'robotwin_qwen_formal_timing_audit_code': ROOT / 'tools/acrosswam2/audit_robotwin_formal_timing_prefix.py',
    'robotwin_qwen_formal_timing_prefix': TARGET / 'diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1356.json',
}

COVERAGE = {
    'qwen_flow36_direct': TARGET / 'eval_runs/robotwin_qwen_flow36_full50x2_20261022/'
        'qwen_flow36_direct_75k_best__demo_randomized/coverage_full50x2_20261022/.task_scheduler.json',
    'qwen_flow36_none': TARGET / 'eval_runs/robotwin_qwen_flow36_full50x2_20261022/'
        'qwen_flow36_none_75k_best__demo_randomized/coverage_full50x2_20261022/.task_scheduler.json',
    'vam2_l1_none': TARGET / 'eval_runs/robotwin_vam2_full50x2_20261022/'
        'vam2_multiview_full75k_s0_best__demo_randomized/coverage_full50x2_20261022/.task_scheduler.json',
}


def sha(path: Path) -> str:
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            value.update(block)
    return value.hexdigest()


def git(*args: str) -> bytes:
    return subprocess.check_output(['git', '-c', f'safe.directory={ROOT}', '-C', str(ROOT), *args])


def read_status(path: Path) -> str:
    data = json.loads(path.read_text())
    return str(data.get('status', data.get('phase', 'MISSING')))


def flow12_step() -> int:
    log = ROOT / 'logs/local_a100/robotwin_bottleneck_study_20261012_s0/'
    log /= 'formal_study_flow_h12_none_20261012_s0.log'
    with log.open('rb') as stream:
        stream.seek(max(0, log.stat().st_size - 100000))
        matches = re.findall(rb'(\d{4,6})/75000', stream.read())
    if not matches:
        raise ValueError('No current Flow12 step found in log tail')
    return int(matches[-1])


def build() -> dict:
    artifacts = {}
    for name, path in ARTIFACTS.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        artifacts[name] = {'path': str(path), 'bytes': path.stat().st_size,
                           'sha256': sha(path)}
    build_manifest = json.loads(ARTIFACTS['paper_build_manifest'].read_text())
    if (build_manifest['status'] != 'PDF_BUILT_SOURCE_QA_PASS'
            or build_manifest['pdf_sha256'] != artifacts['paper_pdf']['sha256']
            or build_manifest['source_sha256']['iclr2027/acrosswam2_v1.tex']
            != artifacts['paper_source']['sha256']):
        raise ValueError('Current PDF/source disagree with the frozen build manifest')
    for relative, expected in build_manifest['source_sha256'].items():
        source = ROOT / relative
        if not source.is_file() or sha(source) != expected:
            raise ValueError(f'Paper input changed since reproducible PDF build: {source}')
    build_script = Path(build_manifest['build_script'])
    if not build_script.is_file() or sha(build_script) != build_manifest['build_script_sha256']:
        raise ValueError('Paper build script changed since reproducible PDF build')
    for name in ('paper_static_audit', 'paper_libero_claim_audit',
                 'libero_three_seed_aggregation', 'robotwin_fixed_request_efficiency_audit'):
        if read_status(ARTIFACTS[name]) != 'PASS':
            raise ValueError(f'Completed audit is not PASS: {name}')
    if read_status(ARTIFACTS['vam2_l1_selected_screen']) != 'DESCRIPTIVE_SCREEN_COMPLETE':
        raise ValueError('VAM2 selected-task screen is not complete')
    if read_status(ARTIFACTS['robotwin_coverage_prefix_outcomes_0325']) != 'DESCRIPTIVE_PREFIX_NOT_FORMAL':
        raise ValueError('Historical coverage audit has the wrong evidence class')
    completed_coverage = json.loads(ARTIFACTS['robotwin_coverage_complete_outcomes'].read_text())
    if (completed_coverage.get('status') != 'DESCRIPTIVE_PREFIX_NOT_FORMAL'
            or {name: (run['partition']['completed'], run['completed_episodes'])
                for name, run in completed_coverage['runs'].items()
                if name in ('qwen_direct', 'qwen_none', 'vam2_l1')}
            != {name: (50, 100) for name in ('qwen_direct', 'qwen_none', 'vam2_l1')}):
        raise ValueError('Frozen complete coverage does not contain 50x2 per arm')
    pairwise = json.loads(ARTIFACTS['robotwin_coverage_complete_paired_seeds'].read_text())
    direct_vam2 = pairwise.get('comparisons', {}).get('qwen_direct_vs_vam2_l1', {})
    if (pairwise.get('status') != 'DESCRIPTIVE_PREFIX_NOT_FORMAL'
            or direct_vam2.get('matched_seed_episode_pairs') != 93
            or direct_vam2.get('first_successes_on_matched_seeds') != 58
            or direct_vam2.get('second_successes_on_matched_seeds') != 3):
        raise ValueError('Frozen VAM2/Qwen common-seed coverage evidence is invalid')
    if read_status(ARTIFACTS['robotwin_val_mse_scope_audit']) != 'PASS_SCOPE_AUDIT':
        raise ValueError('Validation MSE scope audit is not verified')
    parity = json.loads(ARTIFACTS['vam2_l1_deploy_parity_diagnostic'].read_text())
    if (parity.get('status') != 'PASS_DIAGNOSTIC' or parity.get('sample_count') != 24
            or parity.get('train_vs_deploy_prediction_max_abs') != 0.0):
        raise ValueError('VAM2 deploy parity diagnostic is not verified')
    flow12_screen = json.loads(ARTIFACTS['flow12_75k_selected_screen'].read_text())
    if (flow12_screen.get('status') != 'DESCRIPTIVE_SCREEN_COMPLETE'
            or flow12_screen.get('episodes') != 20):
        raise ValueError('Flow12 selected-task screen is not complete')
    vam_queue = json.loads(ARTIFACTS['vam2_flow36_75k_queue_preflight'].read_text())
    if (vam_queue.get('steps') != 75000 or vam_queue.get('physical_gpu') != 7
            or vam_queue.get('config') != str(ARTIFACTS['vam2_flow36_75k_config'])
            or vam_queue.get('sources_sha256', {}).get(str(ARTIFACTS['vam2_flow36_75k_config']))
            != artifacts['vam2_flow36_75k_config']['sha256']):
        raise ValueError('VAM2 Flow36 75k queue preflight does not match the frozen config')
    early = json.loads(ARTIFACTS['vam2_flow36_75k_step500_audit'].read_text())
    archive = json.loads(ARTIFACTS['vam2_flow36_75k_step500_archive_manifest'].read_text())
    if (early.get('status') != 'STEP500_VERIFIED' or early.get('step') != 500
            or early.get('config_sha256') != artifacts['vam2_flow36_75k_config']['sha256']
            or early.get('queue_preflight_sha256') != artifacts['vam2_flow36_75k_queue_preflight']['sha256']
            or archive.get('status') != 'PASS'
            or archive.get('audit_json_sha256') != artifacts['vam2_flow36_75k_step500_audit']['sha256']
            or archive.get('files', {}).get('model.safetensors', {}).get('sha256')
            != early.get('best_model_sha256')):
        raise ValueError('First VAM2 Flow36 75k validation or resume archive is inconsistent')
    next_best = json.loads(ARTIFACTS['vam2_flow36_75k_step1000_audit'].read_text())
    prior = next_best.get('prior_validation') or {}
    if (next_best.get('status') != 'BEST_VALIDATION_CHECKPOINT_VERIFIED'
            or next_best.get('step') != 1000
            or next_best.get('config_sha256') != artifacts['vam2_flow36_75k_config']['sha256']
            or next_best.get('queue_preflight_sha256') != artifacts['vam2_flow36_75k_queue_preflight']['sha256']
            or prior.get('sha256') != artifacts['vam2_flow36_75k_step500_audit']['sha256']
            or prior.get('step') != 500
            or not math.isclose(next_best['val_action_mse'], 0.09286514417164855, abs_tol=1e-12)
            or next_best['val_action_mse'] >= early['val_action_mse']):
        raise ValueError('VAM2 Flow36 step1000 trend disagrees with frozen step500 baseline')
    step2000 = json.loads(ARTIFACTS['vam2_flow36_75k_step2000_audit'].read_text())
    prior2000 = step2000.get('prior_validation') or {}
    if (step2000.get('status') != 'BEST_VALIDATION_CHECKPOINT_VERIFIED'
            or step2000.get('step') != 2000
            or step2000.get('config_sha256') != artifacts['vam2_flow36_75k_config']['sha256']
            or prior2000.get('sha256') != artifacts['vam2_flow36_75k_step1000_audit']['sha256']
            or prior2000.get('step') != 1000
            or not math.isclose(step2000['val_action_mse'], 0.09083630939324697, abs_tol=1e-12)
            or step2000['val_action_mse'] >= next_best['val_action_mse']):
        raise ValueError('VAM2 Flow36 step2000 trend disagrees with the frozen step1000 baseline')
    timing = json.loads(ARTIFACTS['robotwin_qwen_formal_timing_prefix'].read_text())
    if (timing.get('status') != 'PARTIAL_FORMAL_RUN_TIMING_NOT_CONTROL_HZ'
            or timing.get('partition_at_audit', {}).get('completed') != 11
            or timing.get('completed_episodes') != 550
            or len(timing.get('completed_task_summaries', [])) != 11
            or not math.isclose(timing.get('simulator_steps_per_worker_task_wall_second'),
                                2.7926261008982722, abs_tol=1e-12)):
        raise ValueError('Formal direct timing snapshot has the wrong evidence class or count')
    for row in timing['completed_task_summaries']:
        summary = Path(row['summary_path'])
        if not summary.is_file() or sha(summary) != row['summary_sha256']:
            raise ValueError(f'Frozen formal task summary changed: {summary}')
    for name, identity in archive['files'].items():
        stored = Path(archive['archive']) / name
        if not stored.is_file() or stored.stat().st_size != identity['bytes'] \
                or sha(stored) != identity['sha256']:
            raise ValueError(f'Archived first VAM2 Flow36 checkpoint is incomplete: {name}')
    if read_status(ARTIFACTS['robotwin_qwen_formal_manifest']) != 'FROZEN':
        raise ValueError('Qwen formal protocol manifest is not frozen')
    qwen_screen = json.loads(ARTIFACTS['qwen_flow36_selected_screen'].read_text())
    if (qwen_screen.get('status') != 'DESCRIPTIVE_SCREEN_COMPLETE'
            or set(qwen_screen.get('arms', {})) != {'direct', 'none'}
            or any(arm.get('episodes') != 20 for arm in qwen_screen['arms'].values())):
        raise ValueError('Qwen selected-task screen lacks 20 accepted episodes per arm')

    coverage = {}
    for name, path in COVERAGE.items():
        data = json.loads(path.read_text())
        counts = {key: len(data[key]) for key in ('completed', 'in_progress', 'pending', 'failed')}
        if sum(counts.values()) != 50:
            raise ValueError(f'Coverage task partition is not 50: {name}')
        coverage[name] = {'scheduler_path': str(path), **counts,
                          'updated_at': data.get('updated_at')}
    tracked_diff = git('diff', '--binary')
    porcelain = git('status', '--porcelain', '--untracked-files=normal')
    return {
        'schema': 'acrosswam2-reproducibility-index/1',
        'status': 'PARTIAL_OPEN_ACCEPTANCE',
        'snapshot_time': datetime.now().astimezone().isoformat(),
        'repository': {'path': str(ROOT), 'head': git('rev-parse', 'HEAD').decode().strip(),
                       'tracked_diff_sha256': hashlib.sha256(tracked_diff).hexdigest(),
                       'worktree_dirty': bool(porcelain.strip()),
                       'porcelain_sha256_before_output': hashlib.sha256(porcelain).hexdigest()},
        'artifacts': artifacts,
        'running_or_queued': {
            'flow12_step': flow12_step(),
            'flow12_total_steps': 75000,
            'qwen_formal_50x50': read_status(OVERLAY / 'logs/qwen_flow36_full50n50_20261022/state.json'),
            'qwen_flow36_seed1_training': read_status(OVERLAY / 'logs/flow36_seed1_pair_20261022/state.json'),
            'qwen_flow36_seed1_paired_50x50': read_status(
                OVERLAY / 'logs/qwen_flow36_seed1_paired_full50n50_20261022/state.json'),
            'flow36_formal_statistics': read_status(
                OVERLAY / 'logs/flow36_formal_stats_after_evals_20261022/state.json'),
            'vam2_flow36_matched_75k': read_status(TARGET / 'vam2_flow36_full75k_20261022/queue/state.json'),
            'overlay_instruction_and_paired_seed_repair': read_status(
                OVERLAY / 'logs/overlay_instruction_seed_fix_wait_20261022/state.json'),
            'vam2_flow36_paired_50x50': read_status(
                TARGET / 'vam2_flow36_paired_full50n50_20261022/queue/state.json'),
            'vam2_l1_deploy_parity_diagnostic': read_status(
                TARGET / 'diagnostics/vam2_l1_deploy_parity_20261022/queue/state.json'),
            'coverage': coverage,
        },
        'open_acceptance': {
            'qwen_formal_paired_50x50': 'requires COMPLETE and audited paired result; see running_or_queued',
            'qwen_flow36_seed1_paired_50x50': 'requires both seed-1 75k arms, best exports, seed-0 accepted-seed schedule and 2x2500 audited episodes; see running_or_queued',
            'flow36_formal_statistics': 'requires terminal audited Qwen seed-0, VAM2 Flow36 and Qwen seed-1 closed-loop outputs; reports staged as dependencies complete',
            'vam2_flow36_75k_and_closed_loop': 'requires complete trainer, export and 2500-episode audited paired evaluation; see running_or_queued',
            'wam1_same_protocol_checkpoint': {'path': str(WAM1), 'readable': WAM1.is_file()},
            'provider_connected_robot_closed_loop': 'not evidenced',
            'end_to_end_control_frequency': 'not measured; fixed-request latency is narrower',
            'researcher_or_coauthor_review': 'not recorded',
        },
        'interpretation': 'Hashes identify local files at this snapshot. Active jobs and open gates are not completed results.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    payload = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    print(json.dumps({'status': payload['status'], 'output': str(args.output),
                      'artifacts': len(payload['artifacts']),
                      'coverage': {name: row['completed'] for name, row in
                                   payload['running_or_queued']['coverage'].items()}},
                     ensure_ascii=False))


if __name__ == '__main__':
    main()
