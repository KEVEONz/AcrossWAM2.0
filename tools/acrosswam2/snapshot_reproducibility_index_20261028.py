#!/usr/bin/env python3
"""Verify the current manuscript bundle and snapshot open experiment gates."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess


ROOT = Path('/data/models/AcrossWAM2.0')
DATA = Path('/data/models/vam2-data-1/AcrossWAM2.0_migrated')
OVERLAY = Path('/data/vam2_backbone_swap_20261018')
BUILD = DATA / 'paper_build_20261028_raw_recovered'

STABLE = {
    'manuscript_runbook': ROOT / 'docs/manuscripts/README_20261028.md',
    'internal_review_packet': ROOT / 'docs/manuscripts/internal_review_20261028/immutable_packet.md',
    'internal_reviewer_technical': ROOT / 'docs/manuscripts/internal_review_20261028/reviewer_1_technical.md',
    'internal_reviewer_novelty': ROOT / 'docs/manuscripts/internal_review_20261028/reviewer_2_novelty.md',
    'internal_reviewer_readability': ROOT / 'docs/manuscripts/internal_review_20261028/reviewer_3_readability.md',
    'internal_review_synthesis': ROOT / 'docs/manuscripts/internal_review_20261028/cross_review_synthesis.md',
    'raw_libero_recovery_check': ROOT / 'docs/manuscripts/internal_review_20261028/raw_libero_recovery_check.json',
    'index_generator': ROOT / 'tools/acrosswam2/snapshot_reproducibility_index_20261028.py',
    'english_source': ROOT / 'iclr2027/acrosswam2_v1.tex',
    'chinese_source': ROOT / 'docs/manuscripts/acrosswam2_v1_zh.md',
    'pdf_build_script': ROOT / 'experiments/run_scripts/build_acrosswam2_v1_pdf.sh',
    'paper_bibliography': ROOT / 'iclr2027/iclr2027_conference.bib',
    'paper_math_commands': ROOT / 'iclr2027/math_commands.tex',
    'libero_main_table': ROOT / 'docs/reports/frozen_indices/libero10_multiseed_main_tables.tex',
    'libero_per_task_table': ROOT / 'docs/reports/frozen_indices/libero10_per_task_multiseed.tex',
    'architecture_figure': ROOT / 'docs/manuscripts/figures/acrosswam2_architecture_v1.png',
    'libero_multiseed_figure': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.pdf',
    'libero_paired_figure_script': ROOT / 'tools/acrosswam2/render_libero_paired_figure.py',
    'libero_paired_figure_qa': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2_qa.md',
    'libero_paired_figure_rates': ROOT / 'docs/manuscripts/figures/libero10_paired_figure_rates.csv',
    'libero_paired_figure_deltas': ROOT / 'docs/manuscripts/figures/libero10_paired_figure_deltas.csv',
    'libero_paired_figure_svg': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.svg',
    'libero_paired_figure_tiff': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.tiff',
    'libero_paired_figure_alignment': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.alignment.json',
    'libero_paired_figure_collision_audit': ROOT / 'docs/manuscripts/figures/libero10_paired_comparison_v2.collision-audit.json',
    'pdf': BUILD / 'acrosswam2_v1.pdf',
    'pdf_build_manifest': BUILD / 'build_manifest.json',
    'paper_source_audit': BUILD / 'source_audit.json',
    'paper_libero_claim_audit': BUILD / 'libero_claim_audit.json',
    'paper_extended_claim_audit': BUILD / 'extended_claim_audit.json',
    'cvpr2027_author_kit': ROOT / 'docs/author-kit-CVPR2027-v1-latex.zip',
    'cvpr2027_source_preparer': ROOT / 'cvpr2027/prepare_acrosswam2_cvpr.py',
    'cvpr2027_main_source': ROOT / 'cvpr2027/acrosswam2_cvpr2027.tex',
    'cvpr2027_supplement_source': ROOT / 'cvpr2027/acrosswam2_cvpr2027_supplement.tex',
    'cvpr2027_source_package': DATA / 'paper_build_cvpr2027_20261029/acrosswam2_cvpr2027_source.zip',
    'cvpr2027_main_pdf': DATA / 'paper_build_cvpr2027_20261029/acrosswam2_cvpr2027.pdf',
    'cvpr2027_supplement_pdf': DATA / 'paper_build_cvpr2027_20261029/acrosswam2_cvpr2027_supplement.pdf',
    'cvpr2027_build_manifest': DATA / 'paper_build_cvpr2027_20261029/build_manifest.json',
    'libero_three_seed_aggregation': ROOT / 'docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json',
    'libero_embedded_consistency_auditor': ROOT / 'tools/acrosswam2/audit_libero_embedded_aggregation.py',
    'libero_embedded_consistency_report': ROOT / 'docs/reports/frozen_indices/libero_embedded_consistency_20261028.json',
    'libero_raw_archive': ROOT / 'libero10_3seed_4arm_raw_episodes.zip',
    'libero_raw_reanalysis_auditor': ROOT / 'tools/acrosswam2/audit_recovered_libero_zip_20261028.py',
    'libero_raw_reanalysis_receipt': DATA / 'diagnostics/libero10_raw_episodes_verified_20261028/audit.json',
    'robotwin_v4_direct_postflight': DATA / 'eval_runs/raster_v4_20261024/queue/direct_audit.json',
    'robotwin_v6_formal_manifest': DATA / 'diagnostics/qwen_detflow_raster_v6_formal_manifest_20261028.json',
    'robotwin_v6_accepted_seeds': DATA / 'diagnostics/qwen_detflow_raster_v6_paired_v4_seeds_20261028.json',
    'robotwin_v6_aux_launcher': DATA / 'diagnostics/launch_aux_qwen_detflow_raster_v6_worker_20261028.py',
    'robotwin_v6_seed2_cotraining_sampler': DATA / 'diagnostics/sample_qwen_v6_seed2_cotraining_20261028.py',
    'robotwin_v6_baseline_gpu4_worker5_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu4_worker5_20261028/preflight.json',
    'robotwin_v6_ensemble_gpu4_worker5_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_ensemble12_gpu4_worker5_20261028/preflight.json',
    'robotwin_v6_replan_gpu1_worker3_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu1_worker3_20261028/preflight.json',
    'robotwin_v6_baseline_gpu2_worker6_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu2_worker6_20261028/preflight.json',
    'robotwin_v6_ensemble_gpu3_worker6_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_ensemble12_gpu3_worker6_20261028/preflight.json',
    'robotwin_v6_replan_gpu5_worker4_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu5_worker4_20261028/preflight.json',
    'robotwin_v6_replan_gpu6_worker5_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu6_worker5_20261028/preflight.json',
    'robotwin_v6_baseline_gpu1_worker7_preflight': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu1_worker7_20261028/preflight.json',
    'robotwin_v6_gpu1_rebalance_receipt': DATA / 'diagnostics/qwen_v6_gpu1_worker_rebalance_20261028.json',
    'robotwin_v6_gpu1_rebalance_initial_throughput': DATA / 'diagnostics/qwen_v6_gpu1_rebalance_initial_throughput_20261028.json',
    'robotwin_v6_postrebalance_35min_decision': DATA / 'diagnostics/qwen_v6_postrebalance_35min_decision_20261028.json',
    'robotwin_v6_replay_risk_priority_tool': DATA / 'diagnostics/prioritize_qwen_v6_replay_risk_tasks_20261028.py',
    'robotwin_v6_replay_risk_priority_receipt': DATA / 'diagnostics/qwen_v6_replay_risk_task_priority_20261028.json',
    'robotwin_v4_exact_seed_expert_replay_failure_audit': DATA / 'diagnostics/qwen_v4_exact_seed_expert_replay_failure_audit_20261028.json',
    'robotwin_v6_paired_seed_recovery_controller': DATA / 'diagnostics/auto_recover_qwen_v6_paired_seed_failures_20261028.py',
    'robotwin_v6_quarantined_gpu4_launcher': DATA / 'diagnostics/launch_aux_qwen_detflow_raster_v6_worker_quarantined_20261028.py',
    'robotwin_v6_quarantined_gpu4_waiter': DATA / 'diagnostics/wait_launch_qwen_v6_quarantined_gpu4_worker7_20261028.py',
    'robotwin_v6_replan_seed_quarantine_receipt': DATA / 'diagnostics/qwen_v6_place_bread_seed100105_quarantine_20261028.json',
    'robotwin_v6_paired_seed_recovery_restart_receipt': DATA / 'diagnostics/qwen_v6_paired_seed_auto_recovery_20261028/restart_handoff_20261028_1009.json',
    'vam2_flow36_exploratory_48': DATA / 'eval_runs/vam2_flow36_seed1_raster_v4_20261025/pilot_48_paired_snapshot_20261026.json',
    'vam2_grasp_diagnostic': DATA / 'diagnostics/vam2_same_scene_grasp_contact_audit_20261028.json',
    'vam2_qwen_trainability_audit': DATA / 'diagnostics/vam2_qwen_trainability_capacity_audit_20261028.json',
    'vam2_spatial_camera_order_auditor': DATA / 'diagnostics/audit_vam2_spatial_camera_order_20261028.py',
    'vam2_spatial_camera_order_report': DATA / 'diagnostics/vam2_spatial_camera_order_audit_20261028.json',
    'vam2_spatial_optimizer_auditor': DATA / 'diagnostics/audit_vam2_spatial_optimizer_20261028.py',
    'vam2_spatial_optimizer_report': DATA / 'diagnostics/vam2_spatial_optimizer_audit_20261028.json',
    'vam2_image_preprocess_auditor': DATA / 'diagnostics/audit_vam2_image_preprocess_20261028.py',
    'vam2_image_preprocess_report': DATA / 'diagnostics/vam2_image_preprocess_audit_20261028.json',
    'vam2_restored_null_text_context': Path('/data/vam2_family_balanced_shadow_20261022/artifacts/vam2_target/null_text_context_umt5xxl.pt'),
    'vam2_real_constructor_cache_auditor': DATA / 'diagnostics/audit_vam2_real_constructor_cache_20261028.py',
    'vam2_real_constructor_cache_report': DATA / 'diagnostics/vam2_real_constructor_cache_audit_20261028.json',
    'vam2_real_visual_cpu_load_auditor': DATA / 'diagnostics/audit_vam2_real_visual_cpu_load_20261028.py',
    'vam2_real_visual_cpu_load_report': DATA / 'diagnostics/vam2_real_visual_cpu_load_audit_20261028.json',
    'vam2_uncached_text_cpu_auditor': DATA / 'diagnostics/audit_vam2_uncached_text_cpu_20261028.py',
    'vam2_uncached_text_cpu_report': DATA / 'diagnostics/vam2_uncached_text_cpu_audit_20261028.json',
    'vam2_text_cache_cpu_benchmark_script': DATA / 'diagnostics/benchmark_vam2_text_cache_cpu_20261028.py',
    'vam2_text_padding_lengths_auditor': DATA / 'diagnostics/audit_vam2_text_padding_lengths_20261028.py',
    'vam2_text_padding_lengths_report': DATA / 'diagnostics/vam2_text_padding_lengths_20261028.json',
    'vam2_trimmed_umt5_equivalence_auditor': DATA / 'diagnostics/audit_vam2_trimmed_umt5_equivalence_20261028.py',
    'vam2_trimmed_umt5_equivalence_report': DATA / 'diagnostics/vam2_trimmed_umt5_equivalence_20261028.json',
    'vam2_family_text_chunk_precomputer': DATA / 'diagnostics/precompute_vam2_family_text_chunks_20261028.py',
    'vam2_family_text_cache_merger': DATA / 'diagnostics/merge_vam2_family_text_cache_20261028.py',
    'vam2_family_text_cache_merge_waiter': DATA / 'diagnostics/wait_merge_vam2_family_text_cache_20261028.py',
    'vam2_family_merged_cache_adapter_auditor': DATA / 'diagnostics/audit_vam2_merged_cache_adapter_20261028.py',
    'vam2_cache_adoption_chain_auditor': DATA / 'diagnostics/audit_vam2_cache_adoption_chain_20261028.py',
    'vam2_cache_adoption_chain_report': DATA / 'diagnostics/vam2_cache_adoption_chain_20261028.json',
    'vam2_cached_refreeze_stager': DATA / 'diagnostics/stage_vam2_cached_refreeze_20261028.py',
    'vam2_uncached_text_cpu_report': DATA / 'diagnostics/vam2_uncached_text_cpu_audit_20261028.json',
    'wam1_exact_slim_identity': ROOT / 'docs/reports/frozen_indices/wam1_exact_slim_identity_current_host_20261023.json',
    'wam1_matched_launch_gaps': ROOT / 'docs/reports/frozen_indices/wam1_matched_launch_gaps_20261028.json',
    'seed2_training_manifest': OVERLAY / 'experiments/manifests/flow36_seed2_pair_20261022.json',
    'seed2_colocated_controller': OVERLAY / 'experiments/run_scripts/run_flow36_seed2_colocated_20261028.py',
    'seed2_v6_handoff_controller': OVERLAY / 'experiments/run_scripts/run_flow36_seed2_colocated_v6_handoff_20261028.py',
    'seed2_v6_handoff_restart_receipt': OVERLAY / 'logs/flow36_seed2_pair_20261022/v6_handoff_restart_20261028_1013.json',
    'vam2_spatial_training_manifest': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/queue/manifest.json',
    'seed0_no_world_v6_controller': DATA / 'diagnostics/run_qwen_seed0_none_raster_v6_after_reference_20261028.py',
    'seed2_raster_v6_controller': DATA / 'diagnostics/run_qwen_seed2_raster_v6_after_training_20261028.py',
    'vam2_spatial_training_controller': DATA / 'diagnostics/run_vam2_spatial_after_v6_20261028.py',
    'vam2_spatial_pilot48_controller': DATA / 'diagnostics/run_vam2_spatial_pilot48_after_training_20261028.py',
    'vam2_spatial_pilot48_manifest': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/pilot48_after_training/manifest.json',
    'vam2_spatial_pilot48_accepted_seeds': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/pilot48_after_training/accepted_seed_schedule.json',
    'vam2_spatial_gpu6_early_smoke_controller': DATA / 'diagnostics/run_vam2_spatial_gpu6_early_smoke_20261028.py',
    'vam2_spatial_gpu6_early_smoke_manifest': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/gpu6_early_smoke/manifest.json',
    'vam2_spatial_formal50_controller': DATA / 'diagnostics/run_vam2_spatial_formal50_after_pilot_20261028.py',
    'vam2_spatial_formal50_manifest': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/manifest.json',
    'vam2_spatial_eval_adapter': Path('/data/vam2_spatial_eval_20261028/starVLA/model/framework/acrosswam2/adapters/vam2.py'),
}

VOLATILE = {
    'robotwin_v6_postflight': DATA / 'eval_runs/qwen_detflow_raster_v6_20261028/formal_audit.json',
    'robotwin_v6_completed_task_pairs': DATA / 'diagnostics/qwen_detflow_raster_v6_completed_task_pairs_20261028.json',
    'robotwin_v6_paired_seed_recovery': DATA / 'diagnostics/qwen_v6_paired_seed_auto_recovery_20261028/state.json',
    'robotwin_v6_quarantined_gpu4_wait': DATA / 'diagnostics/qwen_v6_quarantined_gpu4_worker7_wait_20261028/state.json',
    'robotwin_v6_baseline_gpu4_worker5': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu4_worker5_20261028/state.json',
    'robotwin_v6_ensemble_gpu4_worker5': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_ensemble12_gpu4_worker5_20261028/state.json',
    'robotwin_v6_replan_gpu1_worker3': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu1_worker3_20261028/state.json',
    'robotwin_v6_baseline_gpu2_worker6': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu2_worker6_20261028/state.json',
    'robotwin_v6_ensemble_gpu3_worker6': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_ensemble12_gpu3_worker6_20261028/state.json',
    'robotwin_v6_replan_gpu5_worker4': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu5_worker4_20261028/state.json',
    'robotwin_v6_replan_gpu6_worker5': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_replan24_gpu6_worker5_20261028/state.json',
    'robotwin_v6_baseline_gpu1_worker7': DATA / 'diagnostics/qwen_detflow_raster_v6_aux_baseline12_gpu1_worker7_20261028/state.json',
    'seed2_training': OVERLAY / 'logs/flow36_seed2_pair_20261022/state.json',
    'seed2_v6_handoff': OVERLAY / 'logs/flow36_seed2_pair_20261022/v6_handoff_state.json',
    'seed2_no_world_current_best_audit': DATA / 'diagnostics/flow36_seed2_no_world_current_best_audit_20261028.json',
    'seed2_evaluation_queue': DATA / 'eval_runs/qwen_seed2_detflow_raster_v6_20261028/queue/state.json',
    'seed0_no_world_v6_queue': DATA / 'eval_runs/qwen_seed0_none_detflow_raster_v6_20261028/queue/state.json',
    'vam2_spatial_training_queue': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/queue/state.json',
    'vam2_spatial_pilot48_queue': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/pilot48_after_training/state.json',
    'vam2_spatial_pilot48_result': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/pilot48_after_training/pilot_audit.json',
    'vam2_spatial_gpu6_early_smoke_queue': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/gpu6_early_smoke/state.json',
    'vam2_spatial_gpu6_early_smoke_result': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/gpu6_early_smoke/preview_audit.json',
    'vam2_spatial_formal50_queue': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/state.json',
    'vam2_spatial_formal50_result': DATA / 'vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/formal_audit.json',
    'vam2_text_cache_worker0': DATA / 'vam2_spatial_text_cache_precompute_20261028/worker00_of_04.json',
    'vam2_text_cache_worker1': DATA / 'vam2_spatial_text_cache_precompute_20261028/worker01_of_04.json',
    'vam2_text_cache_worker2': DATA / 'vam2_spatial_text_cache_precompute_20261028/worker02_of_04.json',
    'vam2_text_cache_worker3': DATA / 'vam2_spatial_text_cache_precompute_20261028/worker03_of_04.json',
    'vam2_text_cache_merge_waiter': DATA / 'vam2_spatial_text_cache_precompute_20261028/merge_waiter_state.json',
}


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def verified_manifest(path: Path) -> tuple[dict, str]:
    row = read(path)
    recorded = row.pop('manifest_sha256')
    encoded = json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    if hashlib.sha256(encoded).hexdigest() != recorded:
        raise ValueError(f'Manifest self-hash differs: {path}')
    return row, recorded


def artifact(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': sha(path)}


def observed_training_step() -> int | None:
    path = OVERLAY / 'logs/flow36_seed2_pair_20261022/formal_study_flow_h36_none_20261022_s2.log'
    if not path.is_file():
        return None
    with path.open('rb') as stream:
        stream.seek(max(0, path.stat().st_size - 400000))
        matches = re.findall(rb'(\d+)/75000', stream.read())
    return int(matches[-1]) if matches else None


def build() -> dict:
    stable = {name: artifact(path) for name, path in STABLE.items()}
    bundle = read(STABLE['pdf_build_manifest'])
    if (bundle.get('status') != 'PASS' or bundle.get('pages') != 11
            or bundle.get('pdf_sha256') != stable['pdf']['sha256']
            or bundle.get('tex_sha256') != stable['english_source']['sha256']
            or bundle.get('zh_sha256') != stable['chinese_source']['sha256']):
        raise ValueError('Latest 11-page PDF does not match current English/Chinese sources')
    for name, expected in bundle['audits'].items():
        audit = BUILD / name
        if expected != 'PASS' or read(audit).get('status') != 'PASS':
            raise ValueError(f'Current PDF audit did not pass: {audit}')
    cvpr = read(STABLE['cvpr2027_build_manifest'])
    if (cvpr.get('status') != 'PASS_LAYOUT_AND_STANDALONE_BUILD'
            or cvpr.get('template_archive_sha256') != stable['cvpr2027_author_kit']['sha256']
            or cvpr.get('source_draft_sha256') != stable['english_source']['sha256']
            or cvpr.get('source_files_sha256', {}).get('acrosswam2_cvpr2027.tex')
               != stable['cvpr2027_main_source']['sha256']
            or cvpr.get('source_files_sha256', {}).get('acrosswam2_cvpr2027_supplement.tex')
               != stable['cvpr2027_supplement_source']['sha256']
            or cvpr.get('source_zip_sha256') != stable['cvpr2027_source_package']['sha256']
            or cvpr.get('main_pdf_sha256') != stable['cvpr2027_main_pdf']['sha256']
            or cvpr.get('supplement_pdf_sha256') != stable['cvpr2027_supplement_pdf']['sha256']
            or cvpr.get('main_pages_including_references') != 8
            or cvpr.get('supplement_pages') != 1):
        raise ValueError('CVPR review-layout package differs from verified build')
    source_audit = read(STABLE['paper_source_audit'])
    paper_inputs = {str(STABLE[name]) for name in ('paper_math_commands', 'libero_main_table', 'libero_per_task_table')}
    paper_figures = {str(STABLE[name]) for name in ('architecture_figure', 'libero_multiseed_figure')}
    if (set(source_audit['inputs']) != paper_inputs
            or set(source_audit['figures']) != paper_figures
            or set(source_audit['bibliographies']) != {str(STABLE['paper_bibliography'])}):
        raise ValueError('Current paper input/figure bibliography set differs from source audit')
    extended = read(STABLE['paper_extended_claim_audit'])
    if (extended.get('status') != 'PASS'
            or extended.get('english_sha256') != stable['english_source']['sha256']
            or extended.get('chinese_sha256') != stable['chinese_source']['sha256']
            or extended['raw_libero_rollouts'].get('expected_sha256_count') != 12
            or extended['raw_libero_rollouts'].get('matching_local_files') != 12):
        raise ValueError('Current bilingual extended-claim/provenance audit is not PASS')
    if read(STABLE['libero_three_seed_aggregation']).get('status') != 'PASS':
        raise ValueError('LIBERO three-seed aggregation is not PASS')
    embedded = read(STABLE['libero_embedded_consistency_report'])
    if (embedded.get('status') != 'PASS_DERIVED_COUNTS_ONLY'
            or embedded.get('source_sha256') != stable['libero_three_seed_aggregation']['sha256']
            or embedded.get('checked_training_seeds') != [0, 1, 2]
            or embedded.get('checked_pairwise_comparisons_per_seed') != 6):
        raise ValueError('LIBERO embedded-count arithmetic audit is not PASS')
    raw_receipt = read(STABLE['libero_raw_reanalysis_receipt'])
    if (raw_receipt.get('status') != 'PASS_RAW_EPISODES_AND_RECOMPUTED_STATISTICS'
            or raw_receipt.get('archive_sha256') != stable['libero_raw_archive']['sha256']
            or raw_receipt.get('frozen_aggregation_sha256') != stable['libero_three_seed_aggregation']['sha256']
            or raw_receipt.get('audit_source_sha256') != stable['libero_raw_reanalysis_auditor']['sha256']
            or len(raw_receipt.get('episode_files', [])) != 12):
        raise ValueError('Recovered LIBERO episode reanalysis is not verified')
    for row in raw_receipt['episode_files']:
        if (row.get('episodes') != 100 or sha(Path(row['path'])) != row['sha256']):
            raise ValueError('Recovered LIBERO episode file changed')
    direct = read(STABLE['robotwin_v4_direct_postflight'])
    if direct.get('status') != 'PASS' or direct.get('episodes') != 2500 or direct.get('successes') != 511:
        raise ValueError('Completed RoboTwin direct 50x50 result changed')
    pilot = read(STABLE['vam2_flow36_exploratory_48'])
    if (pilot.get('status') != 'EXPLORATORY_ONLY' or pilot.get('episodes_per_arm') != 48
            or pilot.get('vam2_successes') != 0 or pilot.get('qwen_direct_successes') != 16):
        raise ValueError('VAM2 exploratory 48-episode evidence changed')
    if read(STABLE['vam2_grasp_diagnostic']).get('status') != 'PASS_DIAGNOSTIC':
        raise ValueError('Single-scene grasp diagnostic is not verified')
    if read(STABLE['vam2_qwen_trainability_audit']).get('status') != 'PASS':
        raise ValueError('Trainability comparison audit is not PASS')
    wam1 = read(STABLE['wam1_exact_slim_identity'])
    weight = Path(wam1['checkpoint']['path'])
    if (wam1.get('status') != 'PASS_EXACT_WAM1_SLIM_IDENTITY_AND_CURRENT_HOST_LOADER_SMOKE'
            or weight != ROOT / 'pytorch_model.pt'
            or weight.stat().st_size != wam1['checkpoint']['bytes']
            or sha(weight) != wam1['checkpoint']['sha256']):
        raise ValueError('Current-host WAM1 slim checkpoint identity changed')
    v6, v6_sha = verified_manifest(STABLE['robotwin_v6_formal_manifest'])
    seeds, seeds_sha = verified_manifest(STABLE['robotwin_v6_accepted_seeds'])
    if (v6['accepted_seed_manifest_sha256'] != seeds_sha
            or v6['source_v4_audit_sha256'] != stable['robotwin_v4_direct_postflight']['sha256']
            or len(v6['tasks']) != 50 or v6['episodes_per_task'] != 50
            or set(v6['tasks']) != set(seeds['tasks'])
            or any(len(seeds['tasks'][task]) != 50 for task in v6['tasks'])):
        raise ValueError('RoboTwin raster-v6 reference or accepted-seed identity changed')
    for name, arm, gpu, index in (
        ('robotwin_v6_baseline_gpu4_worker5_preflight', 'baseline12', 4, 5),
        ('robotwin_v6_ensemble_gpu4_worker5_preflight', 'ensemble12', 4, 5),
        ('robotwin_v6_replan_gpu1_worker3_preflight', 'replan24', 1, 3),
        ('robotwin_v6_baseline_gpu2_worker6_preflight', 'baseline12', 2, 6),
        ('robotwin_v6_ensemble_gpu3_worker6_preflight', 'ensemble12', 3, 6),
        ('robotwin_v6_replan_gpu5_worker4_preflight', 'replan24', 5, 4),
    ):
        aux = read(STABLE[name])
        if (aux.get('status') != 'PASS_RASTER_V6_AUX_PREFLIGHT'
                or aux.get('arm') != arm or aux.get('gpu') != gpu
                or aux.get('worker_index') != index
                or aux.get('formal_manifest_sha256') != v6_sha
                or aux.get('paired_seed_manifest_sha256') != seeds_sha
                or aux.get('checkpoint_sha256') != v6['checkpoint_sha256']
                or aux.get('launcher_sha256') != stable['robotwin_v6_aux_launcher']['sha256']):
            raise ValueError(f'New raster-v6 {arm} worker preflight differs from frozen protocol')
    spatial, spatial_sha = verified_manifest(STABLE['vam2_spatial_training_manifest'])
    if spatial.get('schema') != 'vam2-spatial-family-balanced-training-queue/1':
        raise ValueError('VAM2 spatial training manifest changed')
    pilot, pilot_sha = verified_manifest(STABLE['vam2_spatial_pilot48_manifest'])
    pilot_seeds, pilot_seed_sha = verified_manifest(STABLE['vam2_spatial_pilot48_accepted_seeds'])
    if (pilot.get('schema') != 'vam2-spatial-adapter-pilot48-after-training/1'
            or pilot.get('training_manifest_sha256') != spatial_sha
            or pilot.get('seed_schedule_sha256') != pilot_seed_sha
            or pilot.get('source_sha256', {}).get(str(STABLE['vam2_spatial_pilot48_controller']))
               != stable['vam2_spatial_pilot48_controller']['sha256']
            or pilot.get('source_sha256', {}).get(str(STABLE['vam2_spatial_eval_adapter']))
               != stable['vam2_spatial_eval_adapter']['sha256']
            or len(pilot.get('tasks', [])) != 24
            or pilot_seeds.get('episodes_per_task') != 2
            or set(pilot['tasks']) != set(pilot_seeds['tasks'])):
        raise ValueError('VAM2 spatial 48-episode future quality screen contract changed')
    for path, expected in pilot['source_sha256'].items():
        if sha(Path(path)) != expected:
            raise ValueError(f'VAM2 spatial evaluation source changed: {path}')
    early, _ = verified_manifest(STABLE['vam2_spatial_gpu6_early_smoke_manifest'])
    if (early.get('schema') != 'vam2-spatial-gpu6-early-engineering-smoke/1'
            or early.get('training_manifest_sha256') != spatial_sha
            or early.get('gpu') != 6 or early.get('steps') != 200
            or early.get('effective_batch') != 16
            or early.get('source_sha256', {}).get(str(STABLE['vam2_spatial_gpu6_early_smoke_controller']))
               != stable['vam2_spatial_gpu6_early_smoke_controller']['sha256']):
        raise ValueError('VAM2 GPU6 conditional early smoke contract changed')
    for path, expected in early['source_sha256'].items():
        if sha(Path(path)) != expected:
            raise ValueError(f'VAM2 GPU6 early smoke source changed: {path}')
    formal, _ = verified_manifest(STABLE['vam2_spatial_formal50_manifest'])
    if (formal.get('schema') != 'vam2-spatial-formal50-after-pilot/1'
            or formal.get('pilot_manifest_sha256') != pilot_sha
            or formal.get('source_v4_audit_sha256') != stable['robotwin_v4_direct_postflight']['sha256']
            or formal.get('source_v6_seeds_sha256') != seeds_sha
            or formal.get('source_sha256', {}).get(str(STABLE['vam2_spatial_formal50_controller']))
               != stable['vam2_spatial_formal50_controller']['sha256']
            or len(formal.get('tasks', [])) != 50
            or formal.get('episodes_per_task') != 50):
        raise ValueError('VAM2 spatial formal 50x50 conditional contract changed')
    for path, expected in formal['source_sha256'].items():
        if sha(Path(path)) != expected:
            raise ValueError(f'VAM2 spatial formal evaluation source changed: {path}')
    volatile = {}
    for name, path in VOLATILE.items():
        row = read(path) if path.is_file() else {}
        volatile[name] = {'path': str(path), 'status_at_snapshot': row.get('status', 'NOT_CREATED'),
                          'updated_at_utc': row.get('updated_at_utc'),
                          'scope': 'State-file snapshot only; inspect host processes and final postflight separately.'}
    head = subprocess.check_output(['git', '-c', f'safe.directory={ROOT}', '-C', str(ROOT),
                                    'rev-parse', 'HEAD'], text=True).strip()
    tracked_dirty = bool(subprocess.check_output(['git', '-c', f'safe.directory={ROOT}', '-C', str(ROOT),
                                                   'status', '--porcelain', '--untracked-files=no'], text=True).strip())
    return {
        'schema': 'acrosswam2-reproducibility-index/20261028',
        'status': 'PARTIAL_OPEN_ACCEPTANCE',
        'snapshot_at_utc': datetime.now(timezone.utc).isoformat(),
        'repository': {'path': str(ROOT), 'head': head, 'tracked_worktree_dirty': tracked_dirty},
        'stable_artifacts': stable,
        'volatile_state_snapshots': volatile,
        'verified_completed_results': {
            'libero_three_seed': 'PASS source-to-manuscript, embedded-count arithmetic, and recovered 12-file raw episode reanalysis (1200 episodes; exact pairing and 10000-draw bootstrap)',
            'robotwin_seed0_direct_raster_v4': {'successes': 511, 'episodes': 2500, 'success_rate': 511 / 2500},
            'vam2_flow36_exploratory': {'vam2_successes': 0, 'qwen_successes': 16,
                                       'episodes_per_arm': 48, 'scope': 'selected paired task-seed screen only'},
            'wam1_slim_identity': 'Exact local checkpoint and diagnostic repository-loader smoke PASS; original AcrossWAM loader and same-protocol rollout are absent',
        },
        'open_acceptance': [
            'RoboTwin raster-v6 three arms each need 50 tasks x 50 accepted seeds and final independent postflight PASS; replan24 place_bread_skillet seed 100105 is quarantined after nonreproducible expert prefilter replay, so current postflight is FAIL.',
            'Seed-0 no-world raster-v6 needs its own 50x50 postflight and exact paired comparison.',
            'Qwen seed-2 no-world and direct-world each need complete 75k training, best exports, and formal 50x50 rollouts.',
            'VAM2 spatial-adapter smoke, 75k training and closed-loop quality gate remain pending.',
            'Conditional GPU6 single-card 200-step engineering preview may start only while Qwen seed-0 rollout occupies 0/4/7; it cannot replace the formal four-card smoke/75k.',
            'VAM2 spatial 24-task x 2-seed exact-key pilot waits for completed training/export; it is exploratory and cannot replace formal 50x50.',
            'VAM2 spatial formal 50x50 queue waits for a nonzero 48-episode quality signal and all-eight-GPU resource gate; its 2500 episodes and final postflight remain pending.',
            'WAM1 same-protocol closed-loop and runtime comparisons remain pending.',
            'LIBERO raw episodes are recovered and reanalyzed; historical checkpoint and simulator asset bytes were not revalidated by that archive.',
            'End-to-end robot control frequency and human manuscript review remain pending.',
        ],
        'training_step_observed_in_log': observed_training_step(),
        'note': 'Stored hashes bind completed files at this instant; volatile state files and partial episodes are not final results. The manuscript remains an internal draft.',
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'docs/manuscripts/reproducibility_index_20261028.json')
    args = parser.parse_args()
    result = build()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temp = args.output.with_suffix(args.output.suffix + '.tmp')
    temp.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    temp.replace(args.output)
    print(json.dumps({'status': result['status'], 'artifacts': len(result['stable_artifacts']),
                      'pdf_pages': 11, 'robotwin_direct_successes': 511,
                      'training_step_observed_in_log': result['training_step_observed_in_log']}))


if __name__ == '__main__':
    main()
