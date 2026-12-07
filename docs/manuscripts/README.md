# AcrossWAM2 manuscript workspace

> **Historical 2026-10-22—26 runbook.** The current 2026-10-28 manuscript, 11-page PDF, WAM1 checkpoint status and active experiment gates are in [README_20261028.md](README_20261028.md). The paths and queue states below are retained only as a dated record.

## Historical draft snapshot

- English ICLR-style source: `/data/models/AcrossWAM2.0/iclr2027/acrosswam2_v1.tex`
- Latest compiled 10-page PDF (2026-10-26): [`paper_build_20261026/acrosswam2_v1.pdf`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261026/acrosswam2_v1.pdf); SHA-256 `c6faf1eeeb4121b9da6fb5d13952841b230a23fc0dc4c99ef80d0223b101c8ba`. The 2026-10-22 build remains a historical snapshot in [`builds/20261022/acrosswam2_v1.pdf`](builds/20261022/acrosswam2_v1.pdf).
- Build QA: [`source audit`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261026/source_audit.json), [`LIBERO numerical audit`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261026/libero_claim_audit.json), and [`new RoboTwin/VAM2 numerical audit`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261026/robotwin_claim_audit.json), all PASS; the 2026-10-22 [`build manifest`](builds/20261022/build_manifest.json) and [`PDF build report`](../reports/PAPER_PDF_BUILD_20261022.md) remain historical.
- Chinese companion draft: `/data/models/AcrossWAM2.0/docs/manuscripts/acrosswam2_v1_zh.md`
- Month-end delivery plan: [`PAPER_DEADLINE_RECOVERY_20261026.md`](../reports/PAPER_DEADLINE_RECOVERY_20261026.md).
- Figures and deterministic renderer: `figures/` and `/data/models/AcrossWAM2.0/tools/acrosswam2/render_paper_figures.py`
- Current claim/evidence audit: `/data/models/AcrossWAM2.0/docs/reports/PAPER_CLAIM_EVIDENCE_AUDIT_20261022.md`; the 10/4 audit remains historical.
- Static source audit: `/data/models/AcrossWAM2.0/docs/reports/frozen_indices/acrosswam2_paper_v1_static_audit_l1_alignment_20261022.json` (PASS).
- Numerical data-to-text audit: `/data/models/AcrossWAM2.0/docs/reports/frozen_indices/acrosswam2_paper_claim_audit_l1_alignment_20261022.json` (PASS; checks the frozen LIBERO claims, not all new RoboTwin/VAM2 prose).

The new WAM2 draft is a sidecar; it intentionally does **not** overwrite or restructure the existing `iclr2027_conference.tex`, which is an AcrossWAM1.0 draft with legacy claims and results. The two drafts must remain separate until the WAM2 manuscript is reviewed and approved for any final merge.

## Build and validation

From the repository root, build to the independent data disk:

```bash
bash experiments/run_scripts/build_acrosswam2_v1_pdf.sh \
  /data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_manual
```

The script runs pdfLaTeX, BibTeX and two more pdfLaTeX passes with a fixed build date and PDF trailer ID. Two independent output directories produced identical PDF bytes on 2026-10-22. The final 10 pages were rendered and visually checked for clipping; the LaTeX log has no overfull boxes or unresolved citations/references. Rerun the source and numerical claim audits after any manuscript edit. Researcher/coauthor review remains open.

## Reproducibility runbook and result index

The [machine-readable index](/data/models/AcrossWAM2.0/docs/manuscripts/reproducibility_index_20261022.json) binds 42 currently available source, protocol, configuration, build and result files to their local SHA-256 hashes. Its status is `PARTIAL_OPEN_ACCEPTANCE`: running queue entries are a time-stamped snapshot, not final outcomes. The [index generator](/data/models/AcrossWAM2.0/tools/acrosswam2/snapshot_reproducibility_index_20261022.py) verifies that the current PDF, all frozen PDF inputs, build script and completed audit statuses still match before writing a new snapshot.

From `/data/models/AcrossWAM2.0`, the CPU checks can be rerun without starting a GPU job:

```bash
CUDA_VISIBLE_DEVICES='' NO_ALBUMENTATIONS_UPDATE=1 \
  /data/envs/acrosswam2-fastpath-20261012/bin/python -m pytest tests/acrosswam2 -q -rs
/data/envs/acrosswam2-fastpath-20261012/bin/python \
  tools/acrosswam2/snapshot_reproducibility_index_20261022.py \
  --output /tmp/acrosswam2-repro-check.json
CUDA_VISIBLE_DEVICES='' NO_ALBUMENTATIONS_UPDATE=1 \
  PYTHONPATH=/data/vam2_backbone_swap_20261018:/data/vam2_backbone_swap_20261018/third_party:/data/models/AcrossWAM2.0 \
  /data/envs/acrosswam2-fastpath-20261012/bin/python -m pytest \
  /data/vam2_backbone_swap_20261018/tests/acrosswam2/test_vam2_backbone_adapter.py \
  -q -rs -p no:cacheprovider
```

On 2026-10-22 the main CPU suite returned **200 passed, 1 skipped**; the skip requires four historical external mature checkpoints. The separate VAM2 overlay tests returned **6 passed**. The current repository has uncommitted work, so the index records the Git HEAD plus hashes of its tracked diff and pre-output status; it does not imply a clean release tag. Datasets, checkpoints and evaluation runs remain outside Git.

| Evidence level | Current source of truth | Interpretation |
|---|---|---|
| LIBERO three training seeds | [verified aggregation](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json) | E1/E2D/E2R/E2W paired result; residual success-gain claim remains NO-GO. |
| RoboTwin selected-task screens | [VAM2 10×2](/data/vam2_backbone_swap_20261018/logs/vam2_full75k_closedloop_screen_20261021/summary.json), [Qwen Flow36 10×2](/data/vam2_backbone_swap_20261018/logs/flow75k_closedloop_screen_20261018/summary.json) | Descriptive small samples, not full50 success rates. |
| Fixed-request deployment | [efficiency audit](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/robotwin_deployment_efficiency_audit_20261022.json) | Warm policy-query latency/VRAM only; no measured end-to-end control frequency. |
| Formal direct-arm timing prefix | [read-only timing audit](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1356.json) | Eleven completed 50-episode tasks and source hashes; 2.79 simulator action steps per worker task-wall second. This is not actual control Hz or formal overall success. |
| VAM2 Flow36 engineering pilot | [step2000 audit](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/vam2_flow36_pilot_step2000_20261022.json) and [postflight](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_pilot_20261022/postflight/state.json) | Completed 2k training and fixed-request query gate; no closed-loop result. |
| Qwen formal RoboTwin 50×50 | [v2 frozen protocol](/data/vam2_backbone_swap_20261018/experiments/manifests/qwen_flow36_full50n50_20261022_v2.json), [instruction-seed repair](/data/models/AcrossWAM2.0/docs/reports/ROBOTWIN_INSTRUCTION_SEED_FIX_20261022.md), and [live queue](/data/vam2_backbone_swap_20261018/logs/qwen_flow36_full50n50_20261022/state.json) | The direct arm is running; the no-world arm starts only after full direct postflight and accepted-seed freeze. Do not report a formal rate until both 2,500-episode arms pass postflight. |
| Qwen Flow36 seed-1 75k and paired 50×50 | [frozen training manifest](/data/vam2_backbone_swap_20261018/experiments/manifests/flow36_seed1_pair_20261022.json), [early parallel gate](/data/models/AcrossWAM2.0/docs/reports/ROBOTWIN_QWEN_SEED1_EARLY_EVAL_GATE_20261022.md), [paired-evaluation controller](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_qwen_flow36_seed1_paired_full50n50_after_training_20261022.py), and [live evaluation queue](/data/vam2_backbone_swap_20261018/logs/qwen_flow36_seed1_paired_full50n50_20261022/state.json) | No-world training is running; direct training follows automatically. After both seed-1 exports and seed-0 direct postflight freeze the accepted-seed schedule, the paired evaluator may use GPUs1/2/3/5 while seed-0 no-world runs on GPUs0/4/6/7. Final cross-seed comparison still requires seed-0 pair postflight. No seed-1 closed-loop result yet. |
| VAM2 Flow36 matched 75k | [single-variable config](/data/vam2_backbone_swap_20261018/starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_full75k_s0.yaml), [live priority gate](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_full75k_20261022/queue/state.json), and [step2000 audit](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step2000_20261022.json) | The trainer is running on GPU7 in the Qwen-direct window; validation-best MSE at steps500/1000/2000 was 0.10145/0.09287/0.09084 with complete recovery states. It will yield GPU7 for Qwen no-world and resume later; no Flow36 closed-loop result yet. |
| VAM2 Flow36 matched 50×50 | [gate-protected paired evaluator](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_paired_full50n50_after_training_20261022.py) and [live queue](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_paired_full50n50_20261022/queue/state.json) | Waits for matched 75k export, Qwen formal accepted-seed pairing and the repaired overlay bridge; no VAM2 Flow36 rollout has started. |
| Flow36 full50 paired statistics | [audited aggregator](/data/models/AcrossWAM2.0/tools/acrosswam2/aggregate_robotwin_flow36_formal.py), [two targeted tests](/data/models/AcrossWAM2.0/tests/acrosswam2/test_aggregate_robotwin_flow36_formal.py), and [live no-GPU queue](/data/vam2_backbone_swap_20261018/logs/flow36_formal_stats_after_evals_20261022/state.json) | Produces staged exact-seed statistics only after each formal pair reaches `COMPLETE`; validates raw summaries, task metadata and checkpoint hashes again. No statistical report exists while these inputs are still running. |

The [current-host WAM1 asset audit](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/wam1_baseline_asset_availability_20261022.json) confirms that the original slim checkpoint path `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt` and its compatible loader are currently unavailable. Same-protocol WAM1 success/runtime, provider-connected robot closed loop, the completed Qwen 50×50 pair, actual control frequency and human manuscript review remain open acceptance items. Do not relaunch an existing queue to reproduce an in-progress run; use its frozen manifest, status file, raw results and final postflight after it completes.

## Claim discipline

This is a research draft, not an assertion that all month-plan milestones passed. It reports the three-seed LIBERO comparison and parameter-only reduction. Later engineering evidence includes Qwen3-VL C2, a real VAM2 golden run, descriptive RoboTwin screens, 75k training, and same-device fixed-request policy-query latency/VRAM. Matched WAM1 success/runtime, actual end-to-end control frequency, and a completed paired 75k RoboTwin full50 comparison remain open.
