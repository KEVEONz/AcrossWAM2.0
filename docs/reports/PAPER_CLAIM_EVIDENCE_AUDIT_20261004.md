# AcrossWAM2 paper v1 claim/evidence audit (2026-10-04)

Scope: English draft `iclr2027/acrosswam2_v1.tex` and Chinese companion `docs/manuscripts/acrosswam2_v1_zh.md`. This is a draft consistency audit, not a final scientific review or submission approval.

## Claim-to-evidence matrix

| Manuscript claim | Authoritative evidence | Status / boundary |
|---|---|---|
| Canonical policy context is 64×512 and downstream modules use a family-adapter boundary | `starVLA/model/framework/acrosswam2/policy_context.py`, `adapters/`, `backend.py`; configs | Supported as an implementation claim; not a universal VLM generalization claim |
| Mature comparison uses Qwen3.5-0.8B and E1/E2D/E2R/E2W | Four frozen mature configs and training artifacts | Supported |
| Three-seed LIBERO-10 rates are E1 83.7±4.2, E2D 87.7±3.8, E2R 85.7±3.1, E2W 83.7±6.0 | Verified aggregation `docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`; generated table | Supported; per-seed means weighted equally, SD across only three seeds |
| E2D has higher point estimate than E1 | Same verified aggregation: +1/+13/−2 pp by seed, mean +4 pp | Descriptive only; hierarchical paired 95% interval [−7.0,+16.7] includes zero |
| Residual improves success | G3 report and paired seed deltas: E2R−E1 −2/+10/−2 pp; E2R−E2D −3/−3/0 pp | **Not supported / NO-GO**; draft explicitly avoids this claim |
| Feature prediction beats persistence | `MATURE_GPU567_SEED0_POSTFLIGHT_20260920.md`, 128 held-out samples, OpenCLIP spatial features | Supported for this offline sample/feature metric only; not a control-success claim |
| Correct text affects original-task success in E1 and E2D | `RESULTS_UPDATE_20260924.md`; frozen paired summaries | Supported as a seed-0 within-checkpoint text intervention; does not establish successful execution of shuffled alternative goals |
| Parameter budget is under 1.20B and ~39–40% below local WAM1 slim reference | `SEED0_PARAMETER_BUDGET_20260922.md` and machine-readable parameter audit | Supported for unique parameter count/checkpoint bytes only; no matched latency or WAM1 task success |
| Qwen3-VL demonstrates second-VLM C1 compatibility | `results/acrosswam2/conformance/qwen3vl_2b_c1/c1_report.json` | Supported as a real C1 forward/conformance test; no C2 training/resume or vendor-diverse transfer |
| VAM2 is fully compatible | `VAM2_C6_FIXTURE_REPORT_20260924.md` | **Not supported**; only fixture pass, real source/runner/golden sample unavailable |
| RoboTwin shows AcrossWAM2 generalization | `ROBOTWIN_DATASET_AUDIT_20261004.md` | **Not supported**; data container audit only, no WAM2 training/rollout |
| AcrossWAM2 is faster or improves actual control frequency | No matched runtime profile found | **Missing**; parameter count cannot substitute for latency/VRAM/Hz |
| Four-step Flow experiment changes results | `ACTION_FLOW_ABLATION_PROTOCOL_20261004.md` | **Not run**; protocol/tests only |
| AcrossWAM2 exceeds WAM1 success rate | No same-protocol WAM1 LIBERO-10 evaluation | **Missing**; historical WAM1 totals are intentionally not imported as matched comparisons |

## Static manuscript validation performed

- English and Chinese manuscripts are separate new files; legacy AcrossWAM1 `iclr2027_conference.tex` is unchanged by the WAM2 paper creation.
- The two included PNG figure assets exist and are reproducibly generated from code; the results figure reads only the verified three-seed aggregation.
- The main results LaTeX table is included from `docs/reports/frozen_indices/libero10_multiseed_main_tables.tex` rather than manually transcribed into the English draft.
- Citation keys are checked against `iclr2027/iclr2027_conference.bib`; the OpenCLIP reference entry was added using primary-paper metadata.
- LaTeX brace/environment balance and input-file presence passed `tools/acrosswam2/audit_manuscript_sources.py`; machine result: `docs/reports/frozen_indices/acrosswam2_paper_v1_static_audit_20261004.json` (12 citations, 16 labels, all required inputs/figures present).
- The manuscript-audit and per-task-export targeted tests passed (4 total). The complete `tests/acrosswam2` suite passed 109 tests with 2 SWIG deprecation warnings. Per-task LIBERO-10 results are generated from the verified aggregation and included in the appendix as TeX plus JSON/CSV exports. No PDF compilation is claimed because TeX/BibTeX executables were unavailable on the active PATH.

## Data-to-manuscript numerical cross-check (2026-10-04)

- Added `tools/acrosswam2/audit_paper_claims.py` and three contract tests. It derives each method's three-seed mean/sample SD, seed-level success counts, key E2D/E2R paired intervals, and the per-task export's aggregation hash from the verified aggregation JSON, then checks the English/Chinese drafts and generated main table.
- Machine result: `docs/reports/frozen_indices/acrosswam2_paper_claim_audit_20261004.json`, status PASS, aggregation SHA-256 `07e27414eb434fb0ef4343bc2e68320009fbbcdfa8e1f5fee64424464321014a`.
- This audit found that the English Results paragraph omitted the E2R-vs-E1 and E2R-vs-Direct intervals even though the source table contained them. The paragraph now reports `[--6.7,+13.7]` and `[--9.3,+5.3]`; the independent numerical audit now verifies all three principal paired intervals.
- At the time of the paper-claim audit, targeted manuscript/per-task/claim-audit tests passed 7 tests and full `tests/acrosswam2` passed 112 tests in 182.49s. Afterward, the WAM1 initial-state schedule utility added 3 contract tests and the source-level negative-sign formatting guard added 1 test; the latest complete suite rerun passed **116 tests, 2 SWIG deprecation warnings in 127.50s**. These are source consistency and software tests only, not human review or TeX compilation.

## Required final-review items

1. Install or activate an approved TeX toolchain and compile the English draft to PDF; resolve all warnings/errors and inspect the rendered tables/figures.
2. Have the research team verify dataset/protocol/author details and all references; this automated consistency pass is not peer review.
3. Complete the manuscript v1 compile and human review; keep matched WAM1, runtime, RoboTwin, VAM2, C2 and Flow missing results explicitly scoped until measured or explicitly scoped out by the project owner.

## Additional source-level red-team check (2026-10-04)

- A line-by-line pass found that prose used TeX `--7.0` / `--2` to express negative numeric values. In TeX text mode, `--` is an en dash, not a mathematical minus. The abstract and Results now use math-mode negative values (for example `$[-7.0, +16.7]$`); the Chinese companion already used the Unicode minus glyph.
- Strengthened `tools/acrosswam2/audit_paper_claims.py` and added a regression test so the correct E2D interval must occur in both abstract and Results, with math-mode minus formatting. The malformed-en-dash mutation is now rejected. The targeted claim-audit tests pass 4/4.
- Added the missing official Qwen3.5 model-series reference to the English bibliography and Chinese companion reference list. The Qwen-hosted model card itself supplies the recommended citation and points to the official Qwen3.5 release page: [Qwen3.5-0.8B model card](https://huggingface.co/Qwen/Qwen3.5-0.8B) and [official Qwen3.5 announcement](https://qwen.ai/blog?id=qwen3.5).
- Rerun static source audit: 13 citation keys, 16 labels, all included tables/figures resolve, PASS. This remains static/source-level review only; no PDF build or independent coauthor review has occurred.
4. Do not submit the old WAM1 LaTeX as the WAM2 manuscript.
