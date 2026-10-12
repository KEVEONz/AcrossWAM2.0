# AcrossWAM2.0 multi-seed update (2026-09-26)

## Executive status

The seed-2 E1/E2D/E2R/E2W training queue completed successfully on physical GPUs 5/6/7. Together with seeds 0 and 1, all twelve registered 25k runs now have complete final checkpoints and validation-selected best pointers under the same effective-batch-96 contract. Seed-1 closed-loop postflight also completed. Seed-2 validation-best export and four-arm LIBERO-10 postflight started on GPU4 at 16:40 CST and is still running; therefore the three-training-seed closed-loop conclusion is not yet final.

## 1. Seed-1 closed-loop result

Protocol: validation-best deploy packages, `libero_10`, 10 tasks × 10 fixed episode keys, simulator seed 0, execution chunk 8, correct task text, serial evaluation on physical GPU4.

| Arm | Success | Δ vs E1 | Exact paired McNemar p vs E1 |
|---|---:|---:|---:|
| E1 | 79/100 | — | — |
| E2D | **92/100** | +13 pp | **0.01062** |
| E2R | 89/100 | +10 pp | 0.07552 |
| E2W | 90/100 | +11 pp | **0.03469** |

E2D is the strongest seed-1 arm. E2R does not beat E2D or the equal-capacity wider control E2W, so this seed still does not isolate a residual-specific advantage. E2R's improvement over E1 is not significant under the registered exact paired test.

Frozen evidence: `results/eval_runs/libero/acrosswam2_mature_gpu4_seed1_paired/mature_gpu567_s1_libero10_t10e10_chunk8_gpu4/paired_summary.json`.

## 2. Two-seed closed-loop interim view

| Arm | Seed 0 | Seed 1 | Unweighted mean | Range |
|---|---:|---:|---:|---:|
| E1 | 85% | 79% | 82% | 6 pp |
| E2D | 86% | 92% | **89%** | 6 pp |
| E2R | 83% | 89% | 86% | 6 pp |
| E2W | 78% | 90% | 84% | 12 pp |

This table is descriptive only: two training seeds are insufficient for the pre-registered final stability claim. E2D currently has the best mean, while E2R changes from −2 pp versus E1 at seed 0 to +10 pp at seed 1. The sign change is exactly why seed-2 evaluation must finish before G3 is signed.

## 3. Three-seed offline validation

All entries are validation-selected `val/action_mse`; lower is better.

| Arm | Seed 0 | Seed 1 | Seed 2 | Mean ± sample SD |
|---|---:|---:|---:|---:|
| E1 | 0.0236088 | 0.0241579 | 0.0237480 | 0.0238382 ± 0.0002855 |
| E2D | 0.0238529 | 0.0237132 | 0.0241635 | 0.0239098 ± 0.0002305 |
| E2R | 0.0236912 | 0.0240053 | 0.0241818 | 0.0239594 ± 0.0002485 |
| E2W | 0.0240044 | 0.0234993 | 0.0235175 | **0.0236737 ± 0.0002865** |

Seed-2 best checkpoints are E1 step 12,500, E2D step 12,000, E2R step 12,500 and E2W step 12,000. On the three-seed offline mean, E2W is best and E2R is worst. Thus the complete offline evidence does not support a residual-specific advantage.

## 4. Training and runtime status

- Seed-2 terminal status: E1/E2D/E2R/E2W individual status files and the parent queue are all `0`.
- Completion times: E1 2026-09-24 22:23, E2D 2026-09-25 12:04, E2R 2026-09-26 00:45, E2W/queue 2026-09-26 07:31 CST.
- Seed-2 GPU4 postflight was admitted with more than 12 GiB free and started at 16:40 CST. GPU4 also had an unrelated approximately 15 GiB external process; it was not terminated or modified. This run is valid for task success, but must not be used for uncontaminated latency benchmarking.
- The postflight first exports and hashes all four validation-best deploy packages, then evaluates E1→E2D→E2R→E2W and writes an exact paired summary. No partial arm is used for a final claim.

## 5. Current scientific decision

The lightweight and language-grounding claims remain supported. The residual-success claim remains provisional NO-GO: seed 1 is favorable relative to E1 but not significant and not better than Direct/wider controls; seeds 0 and the full three-seed offline table are unfavorable. The final G3 decision waits only for the already-running seed-2 closed-loop postflight and three-seed aggregation.


## 6. Final seed-2 postflight and G3 closeout (2026-10-04)

The seed-2 postflight completed with terminal status 0 on 2026-09-26. Results were E1/E2D/E2R/E2W = 87/85/85/83 out of 100. The verified three-seed aggregation is `docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`; it validates exact paired episodes across arms, protocol settings, and hashes of all 12 validation-best exports.

Across seeds 0/1/2, equal-weighted rates are E1 83.7±4.2%, E2D 87.7±3.8%, E2R 85.7±3.1%, and E2W 83.7±6.0% (sample SD across three training seeds). E2R does not consistently exceed E1, E2D, or E2W. The registered G3 residual-success contribution is therefore **NO-GO**. E2D is a descriptive lead for further evaluation, not a confirmed causal world-model benefit: hierarchical paired intervals include zero, and the seed-0 world-gate-zero audit showed no aggregate difference. Full decision and limitations: `docs/reports/G3_FINAL_DECISION_20261004.md`.
