# Mature GPU567 Seed-0 Postflight (2026-09-20)

## Scope

This report covers the matched three-card mature E1/E2D/E2R/E2W seed-0 runs. All arms use physical GPUs 5/6/7, per-device batch 32 (effective batch 96), full Qwen3.5-0.8B fine-tuning, 25,000 optimizer updates, the same task-stratified LIBERO manifest, validation every 500 steps and `val/action_mse` checkpoint selection. It must not be mixed numerically with the older four-card/effective-batch-128 E1 run.

## Training and validation-best checkpoints

All four formal arms reached complete `final_step_25000` checkpoints and exited with status 0. No training process remains.

| Arm | Registered variable | Validation-best step | `val/action_mse` |
|---|---|---:|---:|
| E1 | no world | 12,000 | **0.0236087634** |
| E2R | residual world | 12,000 | 0.0236911750 |
| E2D | direct world | 14,000 | 0.0238528749 |
| E2W | no world, parameter-matched wider action expert | 10,500 | 0.0240043582 |

E2R is 0.678% lower than E2D and 1.305% lower than E2W, but 0.349% higher than E1. Therefore the residual claim is **not established offline**: it separates from the direct and capacity controls by small margins, yet fails the pre-registered requirement to beat the no-world baseline.

## Validation-best deployment exports

Each package was exported from its own immutable best pointer. The exporter restored only the tied Qwen LM-head alias and verified source/output hashes.

| Arm | Output SHA-256 |
|---|---|
| E1 | `4b4b93a013f978302c296ac321d950b6ea87825899c8ffe2ea057a5da992d92d` |
| E2D | `65735958e8684febbb6c8a43114538f487bf08bdf8c5dfac5182ec073a135e6e` |
| E2R | `a2bdbbc1f6fb9ea2a858f5583b818e76b97f66b2b1195ee6b81140853891c190` |
| E2W | `a8ac96d1489d6b3b755dd7f83162a46aaad34aee8ee7c8bb73de39e8320f1c6d` |

Manifests are under `/9950backfile/zhangyafei/AcrossWAM2.0/results/deploy/<arm>_mature_gpu567_s0_best/export_manifest.json`.

## World-feature prediction versus persistence

The same 128 held-out samples (40 exact tasks, 17 task families) were evaluated at 0.2 s and 0.4 s. Unlike the earlier 2k mechanism screen, both mature world models now beat current-feature persistence.

| Arm | Horizon | Prediction MSE | Persistence MSE | Relative gain | Prediction cosine | Persistence cosine |
|---|---:|---:|---:|---:|---:|---:|
| E2D | 0.2 s | 0.0657583 | 0.0716530 | 8.23% | 0.966404 | 0.964167 |
| E2D | 0.4 s | 0.0695912 | 0.1032471 | 32.60% | 0.964415 | 0.948367 |
| E2R | 0.2 s | **0.0651263** | 0.0716530 | **9.11%** | **0.966779** | 0.964167 |
| E2R | 0.4 s | **0.0694136** | 0.1032471 | **32.77%** | **0.964578** | 0.948367 |

E2R is modestly better than E2D at both horizons. These are frozen OpenCLIP spatial features with no deterministic pixel decoder; PSNR, SSIM, LPIPS and RGB sample video are correctly marked `not_applicable`. The saved triptychs are feature visualizations, not generated RGB frames.

## World-route causal audit

The learned sigmoid gates remain small: E2D `0.0174963`, E2R `0.0175698`. Relative to the default action MSE:

| Intervention | E2D change | E2R change |
|---|---:|---:|
| gate zero | -0.056% | +0.178% |
| future zero | +0.086% | +0.397% |
| future batch shuffle | +0.105% | +0.277% |

E2R has a larger and directionally useful dependency on its world route, but the effect is still small. Time swap is numerically invariant because the current fusion treats flattened future tokens as a set without explicit temporal position; it is a structural diagnostic, not evidence of temporal robustness.

## Current decision and next gate

G3 remains **OPEN / NOT PASSED**. The offline evidence supports only: mature E2R predicts future OpenCLIP features slightly better than E2D and is more sensitive to world ablations, while its validation action MSE is still slightly worse than E1. A four-arm paired `libero_spatial` 10-task × 10-trial validation-best rollout has been launched on physical GPUs 5/6/7. Saturation will trigger the pre-registered non-saturated suite/perturbation follow-up; closed-loop success, not offline MSE, determines the residual claim.

## Closed-loop addendum (verified 2026-09-22)

Both launched four-arm paired rollouts finished with status 0. The evaluation used each arm's validation-best exported checkpoint, task/episode keys matched exactly, and each arm completed 100 episodes per suite. The `libero_spatial` screen is near saturation; `libero_10` is non-saturated.

| Suite | E1 | E2D | E2R | E2W |
|---|---:|---:|---:|---:|
| LIBERO Spatial | 98/100 | 99/100 | 97/100 | 100/100 |
| LIBERO-10 | 87/100 | 88/100 | 84/100 | 77/100 |

On LIBERO-10, E2R trails E1 by 3 percentage points and E2D by 4 points; paired exact McNemar p-values are `0.648` and `0.523`, respectively. E2D exceeds E1 by only 1 point (p=`1.0`). The current data therefore **do not establish any closed-loop gain for residual modeling**, and do not establish Direct superiority either. This is seed 0 only; the upcoming multi-seed and causal rollouts remain required for a final G3 decision. Spatial's 97—100% range is too saturated to discriminate the methods.

Frozen paired summaries:

- `/9950backfile/zhangyafei/AcrossWAM2.0/results/eval_runs/libero/acrosswam2_mature_gpu567_paired/20260920_mature_gpu567_spatial_t10e10_chunk8/paired_summary.json`
- `/9950backfile/zhangyafei/AcrossWAM2.0/results/eval_runs/libero/acrosswam2_mature_gpu567_paired/20260920_mature_gpu567_libero10_t10e10_chunk8/paired_summary.json`

The updated execution calendar is `/9950backfile/zhangyafei/AcrossWAM2.0/docs/acrosswam2_schedule_update_20260922.md`.

## Evidence

- Training status/logs: `/9950backfile/zhangyafei/AcrossWAM2.0/logs/gpu567/`
- Feature reports: `/9950backfile/zhangyafei/AcrossWAM2.0/results/acrosswam2/mature_gpu567_eval/e2d_world_features.json`, `e2r_world_features.json`
- Causal reports: `/9950backfile/zhangyafei/AcrossWAM2.0/results/acrosswam2/mature_gpu567_eval/e2d_world_causal.json`, `e2r_world_causal.json`
- Closed-loop launcher: `/9950backfile/zhangyafei/AcrossWAM2.0/experiments/run_scripts/run_e2_mature_gpu567_paired_eval.sh`
- Closed-loop live log: `/9950backfile/zhangyafei/AcrossWAM2.0/logs/gpu567/mature_paired_eval.log`
