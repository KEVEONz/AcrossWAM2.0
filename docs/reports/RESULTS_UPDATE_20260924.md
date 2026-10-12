# AcrossWAM2.0 results update (2026-09-24)

## Executive decision

All jobs launched on 2026-09-22 terminated with status 0. The evidence now supports two claims: (1) Qwen3.5-0.8B policies use task language in closed loop, because same-episode original-goal success drops under shuffled/zero text; and (2) the current Direct/Residual world path does **not** yield a detectable seed-0 closed-loop benefit when its fusion gate is disabled. Residual remains a G3 **NO-GO/provisional negative result**, not the paper's success-improvement claim. Seed-1 training is complete, but its validation-best closed-loop evaluation has only just started; seed-2 training has started. Therefore no multi-seed control conclusion is yet valid.

## 1. Complete closed-loop language counterfactual

Protocol: each validation-best seed-0 checkpoint, `libero_10`, 10 tasks × 10 fixed episode indices, simulator seed 0, execution chunk 8, physical GPU4. Within each model, correct/shuffled/zero arms have exactly matching episode keys. Shuffled text is a frozen task-level cyclic derangement; zero sends an empty string. Only the policy instruction changes—the environment task and success detector remain the original task.

| Model | Correct | Shuffled | Δ vs correct | Exact paired p | Zero | Δ vs correct | Exact paired p |
|---|---:|---:|---:|---:|---:|---:|---:|
| E1 | 88/100 | 73/100 | −15 pp | 0.00260 | 75/100 | −13 pp | 0.01062 |
| E2D | 92/100 | 75/100 | −17 pp | 0.000488 | 80/100 | −12 pp | 0.00418 |

This establishes **original-task success sensitivity to language** for both checkpoints. It does not prove that the shuffled arm positively follows the alternative instruction, because LIBERO's success detector still measures the original task. All-arm videos were saved for a later blinded alternative-goal review. Do not compare E2D's 92 directly with E1's 88 as a model-selection result: this experiment was designed for within-checkpoint text interventions, not a new model comparison.

Frozen evidence:

- `results/eval_runs/libero/acrosswam2_language_cf_gpu4/20260922_language_cf_e1_libero10_t10e10/paired_summary.json`
- `results/eval_runs/libero/acrosswam2_language_cf_gpu4/20260922_language_cf_e2d_libero10_t10e10/paired_summary.json`

## 2. Closed-loop world gate-zero intervention

Protocol: validation-best seed-0 E2D/E2R, same LIBERO-10 10×10 keys on GPU4, default fusion versus `ACROSSWAM2_WORLD_GATE_OVERRIDE=0`.

| Model | Default | Gate zero | Paired discordance (default-only / zero-only) | Exact p |
|---|---:|---:|---:|---:|
| E2D | 90/100 | 90/100 | 3 / 3 | 1.0 |
| E2R | 83/100 | 82/100 | 6 / 5 | 1.0 |

The intervention produces no aggregate E2D difference and a nonsignificant −1 pp E2R difference. Combined with the learned gate near 0.0175 and small offline causal deltas, this is direct evidence that the current world route is **not responsible for improved seed-0 task success**. It does not show that the future predictor is useless—the feature predictor beats persistence—but it falsifies the current stronger control-benefit claim.

Frozen evidence: `results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4/20260922_world_gate_cf_libero10_t10e10/paired_summary.json`.

## 3. Seed-0 same-device four-arm rerun

To remove the old GPU567 versus future GPU4 evaluation-device mismatch, all four seed-0 packages were rerun serially on GPU4 under identical LIBERO-10 10×10 settings:

| Arm | Success | Difference vs E1 | Exact paired p vs E1 |
|---|---:|---:|---:|
| E1 | 85/100 | — | — |
| E2D | 86/100 | +1 pp | 1.0 |
| E2R | 83/100 | −2 pp | 0.832 |
| E2W | 78/100 | −7 pp | 0.265 |

This reproduces the qualitative seed-0 ranking: E2R does not beat E1/E2D, and E2D's +1 pp is not significant. The previous GPU567 run was 87/88/84/77; the exact repeated-checkpoint results vary by a few points. Three correct-text repeats give E1 87/88/85 and E2D 88/92/86. Same-key paired repeat differences are nonsignificant, but the 1–6 pp range is an empirical reproducibility warning: report paired within-run comparisons and multi-training-seed uncertainty, not single-run decimals as deterministic quantities.

Frozen evidence: `results/eval_runs/libero/acrosswam2_mature_gpu4_seed0_paired/mature_gpu567_s0_libero10_t10e10_chunk8_gpu4/paired_summary.json`.

## 4. Seed-1 training result (offline only so far)

All four seed-1 runs completed 25,000 optimizer steps with complete final checkpoints. Validation chose:

| Arm | Best step | `val/action_mse` | Difference versus E1 |
|---|---:|---:|---:|
| E1 | 10,000 | 0.0241579 | — |
| E2D | 12,500 | 0.0237132 | −1.841% |
| E2R | 14,000 | 0.0240053 | −0.632% |
| E2W | 12,500 | **0.0234993** | **−2.726%** |

E2R is better than E1 offline but worse than both E2D and equal-capacity E2W; hence seed 1 does not provide a residual-specific offline advantage. This table is not closed-loop evidence. The validation-best export and GPU4 paired evaluation started on 2026-09-24 and must finish before incorporating seed 1 into G3.

## 5. Light-weight result

The validation-best seed-0 deployment states contain 880.203M (E1) and about 899.721M (E2D/E2R/E2W) unique stored parameters, versus the locally verified WAM1 Qwen3.5 slim reference of 1,472.647M: 40.23% and 38.90% fewer, respectively. All satisfy the 1.20B budget. This proves a parameter-count advantage only; same-hardware p50/p95 latency and peak-memory evidence remains pending.

## 6. Active jobs and next decision

- GPU4: seed-1 validation-best four-arm LIBERO-10 paired postflight is active.
- GPU5/6/7: seed-2 E1→E2D→E2R→E2W 25k queue is active under the same effective-batch-96 contract.
- After seed-2 training, use the already frozen seed-2 postflight and aggregate training-seed results hierarchically. If E2R still fails the pre-registered criterion, close G3 as NO-GO and position the paper around the lightweight cross-VLM framework, language-grounded control and the rigorously documented negative world-routing result rather than claiming residual success gains.

Engineering verification after the latest additions: `python -m pytest -q tests/acrosswam2` = **98 passed, 2 warnings**. The warnings are SWIG import deprecations and do not indicate test failures.
