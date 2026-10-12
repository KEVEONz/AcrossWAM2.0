# E1-MATURE Completed Evidence — 2026-09-17

## Decision

**Control-maturity gate passes on the spatial screen.** The 2k adapter-only floor did not imply an invalid action representation: full Qwen3.5 fine-tuning with effective batch128 and25k updates produced100/100 spatial episodes. Proceed to mature E2 comparisons, not more2k architectural screening. This result is not the full LIBERO benchmark and does not establish improvement over WAM1.

## Authoritative artifacts

- Run: `results/acrosswam2/e1_mature_bs128_s0+acrosswam2_libero_e1_l1_mature_formal_s0`
- Training terminal status: `logs/g3/e1_mature_bs128_s0.status=0`
- Complete final checkpoint: `checkpoints/final_step_25000/checkpoint_complete.json`
- Validation-best: step11000, `val/action_mse=0.024846620139266765`
- Best safetensors SHA-256: `5cd58666a7fd9f91701d0d5b1a8922661a87cc11647de69e38e52f038e9b1a11`
- Exported deploy package: `results/acrosswam2/deploy/e1_mature_bs128_s0_best`
- Postflight terminal status: `logs/g3/e1_mature_postflight.status=0`
- Text gate: `results/acrosswam2/e1_mature_bs128_s0_postflight/text_gate_n128.json`
- Closed-loop: `results/eval_runs/libero/acrosswam2_e1_mature_s0/e1_mature_bs128_s0_spatial_t10e10_chunk8/suites/libero_spatial/summary.json`

Training completed2026-09-15 03:57,25,000 updates, approximately7h08m. Last-step validation MSE0.0265665 was worse than best; evaluations correctly used the validation-best checkpoint rather than final weights.

## Language gate

128 validation samples,40 exact tasks,17 semantic task families; three semantic-derangement permutation seeds. Coverage valid, offline gate PASS, task-cluster bootstrap statistically supported.

| Arm | Action MSE | Relative degradation vs correct |
|---|---:|---:|
| correct |0.02438681|—|
| shuffled (3-seed mean) |0.02741513|+12.42%|
| zero |0.02647662|+8.57%|

Task-cluster paired-delta95% CIs: shuffled `[0.00109545,0.00602875]`; zero `[0.00051185,0.00467048]`. This is strong offline evidence of instruction use, not a closed-loop language counterfactual result. Closed-loop correct/shuffled/zero remains required.

## Closed-loop scope

`libero_spatial`,10 tasks×10 initial-state episodes, seed0, execution chunk8: **100/100 successes**. Saturation prevents residual attribution here. Expand identically across arms to other suites and/or a pre-registered non-saturated setting; do not select a favorable setting separately for each method.

## GPU567 follow-on contract

User now authorizes physicalGPU5/6/7. Mature follow-on arms use batch32 per card, effective batch96,25k updates, full fine-tuning, same strict dataset/validation and OpenCLIP identity. A matched batch96 E1 is queued alongside E2R/E2D/E2W; the old batch128 E1 is contextual reference only. New runs start fresh, never masquerade as exact four-to-three-card resume.
