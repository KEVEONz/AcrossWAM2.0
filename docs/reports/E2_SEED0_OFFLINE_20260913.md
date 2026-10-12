# AcrossWAM2 — E2 Seed-0 Offline Results

**Date:** 2026-09-13  
**Decision:** **offline engineering PASS; residual contribution NOT established; G3 remains closed**

## 1. Frozen protocol

E2D (direct world), E2R (residual world), and E2W (no world, parameter-matched wider action expert) use the same task-stratified LIBERO manifest, seed 0, effective batch 8, 2,000 optimizer updates, 200 warmup updates, and validation every 250 updates over 20 batches. Best checkpoints are selected only by `val/action_mse`. E2D/E2R have identical parameters; E2W matches the deployable E2R subsystem within `0.003887%`.

## 2. Validation curves

### Action MSE

| Step | E2D direct | E2R residual | E2W wider/no-world |
|---:|---:|---:|---:|
| 250 | 0.093925 | 0.094599 | 0.097605 |
| 500 | 0.091618 | 0.080571 | 0.088076 |
| 750 | 0.073340 | 0.073629 | 0.074358 |
| 1,000 | 0.065619 | 0.065790 | 0.064424 |
| 1,250 | 0.067485 | 0.063322 | 0.059762 |
| 1,500 | 0.057789 | 0.056863 | 0.054491 |
| 1,750 | 0.054673 | 0.053197 | 0.052794 |
| 2,000 | **0.052708** | **0.051341** | **0.051398** |

All three arms selected step 2,000. The curves remain improving at the endpoint, but extending only one arm is prohibited because it would break the frozen budget comparison.

### Best-checkpoint summary

| Arm | Action MSE ↓ | Action L1 ↓ | Future MSE ↓ | Anchor loss ↓ | Peak allocated/reserved GiB |
|---|---:|---:|---:|---:|---:|
| E2D | 0.052708 | 0.156912 | **0.191808** | 0.240737 | 3.501 / 4.871 |
| E2R | **0.051341** | 0.153407 | 0.220593 | **0.222374** | 3.501 / 4.871 |
| E2W | 0.051398 | **0.152872** | N/A | N/A | **2.705 / 3.744** |

E2R action MSE is 2.59% below E2D and 1.09% below the canonical E1 value (`0.0519087`), but only 0.11% below the parameter-matched E2W control. E2W is 0.98% below E1. Thus the available offline evidence is consistent with a capacity effect and does not isolate residual prediction as the cause of the small E2R advantage.

## 3. Fixed-sample world-feature evaluation

The fixed 16-sample/2-horizon evaluator compares the learned OpenCLIP future prediction to current-feature persistence:

| Arm | Horizon | Prediction MSE ↓ | Persistence MSE ↓ | Prediction cosine ↑ | Persistence cosine ↑ |
|---|---:|---:|---:|---:|---:|
| E2D | 0.2 s | 0.189166 | **0.062561** | 0.899710 | **0.968710** |
| E2D | 0.4 s | 0.188370 | **0.089343** | 0.900250 | **0.955320** |
| E2R | 0.2 s | 0.211570 | **0.062561** | 0.887540 | **0.968710** |
| E2R | 0.4 s | 0.211902 | **0.089343** | 0.887390 | **0.955320** |

Both learned predictors remain worse than persistence. E2D predicts the formal future feature better than E2R, while E2R has slightly lower action MSE. This decoupling is a negative result for the present world-to-action coupling and must be investigated rather than hidden.

OpenCLIP spatial features have no deterministic pixel decoder. Therefore RGB sampled video, PSNR, SSIM, and LPIPS are correctly recorded as **not applicable**, not as missing successes. These metrics become valid only after a decodable VAM2/VAE provider is connected.

## 4. Correct/shuffled/zero text gates

The shared schema-v2 gate covers 128 samples, 40 exact tasks, 17 semantic families, and three valid semantic derangements.

| Arm | Correct MSE | Shuffled MSE | Zero MSE | Raw status | Statistical support |
|---|---:|---:|---:|---|---|
| E2D | 0.063763 | 0.063723 | 0.063687 | fail | false |
| E2R | 0.061020 | 0.061138 | 0.061089 | pass | false |
| E2W | 0.057115 | 0.057134 | 0.057130 | pass | false |

The prediction MSE changes relative to correct text are only `4.20e-6/4.26e-6` (E2D shuffled/zero), `1.40e-5/1.95e-5` (E2R), and `2.76e-6/3.93e-6` (E2W). None is statistically supported. No language-grounding claim is permitted, consistent with the already closed negative G1 result.

## 5. Decision and next gate

The seed-0 offline run validates training stability, checkpoint selection, parameter fairness, compact resume, and evaluator plumbing. It does **not** validate higher robot success rate. G3 remains closed until E1, E2D, E2R, and E2W are evaluated under paired LIBERO initial states with identical execution settings. The first next step is a one-task/one-episode deployment smoke, followed by a small non-saturated paired closed-loop screen. Multi-seed expansion is allowed only after this interface gate passes.

