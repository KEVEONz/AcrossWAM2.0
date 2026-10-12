# AcrossWAM2 Action-Flow Ablation Protocol (2026-10-04)

## 1. Frozen comparison

This is a secondary action-head ablation after the three-seed L1 G3 decision. It compares **no-world Flow vs. Direct-world Flow** on LIBERO, with all components held fixed except whether the action expert receives the direct future-feature branch.

| Setting | Frozen value |
|---|---|
| Backbone / dataset | Qwen3.5-0.8B / LIBERO, same frozen episode manifest as mature controls |
| Train seed / resource cohort | seed 0 / physical GPU5,6,7 / effective batch 96 |
| Training | 200-step three-GPU smoke per arm, then 25,000 updates per arm; same optimizer/config family as mature seed-0 controls |
| Action expert | Four-step flow expert; same dimensions/depth and four inference integration steps in both arms |
| Flow time training distribution | `Beta(1.5,1.5)` per example |
| Validation checkpoint selection | minimum `val/action_mse`, with a frozen flow validation noise seed 20261004 |
| Closed-loop screen | `libero_10`, 10 tasks × 10 fixed paired episode keys, simulator seed 0, action chunk 8 |
| Flow sampling during service evaluation | `ACROSSWAM2_FLOW_SAMPLE_SEED=20261004` |
| Primary interpretation | diagnostic fixed-seed arm comparison only; no multi-seed or generalization claim |

Frozen manifest with config SHA-256 and canonical manifest SHA-256: `manifests/action_flow_ablation_gpu567_s0_v1.json`. Configs:

- `starVLA/config/training/acrosswam2_libero_flow_no_world_mature_gpu567_s0.yaml`
- `starVLA/config/training/acrosswam2_libero_flow_direct_mature_gpu567_s0.yaml`

Launcher: `experiments/run_scripts/run_action_flow_ablation_gpu567_s0.sh`, supports `smoke`, `formal`, and sequential `auto`. It verifies manifest/config hashes, uses only physical GPU5/6/7, checks free memory before every arm, fails closed if the GPU query fails, and keeps run logs/status separate from the immutable protocol manifest.

## 2. Deterministic validation correction

Flow inference starts from Gaussian action noise, so validation `action_mse` is stochastic unless its initial noise is fixed. The AcrossWAM2 config now has `action.flow_validation_seed`; the training evaluator constructs a fresh local `torch.Generator` with that seed **at every validation event** and passes it through `AcrossWAM2Runner` to the Flow action expert. Repeated validation events therefore use the same seeded noise sequence, while the local generator does not advance the training RNG state. L1 evaluation is unchanged. This is necessary for meaningful `val/action_mse` best-checkpoint selection with a sampled action head.

Unit evidence: Flow/L1 head and seed-forwarding tests plus frozen launcher/config contract tests: `8 passed, 2 warnings`; touched Python files compile; launcher `bash -n` and `git diff --check` pass.

## 3. Execution status / boundary

**Protocol is frozen but NOT RUN.** No Flow training, deployment export, or closed-loop result is included. The current Codex GPU authorization request was rejected and the sandbox cannot access NVIDIA driver/NVML. The launcher must not be used to bypass that condition; once an approved host GPU execution path is available, it performs the resource gate on GPU5/6/7 and runs the smoke before either formal arm. Until then, the only evidence is CPU unit testing and static config/launcher validation.
