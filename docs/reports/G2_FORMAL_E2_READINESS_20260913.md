# AcrossWAM2 G2 — Formal E2 Readiness Report

**Date:** 2026-09-13  
**Decision:** **PASS — formal E2 seed-0 may start**  
**Scope:** engineering readiness and fairness only; this report does **not** establish residual-world or closed-loop success gains.

## 1. Frozen inputs

- Dataset: `libero_merged_no_noops_20hz`, 1,693 episodes / 273,465 steps / 40 exact tasks.
- Split: task-stratified SHA-256 v1, ratio 0.01, split seed 2026; train 1,653 episodes / 266,574 steps, validation 40 episodes / 6,891 steps, overlap 0.
- Dataset manifest: `manifests/libero_task_stratified_seed2026.json`, self-hash `82606248984134d6e0f8b42f1718bfe7069093b539d38171a287332901ca4be6`; all 15 meta/data/video files have byte size and SHA-256 records.
- Frozen target: OpenCLIP ConvNeXt-Large-D 320, 64×1536 spatial tokens projected deterministically to 64×512. Checkpoint hash `4572137af44b2e26f01f638337a59688ec289e9363e15c08dde16640afb86988`; projector hash `c7b641a16c957bd17c2e9e80fcc544b3375dc02bcc3e5e810b029cbaebce624c`; golden repeat is bit-exact.

## 2. Fairness contract

| Arm | World parameterization | Action params | World params | Fusion params | Controlled deploy subsystem |
|---|---:|---:|---:|---:|---:|
| E2D | direct | 17,172,512 | 19,517,952 | 1,053,697 | 37,744,161 |
| E2R | residual | 17,172,512 | 19,517,952 | 1,053,697 | 37,744,161 |
| E2W | none + wider action | 36,688,997 | 0 | 1,053,697 | 37,742,694 |

E2W differs from E2R by `0.003887%`, below the pre-registered 1% tolerance. E2D/E2R differ only in `world.mode`; E2W additionally differs only in the registered action-capacity and disabled-future-loss fields. Formal fairness audit: `results/acrosswam2/g2/e2_formal_s0_fairness_audit.json` (**PASS**).

Formal config SHA-256:

- E2D: `0b04751377f64eeeeae63f82c4e90e2c7f510ffc51478ca4c63cd6ba5924770d`
- E2R: `f9c4a22490ad5f5cfecd938cf8d7095164c5c0bfbe9b1ed631bb202d86a7b0a8`
- E2W: `4399ced46534080138b1ecb5d142e37c3288ab1f2844a45adad8067daabd895f`

All formal arms use seed 0, effective batch 8, 2,000 updates, 200 warmup steps, validation every 250 steps over 20 batches, save every 500 steps, and select best checkpoint only by validation action MSE.

## 3. Four-GPU 200-step engineering gate

| Arm | Best step | Val action MSE | Val action L1 | Val future MSE | Peak allocated/reserved GiB | Best checkpoint SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| E2D | 200 | 0.147957 | 0.246572 | 0.627473 | 3.501 / 5.283 | `f853a0df1da046282fc9fb08900ad067a9da6cf9926cb0c50e0c54b64b46e035` |
| E2R | 200 | 0.110737 | 0.242134 | 0.614682 | 3.502 / 5.139 | `9efa3a727f3db4e9da2fcc15e3fcf637f70434c673c1d8bfd0f7b55262a894e4` |
| E2W | 200 | 0.111024 | 0.238449 | N/A | 2.705 / 3.744 | `d57b5da30287acb42871d52ed524c65bfbb334d3e273221a35210ff110703faf` |

All arms completed 200 optimizer steps, four real-time validations, best/periodic/final checkpoints and final model export without NaN, OOM or DDP reduction errors. E2R is only `0.26%` lower in action MSE than equal-capacity E2W, so the smoke result does not rule out capacity and is not a residual-success claim.

## 4. Resume and regression gate

- E2D/E2R/E2W each strictly resumed from its complete `steps_200` checkpoint, restored optimizer/scheduler/RNG state, skipped 200 prior micro-batches, executed step 201, and wrote complete `steps_201` plus `final_step_201` checkpoints.
- Compact checkpoints omit the immutable OpenCLIP teacher. The corrected loader strictly audits deployable keys, reconstructs only approved external keys, restores tied aliases, and never falls back to global `strict=False`.
- Final AcrossWAM2 regression: **53 passed, 2 non-functional SWIG deprecation warnings**.

## 5. Persistence and qualitative-chain gate

The fixed 16-sample evaluator produced 32 horizon-specific OpenCLIP feature triptychs per arm and reports prediction versus current-feature persistence at 0.2s and 0.4s. At 200 steps both models remain much worse than persistence:

- E2D prediction/persistence MSE: `0.640625/0.062561` at 0.2s; `0.638762/0.089343` at 0.4s.
- E2R prediction/persistence MSE: `0.629833/0.062561` at 0.2s; `0.628155/0.089343` at 0.4s.

This is an explicit early negative signal and a reason to retain the formal validation/persistence gate. PSNR, SSIM, LPIPS and sampled RGB video are marked `not_applicable` for the OpenCLIP feature branch because it has no deterministic pixel decoder; fabricating pixel metrics is prohibited. Those metrics activate only after a decodable VAM2/VAE provider is connected.

## 6. G2 sign-off and next action

G2 is signed because target identity, data identity, single-variable fairness, DDP training, checkpoint selection, complete resume and the persistence/fixed-sample evaluation path are all operational. Formal E2 may proceed. G3 remains closed: E2R must beat E1, E2D and E2W in non-saturated paired closed-loop evaluation with multiple seeds before any success-rate claim.

Formal launch order is E2D → E2R → E2W using GPU IDs 0–3 whenever every assigned GPU has at least 16 GiB free; exclusivity or zero utilization is not required, and existing processes must not be terminated.
