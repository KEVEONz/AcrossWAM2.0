# AcrossVAM1-DiT full-data training status (2026-09-05)

## Scope

This stage trains the AcrossVAM1.0-compatible DiT producer that supplies the
first WAM2 world-model path. AcrossVAM remains an explicit external producer;
the WAM runtime does not import its VAE, OpenCLIP or DiT implementation.

## Immutable data recovery and split audit

The source archive was restored under the managed VRS data area. The committed
audit is `docs/metrics/vrs_full_data_audit_20260905.json`.

| Split | labels | directories | usable (>=9 frames) | short/missing |
|---|---:|---:|---:|---:|
| train | 2,526 | 2,526 | 2,419 | 107 |
| validation | 106 | 106 | 103 | 3 |
| test | 105 | 105 | 105 | 0 |

There is no clip-ID overlap between train, validation and test. Test is not
used for checkpoint selection or tuning. Cache inputs contain RGB-derived VAE
latents and text embeddings only; action/state is retained solely as manifest
metadata for later analysis.

Deterministic caches (seed `20260905`, 9 frames = 4 context + 5 target):

- train: 2,419 clips, SHA-256
  `c567a814b68a527b3990bd857c4e4f7c9e01f95951afe29937b38a0ca7c7511a`;
- validation: 103 clips, SHA-256
  `9eb2917b3449f573fd8221236b3f628c5f041b18731bb61f66c67783358086b5`.

Large caches, model weights and generated media are intentionally excluded
from Git. Their absolute storage locations are recorded by each run's local
`run_config.json`, not hard-coded into the repository.

## Training controls

`tools/vam1_dit/train_with_validation.py` implements:

1. online validation every configurable number of optimization steps;
2. whole-row text-conditioning dropout (default experiment probability 0.15);
3. deterministic correct, globally deranged shuffled and zero-text validation
   evaluated using identical diffusion times and noise;
4. `best_model.safetensors` selected only by the lowest held-out correct-text
   flow MSE, plus latest/periodic checkpoints and optimizer state;
5. append-only JSONL events and immutable run/cache provenance.

The text gate passes only when correct-text validation loss is lower than both
shuffled-text and zero-text loss. It is a diagnostic gate, not the checkpoint
selection score, so selection cannot silently optimize a compound metric.

Three 10,000-step seeds (`3407`, `3408`, `3409`) were launched on separate
A800 GPUs with batch size 8, learning rate 1e-4, validation every 500 steps,
two validation Monte Carlo draws and periodic saves every 1,000 steps. Run
outputs live outside Git under `runs/vam1_dit/`.

The first online validation checkpoint (step 500) confirms that the gate and
best-checkpoint path execute on all three full-data runs:

| seed | correct | shuffled | zero | gate |
|---:|---:|---:|---:|:---:|
| 3407 | 0.445892 | 0.445936 | 0.445016 | fail |
| 3408 | 0.442343 | 0.442360 | 0.443616 | pass |
| 3409 | 0.445141 | 0.445241 | 0.443933 | fail |

These are early optimization diagnostics, not final results. The text margins
are still near zero and two seeds fail against zero text; no language-grounding
claim is warranted until later validation checkpoints and generation metrics
are available.

## Generation evaluation

`tools/vam1_dit/evaluate_generation.py` performs rectified-flow Euler sampling,
decodes with the configured VAE, and reports on validation or test only:

- model PSNR, SSIM and LPIPS;
- last-context-frame persistence PSNR, SSIM and LPIPS;
- VAE reconstruction upper-reference PSNR, SSIM and LPIPS;
- side-by-side sampled MP4 videos.

Persistence is a mandatory baseline: a generated model is not counted as a
useful temporal predictor merely for reconstructing a static scene. Test-set
evaluation must be run once after configuration and checkpoint selection are
frozen.

## Verification status

- syntax compilation: passed;
- training-control unit tests: 3/3 passed;
- real-cache construction smoke: passed;
- 20-step training/validation/checkpoint smoke: passed;
- VAE decode, metrics and MP4 generation smoke: passed.

Smoke-generation scores are pipeline checks only and must not be quoted as
model-quality results. Full validation and test tables will be added after the
three seeded runs finish and the validation-selected checkpoints are evaluated.

## Interruption recovery update (2026-09-06)

The trainer now supports in-place `--resume` with configuration/cache-hash
validation, atomic model/state replacement, optimizer restoration, preserved
best-validation selection and archived pre-resume event logs. New checkpoints
also store Python, NumPy, CPU/CUDA and dataloader RNG state, epoch and within-
epoch batch position for exact continuation.

Seeds 3408 and 3409 were interrupted after their step-4000 periodic
checkpoints and have been resumed from those checkpoints on GPUs 0 and 1. The
legacy state files contain model and optimizer state but predate full RNG-state
capture, so these two continuations are valid checkpoint resumes but are not
bit-for-bit continuations of the discarded post-4000 stochastic trajectory.
