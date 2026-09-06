# VAM1-DiT external producer tools

These tools live in AcrossWAM2.0 for experiment reproducibility but load the
model implementation from an external AcrossVAM checkout through the explicit
`--producer-root` argument. No AcrossVAM internals are imported by WAM runtime
modules under `starVLA/model/worlds`.

## Training with online validation

Build split caches after VRS extraction:

```bash
CUDA_VISIBLE_DEVICES=2 python tools/vam1_dit/build_cache.py \
  --producer-root /path/to/AcrossVAM --vrs-root /path/to/VRS/extracted \
  --labels /path/to/AcrossVAM/data/vrs_text/vrs_text_final.jsonl \
  --split train --vae-model /path/to/sd-vae-ft-mse \
  --text-pretrained /path/to/open_clip_pytorch_model.bin \
  --output /path/to/vrs_train.safetensors
```

The cache builder reads RGB only, reports short/missing clips, fixes the VAE
sampling seed, records provenance and never exports action/state as model input.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=tools/vam1_dit \
python tools/vam1_dit/train_with_validation.py \
  --producer-root /path/to/AcrossVAM \
  --train-cache /path/to/vrs_train.safetensors \
  --val-cache /path/to/vrs_val.safetensors \
  --output-dir /path/to/run \
  --steps 10000 --batch-size 8 --text-dropout 0.15 \
  --val-every 500 --val-mc 2 --save-every 1000
```

The trainer writes append-only `events.jsonl`, `best_model.safetensors`,
`latest_model.safetensors`, `trainer_state.pt`, `run_config.json` and
`run_summary.json`. The best model minimizes correct-instruction validation
flow MSE. Every validation also reports correct, globally shuffled and zero-text
conditions plus an explicit text-gate boolean.

Resume an interrupted run in place with the identical training arguments plus
`--resume`. The trainer validates model/data/training compatibility, restores
the latest model and optimizer, and archives the pre-resume event log before
appending a resume marker. New checkpoints additionally preserve Python,
NumPy, CPU/CUDA and dataloader RNG state for exact continuation. Checkpoints
created before this feature restore model/optimizer state but necessarily start
a new stochastic data trajectory.

```bash
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=tools/vam1_dit \
python tools/vam1_dit/train_with_validation.py \
  --producer-root /path/to/AcrossVAM \
  --train-cache /path/to/vrs_train.safetensors \
  --val-cache /path/to/vrs_val.safetensors \
  --output-dir /path/to/interrupted_run \
  --steps 10000 --batch-size 8 --text-dropout 0.15 \
  --val-every 500 --val-mc 2 --save-every 1000 --resume
```

## Generation evaluation

```bash
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=tools/vam1_dit \
python tools/vam1_dit/evaluate_generation.py \
  --producer-root /path/to/AcrossVAM \
  --cache /path/to/vrs_val.safetensors \
  --checkpoint /path/to/best_model.safetensors \
  --vrs-root /path/to/VRS/extracted \
  --vae-model /path/to/sd-vae-ft-mse \
  --output-dir /path/to/eval --max-clips 16 --sampling-steps 50
```

Evaluation reports model, persistence and VAE-reconstruction PSNR/SSIM/LPIPS
against original RGB frames and saves side-by-side MP4 samples. The metrics
artifact records checkpoint/cache SHA-256 and the sampling seed. Only
validation or test cache manifests are accepted.
