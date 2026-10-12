#!/usr/bin/env bash
# Local AcrossWAM2 E1 training on this host.
# Uses idle A100-40GB cards only. Does not touch GPUs already running other jobs.
set -euo pipefail

ROOT="/data/models/AcrossWAM2.0"
PYTHON="/root/miniforge3/envs/acrosswam2/bin/python"
CONFIG="$ROOT/starVLA/config/training/local/acrosswam2_libero_e1_a10040.yaml"
STAGE="${1:-train}"
# Physical 5 and 6 are free. 4 and 7 are occupied by other jobs.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-5,6}"
export HF_HOME="/data/models/AcrossWAM2.0/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p "$HF_HOME" logs

NPROC="$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")"

case "$STAGE" in
  smoke)
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e1_a10040_smoke}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      --datasets.vla_data.per_device_batch_size 2 \
      --datasets.vla_data.num_workers 0 \
      --datasets.vla_data.val_num_workers 0 \
      --trainer.max_train_steps 2 \
      --trainer.num_warmup_steps 1 \
      --trainer.eval_interval 100 \
      --trainer.eval_batches 1 \
      --trainer.save_interval 100000 \
      --trainer.logging_frequency 1 \
      --trainer.gradient_accumulation_steps 1
    ;;
  train)
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e1_a10040_s0}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node "$NPROC" \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG"
    ;;
  *)
    echo "usage: $0 {smoke|train}" >&2
    exit 2
    ;;
esac
