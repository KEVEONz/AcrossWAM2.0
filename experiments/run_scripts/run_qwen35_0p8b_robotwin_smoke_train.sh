#!/usr/bin/env bash
# Contract check plus a 30-step RoboTwin training smoke for Qwen3.5-0.8B.
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM

QWEN35_BIN="${QWEN35_BIN:-/9950backfile/zhangyafei/envs/qwen35vla311/bin}"
export PATH="${QWEN35_BIN}:${PATH}"
export PYTHONPATH="/9950backfile/zhangyafei/LaWAM:${PYTHONPATH:-}"
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASET_ROOT_DIR=/9950backfile/zhangyafei/LaWAM/dataset
export HF_HOME=/9950backfile/zhangyafei/LaWAM/.hf_cache
export TRITON_CACHE_DIR=/9950backfile/zhangyafei/LaWAM/.triton_cache
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR"
unset LD_LIBRARY_PATH || true

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_PROCESSES="${NUM_PROCESSES:-1}"

VLM=results/Checkpoints/qwen35_0p8b_weights
if [ ! -f "$VLM/config.json" ]; then
  echo "missing VLM: $VLM" >&2
  exit 1
fi
if [ ! -d dataset/robotwin_merged ]; then
  echo "missing dataset: dataset/robotwin_merged" >&2
  exit 1
fi

"${QWEN35_BIN}/python" experiments/run_scripts/smoke_qwen35_0p8b_load.py "$VLM"

LOG="results/Checkpoints/smoke/qwen35_0p8b_robotwin_smoke_$(date +%Y%m%d_%H%M%S).log"
mkdir -p results/Checkpoints/smoke
echo "=== START $(date) CUDA=$CUDA_VISIBLE_DEVICES log=$LOG ===" | tee "$LOG"

bash train_lawam.sh \
  --config_yaml=starVLA/config/training/train_robotwin_qwen35_0p8b.yaml \
  --run_id=robotwin_qwen35_0p8b_smoke \
  --run_root_dir=results/Checkpoints/smoke \
  --trainer.max_train_steps=30 \
  --trainer.num_warmup_steps=2 \
  --trainer.save_interval=1000000 \
  --trainer.eval_interval=1000000 \
  --trainer.logging_frequency=5 \
  --trainer.gradient_accumulation_steps=1 \
  --datasets.vla_data.per_device_batch_size=2 \
  >>"$LOG" 2>&1

echo "=== PASS $(date) ===" | tee -a "$LOG"
rg -n "train_loss_total|val_mse_score|Error|Traceback|Training complete" "$LOG" | tail -40
