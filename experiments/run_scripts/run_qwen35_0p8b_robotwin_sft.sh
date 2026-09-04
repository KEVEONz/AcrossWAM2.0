#!/usr/bin/env bash
# Full 100k-step RoboTwin SFT with Qwen3.5-0.8B.
# Run only after run_qwen35_0p8b_robotwin_smoke_train.sh passes.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

QWEN35_BIN="${QWEN35_BIN:-/9950backfile/zhangyafei/envs/qwen35vla311/bin}"
export PATH="${QWEN35_BIN}:${PATH}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASET_ROOT_DIR="${DATASET_ROOT_DIR:-${REPO_ROOT}/dataset}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/.triton_cache}"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR"
unset LD_LIBRARY_PATH || true

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export NUM_PROCESSES="${NUM_PROCESSES:-8}"
CONFIG_YAML="${CONFIG_YAML:-starVLA/config/training/train_robotwin_qwen35_0p8b.yaml}"

# Preserve the RoboTwin baseline's global batch of 256.  Changing the number
# of GPUs without compensating accumulation would introduce a second variable.
PER_DEVICE_BATCH=16
TARGET_GLOBAL_BATCH=256
denominator=$((PER_DEVICE_BATCH * NUM_PROCESSES))
if [ "$denominator" -le 0 ] || [ $((TARGET_GLOBAL_BATCH % denominator)) -ne 0 ]; then
  echo "NUM_PROCESSES=$NUM_PROCESSES cannot realize global batch 256 with per-device batch 16" >&2
  echo "use 1, 2, 4, 8, or 16 processes" >&2
  exit 1
fi
GRAD_ACCUM=$((TARGET_GLOBAL_BATCH / denominator))
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
if ! [[ "${SAVE_INTERVAL}" =~ ^[1-9][0-9]*$ ]]; then
  echo "SAVE_INTERVAL must be a positive integer, got: ${SAVE_INTERVAL}" >&2
  exit 1
fi

VLM=results/Checkpoints/qwen35_0p8b_weights
if [ ! -f "$VLM/config.json" ]; then
  echo "missing VLM: $VLM" >&2
  exit 1
fi
if [ ! -d dataset/robotwin_merged ]; then
  echo "missing dataset: dataset/robotwin_merged" >&2
  exit 1
fi
if [ ! -f "${CONFIG_YAML}" ]; then
  echo "missing training config: ${CONFIG_YAML}" >&2
  exit 1
fi

LOG="${LOG:-/tmp/robotwin_qwen35_0p8b_sft.log}"
{
  echo "=== START $(date) CUDA=$CUDA_VISIBLE_DEVICES N=$NUM_PROCESSES accum=$GRAD_ACCUM global_batch=$TARGET_GLOBAL_BATCH save_interval=$SAVE_INTERVAL ==="
  bash train_lawam.sh \
    --config_yaml="${CONFIG_YAML}" \
    --trainer.gradient_accumulation_steps="$GRAD_ACCUM" \
    --trainer.save_interval="$SAVE_INTERVAL"
  echo "=== DONE exit=$? $(date) ==="
} >"$LOG" 2>&1 </dev/null
