#!/usr/bin/env bash
# Full LIBERO SFT with Qwen3.5-0.8B (25k steps).
# Requires envs/qwen35vla311 (transformers 5.x). Do not use openltm.
set -uo pipefail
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

# GPU 7 is occupied by an unrelated eval server; use 0-6.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6}"
export NUM_PROCESSES="${NUM_PROCESSES:-7}"

VLM=results/Checkpoints/qwen35_0p8b_weights
[ -f "$VLM/config.json" ] || {
  echo "missing VLM symlink $VLM" >&2
  exit 1
}

LOG="${LOG:-/tmp/libero_qwen35_0p8b_sft.log}"
# Avoid pipefail+tee SIGPIPE under detached launch (see run_stage1_lang_cfg_train.sh).
{
  echo "=== START $(date) CUDA=$CUDA_VISIBLE_DEVICES N=$NUM_PROCESSES ==="
  bash train_lawam.sh \
    --config_yaml=starVLA/config/training/train_libero_qwen35_0p8b.yaml
  echo "=== DONE exit=$? $(date) ==="
} >"$LOG" 2>&1 </dev/null
