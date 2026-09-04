#!/usr/bin/env bash
# Smoke-train LIBERO SFT with Qwen3.5-0.8B before committing a full 25k-step run.
#
# Why this env and not openltm:
#   openltm has transformers 4.57 (no Qwen3_5ForConditionalGeneration).
#   qwen35vla311 has transformers 5.3 and already loads the 0.8B weights.
#   starVLA's build_framework imports cleanly here; do not upgrade openltm's
#   transformers in place -- that would risk the Qwen3-VL production path.
#
# What is being checked (not success rate):
#   1. config loads, VLM resizes for <ACT_PH>, freeze_embedding=false takes effect
#   2. a few training steps run and loss is finite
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

# Prefer a free card; override with CUDA_VISIBLE_DEVICES if needed.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export NUM_PROCESSES="${NUM_PROCESSES:-1}"

VLM=results/Checkpoints/qwen35_0p8b_weights
[ -f "$VLM/config.json" ] || {
  echo "missing VLM symlink $VLM -- run: ln -sfn /9950backfile/zhangyafei/Qwen3.5-0.8B $VLM" >&2
  exit 1
}

# Contract smoke first (needs CUDA for Qwen3.5 FLA kernels). Fail fast if ACT_PH / hidden-size is wrong.
echo "=== contract smoke $(date) ==="
"${QWEN35_BIN}/python" experiments/run_scripts/smoke_qwen35_0p8b_load.py "$VLM" \
  || { echo "contract smoke failed" >&2; exit 1; }

LOG=results/Checkpoints/smoke/qwen35_0p8b_smoke_$(date +%Y%m%d_%H%M%S).log
mkdir -p results/Checkpoints/smoke "$(dirname "$LOG")"
echo "=== train smoke $(date) log=$LOG ===" | tee "$LOG"

bash train_lawam.sh \
  --config_yaml=starVLA/config/training/train_libero_qwen35_0p8b.yaml \
  --run_id=libero_qwen35_0p8b_smoke \
  --run_root_dir=results/Checkpoints/smoke \
  --trainer.max_train_steps=30 \
  --trainer.num_warmup_steps=2 \
  --trainer.save_interval=1000000 \
  --trainer.eval_interval=1000000 \
  --trainer.logging_frequency=5 \
  --trainer.gradient_accumulation_steps=1 \
  --datasets.vla_data.per_device_batch_size=2 \
  >>"$LOG" 2>&1
rc=$?
echo "=== DONE exit=$rc $(date) ===" | tee -a "$LOG"

# Surface the two lines that matter without reading the whole log.
rg -n "Loaded .*qwen35|freeze_embedding|resize_token|train_loss_total|Error|Traceback|ALL CHECKS" "$LOG" | tail -40
exit "$rc"
