#!/usr/bin/env bash
# Smoke-train train_robotwin_lang_cfg.yaml before committing GPUs to the real run.
#
# Two things are being checked, neither of which is success rate:
#   1. the config loads, the baseline checkpoint restores, and loss goes down
#   2. the new language-dropout branch in the collator actually executes
# `lang_dropout_prob` is forced to 0.5 here (the real run uses 0.1) so the new branch
# is hit many times in a handful of steps; the rate itself is a one-line comparison
# and is not what could break.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM

export PATH="/public/duyinglong/miniconda3/envs/openltm/bin:${PATH}"
export PYTHONPATH="/9950backfile/zhangyafei/LaWAM:${PYTHONPATH:-}"
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASET_ROOT_DIR=/9950backfile/zhangyafei/LaWAM/dataset
export HF_HOME=/9950backfile/zhangyafei/LaWAM/dataset/.hf_cache
export TRITON_CACHE_DIR=/9950backfile/zhangyafei/LaWAM/dataset/.triton_cache
unset LD_LIBRARY_PATH || true

# GPU 6 is idle; the stage-0 eval owns 2/3/5/7 and other users own 0/1.
export CUDA_VISIBLE_DEVICES=6
export NUM_PROCESSES=1

LOG=/tmp/lang_cfg_smoke_train.log
echo "=== START $(date) ===" | tee "$LOG"
bash train_lawam.sh \
  --config_yaml=starVLA/config/training/train_robotwin_lang_cfg.yaml \
  --run_id=lang_cfg_smoke \
  --run_root_dir=results/Checkpoints/smoke \
  --trainer.max_train_steps=30 \
  --trainer.num_warmup_steps=2 \
  --trainer.save_interval=1000000 \
  --trainer.logging_frequency=5 \
  --trainer.gradient_accumulation_steps=1 \
  --datasets.vla_data.per_device_batch_size=2 \
  --framework.action_model.lang_dropout_prob=0.5 \
  >>"$LOG" 2>&1
echo "=== DONE exit=$? $(date) ===" | tee -a "$LOG"
