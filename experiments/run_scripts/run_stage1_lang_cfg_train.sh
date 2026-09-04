#!/usr/bin/env bash
# Stage 1: language-CFG fine-tune from the SFT baseline.
#
# Justification for running this at all. The plan gated training on the seen->unseen gap
# reaching 3 points; it measured +0.5 (p=0.89), so the gate as written fails. But the gate
# was an inference -- "flat unseen means language generalization is not broken, so guidance
# has little to amplify" -- and stage 0's diagnostic arms refute the premise rather than
# confirming the conclusion:
#
#   language ablation        87.7% -> 11.3%  (-76.4, p<1e-4)   language IS load-bearing
#   mirrored-direction probe 94.9% -> 38.1%  (-56.9, p<1e-4)   adherence only 59.9%
#
# RoboTwin's `unseen` split is simply insensitive: its paraphrases never contradict the
# scene, so success there is flat no matter how much the policy reads. Roughly 40% of
# episodes ignore the one word that decides the task. That is the deficit guidance targets.
#
# Attribution discipline: `lang_dropout_prob` is the only intended variable against the
# baseline config. The batch size is deliberately held at the baseline's 256 even though
# only half the GPUs are free -- 4 x 8 x accum 8 -- because otherwise batch size would be
# a second variable. The inference-side guidance scale is NOT trained in; it stays 1.0 and
# the sweep sets it per run, so scale=1.0 is an exact no-guidance control on this same
# checkpoint and no separate control run is needed.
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

# GPUs 0/1/2/7 belong to other users; 3-6 are idle.
export CUDA_VISIBLE_DEVICES=3,4,5,6
export NUM_PROCESSES=4

LOG=/tmp/stage1_lang_cfg_train.log
# No pipes anywhere on this path. train_lawam.sh ends in `... | tee -a`, and under
# `set -o pipefail` a closed stdout upstream turns into SIGPIPE and an instant exit 141,
# which is exactly how the first launch attempt died. Redirect to a file instead, and
# keep stdin off the terminal so the detached run cannot be stopped by SIGHUP.
{
  echo "=== START $(date) ==="
  bash train_lawam.sh \
    --config_yaml=starVLA/config/training/train_robotwin_lang_cfg.yaml
  echo "=== DONE exit=$? $(date) ==="
} >"$LOG" 2>&1 </dev/null
