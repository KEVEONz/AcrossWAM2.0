#!/usr/bin/env bash
# Smoke test: verify ROBOTWIN_INSTRUCTION_TYPE=unseen actually propagates to the env.
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

export CKPT_PATH=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="lift_pot"
export ROBOTWIN_TEST_NUM=2
export ROBOTWIN_NUM_SLOTS=2
export NUM_WORKERS=1
export GPU_IDS="2"
export PORT_BASE=6960
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1200
export WORKER_RESULT_TIMEOUT_SEC=3600

# the switch under test
export ROBOTWIN_INSTRUCTION_TYPE=unseen

export RUN_TAG="langsmoke_unseen_$(date +%Y%m%d_%H%M%S)"
LOG="results/eval_runs/robotwin/logs/${RUN_TAG}.log"
echo "RUN_TAG=${RUN_TAG}" | tee "$LOG"
echo "INSTRUCTION_TYPE=${ROBOTWIN_INSTRUCTION_TYPE}" | tee -a "$LOG"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
  "$CKPT_PATH" demo_clean "$RUN_TAG" >>"$LOG" 2>&1
echo "EXIT=$?" | tee -a "$LOG"
echo "RUN_TAG=${RUN_TAG}" > /tmp/lang_smoke_tag.txt
