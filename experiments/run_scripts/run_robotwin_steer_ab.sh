#!/usr/bin/env bash
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

# SteerViT stage-2 (joint fine-tune) checkpoint.
export CKPT_PATH=results/Checkpoints/robotwin_steer/20260721_181249+robotwin_steer_stage2/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python

export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

# A/B subset: 3 low performers + 2 mid + 3 baseline-100% (regression check).
export ROBOTWIN_TASKS="hanging_mug open_microwave turn_switch blocks_ranking_size stack_bowls_three click_bell open_laptop place_object_stand"
export ROBOTWIN_TEST_NUM=50
export ROBOTWIN_NUM_SLOTS=6
export NUM_WORKERS=6
export GPU_IDS="0 2 3 4 5 6"
export ROBOTWIN_SAVE_VIDEO=1
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1200
export WORKER_RESULT_TIMEOUT_SEC=3600
export RUN_TAG="steer_ab_$(date +%Y%m%d_%H%M%S)"

LOG="results/eval_runs/robotwin/logs/${RUN_TAG}.log"
echo "RUN_TAG=${RUN_TAG}" | tee "$LOG"
echo "CKPT=${CKPT_PATH}" | tee -a "$LOG"
echo "TASKS=${ROBOTWIN_TASKS}" | tee -a "$LOG"
echo "LOG=${LOG}"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh "$CKPT_PATH" demo_clean "$RUN_TAG" >>"$LOG" 2>&1
echo "EXIT=$?" | tee -a "$LOG"
