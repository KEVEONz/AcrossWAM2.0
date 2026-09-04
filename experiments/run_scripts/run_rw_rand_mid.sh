#!/usr/bin/env bash
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

export CKPT_PATH=results/Checkpoints/robotwin_steer/20260725_155535+robotwin_steer_stage2_mid/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python

export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="hanging_mug open_microwave"
export ROBOTWIN_TEST_NUM=50
export ROBOTWIN_NUM_SLOTS=6
export NUM_WORKERS=2
export GPU_IDS="2 4"
export PORT_BASE=6800
export ROBOTWIN_SAVE_VIDEO=1
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1200
export WORKER_RESULT_TIMEOUT_SEC=7200
export RUN_TAG="rand_mid_s2_20260727_0100"

LOG="results/eval_runs/robotwin/logs/${RUN_TAG}.log"
echo "RUN_TAG=${RUN_TAG}" | tee "$LOG"
echo "CKPT=${CKPT_PATH}" | tee -a "$LOG"
echo "CONFIG=demo_randomized" | tee -a "$LOG"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh "$CKPT_PATH" demo_randomized "$RUN_TAG" >>"$LOG" 2>&1
echo "EXIT=$?" | tee -a "$LOG"
