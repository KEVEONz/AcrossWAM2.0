#!/usr/bin/env bash
# Re-run the mirrored top-up pieces lost to renderer crashes.
#
# Completed and kept: baseline/place_a2b_left (100 eps, SEED=1 block).
# Lost before summary.json was written: baseline/place_a2b_right, and both
# tasks of CFG@3.0. The bridge now checkpoints `partial_episodes.json` after
# every episode, so another mid-run crash no longer costs the whole task.
#
# Slots reduced 4 -> 3: the crashes were "cannot create buffer" from the Vulkan
# renderer once other jobs took the card, and slot count drives that footprint.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

BASE_CKPT=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
CFG_CKPT=results/Checkpoints/robotwin_lang/20260729_081520+robotwin_lang_cfg/final_model/pytorch_model.pt

export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin
export ROBOTWIN_TEST_NUM=100
export SEED=1
export ROBOTWIN_NUM_SLOTS=3
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen
export ROBOTWIN_INSTRUCTION_POOL_JSON=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json

STAMP=$(date +%Y%m%d_%H%M%S)
echo "TOPUP2_STAMP=${STAMP}" | tee /tmp/topup2_stamp.txt

# baseline is missing only the right task -> one worker on GPU 5
(
  export CKPT_PATH="$BASE_CKPT" ROBOTWIN_TASKS="place_a2b_right" \
         NUM_WORKERS=1 GPU_IDS="5" PORT_BASE=8800
  unset LAWAM_LANG_CFG_GUIDANCE_SCALE || true
  tag="topup2_mirrored_baseline_${STAMP}"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >"results/eval_runs/robotwin/logs/${tag}.log" 2>&1
  echo "baseline-right done exit=$?"
) &
PID_A=$!

# CFG needs both tasks -> two workers on GPUs 6/7
(
  export CKPT_PATH="$CFG_CKPT" ROBOTWIN_TASKS="place_a2b_left place_a2b_right" \
         NUM_WORKERS=2 GPU_IDS="6 7" PORT_BASE=8840 LAWAM_LANG_CFG_GUIDANCE_SCALE=3.0
  tag="topup2_mirrored_cfgs3_${STAMP}"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >"results/eval_runs/robotwin/logs/${tag}.log" 2>&1
  echo "cfg done exit=$?"
) &
PID_B=$!

wait "$PID_A"; wait "$PID_B"
echo "TOPUP2_DONE $(date)"
