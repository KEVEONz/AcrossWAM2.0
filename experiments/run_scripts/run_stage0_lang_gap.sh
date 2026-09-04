#!/usr/bin/env bash
# Stage 0: quantify the seen -> unseen instruction generalization gap on the
# existing SFT baseline. Pure evaluation, no training.
#
# Task set rationale: mid-difficulty (headroom to drop, unlike the sr=1.0 tasks)
# and fast (hanging_mug/open_microwave are the two slowest of all 50 tasks).
# place_a2b_left/right are included because the instruction is what disambiguates
# the target direction, so they are the most language-sensitive pair available.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

export CKPT_PATH=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="turn_switch place_phone_stand place_mouse_pad place_fan move_stapler_pad pick_diverse_bottles place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=50
# 4 workers x 4 slots = 16 concurrent sims; the box is already at load ~80/64 cores
# from other users, so do not push this higher.
export NUM_WORKERS=4
export ROBOTWIN_NUM_SLOTS=4
export GPU_IDS="2 3 5 7"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=14400

STAMP=$(date +%Y%m%d_%H%M%S)
echo "STAGE0_STAMP=${STAMP}" | tee /tmp/stage0_stamp.txt

run_one () {
  local cfg="$1" itype="$2" portbase="$3"
  export ROBOTWIN_INSTRUCTION_TYPE="${itype}"
  export PORT_BASE="${portbase}"
  local tag="stage0_${cfg}_${itype}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" | tee "$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" "$cfg" "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" | tee -a "$log"
}

# Core measurement first: same checkpoint, same seed, same episodes, only the
# instruction pool differs -> properly paired.
run_one demo_clean      seen   6900
run_one demo_clean      unseen 6900
# Secondary: does visual randomization compound with instruction paraphrase?
run_one demo_randomized seen   6900
run_one demo_randomized unseen 6900

echo "ALL_STAGE0_DONE $(date)"
