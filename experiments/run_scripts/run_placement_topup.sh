#!/usr/bin/env bash
# Top up the mirrored arm so the conditional-follow-rate comparison can settle.
#
# Reconstructed 2026-08-07 from the run record: the original lived in /tmp and
# was purged by tmp cleanup. Produced the §2.8 numbers in
# docs/lang_cfg_and_slimming_progress.md together with run_topup_missing.sh,
# which re-ran the pieces this script lost to renderer crashes.
#
# Why only the mirrored arm: the conditional follow rate is computed entirely
# within mirrored episodes (of the placements that completed, what fraction
# went to the instructed side), so it needs no pairing against the correct arm.
# n=100 there is already enough for the breakdown-rate control.
#
# SEED=1 shifts the seed block to 200000 so these episodes do not overlap the
# original probe run at 100000.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

BASE_CKPT=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
CFG_CKPT=results/Checkpoints/robotwin_lang/20260729_081520+robotwin_lang_cfg/final_model/pytorch_model.pt
for c in "$BASE_CKPT" "$CFG_CKPT"; do
  [ -f "$c" ] || { echo "missing checkpoint: $c" >&2; exit 1; }
done

export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=100
export SEED=1
export NUM_WORKERS=2
# 3 rather than 4: the Vulkan renderer fails with "cannot create buffer" when
# another job takes the card, and fewer slots keeps the footprint under that.
export ROBOTWIN_NUM_SLOTS=3
export GPU_IDS="0 1"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen
export ROBOTWIN_INSTRUCTION_POOL_JSON=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json

STAMP=$(date +%Y%m%d_%H%M%S)
echo "TOPUP_STAMP=${STAMP}" | tee /tmp/placement_topup_stamp.txt

run_ckpt () {
  local name="$1" ckpt="$2" scale="$3" port="$4"
  export CKPT_PATH="$ckpt"
  export PORT_BASE="$port"
  if [ "$scale" = "none" ]; then
    unset LAWAM_LANG_CFG_GUIDANCE_SCALE || true
  else
    export LAWAM_LANG_CFG_GUIDANCE_SCALE="$scale"
  fi
  local tag="topup_mirrored_${name}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" | tee "$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
}

run_ckpt baseline "$BASE_CKPT" none 8700
run_ckpt cfgs3    "$CFG_CKPT"  3.0  8740

echo "TOPUP_DONE $(date)"
