#!/usr/bin/env bash
# Same placement probe, run on the CFG checkpoint at guidance scale 3.0.
#
# The baseline probe showed the binary adherence metric is dominated by episodes
# where the policy never completes a placement at all: 36% breakdown, and only
# 29.7% of completed placements actually go to the instructed side. The sweep's
# headline result -- adherence climbing 48.9% -> 66.3% with guidance -- is
# therefore ambiguous, because both "more obedience" and "more breakdown" push
# that number up in exactly the same way.
#
# This arm separates them. Scale 3.0 is the strongest setting measured and the
# one carrying the 66.3% claim, so it is where the two readings differ most.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

CKPT="${1:-results/Checkpoints/robotwin_lang/20260729_081520+robotwin_lang_cfg/final_model/pytorch_model.pt}"
[ -f "$CKPT" ] || { echo "checkpoint not found: $CKPT" >&2; exit 1; }

export CKPT_PATH="$CKPT"
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=50
export NUM_WORKERS=2
export ROBOTWIN_NUM_SLOTS=4
export GPU_IDS="0 1"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen
export LAWAM_LANG_CFG_GUIDANCE_SCALE=3.0

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
STAMP=$(date +%Y%m%d_%H%M%S)
echo "CFG_PLACEMENT_PROBE_STAMP=${STAMP}" | tee /tmp/placement_probe_cfg_stamp.txt

port=8500
run_arm () {
  local kind="$1"
  export PORT_BASE="${port}"
  port=$((port + 20))
  if [ "${kind}" = "mirrored" ]; then
    export ROBOTWIN_INSTRUCTION_POOL_JSON="${MIRROR_POOL}"
  else
    unset ROBOTWIN_INSTRUCTION_POOL_JSON || true
  fi
  local tag="cfgplaceprobe_${kind}_s3.0_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" >"$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
}

run_arm correct
run_arm mirrored

echo "CFG_PLACEMENT_PROBE_DONE $(date)"
