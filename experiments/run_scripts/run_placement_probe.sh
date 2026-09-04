#!/usr/bin/env bash
# Adherence-ceiling diagnosis: measure where the object actually lands.
#
# Both the baseline and the CFG checkpoint plateau at 60-68% adherence across
# seven guidance settings. Adherence is currently inferred from a binary success
# flag judged against the *original* direction, which cannot distinguish
#   (a) policy obeyed the flipped instruction  -> scored failure
#   (b) policy never completed any placement   -> scored failure
# and counts only (c) "placed on the original side" as non-adherence. If a large
# share of mirrored episodes are (b), the measured ceiling is partly a floor of
# mechanical failure rather than a limit on instruction following.
#
# The bridge now logs final object/reference geometry per episode, so the three
# outcomes can be counted directly. Run on the untouched baseline: it is the
# cleanest object of study and carries no fine-tune confound.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

CKPT="${1:-results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt}"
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
# GPUs 6/7 were free when this was written but were taken over mid-run by other
# jobs (7 hit 81149/81920 MiB), which killed both arms with renderer OOM and
# CUBLAS failures. 0/1 currently hold ~46GB free each.
export GPU_IDS="0 1"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
STAMP=$(date +%Y%m%d_%H%M%S)
echo "PLACEMENT_PROBE_STAMP=${STAMP}" | tee /tmp/placement_probe_stamp.txt

port=8300
run_arm () {
  local kind="$1"
  export PORT_BASE="${port}"
  port=$((port + 20))
  if [ "${kind}" = "mirrored" ]; then
    export ROBOTWIN_INSTRUCTION_POOL_JSON="${MIRROR_POOL}"
  else
    unset ROBOTWIN_INSTRUCTION_POOL_JSON || true
  fi
  local tag="placeprobe_${kind}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" >"$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
}

run_arm correct
run_arm mirrored

echo "PLACEMENT_PROBE_DONE $(date)"
