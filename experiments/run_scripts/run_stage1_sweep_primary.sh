#!/usr/bin/env bash
# Stage 1 sweep, primary metric only.
#
# Scope is deliberately narrower than /tmp/run_stage1_cfg_sweep.sh: only GPUs 6 and 7 are
# free (another job holds 0-5), so this runs just the arms that produce the primary
# metric -- language adherence on the mirrored-direction probe -- and defers the 8-task
# no-regression constraint until more cards free up. 4 scales x 2 arms x 2 tasks x 50
# episodes = 800 episodes.
#
# scale=1.0 runs first on purpose. The guidance formula collapses exactly to v_cond there,
# so that arm is both the control for the sweep AND a check on the fine-tune itself: if it
# does not land near the SFT baseline (correct 94.9%, mirrored 38.1%, adherence 59.9%),
# then the 20k-step fine-tune moved the policy on its own and the guidance arms cannot be
# read as a clean single-variable comparison against the baseline.
#
# Both arms are needed at every scale because adherence is a ratio: the `correct` arm is
# the denominator, and guidance changes the policy in that arm too.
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
export GPU_IDS="6 7"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
STAMP=$(date +%Y%m%d_%H%M%S)
echo "STAGE1_SWEEP_STAMP=${STAMP}" | tee /tmp/stage1_sweep_stamp.txt

port=7800
run_arm () {
  local kind="$1" scale="$2"
  export LAWAM_LANG_CFG_GUIDANCE_SCALE="${scale}"
  export PORT_BASE="${port}"
  port=$((port + 20))
  if [ "${kind}" = "mirrored" ]; then
    export ROBOTWIN_INSTRUCTION_POOL_JSON="${MIRROR_POOL}"
  else
    unset ROBOTWIN_INSTRUCTION_POOL_JSON || true
  fi
  local tag="stage1_${kind}_s${scale}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" >"$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
}

for s in 1.0 1.5 2.0 3.0; do
  run_arm correct  "$s"
  run_arm mirrored "$s"
done

echo "ALL_STAGE1_SWEEP_DONE $(date)"
