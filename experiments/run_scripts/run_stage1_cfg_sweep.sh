#!/usr/bin/env bash
# Stage 1 evaluation: sweep the language guidance scale on ONE checkpoint.
#
# Not launched by default; it needs the lang-CFG fine-tune to exist first, and that
# training is the decision currently sitting with the user.
#
# PRIMARY METRIC CHANGED FROM THE ORIGINAL PLAN, and this is the reason:
#
# The plan pre-registered `demo_clean x unseen` success as the primary metric. Stage 0
# measured it and it is saturated -- seen 87.2% vs unseen 87.7% (p=0.89) on demo_clean,
# 83.7% vs 84.8% (p=0.70) on demo_randomized. RoboTwin's `unseen` templates are
# near-copies of `seen` (mean nearest-neighbour token Jaccard 0.72) and, crucially, they
# never contradict the scene, so success on that split is flat regardless of how much or
# how little the policy reads. It cannot detect a change in language adherence, so it
# cannot be the metric a guidance sweep is scored on.
#
# The mirrored-direction probe can. Handing `place_a2b_left` its sibling's templates
# changes one word, keeps wording in-distribution, and puts the instruction in direct
# conflict with the visual prior. On the SFT baseline it scores adherence 57.1%
# [46.5%, 67.0%] -- so roughly two of every five episodes ignore the instruction outright.
# That is the deficit guidance is supposed to close, and it is measurable.
#
# Expected signature if language CFG works:
#   adherence rises monotonically with scale on the mirrored arms, AND
#   correct-instruction success does not regress on the constraint arms.
# Guidance that only degrades everything will show up as both moving together.
#
# Usage: bash run_stage1_cfg_sweep.sh <checkpoint.pt>
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

CKPT="${1:?usage: run_stage1_cfg_sweep.sh <checkpoint.pt>}"

export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TEST_NUM=50
export NUM_WORKERS=4
export ROBOTWIN_NUM_SLOTS=4
export GPU_IDS="2 3 5 7"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=14400
export PORT_BASE=7500

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
# The probe only exists for the a2b pair, which is the only place in RoboTwin where the
# instruction and the scene can be made to disagree with a one-word edit.
PROBE_TASKS="place_a2b_left place_a2b_right"
ALL_TASKS="turn_switch place_phone_stand place_mouse_pad place_fan move_stapler_pad pick_diverse_bottles place_a2b_left place_a2b_right"

STAMP=$(date +%Y%m%d_%H%M%S)
echo "STAGE1_STAMP=${STAMP}" | tee /tmp/stage1_stamp.txt

run_arm () {
  local kind="$1" scale="$2" tasks="$3"
  export ROBOTWIN_TASKS="${tasks}"
  export ROBOTWIN_INSTRUCTION_TYPE=seen
  export LAWAM_LANG_CFG_GUIDANCE_SCALE="${scale}"
  if [ "${kind}" = "mirrored" ]; then
    export ROBOTWIN_INSTRUCTION_POOL_JSON="${MIRROR_POOL}"
  else
    unset ROBOTWIN_INSTRUCTION_POOL_JSON || true
  fi
  local tag="stage1_${kind}_s${scale}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" | tee "$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" | tee -a "$log"
}

# Primary: adherence vs scale. scale=1.0 collapses the guidance formula to v_cond exactly,
# so the control arm is this same checkpoint under a different env var -- no separate
# control training, hence none of the schedule/step-count confounds that made the SteerViT
# round unattributable. The `correct` arm at each scale is the denominator the adherence
# metric needs, so both are run at every scale.
for s in 1.0 1.5 2.0 3.0; do
  run_arm correct  "$s" "$PROBE_TASKS"
  run_arm mirrored "$s" "$PROBE_TASKS"
done

# Constraint: full task set must not regress. Endpoints only.
run_arm correct 1.0 "$ALL_TASKS"
run_arm correct 2.0 "$ALL_TASKS"

echo "ALL_STAGE1_DONE $(date)"
cat <<'EOF'

score with:
  for s in 1.0 1.5 2.0 3.0; do
    python tools/language_adherence.py \
      --correct  results/eval_runs/robotwin/<ckpt>__demo_clean/stage1_correct_s${s}_<STAMP> \
      --mirrored results/eval_runs/robotwin/<ckpt>__demo_clean/stage1_mirrored_s${s}_<STAMP>
  done
  python tools/compare_paired_eval.py \
    --a <stage1_correct_s1.0_ALL> --b <stage1_correct_s2.0_ALL> --label-a s1.0 --label-b s2.0
EOF
