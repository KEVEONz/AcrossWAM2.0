#!/usr/bin/env bash
# Baseline-direct guidance sweep: is the CFG fine-tune necessary at all?
#
# The stage-1 sweep established two things that point in opposite directions:
# guidance genuinely raises adherence within the fine-tuned checkpoint
# (mirrored 48.5% -> 31.3%, paired p=0.0005), but the fine-tune itself LOWERED
# adherence relative to the SFT baseline (mirrored 37.0% -> 48.0%, p=0.0192).
# End-to-end, CFG@3.0 vs baseline is not significant on either arm.
#
# So the open question is no longer "does guidance work" but "did we need the
# 20k-step fine-tune to get it". The unconditional branch
# (`_run_uncond_language_stage`) is purely inference-side -- it re-runs the VLM
# on `uncond_instruction` and reuses the LAM features -- and `flow_cfg` is a
# dataclass, so `lang_cfg_guidance_scale` exists with default 1.0 even though
# the baseline's config.yaml predates the field. The baseline weights can
# therefore serve every arm of this sweep unmodified.
#
# Expected confound, stated up front: the baseline never saw
# "Perform the default behavior." in training (`lang_dropout_prob` was 0), so
# its unconditional branch is out-of-distribution -- the language ablation had
# it collapsing to 11.3% under that string, i.e. `v_uncond` is a bad policy, not
# a calibrated task-agnostic prior. Extrapolating away from a bad prior may
# still help, or may be noise. That is exactly what this measures. This arm can
# answer "was the fine-tune necessary"; it cannot by itself answer "what dropout
# rate is best".
#
# scale=1.0 is NOT re-run: the stage0d baseline pair already is that arm (no env
# var -> scale 1.0 -> uncond branch never built), and at 100 episodes/task it is
# a stronger anchor than a fresh 50. So 3 scales x 2 arms x 2 tasks x 50 = 600
# episodes, ~4.5h on GPUs 6/7 by the stage-1 run's pace.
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
export GPU_IDS="6 7"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
STAMP=$(date +%Y%m%d_%H%M%S)
echo "BASELINE_SWEEP_STAMP=${STAMP}" | tee /tmp/baseline_sweep_stamp.txt

port=7900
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
  local tag="basecfg_${kind}_s${scale}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} at $(date) ===" >"$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
}

for s in 1.5 2.0 3.0; do
  run_arm correct  "$s"
  run_arm mirrored "$s"
done

echo "ALL_BASELINE_SWEEP_DONE $(date)"
