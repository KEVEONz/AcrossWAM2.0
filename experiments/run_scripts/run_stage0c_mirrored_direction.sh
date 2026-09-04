#!/usr/bin/env bash
# Stage 0c: mirrored-direction probe. Pure evaluation, no training.
#
# Why this arm exists. Stage 0b destroyed the instruction ("Perform the default
# behavior.") and success collapsed, which looks like proof that the policy reads
# language. It is not, on its own: `language_dropout_prob` was 0 for the whole SFT run,
# so that exact string never appeared in training and the collapse is equally consistent
# with "the policy is brittle to any unfamiliar instruction string", independent of what
# the string means.
#
# This arm removes the confound. `place_a2b_left` and `place_a2b_right` share a template
# distribution; handing each one its sibling's templates verbatim keeps wording, length
# and vocabulary exactly in-distribution and changes only the single word naming the
# target side. Nothing in the scene indicates which side is wanted, so:
#
#   success collapses  -> the policy follows instruction content, and the flat stage-0a
#                         seen/unseen result really does mean the language pathway
#                         generalizes across paraphrase
#   success holds      -> the policy infers the task from the scene and ignores content;
#                         stage 0b measured brittleness to unfamiliar strings, not
#                         language grounding
#
# Baselines to compare against, same seeds and same episodes (stage-0a `seen` arm):
#   place_a2b_left  46/50 = 92%
#   place_a2b_right 48/50 = 96%
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

# The box is saturated (stage-0a demo_randomized on GPUs 2/3/5/7, stage-0b ablation on
# 4/6). Wait for the randomized arm's master to exit before claiming its cards, rather
# than oversubscribing 22 concurrent sims onto a 64-core node already at load ~117.
WAIT_PID="${WAIT_FOR_PID:-}"
if [ -n "$WAIT_PID" ]; then
  echo "waiting for pid ${WAIT_PID} to exit before starting ..."
  while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
  echo "pid ${WAIT_PID} gone at $(date); starting"
  sleep 30
fi

export CKPT_PATH=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=50
export NUM_WORKERS=2
export ROBOTWIN_NUM_SLOTS=4
export GPU_IDS="2 5"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=14400
export PORT_BASE=7400

# Keep `seen` so this is a strict one-variable change against the stage-0a `seen` arm:
# the pool below overrides template selection, nothing else differs.
export ROBOTWIN_INSTRUCTION_TYPE=seen
export ROBOTWIN_INSTRUCTION_POOL_JSON=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json

STAMP=$(date +%Y%m%d_%H%M%S)
TAG="stage0c_mirrordir_${STAMP}"
LOG="results/eval_runs/robotwin/logs/${TAG}.log"
echo "STAGE0C_TAG=${TAG}" | tee /tmp/stage0c_tag.txt
echo "=== START ${TAG} at $(date) ===" | tee "$LOG"
echo "pool=${ROBOTWIN_INSTRUCTION_POOL_JSON}" | tee -a "$LOG"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
  "$CKPT_PATH" demo_clean "$TAG" >>"$LOG" 2>&1
echo "=== DONE ${TAG} exit=$? at $(date) ===" | tee -a "$LOG"
