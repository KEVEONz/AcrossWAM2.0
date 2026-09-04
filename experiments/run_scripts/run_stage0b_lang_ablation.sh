#!/usr/bin/env bash
# Stage 0b: language ablation. Pure evaluation, no training.
#
# Stage 0a compared `seen` vs `unseen` instructions and found no gap. That is ambiguous
# on its own, because RoboTwin's `unseen` pool is only a paraphrase of `seen` (measured:
# mean nearest-neighbour token Jaccard 0.72, 12 out-of-vocabulary words across all 8
# tasks, 11 of 72 templates are pure word-order permutations). A flat result there is
# equally consistent with "the language pathway generalizes" and "the policy barely reads
# the instruction".
#
# This arm separates them. Observations, seeds and episodes are identical to the stage-0a
# `seen` arm; only the instruction is destroyed, replaced by the same task-agnostic string
# the language-CFG training uses as its unconditional prompt. Whatever success survives is
# what vision alone buys.
#
# Decision value: if the ablation barely dents success, then there is no language signal
# for guidance to amplify, and stage 1 should not be trained. If success collapses, the
# policy does depend on language and the flat seen/unseen result really does mean the
# pathway generalizes -- in which case stage 1 is also unattractive, but for the opposite
# reason. Either way this is the measurement that decides it, which stage 0a could not.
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

# Same 8 tasks and same 50 episodes as stage 0a, so every episode pairs by seed.
export ROBOTWIN_TASKS="turn_switch place_phone_stand place_mouse_pad place_fan move_stapler_pad pick_diverse_bottles place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=50
# GPUs 2/3/5/7 are still running the stage-0a demo_randomized arms, so this shares the
# box on the two idle cards. 2x3 = 6 concurrent sims keeps the extra CPU load modest;
# the node is already at load ~117 on 64 cores from other users.
export NUM_WORKERS=2
export ROBOTWIN_NUM_SLOTS=3
export GPU_IDS="4 6"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=14400
export PORT_BASE=7300

# `instruction_type` is irrelevant once the override is set, but keep it at `seen` so the
# run is a strict one-variable change against the stage-0a `seen` arm.
export ROBOTWIN_INSTRUCTION_TYPE=seen
export ROBOTWIN_INSTRUCTION_OVERRIDE="Perform the default behavior."

STAMP=$(date +%Y%m%d_%H%M%S)
TAG="stage0b_langablation_${STAMP}"
LOG="results/eval_runs/robotwin/logs/${TAG}.log"
echo "STAGE0B_TAG=${TAG}" | tee /tmp/stage0b_tag.txt
echo "=== START ${TAG} at $(date) ===" | tee "$LOG"
echo "override='${ROBOTWIN_INSTRUCTION_OVERRIDE}'" | tee -a "$LOG"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
  "$CKPT_PATH" demo_clean "$TAG" >>"$LOG" 2>&1
echo "=== DONE ${TAG} exit=$? at $(date) ===" | tee -a "$LOG"
