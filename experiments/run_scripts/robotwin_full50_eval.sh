#!/usr/bin/env bash
# Frozen RoboTwin randomized protocol (manifests/robotwin_randomized_full50_seed0_protocol_v1.json):
# 50 tasks x 50 episodes, demo_randomized, SEED=0, 12-step replan, BF16, no ensemble, no video,
# one policy-server worker per GPU. Deviations from the protocol text are scheduling only: 8 GPUs
# instead of 4, and 1 RoboTwin slot per worker instead of 4 (ee actions run a CuRobo plan per step on
# the GPU; 4 concurrent slots per A100-40GB stalled to ~7 steps/min). The simulator waits for every
# action and each episode is fixed by its accepted seed, so outcomes are unaffected.
# usage: CK=<final_model/pytorch_model.pt> RUN_TAG=<tag> robotwin_full50_eval.sh
set -euo pipefail
ROOT=/data/models/AcrossWAM2.0
cd "$ROOT"
: "${CK:?set CK to the deploy pytorch_model.pt}"
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7}
export NUM_WORKERS=$(awk -F, '{print NF}' <<<"$CUDA_VISIBLE_DEVICES")
export ROBOTWIN_NUM_SLOTS=${ROBOTWIN_NUM_SLOTS:-1} ROBOTWIN_TEST_NUM=${ROBOTWIN_TEST_NUM:-50} SEED=0
export ROBOTWIN_REPLAN_STEPS=12 ROBOTWIN_ACTION_ENSEMBLE=0 ROBOTWIN_ACTION_ENSEMBLE_ALPHA=0
export ROBOTWIN_SKIP_GET_OBS_WITHIN_REPLAN=1 ROBOTWIN_SAVE_VIDEO=0 USE_BF16=1
# Vulkan/SAPIEN may still open physical GPU0 despite CUDA_VISIBLE_DEVICES. Keep
# every native renderer in a private mount namespace unless explicitly opted out.
export ROBOTWIN_ISOLATE_RENDER_DEVICE=${ROBOTWIN_ISOLATE_RENDER_DEVICE:-1}
export ROBOTWIN_PATH=/data/models/robotwin/RoboTwin_protocol
export ROBOTWIN_PYTHON=/data/models/robotwin/envs/robotwin/bin/python
export STAR_VLA_PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
export ROBOTWIN_EVAL_ROOT=${ROBOTWIN_EVAL_ROOT:-$ROOT/results/eval_runs/robotwin_full50_randomized}
export HF_HOME=$ROOT/.hf_home PORT_BASE=${PORT_BASE:-6710}
exec "$STAR_VLA_PYTHON" examples/Robotwin/eval_files/batched_eval_runner.py \
  --mode master --ckpt_path "$CK" --task_config demo_randomized --run_tag "${RUN_TAG:?set RUN_TAG}"
