#!/usr/bin/env bash
# RoboTwin closed-loop evaluation for a Qwen3.5-0.8B checkpoint.
# MODE=smoke runs lift_pot with 2 trials; MODE=official uses all default tasks.
set -euo pipefail
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

MODE="${MODE:-smoke}"
CKPT="${CKPT_PATH:-}"
if [ -z "$CKPT" ] || [ ! -f "$CKPT" ]; then
  echo "set CKPT_PATH to a Qwen3.5 RoboTwin final_model/pytorch_model.pt" >&2
  exit 1
fi
if [ "$MODE" != "smoke" ] && [ "$MODE" != "official" ]; then
  echo "MODE must be smoke or official, got: $MODE" >&2
  exit 1
fi

export ROBOTWIN_PATH="${ROBOTWIN_PATH:-/9950backfile/zhangyafei/RoboTwin}"
export ROBOTWIN_PYTHON="${ROBOTWIN_PYTHON:-/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-/9950backfile/zhangyafei/envs/qwen35vla311/bin/python}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-${REPO_ROOT}/.hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/.triton_cache}"
export ROBOTWIN_EVAL_ROOT="${ROBOTWIN_EVAL_ROOT:-results/eval_runs/robotwin}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-results/eval_runs/robotwin}"
export USE_BF16=1
export ROBOTWIN_SAVE_VIDEO="${ROBOTWIN_SAVE_VIDEO:-0}"
unset LD_LIBRARY_PATH || true

if [ "$MODE" = "smoke" ]; then
  export ROBOTWIN_TASKS="${ROBOTWIN_TASKS:-lift_pot}"
  export ROBOTWIN_TEST_NUM="${ROBOTWIN_TEST_NUM:-2}"
  export ROBOTWIN_NUM_SLOTS="${ROBOTWIN_NUM_SLOTS:-1}"
  export NUM_WORKERS="${NUM_WORKERS:-1}"
  export GPU_IDS="${GPU_IDS:-0}"
  export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-900}"
else
  unset ROBOTWIN_TASKS || true
  export ROBOTWIN_TEST_NUM="${ROBOTWIN_TEST_NUM:-50}"
  export ROBOTWIN_NUM_SLOTS="${ROBOTWIN_NUM_SLOTS:-7}"
  export NUM_WORKERS="${NUM_WORKERS:-7}"
  export GPU_IDS="${GPU_IDS:-0 1 2 3 4 5 6}"
  export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-1200}"
  export WORKER_RESULT_TIMEOUT_SEC="${WORKER_RESULT_TIMEOUT_SEC:-3600}"
fi

export RUN_TAG="${RUN_TAG:-qwen35_${MODE}_$(date +%Y%m%d_%H%M%S)}"
mkdir -p results/eval_runs/robotwin/logs
LOG="results/eval_runs/robotwin/logs/${RUN_TAG}.log"
echo "MODE=$MODE CKPT=$CKPT RUN_TAG=$RUN_TAG" | tee "$LOG"
bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
  "$CKPT" demo_clean "$RUN_TAG" >>"$LOG" 2>&1
echo "PASS log=$LOG"
