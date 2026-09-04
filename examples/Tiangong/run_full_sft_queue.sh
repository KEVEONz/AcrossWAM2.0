#!/usr/bin/env bash
# Sequential full SFT: blocks -> weigh (gripper already finished).
# Usage: run_full_sft_queue.sh [blocks|weigh|all]
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
LAUNCH="${REPO_ROOT}/examples/Tiangong/launch_full_sft.sh"
LOG_ROOT="/tmp/lawam_full_sft_queue"
mkdir -p "${LOG_ROOT}"

MODE="${1:-all}"
shift || true

export PATH="/public/duyinglong/miniconda3/envs/openltm/bin:${PATH}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export DATASET_ROOT_DIR="${DATASET_ROOT_DIR:-${REPO_ROOT}/dataset}"
export HF_HOME="${HF_HOME:-${REPO_ROOT}/dataset/.hf_cache}"
export HF_HUB_CACHE="${HF_HUB_CACHE:-${HF_HOME}/hub}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${REPO_ROOT}/dataset/.triton_cache}"
export NUM_PROCESSES="${NUM_PROCESSES:-8}"

EXTRA_ARGS=(
  --datasets.vla_data.per_device_batch_size 8
  --trainer.gradient_accumulation_steps 4
)

run_task() {
  local task="$1"
  local log="${LOG_ROOT}/${task}_$(date +%Y%m%d_%H%M%S).log"
  echo "[queue $(date '+%F %T')] starting ${task} -> ${log}"
  echo "[queue] python=$(which python)"
  bash "${LAUNCH}" "${task}" "${EXTRA_ARGS[@]}" >"${log}" 2>&1
  local rc=$?
  echo "[queue $(date '+%F %T')] ${task} exited rc=${rc}"
  return "${rc}"
}

case "${MODE}" in
  blocks) run_task blocks ;;
  weigh) run_task weigh ;;
  all)
    run_task blocks
    run_task weigh
    ;;
  *)
    echo "Usage: $0 [blocks|weigh|all]" >&2
    exit 1
    ;;
esac
echo "[queue $(date '+%F %T')] queue done (mode=${MODE})"
