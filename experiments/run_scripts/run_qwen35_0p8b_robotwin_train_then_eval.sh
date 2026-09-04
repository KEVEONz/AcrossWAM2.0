#!/usr/bin/env bash
# Persistent end-to-end job: four-GPU full training, smoke evaluation, then official evaluation.
set -eEuo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

RUN_TIMESTAMP="${RUN_TIMESTAMP:-$(date +%Y%m%d_%H%M%S)}"
RUN_ID="${RUN_ID:-robotwin_qwen35_0p8b_sft}"
CONFIG_YAML="${CONFIG_YAML:-starVLA/config/training/train_robotwin_qwen35_0p8b.yaml}"
PIPELINE_NAMESPACE="${PIPELINE_NAMESPACE:-qwen35_robotwin}"
EVAL_TAG_PREFIX="${EVAL_TAG_PREFIX:-qwen35}"
RUN_DIR="${REPO_ROOT}/results/Checkpoints/robotwin/${RUN_TIMESTAMP}+${RUN_ID}"
PIPELINE_DIR="${REPO_ROOT}/results/pipeline_runs/${PIPELINE_NAMESPACE}/${RUN_TIMESTAMP}"
STATUS_FILE="${PIPELINE_DIR}/status.txt"
TRAIN_GPUS="${TRAIN_GPUS:-4,5,6,7}"
EVAL_GPU_IDS="${EVAL_GPU_IDS:-${TRAIN_GPUS//,/ }}"
SMOKE_GPU="${SMOKE_GPU:-${TRAIN_GPUS%%,*}}"
NUM_PROCESSES="${NUM_PROCESSES:-4}"
SAVE_INTERVAL="${SAVE_INTERVAL:-5000}"
CURRENT_STAGE="INITIALIZING"

mkdir -p "${PIPELINE_DIR}"

write_status() {
  printf '%s stage=%s timestamp=%s run_dir=%s\n' \
    "$1" "${CURRENT_STAGE}" "$(date --iso-8601=seconds)" "${RUN_DIR}" >"${STATUS_FILE}.tmp"
  mv "${STATUS_FILE}.tmp" "${STATUS_FILE}"
}

on_error() {
  exit_code=$?
  write_status "FAILED exit_code=${exit_code}"
  exit "${exit_code}"
}
trap on_error ERR

CURRENT_STAGE="TRAINING"
write_status RUNNING
CUDA_VISIBLE_DEVICES="${TRAIN_GPUS}" \
NUM_PROCESSES="${NUM_PROCESSES}" \
SAVE_INTERVAL="${SAVE_INTERVAL}" \
LAWAM_RUN_TIMESTAMP="${RUN_TIMESTAMP}" \
NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-ens17f0}" \
TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/acrosswam_triton_${USER:-user}}" \
LOG="${PIPELINE_DIR}/train_driver.log" \
CONFIG_YAML="${CONFIG_YAML}" \
bash "${SCRIPT_DIR}/run_qwen35_0p8b_robotwin_sft.sh"

CKPT_PATH="${RUN_DIR}/final_model/pytorch_model.pt"
if [[ ! -f "${CKPT_PATH}" ]]; then
  echo "Training exited successfully but final checkpoint is missing: ${CKPT_PATH}" >&2
  false
fi

CURRENT_STAGE="SMOKE_EVAL"
write_status RUNNING
MODE=smoke \
CKPT_PATH="${CKPT_PATH}" \
GPU_IDS="${SMOKE_GPU}" \
ROBOTWIN_NUM_SLOTS=1 \
NUM_WORKERS=1 \
RUN_TAG="${EVAL_TAG_PREFIX}_${RUN_TIMESTAMP}_smoke" \
bash "${SCRIPT_DIR}/run_qwen35_0p8b_robotwin_eval.sh"

CURRENT_STAGE="OFFICIAL_EVAL"
write_status RUNNING
MODE=official \
CKPT_PATH="${CKPT_PATH}" \
GPU_IDS="${EVAL_GPU_IDS}" \
ROBOTWIN_NUM_SLOTS="${NUM_PROCESSES}" \
NUM_WORKERS="${NUM_PROCESSES}" \
RUN_TAG="${EVAL_TAG_PREFIX}_${RUN_TIMESTAMP}_official" \
bash "${SCRIPT_DIR}/run_qwen35_0p8b_robotwin_eval.sh"

CURRENT_STAGE="COMPLETE"
write_status SUCCEEDED
printf 'Training and both evaluation stages completed successfully.\n'
