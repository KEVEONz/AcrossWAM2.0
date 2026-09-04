#!/usr/bin/env bash
# Step2: after Tiangong jobs finish (or when GPUs free), SFT on LIBERO then RoboTwin.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="/public/duyinglong/miniconda3/envs/openltm/bin:${PATH}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export DATASET_ROOT_DIR="${REPO_ROOT}/dataset"
export HF_HOME="${REPO_ROOT}/dataset/.hf_cache"
export HF_HUB_CACHE="${HF_HOME}/hub"
export HF_DATASETS_CACHE="${HF_HOME}/datasets"
export TRANSFORMERS_CACHE="${HF_HOME}/transformers"
export TRITON_CACHE_DIR="${REPO_ROOT}/dataset/.triton_cache"
export NUM_PROCESSES="${NUM_PROCESSES:-8}"

LOG_ROOT=/tmp/lawam_sim_sft_queue
mkdir -p "${LOG_ROOT}" "${HF_HOME}"

wait_pattern() {
  local pat="$1"
  echo "[sim-sft $(date '+%F %T')] waiting for: ${pat}"
  while pgrep -f "${pat}" >/dev/null 2>&1; do
    sleep 60
  done
  echo "[sim-sft $(date '+%F %T')] clear: ${pat}"
}

run_cfg() {
  local name="$1"
  local cfg="$2"
  shift 2
  local log="${LOG_ROOT}/${name}_$(date +%Y%m%d_%H%M%S).log"
  echo "[sim-sft $(date '+%F %T')] starting ${name} -> ${log}"
  # Use --config_yaml= and --run_id= forms: train_lawam.sh treats bare
  # positionals as config paths, and DEFAULT_CONFIG is already train_libero.yaml.
  bash train_lawam.sh --config_yaml="${cfg}" "$@" >"${log}" 2>&1
  echo "[sim-sft $(date '+%F %T')] ${name} exited rc=$?"
}

# LIBERO first (smaller), then RoboTwin (long).
# Skip wait if called with "now" (GPUs already free).
if [[ "${1:-}" != "now" ]]; then
  wait_pattern 'train_starvla.py.*tiangong'
fi

run_cfg libero starVLA/config/training/train_libero.yaml \
  --run_id=libero_sft_from_pretrain \
  --datasets.vla_data.per_device_batch_size=8 \
  --trainer.gradient_accumulation_steps=4

run_cfg robotwin starVLA/config/training/train_robotwin.yaml \
  --run_id=robotwin_sft_from_pretrain \
  --datasets.vla_data.per_device_batch_size=8 \
  --trainer.gradient_accumulation_steps=4

echo "[sim-sft $(date '+%F %T')] all sim SFT jobs finished"
