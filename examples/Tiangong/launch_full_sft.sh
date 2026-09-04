#!/usr/bin/env bash
# Launch Tiangong full SFT with writable caches and GPU-aware defaults.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

TASK="${1:?Usage: $0 <gripper|blocks|weigh|dex_mix> [extra overrides...]}"
shift || true

case "${TASK}" in
  gripper) CFG="starVLA/config/training/train_tiangong_gripper.yaml" ;;
  blocks) CFG="starVLA/config/training/train_tiangong_blocks.yaml" ;;
  weigh) CFG="starVLA/config/training/train_tiangong_weigh.yaml" ;;
  dex_mix) CFG="starVLA/config/training/train_tiangong_dex_mix.yaml" ;;
  *)
    echo "Unknown task: ${TASK}" >&2
    exit 1
    ;;
esac

# Force the known-good env (conda activate is unreliable under nohup/non-interactive).
OPENLTM_BIN="/public/duyinglong/miniconda3/envs/openltm/bin"
if [[ -x "${OPENLTM_BIN}/python" ]]; then
  export PATH="${OPENLTM_BIN}:${PATH}"
elif [[ -f /public/duyinglong/miniconda3/etc/profile.d/conda.sh ]]; then
  # shellcheck disable=SC1091
  source /public/duyinglong/miniconda3/etc/profile.d/conda.sh
  conda activate openltm 2>/dev/null || conda activate lawam 2>/dev/null || true
fi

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

mkdir -p "${HF_HOME}" "${HF_HUB_CACHE}" "${HF_DATASETS_CACHE}" "${TRANSFORMERS_CACHE}" "${TRITON_CACHE_DIR}"

echo "[launch_full_sft] task=${TASK}"
echo "[launch_full_sft] python=$(which python)"
echo "[launch_full_sft] gpus=${NUM_PROCESSES}"
echo "[launch_full_sft] HF_HOME=${HF_HOME}"

bash train_lawam.sh "${CFG}" \
  --run_id "tiangong_${TASK}_full_sft" \
  "$@"
