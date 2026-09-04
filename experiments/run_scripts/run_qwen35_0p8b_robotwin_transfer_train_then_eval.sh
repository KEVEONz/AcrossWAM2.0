#!/usr/bin/env bash
# Full retraining pipeline initialized from the audited Qwen3-VL -> Qwen3.5 merge.
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
export RUN_ID="robotwin_qwen35_0p8b_transfer_sft"
export CONFIG_YAML="starVLA/config/training/train_robotwin_qwen35_0p8b_transfer.yaml"
export PIPELINE_NAMESPACE="qwen35_robotwin_transfer"
export EVAL_TAG_PREFIX="qwen35_transfer"
exec bash "${SCRIPT_DIR}/run_qwen35_0p8b_robotwin_train_then_eval.sh"
