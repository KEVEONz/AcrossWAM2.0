#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
RUN_DIR="$ROOT/results/acrosswam2/e1_mature_bs128_s0+acrosswam2_libero_e1_l1_mature_formal_s0"
TRAIN_STATUS="$ROOT/logs/g3/e1_mature_bs128_s0.status"
DEPLOY_DIR="$ROOT/results/acrosswam2/deploy/e1_mature_bs128_s0_best"
POST_DIR="$ROOT/results/acrosswam2/e1_mature_bs128_s0_postflight"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-86400}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"

export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
cd "$ROOT"
mkdir -p "$POST_DIR"

started="$(date +%s)"
while [[ ! -f "$TRAIN_STATUS" ]]; do
  if (( $(date +%s) - started >= MAX_WAIT_SECONDS )); then
    echo "Timed out waiting for formal training status: $TRAIN_STATUS" >&2
    exit 75
  fi
  echo "[$(date --iso-8601=seconds)] E1 mature training still active"
  sleep "$POLL_SECONDS"
done
train_status="$(tr -d '[:space:]' < "$TRAIN_STATUS")"
if [[ "$train_status" != "0" ]]; then
  echo "Formal training failed with status=$train_status; postflight refused." >&2
  exit 70
fi
[[ -f "$RUN_DIR/checkpoints/final_step_25000/checkpoint_complete.json" ]] || {
  echo "Training status is zero but final checkpoint is incomplete." >&2
  exit 74
}

wait_for_gpu0() {
  local free
  while true; do
    free="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0 | tr -d ' ')"
    echo "[$(date --iso-8601=seconds)] gpu0_free_mib=$free threshold=$MIN_FREE_MEMORY_MIB"
    (( free >= MIN_FREE_MEMORY_MIB )) && return 0
    sleep "$POLL_SECONDS"
  done
}

"$PYTHON" tools/acrosswam2/export_best_deploy.py \
  --run-dir "$RUN_DIR" --out-dir "$DEPLOY_DIR" \
  | tee "$POST_DIR/export_best_deploy.log"

BEST_SAFE="$(jq -r '.checkpoint_path' "$RUN_DIR/checkpoints/best_checkpoint.json")/model.safetensors"
BEST_PT="$DEPLOY_DIR/final_model/pytorch_model.pt"
[[ -f "$BEST_SAFE" && -f "$BEST_PT" ]] || { echo "best checkpoint export missing" >&2; exit 66; }

wait_for_gpu0
CUDA_VISIBLE_DEVICES=0 "$PYTHON" tools/acrosswam2/smoke_libero_deployment.py \
  --checkpoint "$BEST_PT" --device cuda:0 --bf16 \
  --output "$POST_DIR/deployment_smoke.json" \
  2>&1 | tee "$POST_DIR/deployment_smoke.log"

wait_for_gpu0
CUDA_VISIBLE_DEVICES=0 "$PYTHON" tools/acrosswam2/evaluate_text_gates.py \
  --config "$RUN_DIR/config.yaml" --checkpoint "$BEST_SAFE" \
  --output "$POST_DIR/text_gate_n128.json" \
  --num-samples 128 --minimum-effective-samples 128 --min-task-families 8 \
  --permutation-seeds 2026,2027,2028 --batch-size 8 --bootstrap-draws 10000 \
  --device cuda:0 \
  2>&1 | tee "$POST_DIR/text_gate_n128.log"

export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="$PYTHON"
export GPU_ID=0 EVAL_GPU_ID=0 NUM_WORKERS=1 EVAL_ACTION_CHUNK_LEN=8
export SAVE_VIDEOS=True SAVE_ONLY_FAILURE_VIDEOS=True
export SERVER_STARTUP_TIMEOUT_SEC=600 WORKER_RESULT_TIMEOUT_SEC=1200 PORT_BASE=6894

wait_for_gpu0
export LIBERO_RUN_GROUP=acrosswam2_e1_mature_gate RUN_TAG=e1_mature_bs128_s0_one_episode
export NUM_TRIALS_PER_TASK=1 MAX_TASKS=1
bash "$SUITE_SCRIPT" "$BEST_PT" libero_spatial 0 \
  2>&1 | tee "$POST_DIR/libero_one_episode.log"

wait_for_gpu0
export LIBERO_RUN_GROUP=acrosswam2_e1_mature_s0 RUN_TAG=e1_mature_bs128_s0_spatial_t10e10_chunk8
export NUM_TRIALS_PER_TASK=10 MAX_TASKS=10
bash "$SUITE_SCRIPT" "$BEST_PT" libero_spatial 0 \
  2>&1 | tee "$POST_DIR/libero_spatial_t10e10.log"

SUMMARY="$ROOT/results/eval_runs/libero/$LIBERO_RUN_GROUP/$RUN_TAG/suites/libero_spatial/summary.json"
[[ -f "$SUMMARY" ]] || { echo "missing closed-loop summary: $SUMMARY" >&2; exit 66; }
cp "$SUMMARY" "$POST_DIR/libero_spatial_summary.json"
echo "[$(date --iso-8601=seconds)] E1 mature postflight complete"
