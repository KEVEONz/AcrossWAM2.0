#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
RUN_TAG="${RUN_TAG:-20260913_paired_screen_spatial_t2e5_chunk8}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"

NAMES=(e1 e2d e2r e2w)
GPUS=(0 1 2 3)
CKPTS=(
  "$ROOT/results/acrosswam2/g1_e1_strat_ddp2000+acrosswam2_libero_e0/final_model/pytorch_model.pt"
  "$ROOT/results/acrosswam2/formal_e2d_s0+acrosswam2_libero_e2d_direct_openclip_formal_s0/final_model/pytorch_model.pt"
  "$ROOT/results/acrosswam2/formal_e2r_s0+acrosswam2_libero_e2r_residual_openclip_formal_s0/final_model/pytorch_model.pt"
  "$ROOT/results/acrosswam2/formal_e2w_s0+acrosswam2_libero_e2w_wider_action_formal_s0/final_model/pytorch_model.pt"
)

cd "$ROOT"
export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-$PYTHON}"
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2}"
export TOKENIZERS_PARALLELISM=false
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-5}"
export MAX_TASKS="${MAX_TASKS:-2}"
export NUM_WORKERS=1
export EVAL_ACTION_CHUNK_LEN="${EVAL_ACTION_CHUNK_LEN:-8}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-True}"
export SAVE_ONLY_FAILURE_VIDEOS="${SAVE_ONLY_FAILURE_VIDEOS:-True}"
export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-600}"
export WORKER_RESULT_TIMEOUT_SEC="${WORKER_RESULT_TIMEOUT_SEC:-1200}"

for checkpoint in "${CKPTS[@]}"; do
  [[ -f "$checkpoint" ]] || { echo "missing checkpoint: $checkpoint" >&2; exit 66; }
done

mapfile -t FREE_ROWS < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0,1,2,3)
[[ "${#FREE_ROWS[@]}" -eq 4 ]] || { echo "could not query GPU 0-3" >&2; exit 69; }
for i in "${!FREE_ROWS[@]}"; do
  free="${FREE_ROWS[$i]// /}"
  if (( free < MIN_FREE_MEMORY_MIB )); then
    echo "GPU ${GPUS[$i]} has ${free} MiB free, below ${MIN_FREE_MEMORY_MIB} MiB" >&2
    exit 75
  fi
done

ROOT_OUT="$ROOT/results/eval_runs/libero/acrosswam2_e2_paired_screen/$RUN_TAG"
mkdir -p "$ROOT_OUT/logs"
printf '%s\n' "run_tag=$RUN_TAG" "suite=libero_spatial" "max_tasks=$MAX_TASKS" \
  "trials_per_task=$NUM_TRIALS_PER_TASK" "eval_action_chunk_len=$EVAL_ACTION_CHUNK_LEN" \
  "free_mib=${FREE_ROWS[*]}" > "$ROOT_OUT/protocol.txt"

pids=()
for i in "${!NAMES[@]}"; do
  name="${NAMES[$i]}"
  gpu="${GPUS[$i]}"
  checkpoint="${CKPTS[$i]}"
  (
    export GPU_ID="$gpu" EVAL_GPU_ID="$gpu"
    export LIBERO_RUN_GROUP="acrosswam2_${name}_s0"
    export RUN_TAG="$RUN_TAG"
    export PORT_BASE="$((6494 + i * 100))"
    bash "$SUITE_SCRIPT" "$checkpoint" libero_spatial 0
  ) > "$ROOT_OUT/logs/${name}.launcher.log" 2>&1 &
  pids+=("$!")
  sleep 2
done

fail=0
for i in "${!pids[@]}"; do
  if wait "${pids[$i]}"; then
    echo "[PASS] ${NAMES[$i]}"
  else
    status=$?
    echo "[FAIL] ${NAMES[$i]} status=$status" >&2
    fail=$((fail + 1))
  fi
done
(( fail == 0 )) || exit "$fail"

E1_RUN="$ROOT/results/eval_runs/libero/acrosswam2_e1_s0/$RUN_TAG"
for variant in e2d e2r e2w; do
  "$PYTHON" tools/compare_libero_eval.py \
    --a "$E1_RUN" \
    --b "$ROOT/results/eval_runs/libero/acrosswam2_${variant}_s0/$RUN_TAG" \
    --label-a e1 --label-b "$variant" --suites libero_spatial \
    --output-json "$ROOT_OUT/e1_vs_${variant}.json" \
    > "$ROOT_OUT/e1_vs_${variant}.txt"
done

echo "paired screen complete: $ROOT_OUT"
