#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
RUN_TAG="${RUN_TAG:-20260920_mature_gpu567_spatial_t10e10_chunk8}"
TASK_SUITE="${TASK_SUITE:-libero_spatial}"
MAX_TASKS="${MAX_TASKS:-10}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"

NAMES=(e1 e2d e2r e2w)
GPUS=(5 6 7 5)
PORTS=(7594 7694 7794 7894)
DEPLOY_DIRS=(
  "$ROOT/results/deploy/e1_mature_gpu567_s0_best"
  "$ROOT/results/deploy/e2d_mature_gpu567_s0_best"
  "$ROOT/results/deploy/e2r_mature_gpu567_s0_best"
  "$ROOT/results/deploy/e2w_mature_gpu567_s0_best"
)

cd "$ROOT"
export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-$PYTHON}"
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export NUM_WORKERS=1
export EVAL_ACTION_CHUNK_LEN="${EVAL_ACTION_CHUNK_LEN:-8}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-True}"
export SAVE_ONLY_FAILURE_VIDEOS="${SAVE_ONLY_FAILURE_VIDEOS:-True}"
export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-600}"
export WORKER_RESULT_TIMEOUT_SEC="${WORKER_RESULT_TIMEOUT_SEC:-1800}"

ROOT_OUT="$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_paired/$RUN_TAG"
mkdir -p "$ROOT_OUT/logs"

declare -a CKPTS=()
for i in "${!NAMES[@]}"; do
  manifest="${DEPLOY_DIRS[$i]}/export_manifest.json"
  checkpoint="${DEPLOY_DIRS[$i]}/final_model/pytorch_model.pt"
  [[ -f "$manifest" && -f "$checkpoint" ]] || {
    echo "missing validation-best deploy package for ${NAMES[$i]}: ${DEPLOY_DIRS[$i]}" >&2
    exit 66
  }
  [[ "$(jq -r '.status' "$manifest")" == "PASS" ]] || {
    echo "non-PASS deploy manifest: $manifest" >&2
    exit 65
  }
  expected_hash="$(jq -r '.output_sha256' "$manifest")"
  actual_hash="$(sha256sum "$checkpoint" | awk '{print $1}')"
  [[ "$actual_hash" == "$expected_hash" ]] || {
    echo "deploy hash mismatch for ${NAMES[$i]}" >&2
    exit 74
  }
  CKPTS+=("$checkpoint")
done

mapfile -t FREE_ROWS < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5,6,7)
[[ "${#FREE_ROWS[@]}" -eq 3 ]] || { echo "could not query GPU 5-7" >&2; exit 69; }
for i in "${!FREE_ROWS[@]}"; do
  free="${FREE_ROWS[$i]// /}"
  if (( free < MIN_FREE_MEMORY_MIB )); then
    echo "GPU $((i + 5)) has ${free} MiB free, below ${MIN_FREE_MEMORY_MIB} MiB" >&2
    exit 75
  fi
done

{
  printf 'schema_version=acrosswam2-mature-paired-eval/1.0\n'
  printf 'run_tag=%s\n' "$RUN_TAG"
  printf 'task_suite=%s\n' "$TASK_SUITE"
  printf 'max_tasks=%s\n' "$MAX_TASKS"
  printf 'trials_per_task=%s\n' "$NUM_TRIALS_PER_TASK"
  printf 'eval_action_chunk_len=%s\n' "$EVAL_ACTION_CHUNK_LEN"
  printf 'seed=0\n'
  printf 'physical_gpus=5,6,7\n'
  printf 'launch_free_mib=%s\n' "${FREE_ROWS[*]}"
  for i in "${!NAMES[@]}"; do
    printf '%s_checkpoint=%s\n' "${NAMES[$i]}" "${CKPTS[$i]}"
    printf '%s_checkpoint_sha256=%s\n' "${NAMES[$i]}" "$(jq -r '.output_sha256' "${DEPLOY_DIRS[$i]}/export_manifest.json")"
    printf '%s_validation_step=%s\n' "${NAMES[$i]}" "$(jq -r '.step' "${DEPLOY_DIRS[$i]}/export_manifest.json")"
    printf '%s_validation_action_mse=%s\n' "${NAMES[$i]}" "$(jq -r '.metric' "${DEPLOY_DIRS[$i]}/export_manifest.json")"
  done
} > "$ROOT_OUT/protocol.txt"

arm_summary() {
  local name="$1"
  printf '%s/results/eval_runs/libero/acrosswam2_mature_gpu567_%s_s0/%s/suites/%s/summary.json' \
    "$ROOT" "$name" "$RUN_TAG" "$TASK_SUITE"
}

run_arm() {
  local index="$1" name gpu port checkpoint summary expected_episodes
  name="${NAMES[$index]}"
  gpu="${GPUS[$index]}"
  port="${PORTS[$index]}"
  checkpoint="${CKPTS[$index]}"
  summary="$(arm_summary "$name")"
  expected_episodes=$((MAX_TASKS * NUM_TRIALS_PER_TASK))
  if [[ -f "$summary" ]] \
      && [[ "$(jq -r '.total_episodes // -1' "$summary")" == "$expected_episodes" ]] \
      && [[ "$(jq -r '.checkpoint_path // empty' "$summary")" == "$checkpoint" ]]; then
    echo "[SKIP] ${name}: complete matching summary exists"
    printf '0\n' > "$ROOT_OUT/logs/${name}.status"
    return 0
  fi
  if [[ -f "$summary" ]]; then
    echo "refusing stale/mismatched summary for ${name}: $summary" >&2
    return 74
  fi
  echo "[$(date --iso-8601=seconds)] starting ${name} on physical GPU ${gpu}"
  set +e
  (
    export GPU_ID="$gpu" EVAL_GPU_ID="$gpu"
    export LIBERO_RUN_GROUP="acrosswam2_mature_gpu567_${name}_s0"
    export RUN_TAG TASK_SUITE MAX_TASKS NUM_TRIALS_PER_TASK
    export PORT_BASE="$port"
    bash "$SUITE_SCRIPT" "$checkpoint" "$TASK_SUITE" 0
  ) > "$ROOT_OUT/logs/${name}.launcher.log" 2>&1
  status=$?
  set -e
  printf '%s\n' "$status" > "$ROOT_OUT/logs/${name}.status"
  if (( status != 0 )); then
    echo "[FAIL] ${name} status=${status}" >&2
    return "$status"
  fi
  [[ -f "$summary" ]] || { echo "missing summary after ${name}: $summary" >&2; return 66; }
  [[ "$(jq -r '.total_episodes // -1' "$summary")" == "$expected_episodes" ]] || {
    echo "incomplete episode count for ${name}" >&2
    return 65
  }
  echo "[PASS] ${name}"
}

# Wave 1 uses all authorized cards. E2W runs in wave 2 on GPU5 so no card is oversubscribed.
pids=()
for index in 0 1 2; do
  run_arm "$index" &
  pids+=("$!")
  sleep 2
done
fail=0
for pid in "${pids[@]}"; do
  wait "$pid" || fail=$((fail + 1))
done
(( fail == 0 )) || { echo "wave 1 failed (${fail} arms); E2W not launched" >&2; exit "$fail"; }
run_arm 3

E1_RUN="$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_e1_s0/$RUN_TAG"
for variant in e2d e2r e2w; do
  "$PYTHON" tools/compare_libero_eval.py \
    --a "$E1_RUN" \
    --b "$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_${variant}_s0/$RUN_TAG" \
    --label-a e1 --label-b "$variant" --suites "$TASK_SUITE" \
    --output-json "$ROOT_OUT/e1_vs_${variant}.json" \
    > "$ROOT_OUT/e1_vs_${variant}.txt"
done
"$PYTHON" tools/acrosswam2/summarize_closed_loop.py \
  --run "e1=$E1_RUN" \
  --run "e2d=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_e2d_s0/$RUN_TAG" \
  --run "e2r=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_e2r_s0/$RUN_TAG" \
  --run "e2w=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu567_e2w_s0/$RUN_TAG" \
  --suite "$TASK_SUITE" --bootstrap-draws 10000 --bootstrap-seed 2026 \
  --output "$ROOT_OUT/paired_summary.json" \
  > "$ROOT_OUT/paired_summary.log"
printf '0\n' > "$ROOT_OUT/complete.status"
echo "mature paired evaluation complete: $ROOT_OUT"
