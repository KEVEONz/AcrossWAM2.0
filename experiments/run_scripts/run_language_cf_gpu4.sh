#!/usr/bin/env bash
# Paired correct/shuffled/zero LIBERO language counterfactuals on physical GPU 4.
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
MODEL="${MODEL:-e1}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
MAX_TASKS="${MAX_TASKS:-2}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-1}"
RUN_TAG="${RUN_TAG:-20260922_language_cf_${MODEL}_${TASK_SUITE}_t${MAX_TASKS}e${NUM_TRIALS_PER_TASK}}"
GPU_ID=4
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"
PORT_BASE="${PORT_BASE:-8094}"

case "$MODEL" in
  e1|e2d|e2r) ;;
  *) echo "unsupported MODEL=$MODEL" >&2; exit 64 ;;
esac
case "$TASK_SUITE:$MAX_TASKS" in
  libero_10:2) MANIFEST="$ROOT/manifests/libero10_t2_language_counterfactual_v1.json" ;;
  libero_10:10) MANIFEST="$ROOT/manifests/libero10_language_counterfactual_v1.json" ;;
  *) echo "no frozen language manifest for $TASK_SUITE / $MAX_TASKS tasks" >&2; exit 64 ;;
esac
[[ -f "$MANIFEST" ]] || { echo "missing language manifest: $MANIFEST" >&2; exit 66; }

DEPLOY="$ROOT/results/deploy/${MODEL}_mature_gpu567_s0_best"
CHECKPOINT="$DEPLOY/final_model/pytorch_model.pt"
EXPORT="$DEPLOY/export_manifest.json"
[[ -f "$CHECKPOINT" && -f "$EXPORT" ]] || { echo "missing validation-best deploy package" >&2; exit 66; }
[[ "$(jq -r '.status' "$EXPORT")" == PASS ]] || { echo "deploy manifest not PASS" >&2; exit 65; }
EXPECTED_HASH="$(jq -r '.output_sha256' "$EXPORT")"
[[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_HASH" ]] || {
  echo "checkpoint SHA-256 mismatch" >&2; exit 74;
}

FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$GPU_ID" | tr -d ' ')"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB >= MIN_FREE_MEMORY_MIB )) || {
  echo "GPU4 has only ${FREE_MIB:-unknown} MiB free; gate=${MIN_FREE_MEMORY_MIB}" >&2; exit 75;
}

cd "$ROOT"
export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-$PYTHON}"
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NUM_WORKERS=1
export EVAL_ACTION_CHUNK_LEN="${EVAL_ACTION_CHUNK_LEN:-8}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-False}"
export SAVE_ONLY_FAILURE_VIDEOS="${SAVE_ONLY_FAILURE_VIDEOS:-False}"
export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-600}"
export WORKER_RESULT_TIMEOUT_SEC="${WORKER_RESULT_TIMEOUT_SEC:-1800}"

OUT="$ROOT/results/eval_runs/libero/acrosswam2_language_cf_gpu4/$RUN_TAG"
mkdir -p "$OUT/logs"
MANIFEST_HASH="$(sha256sum "$MANIFEST" | awk '{print $1}')"
cat > "$OUT/protocol.txt" <<EOF
schema_version=acrosswam2-language-cf/1.0
model=$MODEL
suite=$TASK_SUITE
max_tasks=$MAX_TASKS
trials_per_task=$NUM_TRIALS_PER_TASK
simulator_seed=0
execution_chunk=$EVAL_ACTION_CHUNK_LEN
physical_gpu=4
launch_free_mib=$FREE_MIB
checkpoint=$CHECKPOINT
checkpoint_sha256=$EXPECTED_HASH
language_manifest=$MANIFEST
language_manifest_sha256=$MANIFEST_HASH
arms=correct,shuffled,zero
EOF

for index in 0 1 2; do
  arm=(correct shuffled zero)
  arm="${arm[$index]}"
  group="acrosswam2_language_cf_gpu4_${MODEL}_${arm}"
  summary="$ROOT/results/eval_runs/libero/$group/$RUN_TAG/suites/$TASK_SUITE/summary.json"
  expected_episodes=$((MAX_TASKS * NUM_TRIALS_PER_TASK))
  if [[ -f "$summary" ]]; then
    if [[ "$(jq -r '.total_episodes' "$summary")" == "$expected_episodes" \
       && "$(jq -r '.checkpoint_path' "$summary")" == "$CHECKPOINT" \
       && "$(jq -r '.language_arm' "$summary")" == "$arm" \
       && "$(jq -r '.language_manifest_sha256' "$summary")" == "$MANIFEST_HASH" ]]; then
      echo "[SKIP] complete matching $arm result"
      continue
    fi
    echo "refusing mismatched existing $arm summary" >&2; exit 74
  fi
  export GPU_ID EVAL_GPU_ID="$GPU_ID" LIBERO_RUN_GROUP="$group" RUN_TAG TASK_SUITE MAX_TASKS NUM_TRIALS_PER_TASK
  export ACROSSWAM2_LANGUAGE_ARM="$arm" ACROSSWAM2_LANGUAGE_MANIFEST="$MANIFEST"
  export PORT_BASE=$((8094 + index * 100))
  echo "[$(date -Is)] starting $MODEL/$arm on GPU4"
  set +e
  env -u LD_LIBRARY_PATH bash "$SUITE_SCRIPT" "$CHECKPOINT" "$TASK_SUITE" 0 \
    > "$OUT/logs/$arm.launcher.log" 2>&1
  status=$?
  set -e
  printf '%s\n' "$status" > "$OUT/logs/$arm.status"
  (( status == 0 )) || { tail -n 50 "$OUT/logs/$arm.launcher.log" >&2; exit "$status"; }
  [[ -f "$summary" ]] || { echo "missing summary for $arm" >&2; exit 66; }
  echo "[PASS] $MODEL/$arm"
done

"$PYTHON" tools/acrosswam2/summarize_closed_loop.py \
  --run "correct=$ROOT/results/eval_runs/libero/acrosswam2_language_cf_gpu4_${MODEL}_correct/$RUN_TAG" \
  --run "shuffled=$ROOT/results/eval_runs/libero/acrosswam2_language_cf_gpu4_${MODEL}_shuffled/$RUN_TAG" \
  --run "zero=$ROOT/results/eval_runs/libero/acrosswam2_language_cf_gpu4_${MODEL}_zero/$RUN_TAG" \
  --suite "$TASK_SUITE" --bootstrap-draws 10000 --bootstrap-seed 2026 \
  --output "$OUT/paired_summary.json" > "$OUT/paired_summary.log"
printf '0\n' > "$OUT/complete.status"
echo "language counterfactual paired evaluation complete: $OUT"
