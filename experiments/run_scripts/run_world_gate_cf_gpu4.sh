#!/usr/bin/env bash
# Paired default-vs-gate-zero LIBERO world-route counterfactual on GPU4.
set -euo pipefail
ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="$ROOT/../envs/qwen35vla311/bin/python"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
RUN_TAG="${RUN_TAG:-20260922_world_gate_cf_libero10_t10e10}"
TASK_SUITE="${TASK_SUITE:-libero_10}"
MAX_TASKS="${MAX_TASKS:-10}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"

cd "$ROOT"
[[ -f logs/language_cf/full_queue.status && "$(cat logs/language_cf/full_queue.status)" == 0 ]] || {
  echo "full language GPU4 queue must finish before world-gate audit" >&2; exit 65;
}
export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-$PYTHON}"
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NUM_WORKERS=1
export EVAL_ACTION_CHUNK_LEN="${EVAL_ACTION_CHUNK_LEN:-8}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-True}" SAVE_ONLY_FAILURE_VIDEOS="${SAVE_ONLY_FAILURE_VIDEOS:-True}"
export ACROSSWAM2_LANGUAGE_ARM=correct
unset ACROSSWAM2_LANGUAGE_MANIFEST

OUT="$ROOT/results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4/$RUN_TAG"
mkdir -p "$OUT/logs"
{
  echo "schema_version=acrosswam2-world-gate-cf/1.0"
  echo "suite=$TASK_SUITE"
  echo "max_tasks=$MAX_TASKS"
  echo "trials_per_task=$NUM_TRIALS_PER_TASK"
  echo "seed=0"
  echo "execution_chunk=$EVAL_ACTION_CHUNK_LEN"
  echo "physical_gpu=4"
  echo "arms=e2d_default,e2d_gatezero,e2r_default,e2r_gatezero"
} > "$OUT/protocol.txt"

for model in e2d e2r; do
  DEPLOY="$ROOT/results/deploy/${model}_mature_gpu567_s0_best"
  CHECKPOINT="$DEPLOY/final_model/pytorch_model.pt"
  EXPORT="$DEPLOY/export_manifest.json"
  [[ -f "$CHECKPOINT" && -f "$EXPORT" ]] || { echo "missing $model validation-best package" >&2; exit 66; }
  [[ "$(jq -r '.status' "$EXPORT")" == PASS ]] || { echo "$model deploy manifest not PASS" >&2; exit 65; }
  EXPECTED_HASH="$(jq -r '.output_sha256' "$EXPORT")"
  [[ "$(sha256sum "$CHECKPOINT" | awk '{print $1}')" == "$EXPECTED_HASH" ]] || {
    echo "$model checkpoint hash mismatch" >&2; exit 74;
  }
  printf '%s_checkpoint=%s\n%s_sha256=%s\n' "$model" "$CHECKPOINT" "$model" "$EXPECTED_HASH" >> "$OUT/protocol.txt"
  for condition in default gatezero; do
    FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 4 | tr -d ' ')"
    [[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB >= MIN_FREE_MEMORY_MIB )) || {
      echo "GPU4 free_mib=${FREE_MIB:-unknown} below $MIN_FREE_MEMORY_MIB" >&2; exit 75;
    }
    GROUP="acrosswam2_world_gate_cf_gpu4_${model}_${condition}"
    SUMMARY="$ROOT/results/eval_runs/libero/$GROUP/$RUN_TAG/suites/$TASK_SUITE/summary.json"
    expected_episodes=$((MAX_TASKS * NUM_TRIALS_PER_TASK))
    if [[ "$condition" == gatezero ]]; then
      export ACROSSWAM2_WORLD_GATE_OVERRIDE=0
      expected_gate=0
    else
      unset ACROSSWAM2_WORLD_GATE_OVERRIDE
      expected_gate=null
    fi
    if [[ -f "$SUMMARY" ]]; then
      [[ "$(jq -r '.total_episodes' "$SUMMARY")" == "$expected_episodes" \
         && "$(jq -r '.checkpoint_path' "$SUMMARY")" == "$CHECKPOINT" \
         && "$(jq -r '.world_gate_override // "null"' "$SUMMARY")" == "$expected_gate" ]] || {
        echo "refusing stale/mismatched $model/$condition summary" >&2; exit 74;
      }
      echo "[SKIP] $model/$condition complete"
      continue
    fi
    export GPU_ID=4 EVAL_GPU_ID=4 LIBERO_RUN_GROUP="$GROUP" RUN_TAG TASK_SUITE MAX_TASKS NUM_TRIALS_PER_TASK
    export PORT_BASE=9094
    echo "[$(date -Is)] START $model/$condition GPU4 free=$FREE_MIB"
    set +e
    env -u LD_LIBRARY_PATH bash "$SUITE_SCRIPT" "$CHECKPOINT" "$TASK_SUITE" 0 \
      > "$OUT/logs/${model}_${condition}.launcher.log" 2>&1
    status=$?
    set -e
    printf '%s\n' "$status" > "$OUT/logs/${model}_${condition}.status"
    (( status == 0 )) || { tail -n 50 "$OUT/logs/${model}_${condition}.launcher.log" >&2; exit "$status"; }
    [[ -f "$SUMMARY" && "$(jq -r '.world_gate_override // "null"' "$SUMMARY")" == "$expected_gate" ]] || {
      echo "missing or incorrect world-gate metadata for $model/$condition" >&2; exit 66;
    }
    echo "[PASS] $model/$condition"
  done
done

"$PYTHON" tools/acrosswam2/summarize_closed_loop.py \
  --run "e2d_default=$ROOT/results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4_e2d_default/$RUN_TAG" \
  --run "e2d_gatezero=$ROOT/results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4_e2d_gatezero/$RUN_TAG" \
  --run "e2r_default=$ROOT/results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4_e2r_default/$RUN_TAG" \
  --run "e2r_gatezero=$ROOT/results/eval_runs/libero/acrosswam2_world_gate_cf_gpu4_e2r_gatezero/$RUN_TAG" \
  --suite "$TASK_SUITE" --bootstrap-draws 10000 --bootstrap-seed 2026 \
  --output "$OUT/paired_summary.json" > "$OUT/paired_summary.log"
printf '0\n' > "$OUT/complete.status"
echo "world gate-zero paired audit complete: $OUT"
