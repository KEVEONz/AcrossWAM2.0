#!/usr/bin/env bash
# Export validation-best seed-0/1/2 policies and run exact paired LIBERO-10 on GPU4.
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="$ROOT/../envs/qwen35vla311/bin/python"
SUITE_SCRIPT="$ROOT/examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh"
SEED="${SEED:-1}"
MODE="${MODE:-auto}" # export | eval | auto
RUN_TAG="${RUN_TAG:-mature_gpu567_s${SEED}_libero10_t10e10_chunk8_gpu4}"
TASK_SUITE=libero_10
MAX_TASKS=10
NUM_TRIALS_PER_TASK=10
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-12288}"
[[ "$SEED" =~ ^[012]$ ]] || { echo "SEED must be 0, 1 or 2" >&2; exit 64; }
[[ "$MODE" == export || "$MODE" == eval || "$MODE" == auto ]] || {
  echo "MODE must be export, eval or auto" >&2; exit 64;
}

cd "$ROOT"
mkdir -p logs/gpu4_multiseed
exec 9>"logs/gpu4_multiseed/seed${SEED}_postflight.lock"
flock -n 9 || { echo "seed${SEED} postflight already running" >&2; exit 73; }
trap 'rc=$?; echo "$rc" > "logs/gpu4_multiseed/seed${SEED}_postflight.status"' EXIT

MANIFEST="manifests/e2_mature_gpu567_s${SEED}_queue.json"
[[ -f "$MANIFEST" && "$(jq -r '.seed' "$MANIFEST")" == "$SEED" ]] || {
  echo "missing or incorrect seed manifest" >&2; exit 66;
}
OUT="$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_seed${SEED}_paired/$RUN_TAG"
mkdir -p "$OUT/logs"
{
  echo "schema_version=acrosswam2-mature-multiseed-postflight/1.0"
  echo "training_seed=$SEED"
  echo "simulator_seed=0"
  echo "suite=$TASK_SUITE"
  echo "max_tasks=$MAX_TASKS"
  echo "trials_per_task=$NUM_TRIALS_PER_TASK"
  echo "execution_chunk=8"
  echo "training_gpus=5,6,7"
  echo "eval_gpu=4"
  echo "seed_manifest_sha256=$(sha256sum "$MANIFEST" | awk '{print $1}')"
} > "$OUT/protocol.txt"

declare -A CKPTS=()
for arm in e1 e2d e2r e2w; do
  run_id="$(jq -r --arg arm "$arm" '.configs[$arm].run_id' "$MANIFEST")"
  RUN_DIR="$ROOT/results/acrosswam2/${arm}_mature_gpu567_s${SEED}+${run_id}"
  DEPLOY="$ROOT/results/deploy/${arm}_mature_gpu567_s${SEED}_best"
  [[ -f "$RUN_DIR/checkpoints/final_step_25000/checkpoint_complete.json" \
     && -f "$RUN_DIR/checkpoints/best_checkpoint.json" ]] || {
    echo "seed${SEED} $arm training/checkpoint incomplete: $RUN_DIR" >&2; exit 65;
  }
  if [[ "$MODE" == export || "$MODE" == auto ]]; then
    "$PYTHON" tools/acrosswam2/export_best_deploy.py --run-dir "$RUN_DIR" --out-dir "$DEPLOY" \
      > "$OUT/logs/${arm}_export.log"
  fi
  EXPORT="$DEPLOY/export_manifest.json"
  CKPT="$DEPLOY/final_model/pytorch_model.pt"
  [[ -f "$EXPORT" && -f "$CKPT" && "$(jq -r '.status' "$EXPORT")" == PASS ]] || {
    echo "missing validation-best deploy package: $arm seed${SEED}" >&2; exit 66;
  }
  EXPECTED_HASH="$(jq -r '.output_sha256' "$EXPORT")"
  [[ "$(sha256sum "$CKPT" | awk '{print $1}')" == "$EXPECTED_HASH" ]] || {
    echo "deploy SHA-256 mismatch for $arm seed${SEED}" >&2; exit 74;
  }
  [[ "$(jq -r '.run_dir' "$EXPORT")" == "$RUN_DIR" ]] || {
    echo "deploy package sourced from another run: $arm seed${SEED}" >&2; exit 74;
  }
  CKPTS[$arm]="$CKPT"
  printf '%s_checkpoint=%s\n%s_sha256=%s\n%s_best_step=%s\n%s_best_action_mse=%s\n' \
    "$arm" "$CKPT" "$arm" "$EXPECTED_HASH" "$arm" "$(jq -r '.step' "$EXPORT")" \
    "$arm" "$(jq -r '.metric' "$EXPORT")" >> "$OUT/protocol.txt"
done

if [[ "$MODE" == export ]]; then
  echo "seed${SEED} validation-best packages exported; evaluation not requested"
  exit 0
fi

export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-$PYTHON}"
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib-acrosswam2}"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NUM_WORKERS=1
export EVAL_ACTION_CHUNK_LEN=8 SAVE_VIDEOS=True SAVE_ONLY_FAILURE_VIDEOS=True
export ACROSSWAM2_LANGUAGE_ARM=correct
unset ACROSSWAM2_LANGUAGE_MANIFEST ACROSSWAM2_WORLD_GATE_OVERRIDE

for arm in e1 e2d e2r e2w; do
  FREE_MIB="$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 4 | tr -d ' ')"
  [[ "$FREE_MIB" =~ ^[0-9]+$ ]] && (( FREE_MIB >= MIN_FREE_MEMORY_MIB )) || {
    echo "GPU4 free_mib=${FREE_MIB:-unknown} below gate $MIN_FREE_MEMORY_MIB" >&2; exit 75;
  }
  GROUP="acrosswam2_mature_gpu4_${arm}_s${SEED}"
  SUMMARY="$ROOT/results/eval_runs/libero/$GROUP/$RUN_TAG/suites/$TASK_SUITE/summary.json"
  if [[ -f "$SUMMARY" ]]; then
    [[ "$(jq -r '.total_episodes' "$SUMMARY")" == 100 \
       && "$(jq -r '.checkpoint_path' "$SUMMARY")" == "${CKPTS[$arm]}" \
       && "$(jq -r '.language_arm' "$SUMMARY")" == correct \
       && "$(jq -r '.world_gate_override // "null"' "$SUMMARY")" == null ]] || {
      echo "refusing stale/mismatched summary for seed${SEED}/$arm" >&2; exit 74;
    }
    echo "[SKIP] seed${SEED}/$arm complete"
    continue
  fi
  export GPU_ID=4 EVAL_GPU_ID=4 LIBERO_RUN_GROUP="$GROUP" RUN_TAG TASK_SUITE MAX_TASKS NUM_TRIALS_PER_TASK
  export PORT_BASE=9494
  echo "[$(date -Is)] START seed${SEED}/$arm GPU4 free=$FREE_MIB"
  set +e
  env -u LD_LIBRARY_PATH bash "$SUITE_SCRIPT" "${CKPTS[$arm]}" "$TASK_SUITE" 0 \
    > "$OUT/logs/${arm}.launcher.log" 2>&1
  status=$?
  set -e
  echo "$status" > "$OUT/logs/${arm}.status"
  (( status == 0 )) || { tail -n 50 "$OUT/logs/${arm}.launcher.log" >&2; exit "$status"; }
  [[ -f "$SUMMARY" ]] || { echo "missing summary for seed${SEED}/$arm" >&2; exit 66; }
done

"$PYTHON" tools/acrosswam2/summarize_closed_loop.py \
  --run "e1=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_e1_s${SEED}/$RUN_TAG" \
  --run "e2d=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_e2d_s${SEED}/$RUN_TAG" \
  --run "e2r=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_e2r_s${SEED}/$RUN_TAG" \
  --run "e2w=$ROOT/results/eval_runs/libero/acrosswam2_mature_gpu4_e2w_s${SEED}/$RUN_TAG" \
  --suite "$TASK_SUITE" --bootstrap-draws 10000 --bootstrap-seed 2026 \
  --output "$OUT/paired_summary.json" > "$OUT/paired_summary.log"
echo 0 > "$OUT/complete.status"
echo "seed${SEED} mature paired postflight complete: $OUT"
