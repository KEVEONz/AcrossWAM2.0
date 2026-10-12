#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
SPATIAL_STATUS="$ROOT/logs/gpu567/mature_paired_eval.status"
POLL_SECONDS="${POLL_SECONDS:-60}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
started="$(date +%s)"

cd "$ROOT"
while [[ ! -f "$SPATIAL_STATUS" ]]; do
  if (( $(date +%s) - started >= MAX_WAIT_SECONDS )); then
    echo "timed out waiting for mature spatial evaluation: $SPATIAL_STATUS" >&2
    exit 75
  fi
  echo "[$(date --iso-8601=seconds)] waiting for mature spatial paired evaluation"
  sleep "$POLL_SECONDS"
done

spatial_status="$(tr -d '[:space:]' < "$SPATIAL_STATUS")"
if [[ "$spatial_status" != "0" ]]; then
  echo "spatial paired evaluation failed with status=$spatial_status; non-saturated queue refused" >&2
  exit 70
fi

export TASK_SUITE=libero_10
export RUN_TAG="${RUN_TAG:-20260920_mature_gpu567_libero10_t10e10_chunk8}"
export MAX_TASKS="${MAX_TASKS:-10}"
export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-10}"
export EVAL_ACTION_CHUNK_LEN="${EVAL_ACTION_CHUNK_LEN:-8}"

exec bash experiments/run_scripts/run_e2_mature_gpu567_paired_eval.sh
