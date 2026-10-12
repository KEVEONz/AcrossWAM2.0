#!/usr/bin/env bash
# Full seed-0 original-goal language sensitivity screen, after both 2-task smokes.
set -euo pipefail
ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
cd "$ROOT"
mkdir -p logs/language_cf
exec 9>logs/language_cf/full_queue.lock
flock -n 9 || { echo "language full queue already running" >&2; exit 73; }
trap 'rc=$?; echo "$rc" > logs/language_cf/full_queue.status' EXIT

for model in e1 e2d; do
  status="logs/language_cf/${model}_t2e1.status"
  smoke="results/eval_runs/libero/acrosswam2_language_cf_gpu4/20260922_language_cf_${model}_libero10_t2e1/paired_summary.json"
  [[ -f "$status" && "$(cat "$status")" == 0 && -f "$smoke" ]] || {
    echo "prerequisite $model small smoke not complete" >&2; exit 65;
  }
  [[ "$(jq -r '.status' "$smoke")" == PASS ]] || {
    echo "prerequisite $model paired smoke failed" >&2; exit 65;
  }
done

export MAX_TASKS=10 NUM_TRIALS_PER_TASK=10 TASK_SUITE=libero_10
export SAVE_VIDEOS=True SAVE_ONLY_FAILURE_VIDEOS=False
export EVAL_ACTION_CHUNK_LEN=8
for model in e1 e2d; do
  export MODEL="$model"
  export RUN_TAG="20260922_language_cf_${model}_libero10_t10e10"
  echo "[$(date -Is)] full language screen start model=$model"
  bash experiments/run_scripts/run_language_cf_gpu4.sh \
    2>&1 | tee -a "logs/language_cf/${model}_t10e10.log"
  [[ -f "results/eval_runs/libero/acrosswam2_language_cf_gpu4/$RUN_TAG/complete.status" ]] || {
    echo "missing paired completion for $model" >&2; exit 66;
  }
  echo "[$(date -Is)] full language screen PASS model=$model"
done
echo "full E1/E2D language queue complete"
