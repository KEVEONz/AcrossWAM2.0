#!/usr/bin/env bash
# Wait for the running E1 50x10 eval to exit, train E1-Flow h36 on 8 GPUs, export the
# validation-best deploy package, then run the same 50-task x 10-episode randomized eval.
set -euo pipefail
ROOT=/data/models/AcrossWAM2.0
cd "$ROOT"
PY=/root/miniforge3/envs/acrosswam2/bin/python
RUN="$ROOT/results/acrosswam2_robotwin/robotwin_e1flow_h36_a10040_s0+acrosswam2_robotwin_e1flow_h36_a10040_s0"
OUT="$ROOT/results/acrosswam2_robotwin/deploy_e1flow_h36_a10040_s0_best"
STATUS="$ROOT/logs/local_a100/robotwin_e1flow_chain.status"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$STATUS"; }

log "waiting for E1 eval runner to exit"
while pgrep -f "batched_eval_runner.py --mode master" >/dev/null; do sleep 120; done
log "E1 eval finished; starting E1-Flow h36 formal training"
bash experiments/run_scripts/run_local_a100_schedule.sh robotwin_e1flow_formal_8gpu \
  > logs/local_a100/robotwin_e1flow_formal_8gpu.log 2>&1
[[ -f "$RUN/checkpoints/final_step_25000/checkpoint_complete.json" ]] || { log "training did not complete"; exit 2; }
log "training complete; exporting validation-best deploy package"
"$PY" tools/acrosswam2/export_best_deploy.py --run-dir "$RUN" --out-dir "$OUT" --overwrite >> "$STATUS" 2>&1
log "starting 50-task x 10-episode randomized eval"
CK="$OUT/final_model/pytorch_model.pt" ROBOTWIN_TEST_NUM=10 RUN_TAG=e1flow_h36_a10040_s0_best_n10 \
  ROBOTWIN_EVAL_ROOT="$ROOT/results/eval_runs/robotwin_full50_randomized_n10" \
  experiments/run_scripts/robotwin_full50_eval.sh > logs/local_a100/robotwin_full50_e1flow_n10.log 2>&1
log "eval exit=$?"
