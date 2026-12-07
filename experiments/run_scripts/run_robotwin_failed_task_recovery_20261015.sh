#!/usr/bin/env bash
# Renderer-isolated recovery for the five terminal tasks in the frozen full50
# run. Completed task summaries remain immutable; only failed tasks are opened
# in a new scheduler retry epoch and resumed from their durable journals.
set -euo pipefail

ROOT=/data/models/AcrossWAM2.0
RUN="$ROOT/results/eval_runs/robotwin_full50_randomized/deploy_e1flow_h36_a10040_s0_best__demo_randomized/e1flow_h36_a10040_s0_best_full50"
AUDIT="${AUDIT_DIR:-$ROOT/results/eval_runs/robotwin_full50_randomized/recovery_epoch_20261015}"
PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
STAR_VLA_PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
ROBOTWIN_PYTHON=/data/models/robotwin/envs/robotwin/bin/python
ROBOTWIN_PATH=/data/models/robotwin/RoboTwin_protocol
CKPT=/data/models/AcrossWAM2.0/results/acrosswam2_robotwin/deploy_e1flow_h36_a10040_s0_best/final_model/pytorch_model.pt
GPU_ID="${GPU_ID:-4}"
PORT_BASE="${PORT_BASE:-6790}"
TASKS="move_stapler_pad place_fan place_mouse_pad put_object_cabinet stamp_seal"
LOGDIR="$AUDIT/logs"

mkdir -p "$LOGDIR"
cd "$ROOT"
exec 9>"$AUDIT/queue.lock"
flock -n 9 || { echo "Robotwin recovery queue already running" >&2; exit 73; }
log() { echo "[$(date -Iseconds)] $*" | tee -a "$AUDIT/queue.status"; }
trap 'rc=$?; echo "$rc" > "$AUDIT/exit_code"; log "exit=$rc"' EXIT

if [[ ! -f "$CKPT" || ! -d "$RUN" ]]; then
  echo "missing checkpoint or run directory" >&2
  exit 66
fi

while ! nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits >/dev/null 2>&1; do
  log "WAIT_GPU_DRIVER_OR_GPU${GPU_ID}"
  sleep 30
done
while ! unshare --mount --propagation private true >/dev/null 2>&1; do
  log "WAIT_RENDERER_MOUNT_NAMESPACE_CAPABILITY"
  sleep 30
done
FREE_MIB="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
[[ "$FREE_MIB" =~ ^[0-9]+$ ]] || { echo "invalid GPU memory reading" >&2; exit 69; }
while (( FREE_MIB < 16384 )); do
  log "WAIT_GPU${GPU_ID}_FREE_16G current_mib=${FREE_MIB}"
  sleep 30
  FREE_MIB="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits | tr -d '[:space:]')"
  [[ "$FREE_MIB" =~ ^[0-9]+$ ]] || { log "GPU${GPU_ID}_QUERY_FAILED"; exit 69; }
done

if [[ ! -f "$AUDIT/reopened.json" ]]; then
  log "OPEN_RENDERER_RECOVERY_EPOCH"
  "$PYTHON" tools/acrosswam2/reopen_robotwin_failed_tasks.py \
    --run-dir "$RUN" --audit-dir "$AUDIT" --tasks "$TASKS" --apply
else
  log "REUSE_APPLIED_RECOVERY_EPOCH"
fi

export GPU_IDS="$GPU_ID" NUM_WORKERS=1 ROBOTWIN_RECOVERY_TASKS="$TASKS"
export ROBOTWIN_EVAL_ROOT="$(dirname "$(dirname "$RUN")")"
export OUTPUT_ROOT="$ROBOTWIN_EVAL_ROOT"
export ROBOTWIN_RUN_GROUP=deploy_e1flow_h36_a10040_s0_best__demo_randomized
export ROBOTWIN_RUN_TAG=e1flow_h36_a10040_s0_best_full50
export ROBOTWIN_PATH ROBOTWIN_PYTHON STAR_VLA_PYTHON
export ROBOTWIN_TEST_NUM=50 ROBOTWIN_NUM_SLOTS=1
export ROBOTWIN_RESUME_EPISODES=1 ROBOTWIN_RESUME_INCOMPLETE=1
export ROBOTWIN_REPLAN_STEPS="${ROBOTWIN_REPLAN_STEPS:-12}"
export ROBOTWIN_INSTRUCTION_TYPE="${ROBOTWIN_INSTRUCTION_TYPE:-seen}"
# Keep the raw bridge arguments identical to the original recovery journal.
# Omitting these flags leaves them as ``None`` and strict resume validation
# rejects an otherwise equivalent run (the journal records 0/0).
export ROBOTWIN_ACTION_ENSEMBLE="${ROBOTWIN_ACTION_ENSEMBLE:-0}"
export ROBOTWIN_ACTION_ENSEMBLE_ALPHA="${ROBOTWIN_ACTION_ENSEMBLE_ALPHA:-0}"
# The audited recovery uses SAPIEN's stable raster path; ordinary runs keep
# the upstream RT renderer because the external task code defaults to RT.
export ROBOTWIN_CAMERA_SHADER="${ROBOTWIN_CAMERA_SHADER:-default}"
export ROBOTWIN_ISOLATE_RENDER_DEVICE=1 ROBOTWIN_INFRA_RETRIES=2
# RT camera frames can legitimately take several minutes on a busy A100. The
# bridge still records heartbeats and is killed by the worker only after this
# no-progress window; keep the shorter value available as an override.
export ROBOTWIN_PROGRESS_TIMEOUT_SEC="${ROBOTWIN_PROGRESS_TIMEOUT_SEC:-900}"
export ROBOTWIN_TASK_HEARTBEAT_SEC=30 ROBOTWIN_TASK_LEASE_TIMEOUT_SEC=300
export PORT_BASE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1

log "START_RENDERER_ISOLATED_RECOVERY gpu=${GPU_ID} replan_steps=${ROBOTWIN_REPLAN_STEPS} tasks=${TASKS}"
"$STAR_VLA_PYTHON" examples/Robotwin/eval_files/batched_eval_runner.py \
  --mode worker --ckpt_path "$CKPT" --task_config demo_randomized \
  --run_tag "$ROBOTWIN_RUN_TAG" --worker_index 0 --num_workers 1 \
  > "$LOGDIR/worker.log" 2>&1
log "RECOVERY_WORKER_EXITED"

PLAN_PATH="$(find "$AUDIT" -maxdepth 1 -type f -name 'retry_epoch_*_plan.json' -print | sort -V | tail -1)"
[[ -n "$PLAN_PATH" && -f "$PLAN_PATH" ]] || { echo "missing recovery plan" >&2; exit 67; }
"$PYTHON" - "$PLAN_PATH" <<'PY'
import hashlib, json, pathlib, sys
plan = json.loads(pathlib.Path(sys.argv[1]).read_text())
run = pathlib.Path(plan["run_dir"])
for task, expected in plan["completed_summary_sha256"].items():
    path = run / "tasks" / task / "summary.json"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"completed summary changed during recovery: {task}")
print(f"verified {len(plan['completed_summary_sha256'])} completed summaries")
PY

"$PYTHON" tools/acrosswam2/monitor_robotwin_recovery.py --run-dir "$RUN" \
  > "$AUDIT/recovery_audit.json"
