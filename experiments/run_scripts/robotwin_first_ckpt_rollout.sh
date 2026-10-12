#!/usr/bin/env bash
# Wait for the first formal RoboTwin E1 checkpoint (step 2500), export the
# validation-best deploy package, and run the isolated single-task rollout on it.
set -euo pipefail
ROOT=/data/models/AcrossWAM2.0
RUN="$ROOT/results/acrosswam2_robotwin/robotwin_e1_a10040_s0+acrosswam2_robotwin_e1_a10040_s0"
STEP=${STEP:-2500}
OUT="$ROOT/results/acrosswam2_robotwin/deploy_e1_a10040_s0_step${STEP}"
EVAL_ROOT="$ROOT/results/eval_runs/robotwin_deploy_e1_step${STEP}"
SERVER_GPU=${SERVER_GPU:-7}
MIN_FREE_MIB=${MIN_FREE_MIB:-12000}
PY=/root/miniforge3/envs/acrosswam2/bin/python
cd "$ROOT"
mkdir -p "$EVAL_ROOT"
STATUS="$EVAL_ROOT/status.txt"
log() { echo "[$(date -Iseconds)] $*" | tee -a "$STATUS"; }

log "waiting for $RUN/checkpoints/steps_${STEP}/checkpoint_complete.json"
until [[ -f "$RUN/checkpoints/steps_${STEP}/checkpoint_complete.json" ]]; do sleep 300; done
log "checkpoint complete; exporting validation-best deploy package"
"$PY" tools/acrosswam2/export_best_deploy.py --run-dir "$RUN" --out-dir "$OUT" --overwrite >> "$STATUS" 2>&1

gpu_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$SERVER_GPU" | tr -d ' '; }
if (( $(gpu_free) < MIN_FREE_MIB )); then
  log "GPU$SERVER_GPU free=$(gpu_free)MiB < ${MIN_FREE_MIB}; waiting for memory (training shares this GPU)"
  until (( $(gpu_free) >= MIN_FREE_MIB )); do sleep 300; done
fi
log "admitted GPU$SERVER_GPU free=$(gpu_free)MiB"
CK="$OUT/final_model/pytorch_model.pt"
CUDA_VISIBLE_DEVICES=$SERVER_GPU HF_HOME="$ROOT/.hf_home" "$PY" -m deployment.model_server.server_policy \
  --ckpt_path "$CK" --port 6695 --use_bf16 --idle_timeout 3600 > "$EVAL_ROOT/server.log" 2>&1 &
server_pid=$!
trap 'kill $server_pid 2>/dev/null || true' EXIT
for _ in $(seq 1 120); do (echo > /dev/tcp/127.0.0.1/6695) 2>/dev/null && break; sleep 5; done
log "server ready (pid $server_pid); running isolated rollout"
set +e
CK="$CK" PORT=6695 CKPT_SETTING="wam2_robotwin_e1_step${STEP}" ROBOTWIN_EVAL_ROOT="$EVAL_ROOT" \
  unshare --mount --propagation private /data/models/robotwin/tools/run_robotwin_bridge_isolated.sh > "$EVAL_ROOT/bridge.log" 2>&1
code=$?
set -e
log "bridge exit=$code"
find "$EVAL_ROOT" -name _result.txt -exec tail -3 {} \; >> "$STATUS"
exit $code
