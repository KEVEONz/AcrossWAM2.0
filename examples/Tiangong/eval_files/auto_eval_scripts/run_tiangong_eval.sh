#!/usr/bin/env bash
# Launch LaWAM policy server + Tiangong MuJoCo eval for one task.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CKPT="${1:?Usage: $0 <ckpt_path> <task> [trials]}"
TASK="${2:?task: gripper|blocks|weigh}"
TRIALS="${3:-50}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-10095}"
GPU_ID="${GPU_ID:-0}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/eval_runs/tiangong/${TASK}}"
mkdir -p "${OUTPUT_ROOT}"

echo "[tiangong-eval] starting policy server on GPU ${GPU_ID} port ${PORT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" python -m deployment.model_server.server_policy \
  --ckpt_path "${CKPT}" \
  --port "${PORT}" \
  --use_bf16 \
  >"${OUTPUT_ROOT}/server.log" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" || true
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

echo "[tiangong-eval] waiting for server..."
for _ in $(seq 1 120); do
  if python - <<PY
import socket
s=socket.socket(); s.settimeout(0.5)
try:
  s.connect(("${HOST}", int("${PORT}")))
  print("ok")
except Exception:
  raise SystemExit(1)
finally:
  s.close()
PY
  then
    break
  fi
  sleep 2
done

python examples/Tiangong/eval_files/eval_tiangong.py \
  --ckpt "${CKPT}" \
  --task "${TASK}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trials "${TRIALS}" \
  --output "${OUTPUT_ROOT}/eval_report.json"

echo "[tiangong-eval] report -> ${OUTPUT_ROOT}/eval_report.json"
