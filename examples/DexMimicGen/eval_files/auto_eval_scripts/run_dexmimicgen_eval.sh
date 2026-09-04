#!/usr/bin/env bash
# Launch LaWAM policy server + DexMimicGen PandaDex eval (with optional videos).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "${REPO_ROOT}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"

CKPT="${1:?Usage: $0 <ckpt_path> <env_name> [trials]}"
ENV_NAME="${2:?env: TwoArmBoxCleanup|TwoArmDrawerCleanup|TwoArmLiftTray}"
TRIALS="${3:-10}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-10095}"
GPU_ID="${GPU_ID:-0}"
SAVE_VIDEO="${SAVE_VIDEO:-1}"
LAWAM_PYTHON="${LAWAM_PYTHON:-python}"
DEX_PYTHON="${DEXMIMICGEN_PYTHON:-${LAWAM_PYTHON}}"

OUTPUT_ROOT="${OUTPUT_ROOT:-results/eval_runs/dexmimicgen/${ENV_NAME}}"
mkdir -p "${OUTPUT_ROOT}"

echo "[dex-eval] starting policy server on GPU ${GPU_ID} port ${PORT}"
CUDA_VISIBLE_DEVICES="${GPU_ID}" "${LAWAM_PYTHON}" -m deployment.model_server.server_policy \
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

echo "[dex-eval] waiting for server..."
for _ in $(seq 1 120); do
  if "${LAWAM_PYTHON}" - <<PY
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

VIDEO_FLAG=()
if [[ "${SAVE_VIDEO}" == "1" ]]; then
  VIDEO_FLAG=(--save-video)
fi

export MUJOCO_GL="${MUJOCO_GL:-egl}"
"${DEX_PYTHON}" examples/DexMimicGen/eval_files/eval_dexmimicgen.py \
  --ckpt "${CKPT}" \
  --env "${ENV_NAME}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --trials "${TRIALS}" \
  --seed "${SEED:-0}" \
  --max-steps "${MAX_STEPS:-500}" \
  --output "${OUTPUT_ROOT}/eval_report.json" \
  "${VIDEO_FLAG[@]}"
