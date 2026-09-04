#!/usr/bin/env bash
# Step1: visualize official LIBERO / RoboTwin SFT release on real sim dataset videos.
set -euo pipefail
REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

export PATH="/public/duyinglong/miniconda3/envs/openltm/bin:${PATH}"
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE=offline
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${REPO_ROOT}/dataset/.hf_cache"
export MUJOCO_GL="${MUJOCO_GL:-egl}"

BENCH="${1:?Usage: $0 <libero|robotwin> [gpu_id] [port]}"
GPU_ID="${2:-0}"
PORT="${3:-10096}"

case "${BENCH}" in
  libero)
    CKPT="results/Checkpoints/libero/lawam_libero_sft_release/final_model/pytorch_model.pt"
    OUT="results/eval_runs/libero"
    ;;
  robotwin)
    CKPT="results/Checkpoints/robotwin/lawam_robotwin_sft_release/final_model/pytorch_model.pt"
    OUT="results/eval_runs/robotwin"
    ;;
  *)
    echo "Unknown bench: ${BENCH}" >&2
    exit 1
    ;;
esac

mkdir -p "${OUT}"
echo "[release-viz] bench=${BENCH} gpu=${GPU_ID} port=${PORT}"
echo "[release-viz] ckpt=${CKPT}"

# Avoid killing unrelated processes: only free this port if we own it.
if ss -ltn | grep -q ":${PORT} "; then
  echo "[release-viz] port ${PORT} busy; please pick another" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES="${GPU_ID}" python -m deployment.model_server.server_policy \
  --ckpt_path "${CKPT}" \
  --port "${PORT}" \
  --use_bf16 \
  >"${OUT}/server_release_viz.log" 2>&1 &
SERVER_PID=$!

cleanup() {
  kill "${SERVER_PID}" 2>/dev/null || true
  wait "${SERVER_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "[release-viz] waiting for server pid=${SERVER_PID}"
for i in $(seq 1 120); do
  if python - <<PY
import socket
s=socket.socket(); s.settimeout(0.5)
try:
  s.connect(("127.0.0.1", int("${PORT}")))
except Exception:
  raise SystemExit(1)
finally:
  s.close()
PY
  then
    echo "[release-viz] server ready (${i})"
    break
  fi
  if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
    echo "[release-viz] server died; see ${OUT}/server_release_viz.log" >&2
    exit 1
  fi
  sleep 3
done

python examples/visualize_release_sft.py \
  --bench "${BENCH}" \
  --port "${PORT}" \
  --episodes 0 1 2 \
  --max-steps 40 \
  | tee "${OUT}/release_viz.log"

echo "[release-viz] done -> ${OUT}/videos/"
