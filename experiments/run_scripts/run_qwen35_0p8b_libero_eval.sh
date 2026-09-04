#!/usr/bin/env bash
# Official LIBERO 4-suite closed-loop eval for Qwen3.5-0.8B SFT.
#
# Protocol matched to the 98.0% baseline run (20260719_185241_official):
#   suites = libero_10 / object / goal / spatial
#   50 trials/task, seed=0, NUM_WORKERS=1
# Difference vs that serial launcher: suites run in parallel on 4 GPUs
# (same per-suite protocol; only wall-clock changes).
#
# STAR_VLA_PYTHON must be qwen35vla311 (transformers 5.x). LIBERO sim stays
# on envs/libero. Do not point the policy server at openltm.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM

CKPT="${CKPT_PATH:-results/Checkpoints/libero/20260808_205112+libero_qwen35_0p8b_sft/final_model/pytorch_model.pt}"
[ -f "$CKPT" ] || { echo "missing ckpt: $CKPT" >&2; exit 1; }

export LIBERO_HOME="${LIBERO_HOME:-/9950backfile/zhangyafei/LIBERO}"
export LIBERO_CONFIG_PATH="${LIBERO_CONFIG_PATH:-${LIBERO_HOME}/libero}"
export LIBERO_PYTHON="${LIBERO_PYTHON:-/9950backfile/zhangyafei/envs/libero/bin/python}"
export STAR_VLA_PYTHON="${STAR_VLA_PYTHON:-/9950backfile/zhangyafei/envs/qwen35vla311/bin/python}"
export PYTHONPATH="/9950backfile/zhangyafei/LaWAM:${LIBERO_HOME}:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HOME="${HF_HOME:-/9950backfile/zhangyafei/LaWAM/.hf_cache}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/9950backfile/zhangyafei/LaWAM/.triton_cache}"
mkdir -p "$HF_HOME" "$TRITON_CACHE_DIR"
unset LD_LIBRARY_PATH || true

export NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-50}"
export NUM_WORKERS="${NUM_WORKERS:-1}"
export WORKER_RESULT_TIMEOUT_SEC="${WORKER_RESULT_TIMEOUT_SEC:-1200}"
export SERVER_STARTUP_TIMEOUT_SEC="${SERVER_STARTUP_TIMEOUT_SEC:-900}"
export SAVE_VIDEOS="${SAVE_VIDEOS:-False}"
export LIBERO_CKPT_ALIAS="${LIBERO_CKPT_ALIAS:-libero_qwen35_0p8b_sft}"
export LIBERO_RUN_GROUP="${LIBERO_RUN_GROUP:-${LIBERO_CKPT_ALIAS}}"
export RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)_official}"
export OUTPUT_ROOT="${OUTPUT_ROOT:-results/eval_runs/libero}"

# One GPU per suite (server + eval share the card when NUM_WORKERS=1).
GPU_LIST="${GPU_IDS:-0,1,2,3}"
IFS=',' read -r -a GPUS <<< "${GPU_LIST}"
SUITES=(libero_10 libero_object libero_goal libero_spatial)

SUITE_SCRIPT=examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh
RUN_DIR="${OUTPUT_ROOT}/${LIBERO_RUN_GROUP}/${RUN_TAG}"
mkdir -p "${RUN_DIR}/suites" "${RUN_DIR}/logs"

cat > "${RUN_DIR}/run_meta.json" <<EOF
{
  "run_group": "${LIBERO_RUN_GROUP}",
  "run_tag": "${RUN_TAG}",
  "run_dir": "${RUN_DIR}",
  "checkpoint_path": "${CKPT}",
  "checkpoint_alias": "${LIBERO_CKPT_ALIAS}",
  "suites": "${SUITES[*]}",
  "suite_execution_mode": "parallel",
  "num_trials_per_task": ${NUM_TRIALS_PER_TASK},
  "num_workers": ${NUM_WORKERS},
  "worker_result_timeout_sec": ${WORKER_RESULT_TIMEOUT_SEC},
  "server_startup_timeout_sec": ${SERVER_STARTUP_TIMEOUT_SEC},
  "save_videos": $(printf '%s' "${SAVE_VIDEOS}" | tr '[:upper:]' '[:lower:]'),
  "gpu_ids": "${GPU_LIST}",
  "star_vla_python": "${STAR_VLA_PYTHON}",
  "libero_python": "${LIBERO_PYTHON}",
  "baseline_ref": "libero_sft_self/20260719_185241_official (98.0%)"
}
EOF

echo "=== START $(date) ==="
echo "ckpt=$CKPT"
echo "run_dir=$RUN_DIR"
echo "gpus=${GPU_LIST} suites=${SUITES[*]}"

pids=()
for i in "${!SUITES[@]}"; do
  suite="${SUITES[$i]}"
  gpu="${GPUS[$((i % ${#GPUS[@]}))]}"
  log="${RUN_DIR}/logs/${suite}.launcher.log"
  echo "launch suite=$suite gpu=$gpu run_index=$i log=$log"
  (
    export GPU_ID="${gpu}"
    export EVAL_GPU_ID="${gpu}"
    export CUDA_VISIBLE_DEVICES="${gpu}"
    bash "${SUITE_SCRIPT}" "${CKPT}" "${suite}" "${i}"
  ) >"${log}" 2>&1 &
  pids+=("$!")
  sleep 2
done

fail=0
for i in "${!pids[@]}"; do
  pid="${pids[$i]}"
  suite="${SUITES[$i]}"
  if wait "${pid}"; then
    echo "[OK] ${suite} pid=${pid}"
  else
    rc=$?
    echo "[FAIL] ${suite} pid=${pid} exit=${rc}" >&2
    fail=$((fail + 1))
  fi
done

# Aggregate success counts from episodes.jsonl when present.
python3 - <<'PY' "${RUN_DIR}"
import json, sys
from pathlib import Path
run_dir = Path(sys.argv[1])
suites = ["libero_10", "libero_object", "libero_goal", "libero_spatial"]
rows = []
total_ok = total_n = 0
for s in suites:
    p = run_dir / "suites" / s / "episodes.jsonl"
    if not p.exists():
        print(f"{s}: MISSING {p}")
        continue
    ok = n = 0
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        n += 1
        ok += int(bool(rec.get("success", rec.get("is_success", False))))
    rate = (100.0 * ok / n) if n else float("nan")
    rows.append((s, ok, n, rate))
    total_ok += ok
    total_n += n
    print(f"{s}: {ok}/{n} = {rate:.1f}%")
if total_n:
    print(f"AVERAGE: {total_ok}/{total_n} = {100.0*total_ok/total_n:.1f}%")
summary = {
    "suites": [
        {"suite": s, "success": ok, "total": n, "rate": rate}
        for s, ok, n, rate in rows
    ],
    "average": {
        "success": total_ok,
        "total": total_n,
        "rate": (100.0 * total_ok / total_n) if total_n else None,
    },
}
(run_dir / "summary.json").write_text(json.dumps(summary, indent=2))
print(f"wrote {run_dir / 'summary.json'}")
PY

echo "=== DONE fail=${fail} $(date) ==="
exit "${fail}"
