#!/usr/bin/env bash
# Continue VAM2 adaptation with the exact instruction attached to each clip.
# This queue never opens the E3 policy path unless the unchanged teacher gate
# passes; a failed gate is recorded as a quality hold.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
VAM_PYTHON=/root/AcrossVAM2.0/.venv/bin/python
DATA=/data/models/vam2-data-2/robotwin_adapt_20261012
PROMPTS="$DATA/robotwin_clip_prompts.json"
CONTEXTS="$DATA/text_contexts_clip.safetensors"
RUN=/data/models/vam2-data-2/training_runs/vam2_robotwin_conditioned_prompt_aligned_20261015
LOGDIR="$ROOT/logs/local_a100/vam2_conditioned_prompt_aligned_20261015"
GPU_ID="${GPU_ID:-6}"
MAX_STEPS="${MAX_STEPS:-2000}"
LEARNING_RATE="${VAM2_LEARNING_RATE:-5e-5}"
CONTEXT_BATCH_SIZE="${VAM2_CONTEXT_BATCH_SIZE:-16}"
REQUIRE_GPU_IDLE="${VAM2_REQUIRE_GPU_IDLE:-1}"

mkdir -p "$LOGDIR"
cd "$ROOT"
exec 9>"$LOGDIR/queue.lock"
flock -n 9 || { echo "prompt-aligned VAM2 queue already running" >&2; exit 73; }
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOGDIR/queue.status"; }
trap 'rc=$?; echo "$rc" > "$LOGDIR/exit_code"; log "exit=$rc"' EXIT

wait_for_gpu() {
  local free pids
  while true; do
    if free="$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')" \
      && [[ "$free" =~ ^[0-9]+$ ]] && (( free >= 16384 )); then
      pids="$(nvidia-smi -i "$GPU_ID" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null | tr -d '[:space:]')"
      if [[ "$REQUIRE_GPU_IDLE" != "1" || -z "$pids" ]]; then
        log "GPU${GPU_ID}_READY free_mib=${free} compute_pids=${pids:-none}"
        return
      fi
      log "WAIT_GPU${GPU_ID}_COMPUTE_PROCESSES pids=${pids} free_mib=${free}"
    else
      log "WAIT_GPU${GPU_ID}_FREE_16G"
    fi
    sleep 30
  done
}

wait_for_gpu

"$PYTHON" tools/acrosswam2/prepare_robotwin_vam2_text_prompts.py \
  --index "$DATA/index.jsonl" --output "$PROMPTS"
if [[ ! -f "$CONTEXTS" ]]; then
  log "CACHE_PER_CLIP_UMT5_CONTEXTS"
  "$VAM_PYTHON" tools/acrosswam2/cache_vam2_text_contexts_batched.py \
    --wan-code /data/models/acrossvam2/code/Wan2.2 \
    --checkpoint-dir /data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B \
    --prompts "$PROMPTS" --output "$CONTEXTS" --device cuda:0 \
    --batch-size "$CONTEXT_BATCH_SIZE" \
    > "$LOGDIR/context_cache.log" 2>&1
fi
"$PYTHON" tools/acrosswam2/prepare_robotwin_vam2_text_prompts.py \
  --index "$DATA/index.jsonl" --output "$PROMPTS" --validate-contexts "$CONTEXTS" \
  > "$LOGDIR/context_verify.json"

if [[ ! -f "$RUN/checkpoints/step-$(printf '%08d' "$MAX_STEPS")/adapter/adapter_model.safetensors" ]]; then
  log "START_PROMPT_ALIGNED_CONDITIONED_TRAINING steps=$MAX_STEPS learning_rate=$LEARNING_RATE"
  "$VAM_PYTHON" tools/acrosswam2/train_vam2_robotwin_conditioned_lowmem.py \
    --wan-code /data/models/acrossvam2/code/Wan2.2 \
    --checkpoint-dir /data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B \
    --latent-index "$DATA/index.jsonl" --text-contexts "$CONTEXTS" \
    --context-key-field clip_id --output "$RUN" --run-class engineering \
    --init-adapter /data/models/vam2-data-2/training_runs/vam2_wan22_5b_s1_flowfix_20260923/checkpoints/step-00010000/adapter \
    --max-steps "$MAX_STEPS" --save-every 200 --log-every 10 --grad-accum 2 \
    --batch-size 1 --workers 2 --learning-rate "$LEARNING_RATE" --lora-rank 8 \
    --sigma-shift 5.0 --seed 20261015 --resume auto \
    > "$LOGDIR/training.log" 2>&1
else
  log "REUSE_COMPLETE_PROMPT_ALIGNED_TRAINING steps=$MAX_STEPS"
fi

log "START_UNCHANGED_TEACHER_GATE"
if ! "$PYTHON" tools/acrosswam2/vam2_teacher_gate_robotwin.py \
  --gpu "$GPU_ID" --tag robotwin_conditioned_prompt_aligned_step${MAX_STEPS}_20261015 \
  --release-run "$RUN" --release-step "step-$(printf '%08d' "$MAX_STEPS")" --skip-structure \
  > "$LOGDIR/teacher_gate.log" 2>&1; then
  if "$PYTHON" - "$ROOT/results/vam2_teacher_gate_robotwin_conditioned_prompt_aligned_step${MAX_STEPS}_20261015/teacher_gate.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
raise SystemExit(0 if path.exists() and json.loads(path.read_text()).get("status") == "FAIL" else 1)
PY
  then
    log "QUALITY_HOLD_TEACHER_GATE; E3_POLICY_TRAINING_REMAINS_DISABLED"
    exit 2
  fi
  log "INFRASTRUCTURE_HOLD_TEACHER_GATE; NO_QUALITY_CONCLUSION"
  exit 4
fi

log "START_HELD_OUT_FEATURE_GATE"
if ! "$PYTHON" tools/acrosswam2/vam2_feature_probe_robotwin.py \
  --gpu "$GPU_ID" --release "$RUN/checkpoints/step-$(printf '%08d' "$MAX_STEPS")" --num-windows 256 \
  --output "$ROOT/results/vam2_feature_probe_conditioned_prompt_aligned_step${MAX_STEPS}_20261015" \
  > "$LOGDIR/feature_gate.log" 2>&1; then
  log "QUALITY_HOLD_FEATURE_GATE; E3_POLICY_TRAINING_REMAINS_DISABLED"
  exit 3
fi
log "CANDIDATE_GATES_PASS; E3_POLICY_TRAINING_REQUIRES_A_SEPARATE_MATCHED_EXPERIMENT"
