#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
LOG_DIR="$ROOT/logs/g1"
RUN_DIR="$ROOT/results/acrosswam2/g1_e1_lang_hardneg_ddp2000+acrosswam2_libero_e1_explicit_language_hard_negative"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
POLL_SECONDS="${POLL_SECONDS:-60}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-16384}"
STARTED_AT="$(date +%s)"
STABLE_POLLS=0
mkdir -p "$LOG_DIR" "$ROOT/results/acrosswam2/g1_text_gates"

echo "[$(date --iso-8601=seconds)] waiting for GPU 0-3 capacity (free >= ${MIN_FREE_MEMORY_MIB} MiB each)"
while true; do
  mapfile -t rows < <(
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0,1,2,3
  )
  ready=1
  for row in "${rows[@]}"; do
    memory="${row// /}"
    if (( memory < MIN_FREE_MEMORY_MIB )); then
      ready=0
    fi
  done
  if (( ready == 1 && ${#rows[@]} == 4 )); then
    STABLE_POLLS=$((STABLE_POLLS + 1))
  else
    STABLE_POLLS=0
  fi
  echo "[$(date --iso-8601=seconds)] gpu_rows=${rows[*]} stable_polls=$STABLE_POLLS/3"
  if (( STABLE_POLLS >= 3 )); then
    break
  fi
  if (( $(date +%s) - STARTED_AT >= MAX_WAIT_SECONDS )); then
    echo "Timed out waiting for GPU 0-3; training was not started." >&2
    exit 75
  fi
  sleep "$POLL_SECONDS"
done

echo "[$(date --iso-8601=seconds)] GPU gate passed; starting G1 hard-negative 2k"
cd "$ROOT"
export CUDA_VISIBLE_DEVICES=0,1,2,3
LAWAM_RUN_TIMESTAMP=g1_e1_lang_hardneg_ddp2000 \
  bash experiments/run_scripts/run_acrosswam2_libero_smoke.sh hardneg_ddp2000 \
  2>&1 | tee "$LOG_DIR/e1_lang_hardneg_ddp2000.log"

checkpoint_dir="$(jq -r '.checkpoint_path' "$RUN_DIR/checkpoints/best_checkpoint.json")"
checkpoint="$checkpoint_dir/model.safetensors"
echo "[$(date --iso-8601=seconds)] training complete; evaluating $checkpoint"
export CUDA_VISIBLE_DEVICES=0
export HF_HOME=/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR=/tmp/matplotlib-acrosswam2
export TOKENIZERS_PARALLELISM=false
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/acrosswam2/evaluate_text_gates.py \
  --config starVLA/config/training/acrosswam2_libero_explicit_language_hard_negative.yaml \
  --checkpoint "$checkpoint" \
  --output results/acrosswam2/g1_text_gates/e1_lang_hardneg_text_gate_v2_n128.json \
  --num-samples 128 \
  --minimum-effective-samples 128 \
  --min-task-families 8 \
  --permutation-seeds 2026,2027,2028 \
  --batch-size 8 \
  --bootstrap-draws 10000 \
  --device cuda:0 \
  2>&1 | tee "$LOG_DIR/e1_lang_hardneg_text_gate_v2.log"

echo "[$(date --iso-8601=seconds)] G1 hard-negative train/eval complete"
