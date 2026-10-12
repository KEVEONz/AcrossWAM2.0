#!/usr/bin/env bash
set -euo pipefail
ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="$ROOT/../envs/qwen35vla311/bin/python"
STAGE="${1:-auto}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-36864}"
export CUDA_VISIBLE_DEVICES=5,6,7
export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR=/tmp/matplotlib-acrosswam2
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
cd "$ROOT"
mkdir -p logs/gpu567
exec 9>logs/gpu567/mature_queue.lock
flock -n 9 || { echo 'Queue already running; refusing duplicate launch.' >&2; exit 73; }
trap 'rc=$?; echo "$rc" > logs/gpu567/mature_queue.status' EXIT

admit() {
  local ready row
  local -a rows
  for ((attempt=0; attempt<1440; attempt++)); do
    ready=1
    mapfile -t rows < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 5,6,7)
    [[ "${#rows[@]}" -eq 3 ]] || ready=0
    for row in "${rows[@]}"; do
      [[ "$row" =~ ^[[:space:]]*[0-9]+[[:space:]]*$ ]] || { ready=0; continue; }
      (( ${row// /} >= MIN_FREE_MEMORY_MIB )) || ready=0
    done
    echo "[$(date --iso-8601=seconds)] GPU5/6/7 free_mib=${rows[*]} threshold=$MIN_FREE_MEMORY_MIB ready=$ready"
    (( ready == 1 )) && return 0
    sleep 30
  done
  return 75
}

train() {
  local arm="$1" timestamp="$2"; shift 2
  local config="$ROOT/starVLA/config/training/acrosswam2_libero_${arm}_mature_gpu567_s0.yaml"
  LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" -m torch.distributed.run \
    --standalone --nproc_per_node 3 -m starVLA.training.train_starvla \
    --config_yaml "$config" "$@"
}

smoke() {
  local timestamp=e2r_mature_gpu567_smoke200
  local dir="$ROOT/results/acrosswam2/${timestamp}+acrosswam2_libero_e2r_mature_gpu567_s0"
  [[ -f "$dir/checkpoints/final_step_200/checkpoint_complete.json" ]] && return 0
  admit
  train e2r "$timestamp" --trainer.max_train_steps 200 \
    --trainer.num_warmup_steps 20 --trainer.save_interval 200 \
    --trainer.eval_interval 100 --trainer.eval_batches 2 \
    --trainer.logging_frequency 10 2>&1 | tee logs/gpu567/e2r_mature_smoke200.log
  echo 0 > logs/gpu567/e2r_mature_smoke200.status
}

formal() {
  local arm="$1" timestamp="${1}_mature_gpu567_s0"
  local dir="$ROOT/results/acrosswam2/${timestamp}+acrosswam2_libero_${arm}_mature_gpu567_s0"
  local candidate step latest='' latest_step=-1
  local -a resume=()
  if [[ -f "$dir/checkpoints/final_step_25000/checkpoint_complete.json" ]]; then
    echo "$arm already complete; skipping."
    return 0
  fi
  for candidate in "$dir"/checkpoints/steps_* "$dir"/checkpoints/best_step_* "$dir"/checkpoints/final_step_*; do
    [[ -f "$candidate/checkpoint_complete.json" && -f "$candidate/trainer_state.json" ]] || continue
    step="${candidate##*_}"
    if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then latest="$candidate"; latest_step="$step"; fi
  done
  [[ -z "$latest" ]] || resume=(--trainer.resume_from_checkpoint "$latest")
  admit
  echo "[$(date --iso-8601=seconds)] START $arm 25000 updates effective_batch=96 resume=${latest:-none}"
  train "$arm" "$timestamp" "${resume[@]}" 2>&1 | tee -a "logs/gpu567/${arm}_mature_formal.log"
  echo 0 > "logs/gpu567/${arm}_mature_formal.status"
}

case "$STAGE" in
  smoke) smoke ;;
  e2r|e2d|e2w|e1) formal "$STAGE" ;;
  auto) smoke; formal e2r; formal e2d; formal e2w; formal e1 ;;
  *) echo "usage: $0 {auto|smoke|e2r|e2d|e2w|e1}" >&2; exit 2 ;;
esac
