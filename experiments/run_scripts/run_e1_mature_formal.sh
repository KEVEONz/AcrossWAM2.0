#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
CONFIG="$ROOT/starVLA/config/training/acrosswam2_libero_e1_l1_mature_formal_s0.yaml"
STAGE="${1:-auto}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-24576}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
FORMAL_TIMESTAMP="e1_mature_bs128_s0"
RUN_ID="acrosswam2_libero_e1_l1_mature_formal_s0"

export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
cd "$ROOT"

wait_for_four_gpus() {
  local started now ready row free
  started="$(date +%s)"
  while true; do
    ready=1
    mapfile -t rows < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0,1,2,3)
    [[ "${#rows[@]}" -eq 4 ]] || ready=0
    for row in "${rows[@]}"; do
      free="${row// /}"
      (( free >= MIN_FREE_MEMORY_MIB )) || ready=0
    done
    echo "[$(date --iso-8601=seconds)] free_mib=${rows[*]} threshold=$MIN_FREE_MEMORY_MIB ready=$ready"
    (( ready == 1 )) && return 0
    now="$(date +%s)"
    if (( now - started >= MAX_WAIT_SECONDS )); then
      echo "Timed out while waiting for safe shared GPU capacity." >&2
      return 75
    fi
    sleep "$POLL_SECONDS"
  done
}

latest_complete_checkpoint() {
  local checkpoint_dir="$ROOT/results/acrosswam2/${FORMAL_TIMESTAMP}+${RUN_ID}/checkpoints"
  local latest="" latest_step=-1 candidate step
  [[ -d "$checkpoint_dir" ]] || return 0
  for candidate in "$checkpoint_dir"/steps_* "$checkpoint_dir"/best_step_* "$checkpoint_dir"/final_step_*; do
    [[ -f "$candidate/checkpoint_complete.json" && -f "$candidate/trainer_state.json" ]] || continue
    step="${candidate##*_}"
    if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then
      latest="$candidate"
      latest_step="$step"
    fi
  done
  printf '%s' "$latest"
}

run_smoke() {
  wait_for_four_gpus
  CUDA_VISIBLE_DEVICES=0 LAWAM_RUN_TIMESTAMP=e1_mature_bs32_smoke_v2 "$PYTHON" \
    -m starVLA.training.train_starvla --config_yaml "$CONFIG" \
    --datasets.vla_data.num_workers 0 --datasets.vla_data.val_num_workers 0 \
    --trainer.max_train_steps 3 --trainer.num_warmup_steps 1 \
    --trainer.eval_interval 3 --trainer.eval_batches 1 \
    --trainer.save_interval 3 --trainer.logging_frequency 1
}

run_formal() {
  local output_dir="$ROOT/results/acrosswam2/${FORMAL_TIMESTAMP}+${RUN_ID}"
  if [[ -f "$output_dir/checkpoints/final_step_25000/checkpoint_complete.json" ]]; then
    echo "Formal E1 mature run already complete; skipping."
    return 0
  fi
  wait_for_four_gpus
  local latest
  latest="$(latest_complete_checkpoint)"
  local -a resume_args=()
  if [[ -n "$latest" ]]; then
    echo "Resuming E1 mature run from $latest"
    resume_args=(--trainer.resume_from_checkpoint "$latest")
  else
    echo "Starting E1 mature run from scratch: $output_dir"
  fi
  CUDA_VISIBLE_DEVICES=0,1,2,3 LAWAM_RUN_TIMESTAMP="$FORMAL_TIMESTAMP" "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node 4 \
    -m starVLA.training.train_starvla --config_yaml "$CONFIG" "${resume_args[@]}"
}

case "$STAGE" in
  smoke) run_smoke ;;
  formal) run_formal ;;
  auto) run_smoke && run_formal ;;
  *) echo "usage: $0 {smoke|formal|auto}" >&2; exit 2 ;;
esac
