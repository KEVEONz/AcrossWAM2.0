#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
CONFIG="$ROOT/starVLA/config/training/acrosswam2_libero_qwen3vl_c2_s0.yaml"
STAGE="${1:-auto}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-30720}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"
ALLOWED_GPUS="4,5,6,7"
RUN_ID="acrosswam2_libero_qwen3vl_c2_s0"
RUN_TIMESTAMP="qwen3vl_c2_ddp200_s0"

export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
cd "$ROOT"

select_single_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i "$ALLOWED_GPUS" \
    | awk -F, -v threshold="$MIN_FREE_MEMORY_MIB" '
        {gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2 >= threshold && $2 > best) {best=$2; gpu=$1}}
        END {if (gpu == "") exit 1; print gpu}'
}

wait_for_four_gpus() {
  local started now ready row free
  local expected_gpus
  expected_gpus="$(awk -F, '{print NF}' <<< "$ALLOWED_GPUS")"
  started="$(date +%s)"
  while true; do
    ready=1
    mapfile -t rows < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$ALLOWED_GPUS")
    [[ "${#rows[@]}" -eq "$expected_gpus" ]] || ready=0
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

run_single2() {
  local gpu
  gpu="$(select_single_gpu)" || { echo "No authorized GPU 4-7 has ${MIN_FREE_MEMORY_MIB} MiB free." >&2; return 75; }
  echo "Using shared-capacity GPU $gpu; complete idleness is not required."
  CUDA_VISIBLE_DEVICES="$gpu" LAWAM_RUN_TIMESTAMP=qwen3vl_c2_single2_s0 "$PYTHON" \
    -m starVLA.training.train_starvla --config_yaml "$CONFIG" \
    --datasets.vla_data.per_device_batch_size 1 \
    --datasets.vla_data.num_workers 0 --datasets.vla_data.val_num_workers 0 \
    --trainer.max_train_steps 2 --trainer.num_warmup_steps 1 \
    --trainer.eval_interval 1 --trainer.eval_batches 1 \
    --trainer.save_interval 2 --trainer.logging_frequency 1
}

run_ddp200() {
  local output_dir="$ROOT/results/acrosswam2/${RUN_TIMESTAMP}+${RUN_ID}"
  if [[ -f "$output_dir/checkpoints/final_step_200/checkpoint_complete.json" ]]; then
    echo "Qwen3-VL C2 200-step run already complete; skipping."
    return 0
  fi
  wait_for_four_gpus
  CUDA_VISIBLE_DEVICES="$ALLOWED_GPUS" LAWAM_RUN_TIMESTAMP="$RUN_TIMESTAMP" "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node "$(awk -F, '{print NF}' <<< "$ALLOWED_GPUS")" \
    -m starVLA.training.train_starvla --config_yaml "$CONFIG"
}

run_resume201() {
  local source="$ROOT/results/acrosswam2/${RUN_TIMESTAMP}+${RUN_ID}/checkpoints/final_step_200"
  [[ -f "$source/checkpoint_complete.json" && -f "$source/trainer_state.json" ]] || {
    echo "Refusing incomplete C2 resume source: $source" >&2
    return 74
  }
  wait_for_four_gpus
  CUDA_VISIBLE_DEVICES="$ALLOWED_GPUS" LAWAM_RUN_TIMESTAMP=qwen3vl_c2_resume201_s0 "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node "$(awk -F, '{print NF}' <<< "$ALLOWED_GPUS")" \
    -m starVLA.training.train_starvla --config_yaml "$CONFIG" \
    --trainer.resume_from_checkpoint "$source" \
    --trainer.max_train_steps 201 --trainer.eval_interval 201 \
    --trainer.eval_batches 1 --trainer.save_interval 201 \
    --trainer.logging_frequency 1
}

case "$STAGE" in
  single2) run_single2 ;;
  ddp200) run_ddp200 ;;
  resume201) run_resume201 ;;
  auto) run_single2 && run_ddp200 && run_resume201 ;;
  *) echo "usage: $0 {single2|ddp200|resume201|auto}" >&2; exit 2 ;;
esac
