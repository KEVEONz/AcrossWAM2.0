#!/usr/bin/env bash
# Host-local runs for the 10/1-10/7 schedule items on 8x A100-PCIE-40GB.
# All 8 physical GPUs are authorized (user, 2026-10-07 17:50); each stage checks
# free memory first and never preempts other processes.
set -euo pipefail

ROOT="/data/models/AcrossWAM2.0"
PYTHON="/root/miniforge3/envs/acrosswam2/bin/python"
LOCAL_CFG="$ROOT/starVLA/config/training/local"
STAGE="${1:?usage: $0 STAGE}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-36000}"

export HF_HOME="$ROOT/.cache/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p "$HF_HOME" logs/local_a100

admit() {
  local gpus="$1" row free
  mapfile -t rows < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i "$gpus")
  for row in "${rows[@]}"; do
    free="${row#*,}"; free="${free// /}"
    (( free >= MIN_FREE_MEMORY_MIB )) || { echo "GPU row '$row' below ${MIN_FREE_MEMORY_MIB} MiB" >&2; return 75; }
  done
  echo "[$(date --iso-8601=seconds)] admitted GPUs $gpus: ${rows[*]}"
}

ddp() {
  local gpus="$1" timestamp="$2" config="$3"; shift 3
  admit "$gpus"
  CUDA_VISIBLE_DEVICES="$gpus" LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" -m torch.distributed.run \
    --standalone --nproc_per_node "$(awk -F, '{print NF}' <<<"$gpus")" \
    -m starVLA.training.train_starvla --config_yaml "$config" "$@"
}

FLOW_SMOKE=(--trainer.max_train_steps 200 --trainer.num_warmup_steps 20 --trainer.save_interval 200
            --trainer.eval_interval 100 --trainer.eval_batches 2 --trainer.logging_frequency 10)
C2_CFG="$LOCAL_CFG/acrosswam2_libero_qwen3vl_c2_a10040_s0.yaml"
C2_DDP200="results/acrosswam2/qwen3vl_c2_ddp200_s0+acrosswam2_libero_qwen3vl_c2_s0/checkpoints/final_step_200"

case "$STAGE" in
  flow_smoke_no_world)
    export ACROSSWAM2_FLOW_SAMPLE_SEED=20261004
    ddp "${GPUS:-5,6,7}" flow_no_world_smoke200_s0 "$LOCAL_CFG/acrosswam2_libero_flow_no_world_a10040_s0.yaml" "${FLOW_SMOKE[@]}" "$@" ;;
  flow_smoke_direct)
    export ACROSSWAM2_FLOW_SAMPLE_SEED=20261004
    ddp "${GPUS:-5,6,7}" flow_direct_smoke200_s0 "$LOCAL_CFG/acrosswam2_libero_flow_direct_a10040_s0.yaml" "${FLOW_SMOKE[@]}" "$@" ;;
  c2_single2)
    admit "${GPUS:-4}"
    CUDA_VISIBLE_DEVICES="${GPUS:-4}" LAWAM_RUN_TIMESTAMP=qwen3vl_c2_single2_s0 "$PYTHON" \
      -m starVLA.training.train_starvla --config_yaml "$C2_CFG" \
      --datasets.vla_data.per_device_batch_size 1 \
      --datasets.vla_data.num_workers 0 --datasets.vla_data.val_num_workers 0 \
      --trainer.max_train_steps 2 --trainer.num_warmup_steps 1 \
      --trainer.eval_interval 1 --trainer.eval_batches 1 \
      --trainer.save_interval 2 --trainer.logging_frequency 1 "$@" ;;
  c2_ddp200)
    ddp "${GPUS:-4,5,6,7}" qwen3vl_c2_ddp200_s0 "$C2_CFG" "$@" ;;
  c2_resume201)
    [[ -f "$C2_DDP200/checkpoint_complete.json" && -f "$C2_DDP200/trainer_state.json" ]] || {
      echo "Refusing incomplete C2 resume source: $C2_DDP200" >&2; exit 74; }
    ddp "${GPUS:-4,5,6,7}" qwen3vl_c2_resume201_s0 "$C2_CFG" \
      --trainer.resume_from_checkpoint "$ROOT/$C2_DDP200" \
      --trainer.max_train_steps 201 --trainer.eval_interval 201 \
      --trainer.eval_batches 1 --trainer.save_interval 201 --trainer.logging_frequency 1 "$@" ;;
  c2_transfer_new|c2_transfer_reuse|c2_transfer_adapter)
    arm="${STAGE#c2_transfer_}"
    ddp "${GPUS:?set GPUS}" "qwen3vl_transfer_${arm}_s0" \
      "$LOCAL_CFG/acrosswam2_libero_qwen3vl_transfer_${arm}_a10040_s0.yaml" "$@" ;;
  e3_smoke_e2r|e3_smoke_vam2)
    arm="${STAGE#e3_smoke_}"
    ddp "${GPUS:?set GPUS}" "e3_smoke200_${arm}_s0" "$LOCAL_CFG/acrosswam2_libero_e3_smoke_${arm}_a10040_s0.yaml" "$@" ;;
  robotwin_e1_smoke)
    ddp "${GPUS:-4}" robotwin_e1_smoke200 "$LOCAL_CFG/acrosswam2_robotwin_e1_smoke_a10040.yaml" "$@" ;;
  robotwin_e1_formal)
    ddp "${GPUS:-5,6,7}" robotwin_e1_a10040_s0 "$LOCAL_CFG/acrosswam2_robotwin_e1_a10040_s0.yaml" "$@" ;;
  robotwin_e1_formal_8gpu)
    ddp "${GPUS:-0,1,2,3,4,5,6,7}" robotwin_e1_a10040_s0 "$LOCAL_CFG/acrosswam2_robotwin_e1_a10040_8gpu_s0.yaml" "$@" ;;
  robotwin_e1flow_smoke)
    ddp "${GPUS:-7}" robotwin_e1flow_h36_smoke "$LOCAL_CFG/acrosswam2_robotwin_e1flow_h36_a10040_8gpu_s0.yaml" \
      --datasets.vla_data.per_device_batch_size 2 --datasets.vla_data.num_workers 2 \
      --trainer.max_train_steps 12 --trainer.num_warmup_steps 2 --trainer.eval_interval 12 \
      --trainer.eval_batches 2 --trainer.save_interval 12 --trainer.logging_frequency 1 "$@" ;;
  robotwin_e1flow_formal_8gpu)
    ddp "${GPUS:-0,1,2,3,4,5,6,7}" robotwin_e1flow_h36_a10040_s0 "$LOCAL_CFG/acrosswam2_robotwin_e1flow_h36_a10040_8gpu_s0.yaml" "$@" ;;
  *) echo "unknown stage: $STAGE" >&2; exit 2 ;;
esac
