#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
DIRECT="$ROOT/starVLA/config/training/acrosswam2_libero_direct_openclip.yaml"
RESIDUAL="$ROOT/starVLA/config/training/acrosswam2_libero_residual_openclip.yaml"
WIDER="$ROOT/starVLA/config/training/acrosswam2_libero_wider_action.yaml"
FORMAL_DIRECT="$ROOT/starVLA/config/training/acrosswam2_libero_direct_openclip_formal_s0.yaml"
FORMAL_RESIDUAL="$ROOT/starVLA/config/training/acrosswam2_libero_residual_openclip_formal_s0.yaml"
FORMAL_WIDER="$ROOT/starVLA/config/training/acrosswam2_libero_wider_openclip_formal_s0.yaml"
STAGE="${1:-audit}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-16384}"
POLL_SECONDS="${POLL_SECONDS:-30}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-43200}"

export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled
cd "$ROOT"

select_single_gpu() {
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 0,1,2,3 \
    | awk -F, -v threshold="$MIN_FREE_MEMORY_MIB" '
        {gsub(/ /,"",$1); gsub(/ /,"",$2); if ($2 >= threshold && $2 > best) {best=$2; gpu=$1}}
        END {if (gpu == "") exit 1; print gpu}'
}

wait_for_four_gpus() {
  local started now ready row free
  started="$(date +%s)"
  while true; do
    ready=1
    mapfile -t rows < <(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 0,1,2,3)
    if [[ "${#rows[@]}" -ne 4 ]]; then ready=0; fi
    for row in "${rows[@]}"; do
      free="${row// /}"
      if (( free < MIN_FREE_MEMORY_MIB )); then ready=0; fi
    done
    echo "[$(date --iso-8601=seconds)] free_mib=${rows[*]} threshold=$MIN_FREE_MEMORY_MIB ready=$ready"
    if (( ready == 1 )); then return 0; fi
    now="$(date +%s)"
    if (( now - started >= MAX_WAIT_SECONDS )); then
      echo "Timed out: at least one assigned GPU has <${MIN_FREE_MEMORY_MIB} MiB free." >&2
      return 75
    fi
    sleep "$POLL_SECONDS"
  done
}

run_single2() {
  local config="$1" timestamp="$2" gpu
  gpu="$(select_single_gpu)" || {
    echo "No GPU 0-3 currently has ${MIN_FREE_MEMORY_MIB} MiB free." >&2
    return 75
  }
  echo "Using shared-capacity GPU $gpu (minimum free ${MIN_FREE_MEMORY_MIB} MiB)."
  CUDA_VISIBLE_DEVICES="$gpu" LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" \
    -m starVLA.training.train_starvla --config_yaml "$config" \
    --datasets.vla_data.per_device_batch_size 1 \
    --datasets.vla_data.num_workers 0 --datasets.vla_data.val_num_workers 0 \
    --trainer.max_train_steps 2 --trainer.num_warmup_steps 1 \
    --trainer.eval_interval 1 --trainer.eval_batches 1 \
    --trainer.save_interval 2 --trainer.logging_frequency 1
}

run_ddp200() {
  local config="$1" timestamp="$2"
  wait_for_four_gpus
  CUDA_VISIBLE_DEVICES=0,1,2,3 LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node 4 \
    -m starVLA.training.train_starvla --config_yaml "$config"
}

run_resume201() {
  local config="$1" timestamp="$2" checkpoint="$3"
  if [[ ! -f "$checkpoint/checkpoint_complete.json" || ! -f "$checkpoint/trainer_state.json" ]]; then
    echo "Refusing incomplete resume source: $checkpoint" >&2
    return 74
  fi
  wait_for_four_gpus
  CUDA_VISIBLE_DEVICES=0,1,2,3 LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node 4 \
    -m starVLA.training.train_starvla --config_yaml "$config" \
    --trainer.resume_from_checkpoint "$checkpoint" \
    --trainer.max_train_steps 201 --trainer.eval_interval 201 \
    --trainer.eval_batches 1 --trainer.save_interval 201 \
    --trainer.logging_frequency 1
}

run_formal() {
  local config="$1" timestamp="$2" run_id="$3"
  local output_dir="$ROOT/results/acrosswam2/${timestamp}+${run_id}"
  local checkpoint_dir="$output_dir/checkpoints"
  local latest="" latest_step=-1 candidate step
  if [[ -f "$checkpoint_dir/final_step_2000/checkpoint_complete.json" ]]; then
    echo "Formal run already complete; skipping: $output_dir"
    return 0
  fi
  if [[ -d "$checkpoint_dir" ]]; then
    for candidate in "$checkpoint_dir"/steps_* "$checkpoint_dir"/best_step_* "$checkpoint_dir"/final_step_*; do
      [[ -f "$candidate/checkpoint_complete.json" && -f "$candidate/trainer_state.json" ]] || continue
      step="${candidate##*_}"
      if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then
        latest="$candidate"
        latest_step="$step"
      fi
    done
  fi
  wait_for_four_gpus
  local -a resume_args=()
  if [[ -n "$latest" ]]; then
    echo "Resuming formal run from complete checkpoint: $latest"
    resume_args=(--trainer.resume_from_checkpoint "$latest")
  else
    echo "Starting formal run from scratch: $output_dir"
  fi
  CUDA_VISIBLE_DEVICES=0,1,2,3 LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" \
    -m torch.distributed.run --standalone --nproc_per_node 4 \
    -m starVLA.training.train_starvla --config_yaml "$config" "${resume_args[@]}"
}

E2D_200="$ROOT/results/acrosswam2/g2_e2d_openclip_ddp200+acrosswam2_libero_e2d_direct_openclip_smoke/checkpoints/steps_200"
E2R_200="$ROOT/results/acrosswam2/g2_e2r_openclip_ddp200+acrosswam2_libero_e2r_residual_openclip_smoke/checkpoints/steps_200"
E2W_200="$ROOT/results/acrosswam2/g2_e2w_wider_ddp200+acrosswam2_libero_e2w_wider_action_smoke/checkpoints/steps_200"

case "$STAGE" in
  audit)
    gpu="$(select_single_gpu)" || { echo "No suitable GPU for OpenCLIP audit." >&2; exit 75; }
    CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" tools/acrosswam2/audit_openclip_target.py \
      --device cuda:0 --output results/acrosswam2/g2/openclip_target_audit.json
    ;;
  direct_single2) run_single2 "$DIRECT" g2_e2d_openclip_single2 ;;
  residual_single2) run_single2 "$RESIDUAL" g2_e2r_openclip_single2 ;;
  wider_single2) run_single2 "$WIDER" g2_e2w_wider_single2 ;;
  direct_ddp200) run_ddp200 "$DIRECT" g2_e2d_openclip_ddp200 ;;
  residual_ddp200) run_ddp200 "$RESIDUAL" g2_e2r_openclip_ddp200 ;;
  wider_ddp200) run_ddp200 "$WIDER" g2_e2w_wider_ddp200 ;;
  direct_resume201) run_resume201 "$DIRECT" g2_e2d_resume201 "$E2D_200" ;;
  residual_resume201) run_resume201 "$RESIDUAL" g2_e2r_resume201 "$E2R_200" ;;
  wider_resume201) run_resume201 "$WIDER" g2_e2w_resume201 "$E2W_200" ;;
  all_resume201)
    run_resume201 "$DIRECT" g2_e2d_resume201 "$E2D_200"
    run_resume201 "$RESIDUAL" g2_e2r_resume201 "$E2R_200"
    run_resume201 "$WIDER" g2_e2w_resume201 "$E2W_200"
    ;;
  formal_direct)
    run_formal "$FORMAL_DIRECT" formal_e2d_s0 acrosswam2_libero_e2d_direct_openclip_formal_s0
    ;;
  formal_residual)
    run_formal "$FORMAL_RESIDUAL" formal_e2r_s0 acrosswam2_libero_e2r_residual_openclip_formal_s0
    ;;
  formal_wider)
    run_formal "$FORMAL_WIDER" formal_e2w_s0 acrosswam2_libero_e2w_wider_action_formal_s0
    ;;
  formal_all)
    run_formal "$FORMAL_DIRECT" formal_e2d_s0 acrosswam2_libero_e2d_direct_openclip_formal_s0
    run_formal "$FORMAL_RESIDUAL" formal_e2r_s0 acrosswam2_libero_e2r_residual_openclip_formal_s0
    run_formal "$FORMAL_WIDER" formal_e2w_s0 acrosswam2_libero_e2w_wider_action_formal_s0
    ;;
  paired_ddp200)
    run_ddp200 "$DIRECT" g2_e2d_openclip_ddp200
    run_ddp200 "$RESIDUAL" g2_e2r_openclip_ddp200
    ;;
  *)
    echo "usage: $0 {audit|direct_single2|residual_single2|wider_single2|direct_ddp200|residual_ddp200|wider_ddp200|paired_ddp200|direct_resume201|residual_resume201|wider_resume201|all_resume201|formal_direct|formal_residual|formal_wider|formal_all}" >&2
    exit 2
    ;;
esac
