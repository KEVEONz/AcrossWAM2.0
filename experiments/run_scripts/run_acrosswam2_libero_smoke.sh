#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
CONFIG="$ROOT/starVLA/config/training/acrosswam2_libero_common.yaml"
LANG_CONFIG="$ROOT/starVLA/config/training/acrosswam2_libero_explicit_language.yaml"
HARDNEG_CONFIG="$ROOT/starVLA/config/training/acrosswam2_libero_explicit_language_hard_negative.yaml"
STAGE="${1:-single2}"

export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE=disabled

cd "$ROOT"
COMMON_OVERRIDES=(
  --framework.acrosswam2.vlm.freeze_vision true
  --framework.acrosswam2.vlm.freeze_text true
  --framework.acrosswam2.vlm.gradient_checkpointing false
  --trainer.freeze.vlm_mode adapter-only
)

case "$STAGE" in
  single2)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e0_single2}"
    exec "$PYTHON" -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --datasets.vla_data.per_device_batch_size 1 \
      --datasets.vla_data.num_workers 0 \
      --datasets.vla_data.val_num_workers 0 \
      --trainer.max_train_steps 2 \
      --trainer.eval_interval 1 \
      --trainer.eval_batches 1 \
      --trainer.save_interval 1
    ;;
  ddp200)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e0_ddp200}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      "${COMMON_OVERRIDES[@]}"
    ;;
  ddp2000)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e1_heldout_ddp2000}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --framework.acrosswam2.experiment_id E1-L1-2K \
      --trainer.max_train_steps 2000 \
      --trainer.num_warmup_steps 200 \
      --trainer.eval_interval 250 \
      --trainer.eval_batches 8 \
      --trainer.save_interval 500 \
      --trainer.logging_frequency 50
    ;;
  lang_single2)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e1_lang_single2}"
    exec "$PYTHON" -m starVLA.training.train_starvla \
      --config_yaml "$LANG_CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --datasets.vla_data.per_device_batch_size 1 \
      --datasets.vla_data.num_workers 0 \
      --datasets.vla_data.val_num_workers 0 \
      --trainer.max_train_steps 2 \
      --trainer.num_warmup_steps 1 \
      --trainer.eval_interval 1 \
      --trainer.eval_batches 1 \
      --trainer.save_interval 2 \
      --trainer.logging_frequency 1
    ;;
  lang_ddp2000)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e1_lang_ddp2000}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$LANG_CONFIG" \
      "${COMMON_OVERRIDES[@]}"
    ;;
  strat_ddp2000)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-g1_e1_strat_ddp2000}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --framework.acrosswam2.experiment_id E1-L1-2K-STRAT \
      --trainer.max_train_steps 2000 \
      --trainer.num_warmup_steps 200 \
      --trainer.eval_interval 250 \
      --trainer.eval_batches 20 \
      --trainer.save_interval 500 \
      --trainer.logging_frequency 50
    ;;
  strat_lang_ddp2000)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-g1_e1_lang_strat_ddp2000}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$LANG_CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --framework.acrosswam2.experiment_id E1-LANG-FILM-2K-STRAT \
      --trainer.eval_batches 20
    ;;
  hardneg_single2)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-g1_hardneg_single2}"
    exec "$PYTHON" -m starVLA.training.train_starvla \
      --config_yaml "$HARDNEG_CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --datasets.vla_data.per_device_batch_size 2 \
      --datasets.vla_data.num_workers 0 \
      --datasets.vla_data.val_num_workers 0 \
      --trainer.max_train_steps 2 \
      --trainer.num_warmup_steps 1 \
      --trainer.eval_interval 1 \
      --trainer.eval_batches 1 \
      --trainer.save_interval 2 \
      --trainer.logging_frequency 1
    ;;
  hardneg_ddp2000)
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-g1_e1_lang_hardneg_ddp2000}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$HARDNEG_CONFIG" \
      "${COMMON_OVERRIDES[@]}"
    ;;
  resume201)
    : "${RESUME_CHECKPOINT:?set RESUME_CHECKPOINT to a complete 4-GPU checkpoint directory}"
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
    export LAWAM_RUN_TIMESTAMP="${LAWAM_RUN_TIMESTAMP:-e0_resume201}"
    exec "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
      -m starVLA.training.train_starvla \
      --config_yaml "$CONFIG" \
      "${COMMON_OVERRIDES[@]}" \
      --trainer.resume_from_checkpoint "$RESUME_CHECKPOINT" \
      --trainer.max_train_steps 201 \
      --trainer.eval_interval 201 \
      --trainer.eval_batches 1 \
      --trainer.save_interval 201 \
      --trainer.logging_frequency 1
    ;;
  *)
    echo "usage: $0 {single2|ddp200|ddp2000|lang_single2|lang_ddp2000|strat_ddp2000|strat_lang_ddp2000|hardneg_single2|hardneg_ddp2000|resume201}" >&2
    exit 2
    ;;
esac
