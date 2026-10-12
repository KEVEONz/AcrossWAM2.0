#!/usr/bin/env bash
# Continue the frozen three-card, effective-batch-96 comparison for seeds 1/2.
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="$ROOT/../envs/qwen35vla311/bin/python"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-36864}"
START_SEED="${START_SEED:-1}"
END_SEED="${END_SEED:-2}"
[[ "$START_SEED" =~ ^[12]$ && "$END_SEED" =~ ^[12]$ && "$START_SEED" -le "$END_SEED" ]] || {
  echo "START_SEED/END_SEED must be 1..2 in order" >&2; exit 64;
}

cd "$ROOT"
export CUDA_VISIBLE_DEVICES=5,6,7
export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR=/tmp/matplotlib-acrosswam2
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p logs/gpu567
exec 9>logs/gpu567/mature_multiseed_queue.lock
flock -n 9 || { echo "multiseed queue already running" >&2; exit 73; }
trap 'rc=$?; echo "$rc" > logs/gpu567/mature_multiseed_queue.status' EXIT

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

verify_config() {
  local manifest="$1" arm="$2" config expected actual
  config="$(jq -r --arg arm "$arm" '.configs[$arm].config' "$manifest")"
  expected="$(jq -r --arg arm "$arm" '.configs[$arm].sha256' "$manifest")"
  [[ -f "$config" && "$expected" =~ ^[0-9a-f]{64}$ ]] || {
    echo "missing config/hash for $arm in $manifest" >&2; return 66;
  }
  actual="$(sha256sum "$config" | awk '{print $1}')"
  [[ "$actual" == "$expected" ]] || {
    echo "config hash changed for $arm: $config" >&2; return 74;
  }
  printf '%s\n' "$config"
}

formal() {
  local seed="$1" arm="$2" manifest="$3"
  local config timestamp run_id dir candidate step latest='' latest_step=-1
  local -a resume=()
  config="$(verify_config "$manifest" "$arm")"
  run_id="$(jq -r --arg arm "$arm" '.configs[$arm].run_id' "$manifest")"
  timestamp="${arm}_mature_gpu567_s${seed}"
  dir="$ROOT/results/acrosswam2/${timestamp}+${run_id}"
  if [[ -f "$dir/checkpoints/final_step_25000/checkpoint_complete.json" ]]; then
    echo "[SKIP] $arm seed=$seed complete"
    return 0
  fi
  for candidate in "$dir"/checkpoints/steps_* "$dir"/checkpoints/best_step_* "$dir"/checkpoints/final_step_*; do
    [[ -f "$candidate/checkpoint_complete.json" && -f "$candidate/trainer_state.json" ]] || continue
    step="${candidate##*_}"
    if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then
      latest="$candidate"; latest_step="$step"
    fi
  done
  [[ -z "$latest" ]] || resume=(--trainer.resume_from_checkpoint "$latest")
  admit
  echo "[$(date --iso-8601=seconds)] START arm=$arm seed=$seed steps=25000 effective_batch=96 resume=${latest:-none} config=$config"
  LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" -m torch.distributed.run \
    --standalone --nproc_per_node 3 -m starVLA.training.train_starvla \
    --config_yaml "$ROOT/$config" "${resume[@]}" \
    2>&1 | tee -a "logs/gpu567/${arm}_mature_s${seed}_formal.log"
  [[ -f "$dir/checkpoints/final_step_25000/checkpoint_complete.json" ]] || {
    echo "training exited but final complete checkpoint missing: $dir" >&2; return 66;
  }
  echo 0 > "logs/gpu567/${arm}_mature_s${seed}_formal.status"
}

for ((seed=START_SEED; seed<=END_SEED; seed++)); do
  manifest="$ROOT/manifests/e2_mature_gpu567_s${seed}_queue.json"
  [[ -f "$manifest" ]] || { echo "missing queue manifest: $manifest" >&2; exit 66; }
  [[ "$(jq -r '.seed' "$manifest")" == "$seed" \
     && "$(jq -r '.effective_batch' "$manifest")" == 96 \
     && "$(jq -cr '.gpu_ids' "$manifest")" == '[5,6,7]' ]] || {
    echo "invalid seed/resource contract: $manifest" >&2; exit 65;
  }
  echo "[$(date --iso-8601=seconds)] seed=$seed manifest_sha256=$(sha256sum "$manifest" | awk '{print $1}')"
  for arm in e1 e2d e2r e2w; do
    formal "$seed" "$arm" "$manifest"
  done
done
echo "multi-seed queue complete"
