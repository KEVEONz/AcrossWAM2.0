#!/usr/bin/env bash
# Frozen seed-0 comparison: four-step flow action head, no-world vs direct world.
# This script is prepared only; it must be invoked in an approved host GPU session.
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
PYTHON="/9950backfile/zhangyafei/envs/qwen35vla311/bin/python"
MANIFEST="$ROOT/manifests/action_flow_ablation_gpu567_s0_v1.json"
STAGE="${1:-auto}"
MIN_FREE_MEMORY_MIB="${MIN_FREE_MEMORY_MIB:-36864}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-7200}"
POLL_SECONDS="${POLL_SECONDS:-30}"
FLOW_SAMPLE_SEED="20261004"

export CUDA_VISIBLE_DEVICES="5,6,7"
export ACROSSWAM2_FLOW_SAMPLE_SEED="$FLOW_SAMPLE_SEED"
export HF_HOME="/9950backfile/zhangyafei/AcrossWAM/dataset/.hf_cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR="/tmp/matplotlib-acrosswam2"
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
cd "$ROOT"
mkdir -p logs/gpu567
exec 9>logs/gpu567/action_flow_ablation_s0.lock
flock -n 9 || { echo "Action-flow ablation queue already running." >&2; exit 73; }
trap 'rc=$?; echo "$rc" > logs/gpu567/action_flow_ablation_s0.status' EXIT

verify_frozen_manifest() {
  "$PYTHON" - "$MANIFEST" <<'PY'
import hashlib, json, pathlib, sys
path = pathlib.Path(sys.argv[1])
payload = json.loads(path.read_text())
recorded = payload.pop("manifest_sha256", None)
actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
if recorded != actual:
    raise SystemExit(f"manifest hash mismatch: recorded={recorded} actual={actual}")
if payload.get("status") != "FROZEN":
    raise SystemExit("manifest is not a frozen protocol")
for arm, record in payload["configs"].items():
    config = pathlib.Path(record["config"])
    config_sha = hashlib.sha256(config.read_bytes()).hexdigest()
    if config_sha != record["sha256"]:
        raise SystemExit(f"config hash mismatch for {arm}: {config}")
print(f"frozen manifest verified: {actual}")
PY
}

admit_three_cards() {
  local started now output row ready
  local -a rows
  started="$(date +%s)"
  while true; do
    output="$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits -i 5,6,7)" || {
      echo "nvidia-smi failed; refusing to launch without an authorized GPU memory snapshot." >&2
      return 76
    }
    mapfile -t rows <<< "$output"
    ready=1
    [[ "${#rows[@]}" -eq 3 ]] || ready=0
    for row in "${rows[@]}"; do
      [[ "$row" =~ ^[[:space:]]*[567][[:space:]]*,[[:space:]]*[0-9]+[[:space:]]*$ ]] || { ready=0; continue; }
      local free_mib="${row#*,}"
      free_mib="${free_mib// /}"
      (( free_mib >= MIN_FREE_MEMORY_MIB )) || ready=0
    done
    echo "[$(date --iso-8601=seconds)] GPU5/6/7 free rows=(${rows[*]}) threshold=${MIN_FREE_MEMORY_MIB}MiB ready=${ready}"
    (( ready == 1 )) && return 0
    now="$(date +%s)"
    if (( now - started >= MAX_WAIT_SECONDS )); then
      echo "Timed out before all three authorized cards met the memory gate." >&2
      return 75
    fi
    sleep "$POLL_SECONDS"
  done
}

config_for() {
  case "$1" in
    no_world) echo "$ROOT/starVLA/config/training/acrosswam2_libero_flow_no_world_mature_gpu567_s0.yaml" ;;
    direct) echo "$ROOT/starVLA/config/training/acrosswam2_libero_flow_direct_mature_gpu567_s0.yaml" ;;
    *) echo "unknown flow arm: $1" >&2; return 64 ;;
  esac
}

timestamp_for() {
  case "$1:$2" in
    smoke:no_world) echo "flow_no_world_smoke200_s0" ;;
    smoke:direct) echo "flow_direct_smoke200_s0" ;;
    formal:no_world) echo "flow_no_world_mature_gpu567_s0" ;;
    formal:direct) echo "flow_direct_mature_gpu567_s0" ;;
    *) echo "bad stage/arm: $1/$2" >&2; return 64 ;;
  esac
}

run_train() {
  local stage="$1" arm="$2" config timestamp run_id output_dir planned_steps
  local -a overrides=()
  config="$(config_for "$arm")"
  timestamp="$(timestamp_for "$stage" "$arm")"
  run_id="$($PYTHON - "$config" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["run_id"])
PY
)"
  output_dir="$ROOT/results/acrosswam2/${timestamp}+${run_id}"
  if [[ "$stage" == "smoke" ]]; then
    planned_steps=200
    [[ -f "$output_dir/checkpoints/final_step_200/checkpoint_complete.json" ]] && {
      echo "$arm 200-step smoke already complete; skipping."
      return 0
    }
    overrides=(
      --trainer.max_train_steps 200
      --trainer.num_warmup_steps 20
      --trainer.save_interval 200
      --trainer.eval_interval 100
      --trainer.eval_batches 2
      --trainer.logging_frequency 10
    )
  else
    planned_steps=25000
    [[ -f "$output_dir/checkpoints/final_step_25000/checkpoint_complete.json" ]] && {
      echo "$arm 25k formal run already complete; skipping."
      return 0
    }
    local candidate latest="" latest_step=-1 step
    local -a resume=()
    for candidate in "$output_dir"/checkpoints/steps_* "$output_dir"/checkpoints/best_step_* "$output_dir"/checkpoints/final_step_*; do
      [[ -f "$candidate/checkpoint_complete.json" && -f "$candidate/trainer_state.json" ]] || continue
      step="${candidate##*_}"
      if [[ "$step" =~ ^[0-9]+$ ]] && (( step > latest_step )); then latest="$candidate"; latest_step="$step"; fi
    done
    [[ -z "$latest" ]] || resume=(--trainer.resume_from_checkpoint "$latest")
    overrides=("${resume[@]}")
  fi

  admit_three_cards
  echo "[$(date --iso-8601=seconds)] START stage=$stage arm=$arm run_id=$run_id seed=0 steps=$planned_steps effective_batch=96 flow_steps=4 cfg_sha256=$(sha256sum "$config" | awk '{print $1}')"
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 3 \
    -m starVLA.training.train_starvla --config_yaml "$config" "${overrides[@]}" \
    2>&1 | tee -a "logs/gpu567/${stage}_${arm}_action_flow_s0.log"
  local expected_step=25000
  [[ "$stage" == "smoke" ]] && expected_step=200
  [[ -f "$output_dir/checkpoints/final_step_${expected_step}/checkpoint_complete.json" ]] || {
    echo "$stage/$arm exited without complete final_step_${expected_step}: $output_dir" >&2
    return 66
  }
  echo "[$(date --iso-8601=seconds)] COMPLETE stage=$stage arm=$arm final_step=$expected_step"
}

verify_frozen_manifest
case "$STAGE" in
  smoke) run_train smoke no_world; run_train smoke direct ;;
  formal) run_train formal no_world; run_train formal direct ;;
  auto)
    run_train smoke no_world
    run_train smoke direct
    run_train formal no_world
    run_train formal direct
    ;;
  *) echo "usage: $0 {smoke|formal|auto}" >&2; exit 2 ;;
esac
