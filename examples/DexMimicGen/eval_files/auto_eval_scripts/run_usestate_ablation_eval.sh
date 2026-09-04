#!/usr/bin/env bash
# Paired closed-loop eval of the `use_state` ablation.
#
# Offline validation MSE could not separate the two arms (30 paired eval points,
# sign test p=0.20). That metric is teacher-forced, so it cannot see the failure
# mode proprioception is supposed to prevent: compounding error once the policy
# drifts off the demo distribution. This script runs the closed-loop test that can.
#
# Design notes:
#   * Both arms see identical initial layouts (trial i <- seed SEED+i), so results
#     are paired and can go through McNemar rather than two independent binomials.
#   * max_steps is per task, scaled off the demo length distribution -- the demos
#     run 244/351/560 steps for box/drawer/tray, so a single global cap either
#     starves the long task or wastes hours on the short ones.
#
# Usage: run_usestate_ablation_eval.sh [trials] [seed]
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
unset LD_LIBRARY_PATH || true

TRIALS="${1:-50}"
SEED="${2:-1000}"

OFF_CKPT=results/Checkpoints/dexmimicgen/pandadex/20260805_012513+dex_usestate_off/final_model/pytorch_model.pt
ON_CKPT=results/Checkpoints/dexmimicgen/pandadex/20260805_013603+dex_usestate_on/final_model/pytorch_model.pt
for c in "$OFF_CKPT" "$ON_CKPT"; do
  [ -f "$c" ] || { echo "missing checkpoint: $c" >&2; exit 1; }
done

export LAWAM_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export DEXMIMICGEN_PYTHON=/public/duyinglong/miniconda3/envs/dexmimicgen/bin/python
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export SAVE_VIDEO="${SAVE_VIDEO:-1}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
ROOT="results/eval_runs/dexmimicgen/ablation_${STAMP}"
mkdir -p "$ROOT/logs"
echo "ABLATION_EVAL_ROOT=$ROOT trials=$TRIALS seed=$SEED"

# arm -> GPU. One arm per card so the two run concurrently without sharing memory.
declare -A ARM_GPU=( [off]=7 [on]=6 )
declare -A ARM_CKPT=( [off]="$OFF_CKPT" [on]="$ON_CKPT" )
declare -A ARM_PORT=( [off]=10310 [on]=10360 )
# Generous relative to demo length so a merely slower policy is not scored as a
# failure; success breaks out early so this only costs time on genuine failures.
declare -A TASK_STEPS=( [TwoArmBoxCleanup]=400 [TwoArmDrawerCleanup]=550 [TwoArmLiftTray]=850 )

run_arm () {
  local arm="$1"
  local port="${ARM_PORT[$arm]}"
  for env_name in "${!TASK_STEPS[@]}"; do
    local log="$ROOT/logs/${arm}_${env_name}.log"
    echo "[$(date +%H:%M:%S)] start ${arm}/${env_name} (gpu ${ARM_GPU[$arm]}, port ${port})"
    GPU_ID="${ARM_GPU[$arm]}" PORT="${port}" SEED="${SEED}" \
      MAX_STEPS="${TASK_STEPS[$env_name]}" \
      OUTPUT_ROOT="${ROOT}/${arm}/${env_name}" \
      bash examples/DexMimicGen/eval_files/auto_eval_scripts/run_dexmimicgen_eval.sh \
        "${ARM_CKPT[$arm]}" "$env_name" "$TRIALS" >"$log" 2>&1
    echo "[$(date +%H:%M:%S)] done  ${arm}/${env_name} exit=$?"
    port=$((port + 2))   # fresh port per task; the server is torn down between tasks
  done
}

run_arm off &
PID_OFF=$!
run_arm on &
PID_ON=$!
wait "$PID_OFF"; echo "OFF arm finished"
wait "$PID_ON";  echo "ON arm finished"
echo "ABLATION_EVAL_DONE $(date)  root=$ROOT"
