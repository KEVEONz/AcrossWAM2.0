#!/usr/bin/env bash
# Verify the deployment-slimmed checkpoint still serves rollouts end to end.
# Runs the same task/seed as a reference so the success pattern is comparable.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="place_object_stand"
export ROBOTWIN_TEST_NUM=6
export ROBOTWIN_NUM_SLOTS=3
export NUM_WORKERS=1
export GPU_IDS="4"
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=7200
export ROBOTWIN_INSTRUCTION_TYPE=seen

STAMP=$(date +%Y%m%d_%H%M%S)

run_one () {
  local ckpt="$1" name="$2" portbase="$3"
  export PORT_BASE="${portbase}"
  local tag="slimverify_${name}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  echo "=== START ${tag} ckpt=${ckpt} ===" | tee "$log"
  bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
    "$ckpt" demo_clean "$tag" >>"$log" 2>&1
  echo "=== DONE ${tag} exit=$? ===" | tee -a "$log"
}

run_one results/Checkpoints/deploy/robotwin_sft_baseline_slim/final_model/pytorch_model.pt slim 7100
run_one results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt full 7100

echo "SLIM_VERIFY_STAMP=${STAMP}" | tee /tmp/slim_verify_stamp.txt
echo "SLIM_VERIFY_DONE"
