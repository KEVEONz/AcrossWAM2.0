#!/usr/bin/env bash
# Stage 0d: re-run the mirrored-direction probe at the plan's screening scale.
#
# The 50-episode version already settled the qualitative question (adherence 57.1%,
# -53.6 points vs the correct instruction, exact McNemar p<0.0001). What it does not do
# well is serve as the baseline a guidance sweep gets compared against: the adherence
# 95% CI is [46.5%, 67.0%], about 20 points wide, so a real but moderate improvement from
# guidance would sit inside the noise.
#
# The plan specifies 2 tasks x 100 episodes for screening, and the a2b pair is exactly
# 2 tasks, so this runs the probe at that scale. Both arms are re-run at 100 episodes
# because adherence is a ratio and needs its denominator measured on the same episodes;
# tools/language_adherence.py intersects the arms by seed, so the first 50 seeds simply
# agree with the earlier runs and the rest extend them.
#
# The two arms are independent, so they run concurrently on two GPUs each rather than
# back to back.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
mkdir -p results/eval_runs/robotwin/logs
unset LD_LIBRARY_PATH || true

export CKPT_PATH=results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain/final_model/pytorch_model.pt
export ROBOTWIN_PATH=/9950backfile/zhangyafei/RoboTwin
export ROBOTWIN_PYTHON=/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk
export STAR_VLA_PYTHON=/public/duyinglong/miniconda3/envs/openltm/bin/python
export ROBOTWIN_EVAL_ROOT=results/eval_runs/robotwin
export OUTPUT_ROOT=results/eval_runs/robotwin

export ROBOTWIN_TASKS="place_a2b_left place_a2b_right"
export ROBOTWIN_TEST_NUM=100
export ROBOTWIN_SAVE_VIDEO=0
export USE_BF16=1
export SERVER_STARTUP_TIMEOUT_SEC=1800
export WORKER_RESULT_TIMEOUT_SEC=21600
export ROBOTWIN_INSTRUCTION_TYPE=seen

MIRROR_POOL=/9950backfile/zhangyafei/LaWAM/examples/Robotwin/eval_files/instruction_pools/mirrored_direction.json
STAMP=$(date +%Y%m%d_%H%M%S)
echo "STAGE0D_STAMP=${STAMP}" | tee /tmp/stage0d_stamp.txt

# One worker per task, two GPUs per arm. Stage 0b still holds GPUs 4 and 6.
run_arm () {
  local kind="$1" gpus="$2" port="$3"
  local tag="stage0d_${kind}_${STAMP}"
  local log="results/eval_runs/robotwin/logs/${tag}.log"
  (
    export NUM_WORKERS=2
    export ROBOTWIN_NUM_SLOTS=4
    export GPU_IDS="${gpus}"
    export PORT_BASE="${port}"
    if [ "${kind}" = "mirrored" ]; then
      export ROBOTWIN_INSTRUCTION_POOL_JSON="${MIRROR_POOL}"
    fi
    echo "=== START ${tag} gpus=${gpus} at $(date) ===" >"$log"
    bash examples/Robotwin/eval_files/auto_eval_scripts/auto_eval_robotwin.sh \
      "$CKPT_PATH" demo_clean "$tag" >>"$log" 2>&1
    echo "=== DONE ${tag} exit=$? at $(date) ===" >>"$log"
  ) &
}

run_arm correct  "2 3" 7600
run_arm mirrored "5 7" 7700
wait
echo "ALL_STAGE0D_DONE $(date)"
