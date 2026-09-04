#!/usr/bin/env bash
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM
unset LD_LIBRARY_PATH || true
export PATH=/public/duyinglong/miniconda3/envs/openltm/bin:$PATH
export CUDA_VISIBLE_DEVICES=0,1,2,4,5
export NUM_PROCESSES=5
export HF_HOME=/home/zhangyafei/.cache/huggingface
export LAWAM_RUN_TIMESTAMP=20260727_215000
bash train_lawam.sh starVLA/config/training/train_robotwin_steer_stage2_sm.yaml
