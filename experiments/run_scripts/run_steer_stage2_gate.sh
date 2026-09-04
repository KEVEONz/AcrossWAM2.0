#!/usr/bin/env bash
set -euo pipefail
cd /9950backfile/zhangyafei/LaWAM
unset LD_LIBRARY_PATH || true

export PATH=/public/duyinglong/miniconda3/envs/openltm/bin:$PATH
export DATASET_ROOT_DIR=/9950backfile/zhangyafei/LaWAM/dataset
export HF_HOME=/9950backfile/zhangyafei/LaWAM/dataset/.hf_cache
export CUDA_VISIBLE_DEVICES="0,1,2,3,4,5"
export NUM_PROCESSES=6

export CONFIG_YAML=starVLA/config/training/train_robotwin_steer_stage2.yaml
export ACCELERATE_CONFIG=starVLA/config/accelerate/ddp_bf16.yaml

echo "PATH python: $(which python)"
echo "accelerate:  $(which accelerate)"
echo "CONFIG_YAML: ${CONFIG_YAML}"
bash train_lawam.sh --config_yaml "${CONFIG_YAML}" --accelerate_config "${ACCELERATE_CONFIG}"
