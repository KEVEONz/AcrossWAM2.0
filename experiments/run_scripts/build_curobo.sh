#!/usr/bin/env bash
set -e
export CUDA_HOME=/usr/local/cuda-12.1
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
export TORCH_CUDA_ARCH_LIST="8.0"
export MAX_JOBS=16
export PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
export PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
PIP=/9950backfile/zhangyafei/envs/robotwin/bin/pip
cd /9950backfile/zhangyafei/RoboTwin/envs/curobo
$PIP install -e . --no-build-isolation
echo "CUROBO_INSTALL_EXIT=$?"
$PIP install warp-lang==1.12.0
$PIP install setuptools==69.5.1
echo "CUROBO_ALL_EXIT=$?"
