#!/usr/bin/env bash
# Invoke inside a private mount namespace. Vulkan otherwise probes GPU0 even
# when CUDA_VISIBLE_DEVICES selects another physical device.
set -euo pipefail
selected_gpu="$1"
shift
selected_index="$(nvidia-smi -i "$selected_gpu" --query-gpu=index --format=csv,noheader,nounits)"
selected_uuid="$(nvidia-smi -i "$selected_gpu" --query-gpu=uuid --format=csv,noheader,nounits)"
[[ "$selected_index" =~ ^[0-9]+$ && "$selected_uuid" == GPU-* ]]
for node in /dev/nvidia[0-9]*; do
  [[ "$node" == "/dev/nvidia$selected_index" ]] || mount --bind /dev/null "$node"
done
export CUDA_VISIBLE_DEVICES="$selected_uuid"
export ROBOTWIN_RENDER_DEVICE_ISOLATED=1
exec "$@"
