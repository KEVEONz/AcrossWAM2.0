#!/usr/bin/env bash
# Adapt the S1 flowfix step-10000 LoRA on RoboTwin train clips, then repeat the
# +0.4s teacher gate on the untouched validation windows. GPU 4 only.
set -euo pipefail
ROOT=/data/models/AcrossWAM2.0
DATA=/data/models/vam2-data-2/robotwin_adapt_20261012
RUN=/data/models/vam2-data-2/training_runs/vam2_robotwin_adapt_flowfix10k_20261012
export CUDA_VISIBLE_DEVICES=4
cd "$ROOT"

PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
"$PYTHON" tools/acrosswam2/cache_robotwin_vam2_latents.py --output "$DATA" --limit 512

"$PYTHON" - <<PY
from safetensors.torch import load_file, save_file
source = load_file("/data/models/vam2-data-2/formal_vam2_v1/text/umt5_contexts_v1.safetensors")
save_file(
    {"robotwin": source["robot_video"], "null": source["null"]},
    "$DATA/text_contexts.safetensors",
)
print("text contexts", {key: tuple(value.shape) for key, value in {"robotwin": source["robot_video"], "null": source["null"]}.items()})
PY

cd /root/AcrossVAM2.0
/root/AcrossVAM2.0/.venv/bin/python scripts/train_wan22_lora_flow.py \
  --wan-code /data/models/acrossvam2/code/Wan2.2 \
  --checkpoint-dir /data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B \
  --latent-index "$DATA/index.jsonl" \
  --text-contexts "$DATA/text_contexts.safetensors" \
  --output "$RUN" \
  --run-class engineering \
  --init-adapter /data/models/vam2-data-2/training_runs/vam2_wan22_5b_s1_flowfix_20260923/checkpoints/step-00010000/adapter \
  --max-steps 400 \
  --save-every 200 \
  --log-every 10 \
  --grad-accum 2 \
  --batch-size 1 \
  --workers 2 \
  --learning-rate 5e-5 \
  --lora-rank 8 \
  --sigma-shift 5.0 \
  --seed 20261012 \
  --resume auto

cd "$ROOT"
"$PYTHON" tools/acrosswam2/vam2_teacher_gate_robotwin.py \
  --gpu 4 \
  --tag robotwin_adapt_step400 \
  --release-run "$RUN" \
  --release-step step-00000400 \
  --skip-structure
