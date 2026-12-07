#!/usr/bin/env bash
# Capture new Qwen E1 5k LIBERO successes for qualitative illustration only.
# This is not the historical mature three-seed E1/E2D evaluation.
set -euo pipefail

ROOT=/data/models/vam2-data-1/AcrossWAM2.0_migrated
BASE="$ROOT/libero_vam2_20261026"
OVERLAY="$ROOT/vam2_libero_overlay_20261026"
CKPT=/data/models/AcrossWAM2.0/results/acrosswam2/e1_a10040_s0+acrosswam2_libero_e1_a10040_s0/final_model/pytorch_model.pt
OUT=/data/models/AcrossWAM2.0/cvpr2027/success_visuals_20261030
mkdir -p "$OUT"
[[ -f "$CKPT" ]] || { echo "missing Qwen E1 5k checkpoint" >&2; exit 66; }
[[ -x "$BASE/libero_env/bin/python" && -x "$BASE/train_env/bin/python" ]] || {
  echo "missing LIBERO or policy runtime" >&2; exit 66;
}
command -v nvidia-smi >/dev/null
nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i 6 | grep -Eq '^[[:space:]]*(1[2-9][0-9]{3}|[2-9][0-9]{4})[[:space:]]*$' || {
  echo "GPU6 needs at least 12 GiB free" >&2; exit 75;
}

export LIBERO_HOME="$BASE/libero_vendor_20261026"
export LIBERO_CONFIG_PATH="$BASE/libero_config"
export LIBERO_PYTHON="$BASE/libero_env/bin/python"
export STAR_VLA_PYTHON="$BASE/train_env/bin/python"
export HF_HOME="$BASE/hf_cache"
export MPLCONFIGDIR="$OUT/matplotlib"
export PYTHONPATH="$OVERLAY:${PYTHONPATH:-}"
export OUTPUT_ROOT="$OUT/eval_runs"
export LIBERO_RUN_GROUP=qwen_e1_5000_new_success_video
export RUN_TAG=t3e1_seed0_chunk8_gpu6_20261030
export NUM_GPUS=8 GPU_ID=6 EVAL_GPU_ID=6
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export MAX_TASKS=3 NUM_WORKERS=1 NUM_TRIALS_PER_TASK=1
export EVAL_ACTION_CHUNK_LEN=8 SAVE_VIDEOS=True SAVE_ONLY_FAILURE_VIDEOS=False
export SERVER_STARTUP_TIMEOUT_SEC=600 PORT_BASE=8630
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled
mkdir -p "$MPLCONFIGDIR"

printf 'checkpoint_sha256=' > "$OUT/protocol.txt"
sha256sum "$CKPT" | awk '{print $1}' >> "$OUT/protocol.txt"
cat >> "$OUT/protocol.txt" <<EOF
checkpoint=$CKPT
model=Qwen3.5-0.8B E1, 5000-step local control
suite=libero_10
simulator_seed=0
tasks=0,1,2
episode_index=0 per task
execution_chunk=8
save_videos=True
save_only_failure_videos=False
scope=qualitative new rerun; not historical mature three-seed result
EOF

cd "$OVERLAY"
env -u LD_LIBRARY_PATH bash examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh \
  "$CKPT" libero_10 0 > "$OUT/launcher.log" 2>&1

SUITE="$OUT/eval_runs/$LIBERO_RUN_GROUP/$RUN_TAG/suites/libero_10"
test -s "$SUITE/summary.json"
test -s "$SUITE/episodes.jsonl"
"$LIBERO_PYTHON" - "$SUITE" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]); rows=[json.loads(x) for x in (p/'episodes.jsonl').read_text().splitlines()]
assert len(rows)==3 and {(r['task_id'],r['episode_idx']) for r in rows}=={(i,0) for i in range(3)}
videos=[]
for r in rows:
    path=Path(r['rollout_video_path']) if r['rollout_video_path'] else None
    assert path and path.is_file() and path.stat().st_size>1000
    videos.append({'task_id':r['task_id'],'success':r['success'],'video':str(path)})
(p/'video_inventory.json').write_text(json.dumps(videos,indent=2)+'\n')
print(json.dumps(videos))
PY
