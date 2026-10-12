#!/usr/bin/env bash
# Repair the train/serve conditioning mismatch on the SAME 512 training clips.
# GPU6 only, after its recovered evaluation worker exits. Never uses GPU4.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
VAM_PYTHON=/root/AcrossVAM2.0/.venv/bin/python
LOGDIR="$ROOT/logs/local_a100/vam2_conditioned_repair_20261012"
DATA=/data/models/vam2-data-2/robotwin_adapt_20261012
RUN=/data/models/vam2-data-2/training_runs/vam2_robotwin_conditioned_20261012
mkdir -p "$LOGDIR"
cd "$ROOT"
exec 9>"$LOGDIR/queue.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=6
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOGDIR/queue.status"; }
trap 'rc=$?; echo "$rc" > "$LOGDIR/exit_code"; log "exit=$rc"' EXIT

verify() {
  "$PYTHON" - "$ROOT" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
m = json.loads((root / 'manifests/vam2_conditioned_repair_20261012.json').read_text())
recorded = m.pop('manifest_sha256')
assert hashlib.sha256(json.dumps(m, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest() == recorded
for group in ('source_sha256', 'asset_sha256'):
    for name, expected in m[group].items():
        p = pathlib.Path(name) if name.startswith('/') else root / name
        assert hashlib.sha256(p.read_bytes()).hexdigest() == expected, name
print('Conditioned repair manifest/source/data PASS')
PY
}
verify
log 'WAIT_EVAL_GPU6_RELEASE'
while ! "$PYTHON" - "$ROOT" <<'PY'
import json, pathlib, subprocess, sys
import psutil
root = pathlib.Path(sys.argv[1])
p = root / 'logs/local_a100/robotwin_recovery_20261012/replacement_worker_5.json'
if not p.exists():
    raise SystemExit(75)
pid = json.loads(p.read_text())['pid']
try:
    process = psutil.Process(pid)
    if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
        raise SystemExit(75)
except psutil.NoSuchProcess:
    pass
used = int(subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
raise SystemExit(0 if used < 1000 else 75)
PY
do
  sleep 30
done
verify
log 'START_IMAGE_CONDITIONED_400_STEP_REPAIR'
"$VAM_PYTHON" tools/acrosswam2/train_vam2_robotwin_conditioned.py \
  --wan-code /data/models/acrossvam2/code/Wan2.2 \
  --checkpoint-dir /data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B \
  --latent-index "$DATA/index.jsonl" --text-contexts "$DATA/text_contexts.safetensors" \
  --output "$RUN" --run-class engineering \
  --init-adapter /data/models/vam2-data-2/training_runs/vam2_wan22_5b_s1_flowfix_20260923/checkpoints/step-00010000/adapter \
  --max-steps 400 --save-every 200 --log-every 10 --grad-accum 2 --batch-size 1 --workers 2 \
  --learning-rate 5e-5 --lora-rank 8 --sigma-shift 5.0 --seed 20261012 --resume auto \
  > "$LOGDIR/training.log" 2>&1
log 'START_UNCHANGED_TEACHER_GATE'
if ! "$PYTHON" tools/acrosswam2/vam2_teacher_gate_robotwin.py --gpu 6 \
  --tag robotwin_conditioned_step400 --release-run "$RUN" --release-step step-00000400 \
  --skip-structure > "$LOGDIR/teacher_gate.log" 2>&1; then
  log 'QUALITY_HOLD_TEACHER_GATE; E3 policy training remains disabled'
  exit 2
fi
log 'START_HELD_OUT_FEATURE_GATE_256_EPISODES'
if ! "$PYTHON" tools/acrosswam2/vam2_feature_probe_robotwin.py --gpu 6 \
  --release "$RUN/checkpoints/step-00000400" --num-windows 256 \
  --output "$ROOT/results/vam2_feature_probe_conditioned_step400_20261012" \
  > "$LOGDIR/feature_gate.log" 2>&1; then
  log 'QUALITY_HOLD_FEATURE_GATE; E3 policy training remains disabled'
  exit 3
fi
log 'TEACHER_AND_FEATURE_GATES_PASS; candidate ready for a separately paired E3 experiment'
