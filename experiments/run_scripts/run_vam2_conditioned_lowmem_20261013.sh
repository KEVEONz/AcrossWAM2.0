#!/usr/bin/env bash
# GPU6 only. Training fits beside the existing service; quality gates wait for isolation.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
VAM_PYTHON=/root/AcrossVAM2.0/.venv/bin/python
LOGDIR="$ROOT/logs/local_a100/vam2_conditioned_lowmem_20261013"
DATA=/data/models/vam2-data-2/robotwin_adapt_20261012
RUN=/data/models/vam2-data-2/training_runs/vam2_robotwin_conditioned_lowmem_20261013
mkdir -p "$LOGDIR"
cd "$ROOT"
exec 9>"$LOGDIR/queue.lock"
flock -n 9
export CUDA_VISIBLE_DEVICES=6
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOGDIR/queue.status"; }
trap 'rc=$?; echo "$rc" > "$LOGDIR/exit_code"; log "exit=$rc"' EXIT

verify() {
  "$PYTHON" - "$ROOT" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1])
m = json.loads((root / 'manifests/vam2_conditioned_lowmem_20261013.json').read_text())
recorded = m.pop('manifest_sha256')
assert hashlib.sha256(json.dumps(m, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()).hexdigest() == recorded
for group in ('source_sha256', 'asset_sha256'):
    for name, expected in m[group].items():
        path = pathlib.Path(name) if name.startswith('/') else root / name
        with path.open('rb') as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(8 * 1024**2), b''):
                digest.update(chunk)
        assert digest.hexdigest() == expected, name
smoke = (root / m['smoke_gate']).read_bytes()
assert hashlib.sha256(smoke).hexdigest() == m['smoke_gate_sha256']
gate = json.loads(smoke)
assert gate['status'] == 'PASS' and gate['steps'] == 2
assert gate['peak_reserved_gib'] < 15
print('Low-memory source/data/assets/smoke verification PASS')
PY
}

verify
log 'WAIT_GPU6_TRAINING_RESOURCES'
while ! "$PYTHON" - "$ROOT" <<'PY'
import json, pathlib, subprocess, sys
root = pathlib.Path(sys.argv[1])
audit = json.loads((root / 'logs/local_a100/robotwin_retry_budget_20261013/applied.json').read_text())
assert audit['status'] == 'APPLIED'
free = int(subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip())
raise SystemExit(0 if free >= 16384 else 75)
PY
do sleep 30; done
verify
if "$PYTHON" - "$RUN" <<'PY'
import json, pathlib, sys
final = pathlib.Path(sys.argv[1]) / 'checkpoints/step-00000400'
if not final.exists():
    raise SystemExit(1)
assert json.loads((final / 'metadata.json').read_text())['global_step'] == 400
assert all((final / name).is_file() for name in ('adapter/adapter_model.safetensors', 'trainer_state.pt', 'rng.rank00000.pt'))
PY
then
  log 'REUSE_COMPLETE_400_STEP_REPAIR'
else
  log 'START_IMAGE_CONDITIONED_400_STEP_LOWMEM_REPAIR'
  "$VAM_PYTHON" tools/acrosswam2/train_vam2_robotwin_conditioned_lowmem.py \
  --wan-code /data/models/acrossvam2/code/Wan2.2 \
  --checkpoint-dir /data/models/acrossvam2/checkpoints/Wan2.2-TI2V-5B \
  --latent-index "$DATA/index.jsonl" --text-contexts "$DATA/text_contexts.safetensors" \
  --output "$RUN" --run-class engineering \
  --init-adapter /data/models/vam2-data-2/training_runs/vam2_wan22_5b_s1_flowfix_20260923/checkpoints/step-00010000/adapter \
  --max-steps 400 --save-every 200 --log-every 10 --grad-accum 2 --batch-size 1 --workers 2 \
  --learning-rate 5e-5 --lora-rank 8 --sigma-shift 5.0 --seed 20261012 --resume auto \
    > "$LOGDIR/training.log" 2>&1
fi
log 'COMPLETE_400_STEP_REPAIR'
log 'WAIT_GPU6_QUALITY_GATE_RESOURCES'
while ! "$PYTHON" - <<'PY'
import subprocess
used = int(subprocess.check_output(['nvidia-smi', '-i', '6', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
raise SystemExit(0 if used < 2000 else 75)
PY
do sleep 30; done
verify
log 'START_UNCHANGED_TEACHER_GATE'
if ! "$PYTHON" tools/acrosswam2/vam2_teacher_gate_robotwin.py --gpu 6 \
  --tag robotwin_conditioned_lowmem_step400_20261013 --release-run "$RUN" \
  --release-step step-00000400 --skip-structure > "$LOGDIR/teacher_gate.log" 2>&1; then
  if "$PYTHON" - "$ROOT/results/vam2_teacher_gate_robotwin_conditioned_lowmem_step400_20261013/teacher_gate.json" <<'PY'
import json, pathlib, sys
report = pathlib.Path(sys.argv[1])
raise SystemExit(0 if report.exists() and json.loads(report.read_text()).get('status') == 'FAIL' else 1)
PY
  then
    log 'QUALITY_HOLD_TEACHER_GATE; E3 policy training remains disabled'
    exit 2
  fi
  log 'INFRASTRUCTURE_HOLD_TEACHER_GATE; no quality conclusion'
  exit 4
fi
log 'START_UNCHANGED_FEATURE_GATE'
if ! "$PYTHON" tools/acrosswam2/vam2_feature_probe_robotwin.py --gpu 6 \
  --release "$RUN/checkpoints/step-00000400" --num-windows 256 \
  --output "$ROOT/results/vam2_feature_probe_conditioned_lowmem_step400_20261013" \
  > "$LOGDIR/feature_gate.log" 2>&1; then
  if "$PYTHON" - "$ROOT/results/vam2_feature_probe_conditioned_lowmem_step400_20261013/probe.json" <<'PY'
import json, pathlib, sys
report = pathlib.Path(sys.argv[1])
raise SystemExit(0 if report.exists() and json.loads(report.read_text()).get('status') == 'FAIL' else 1)
PY
  then
    log 'QUALITY_HOLD_FEATURE_GATE; E3 policy training remains disabled'
    exit 3
  fi
  log 'INFRASTRUCTURE_HOLD_FEATURE_GATE; no quality conclusion'
  exit 5
fi
log 'CANDIDATE_GATES_PASS; E3 policy training requires a separate matched experiment'
