#!/usr/bin/env bash
# New timing/initialization cohort: E2D-Flow smoke -> E2D-Flow -> matched E1-Flow.
# Shares only available memory on GPU1/2/3/5; existing evaluation stays running.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=/root/miniforge3/envs/acrosswam2/bin/python
MANIFEST="$ROOT/manifests/robotwin_flow_timefix_20261012_s0.json"
LOGDIR="$ROOT/logs/local_a100/robotwin_flow_timefix_20261012_s0"
CONFIGDIR="$ROOT/starVLA/config/training/local"
export CUDA_VISIBLE_DEVICES=1,2,3,5
export HF_HOME="$ROOT/.cache/huggingface" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_CACHE="$HF_HOME/hub" HF_DATASETS_CACHE="$HF_HOME/datasets"
export MPLCONFIGDIR=/tmp/matplotlib-acrosswam2-timefix
export TOKENIZERS_PARALLELISM=false WANDB_MODE=disabled NO_ALBUMENTATIONS_UPDATE=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 STARVLA_WORKER_OMP_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd "$ROOT"
mkdir -p "$LOGDIR" "$HF_HOME"
exec 9>"$LOGDIR/queue.lock"
flock -n 9 || { echo "This timing-fix queue is already running." >&2; exit 73; }
log() { echo "[$(date -Iseconds)] $*" | tee -a "$LOGDIR/queue.status"; }
trap 'rc=$?; log "queue_exit=$rc"; echo "$rc" > "$LOGDIR/exit_code"' EXIT

"$PYTHON" - "$ROOT" "$MANIFEST" "$LOGDIR" <<'PY'
import hashlib, importlib.metadata, json, pathlib, subprocess, sys
root, manifest, logdir = map(pathlib.Path, sys.argv[1:])
payload = json.loads(manifest.read_text())
recorded = payload.pop("manifest_sha256")
actual = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
if recorded != actual:
    raise SystemExit("Training protocol manifest hash mismatch")
for group in ("source_sha256", "asset_sha256"):
    for name, expected in payload[group].items():
        digest = hashlib.sha256()
        with (root / name).open("rb") as handle:
            for block in iter(lambda: handle.read(8 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"Frozen {group} mismatch: {name}")
git = ["git", "-c", f"safe.directory={root}"]
subprocess.run(git + ["diff", "--exit-code", "HEAD", "--", *payload["source_sha256"]], check=True, stdout=subprocess.DEVNULL)
runtime = {
    "status": "PASS", "manifest_sha256": recorded,
    "git_commit": subprocess.check_output(git + ["rev-parse", "HEAD"], text=True).strip(),
    "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "accelerate", "datasets", "timm")},
    "gpus": payload["gpu_ids"], "effective_batch": payload["effective_batch"],
}
(logdir / "runtime_preflight.json").write_text(json.dumps(runtime, indent=2, sort_keys=True) + "\n")
print(json.dumps(runtime, sort_keys=True), flush=True)
PY

admit() {
  "$PYTHON" - "$ROOT" "$LOGDIR" <<'PY'
import datetime, json, pathlib, shutil, subprocess, sys
root, logdir = map(pathlib.Path, sys.argv[1:])
snapshot = subprocess.check_output([
    "nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits", "-i", "1,2,3,5",
], text=True)
rows = {int(row.split(",")[0]): int(row.split(",")[1]) for row in snapshot.strip().splitlines()}
if set(rows) != {1, 2, 3, 5} or min(rows.values()) < 28672:
    raise SystemExit(f"GPU admission failed (need 28672 MiB free per card): {rows}")
free_bytes = shutil.disk_usage(root).free
if free_bytes < 50 * 1024**3:
    raise SystemExit("Training disk admission failed: need at least 50 GiB free")
record = {"time": datetime.datetime.now().astimezone().isoformat(), "free_mib": rows, "disk_free_bytes": free_bytes}
with (logdir / "gpu_admission.jsonl").open("a") as handle:
    handle.write(json.dumps(record, sort_keys=True) + "\n")
print(json.dumps(record, sort_keys=True), flush=True)
PY
}

run_train() {
  local stage="$1" arm="$2" config run_id timestamp run_dir expected
  local -a overrides=()
  config="$CONFIGDIR/acrosswam2_robotwin_${arm}_h36_timefix_a10040_s0.yaml"
  run_id="$($PYTHON - "$config" <<'PY'
import sys, yaml
print(yaml.safe_load(open(sys.argv[1]))["run_id"])
PY
)"
  timestamp="${stage}_${arm}_timefix_20261012_s0"
  run_dir="$ROOT/results/acrosswam2_robotwin/timefix_20261012/${timestamp}+${run_id}"
  expected=25000
  if [[ "$stage" == smoke ]]; then
    expected=200
    overrides=(--trainer.max_train_steps 200 --trainer.num_warmup_steps 20
      --trainer.eval_interval 100 --trainer.eval_batches 4
      --trainer.save_interval 100000 --trainer.logging_frequency 5)
  fi
  if [[ -f "$run_dir/checkpoints/final_step_${expected}/checkpoint_complete.json" ]]; then
    log "SKIP completed stage=$stage arm=$arm"
    return
  fi
  [[ ! -e "$run_dir" ]] || { log "Refusing existing incomplete run: $run_dir"; return 74; }
  git -c "safe.directory=$ROOT" diff --exit-code HEAD -- starVLA experiments/run_scripts/run_robotwin_flow_timefix_20261012.sh >/dev/null
  admit
  log "START stage=$stage arm=$arm steps=$expected GPUs=$CUDA_VISIBLE_DEVICES effective_batch=96 run=$run_dir"
  LAWAM_RUN_TIMESTAMP="$timestamp" "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node 4 \
    -m starVLA.training.train_starvla --config_yaml "$config" "${overrides[@]}" \
    2>&1 | tee "$LOGDIR/${stage}_${arm}.log"
  [[ -f "$run_dir/checkpoints/final_step_${expected}/checkpoint_complete.json" ]] || {
    log "Missing final checkpoint for $stage/$arm"; return 66;
  }
  "$PYTHON" - "$run_dir" "$arm" <<'PY'
import json, math, pathlib, sys
root, arm = pathlib.Path(sys.argv[1]), sys.argv[2]
rows = [json.loads(line) for line in (root / "summary.jsonl").read_text().splitlines() if line]
metrics = [row["metrics"] for row in rows if row.get("metrics", {}).get("val/action_mse") is not None]
if not metrics or any(not math.isfinite(float(row["val/action_mse"])) for row in metrics):
    raise SystemExit("No finite validation action metric; refusing next stage")
if arm == "e2dflow" and not any(float(row.get("val/future_mse", 0)) > 0 for row in metrics):
    raise SystemExit("No valid future-feature supervision; refusing next stage")
PY
  log "COMPLETE stage=$stage arm=$arm steps=$expected"
}

run_train smoke e2dflow
run_train formal e2dflow
run_train formal e1flow
log "All timing-fix training stages completed"
