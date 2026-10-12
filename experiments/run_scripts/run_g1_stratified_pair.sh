#!/usr/bin/env bash
set -euo pipefail

ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
LAUNCHER="$ROOT/experiments/run_scripts/run_acrosswam2_libero_smoke.sh"
LOG_DIR="$ROOT/logs/g1"
mkdir -p "$LOG_DIR"

export CUDA_VISIBLE_DEVICES=0,1,2,3

echo "[$(date --iso-8601=seconds)] starting task-stratified E1 baseline"
LAWAM_RUN_TIMESTAMP=g1_e1_strat_ddp2000 \
  bash "$LAUNCHER" strat_ddp2000 2>&1 | tee "$LOG_DIR/e1_strat_ddp2000.log"

echo "[$(date --iso-8601=seconds)] baseline complete; starting task-stratified E1-Lang"
LAWAM_RUN_TIMESTAMP=g1_e1_lang_strat_ddp2000 \
  bash "$LAUNCHER" strat_lang_ddp2000 2>&1 | tee "$LOG_DIR/e1_lang_strat_ddp2000.log"

echo "[$(date --iso-8601=seconds)] G1 paired training complete"
