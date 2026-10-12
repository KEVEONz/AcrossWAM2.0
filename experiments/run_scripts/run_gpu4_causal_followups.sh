#!/usr/bin/env bash
# After the confirmed live language screen exits, run world gate and seed-0 GPU4 rerun.
set -euo pipefail
ROOT="/9950backfile/zhangyafei/AcrossWAM2.0"
cd "$ROOT"
mkdir -p logs/gpu4_followups
exec 9>logs/gpu4_followups/followups.lock
flock -n 9 || { echo "GPU4 follow-up queue already running" >&2; exit 73; }
trap 'rc=$?; echo "$rc" > logs/gpu4_followups/followups.status' EXIT

LANG_SESSION=language_cf_full_gpu4
LANG_STATUS=logs/language_cf/full_queue.status
if tmux -S /tmp/acrosswam2.sock has-session -t "$LANG_SESSION" 2>/dev/null; then
  echo "[$(date -Is)] waiting for confirmed language session $LANG_SESSION"
  while tmux -S /tmp/acrosswam2.sock has-session -t "$LANG_SESSION" 2>/dev/null; do
    sleep 30
  done
fi
[[ -f "$LANG_STATUS" && "$(cat "$LANG_STATUS")" == 0 ]] || {
  echo "language full queue not terminal PASS; refusing causal followups" >&2; exit 65;
}

echo "[$(date -Is)] START E2D/E2R world gate-zero on GPU4"
bash experiments/run_scripts/run_world_gate_cf_gpu4.sh \
  2>&1 | tee -a logs/gpu4_followups/world_gate.log
echo "[$(date -Is)] START seed0 four-arm GPU4 re-evaluation"
SEED=0 MODE=auto bash experiments/run_scripts/run_mature_multiseed_postflight_gpu4.sh \
  2>&1 | tee -a logs/gpu4_followups/seed0_rerun.log
echo "GPU4 causal followups complete"
