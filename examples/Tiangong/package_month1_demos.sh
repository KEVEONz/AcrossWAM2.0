#!/usr/bin/env bash
# Package month-1 Tiangong demo artifacts (ckpts, reports, videos placeholders).
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="results/demos/tiangong/month1_${STAMP}"
mkdir -p "${OUT}"/{gripper,blocks,weigh,docs,scripts}

copy_if_exists() {
  local src="$1" dst="$2"
  if [[ -e "${src}" ]]; then
    mkdir -p "$(dirname "${dst}")"
    cp -a "${src}" "${dst}"
    echo "copied ${src} -> ${dst}"
  else
    echo "MISSING ${src}" | tee -a "${OUT}/MISSING.txt"
  fi
}

copy_if_exists "docs/week1_setup.md" "${OUT}/docs/week1_setup.md"
copy_if_exists "docs/failure_analysis.md" "${OUT}/docs/failure_analysis.md"
copy_if_exists "docs/month1_report.md" "${OUT}/docs/month1_report.md"
copy_if_exists "docs/real_smoke_checklist.md" "${OUT}/docs/real_smoke_checklist.md"

for task in gripper blocks weigh; do
  copy_if_exists "results/eval_runs/tiangong/${task}/eval_report.json" \
    "${OUT}/${task}/eval_report.json"
  # Prefer newest checkpoint directory if present.
  CKPT_ROOT="results/Checkpoints/tiangong/${task}"
  if [[ -d "${CKPT_ROOT}" ]]; then
    LATEST="$(ls -dt "${CKPT_ROOT}"/*/ 2>/dev/null | head -1 || true)"
    if [[ -n "${LATEST}" ]]; then
      copy_if_exists "${LATEST}" "${OUT}/${task}/ckpt"
    fi
  fi
  mkdir -p "${OUT}/${task}/videos"
  cat >"${OUT}/${task}/videos/README.md" <<EOF
Place demo mp4 files here:
- demo_01.mp4
- demo_02.mp4
- demo_03.mp4
EOF
done

cp examples/Tiangong/train_tiangong.sh "${OUT}/scripts/"
cp examples/Tiangong/eval_files/auto_eval_scripts/run_tiangong_eval.sh "${OUT}/scripts/"

cat >"${OUT}/MANIFEST.md" <<EOF
# Tiangong Month-1 Demo Package

Generated: ${STAMP}

Contents:
- docs/: setup, failure analysis, month report, real smoke checklist
- gripper|blocks|weigh/: eval reports, ckpt (if available), video placeholders
- scripts/: train / eval helpers

MVP thresholds (sim):
- gripper SR >= 50%
- blocks SR >= 25%
- weigh SR >= 25% (+/-10% mass)
EOF

echo "Demo package ready: ${OUT}"
