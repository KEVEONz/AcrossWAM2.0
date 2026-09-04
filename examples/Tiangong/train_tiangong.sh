#!/usr/bin/env bash
# Convenience wrappers for Tiangong month-1 SFT launches.
set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"

TASK="${1:?Usage: $0 <gripper|blocks|weigh|dex_mix> [extra train_lawam.sh args...]}"
shift || true

case "${TASK}" in
  gripper) CFG="starVLA/config/training/train_tiangong_gripper.yaml" ;;
  blocks) CFG="starVLA/config/training/train_tiangong_blocks.yaml" ;;
  weigh) CFG="starVLA/config/training/train_tiangong_weigh.yaml" ;;
  dex_mix) CFG="starVLA/config/training/train_tiangong_dex_mix.yaml" ;;
  *)
    echo "Unknown task: ${TASK}" >&2
    exit 1
    ;;
esac

echo "[train_tiangong] task=${TASK} cfg=${CFG}"
bash train_lawam.sh "${CFG}" "$@"
