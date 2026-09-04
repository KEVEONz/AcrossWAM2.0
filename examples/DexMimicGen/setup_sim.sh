#!/usr/bin/env bash
# Install robosuite + DexMimicGen in a dedicated conda env for simulation eval.
# Do NOT mix this with the LaWAM training env.
set -euo pipefail

ENV_NAME="${ENV_NAME:-dexmimicgen}"
PYTHON_VERSION="${PYTHON_VERSION:-3.10}"
INSTALL_ROOT="${INSTALL_ROOT:-/9950backfile/zhangyafei}"
ROBOSUITE_DIR="${ROBOSUITE_DIR:-${INSTALL_ROOT}/robosuite}"
DEXMIMICGEN_DIR="${DEXMIMICGEN_DIR:-${INSTALL_ROOT}/dexmimicgen}"

echo "[setup] conda env=${ENV_NAME} python=${PYTHON_VERSION}"
if ! command -v conda >/dev/null 2>&1; then
  echo "conda not found on PATH" >&2
  exit 1
fi

# conda activate references PS1; keep nounset happy in non-interactive shells.
export PS1="${PS1:-}"
# shellcheck disable=SC1091
source "$(conda info --base)/etc/profile.d/conda.sh"

if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  conda create -n "${ENV_NAME}" "python=${PYTHON_VERSION}" -y
fi
conda activate "${ENV_NAME}"

python -m pip install -U pip setuptools wheel
python -m pip install "numpy" "h5py" "imageio" "imageio-ffmpeg" "opencv-python-headless"

# Prefer local zip extracts / existing trees; fall back to shallow git clone.
if [[ ! -f "${ROBOSUITE_DIR}/pyproject.toml" && ! -f "${ROBOSUITE_DIR}/setup.py" ]]; then
  if [[ -f "${INSTALL_ROOT}/robosuite-master.zip" ]]; then
    echo "[setup] extracting ${INSTALL_ROOT}/robosuite-master.zip"
    rm -rf "${ROBOSUITE_DIR}"
    unzip -q -o "${INSTALL_ROOT}/robosuite-master.zip" -d "${INSTALL_ROOT}"
    mv "${INSTALL_ROOT}/robosuite-master" "${ROBOSUITE_DIR}"
  else
    git clone --depth 1 https://github.com/ARISE-Initiative/robosuite.git "${ROBOSUITE_DIR}"
  fi
fi
python -m pip install -e "${ROBOSUITE_DIR}"
# Pin MuJoCo to the version known to work with this cluster's EGL stack.
python -m pip install "mujoco==3.3.2" "opencv-python==4.10.0.84" "opencv-python-headless==4.10.0.84" "scipy==1.11.4"

if [[ ! -f "${DEXMIMICGEN_DIR}/setup.py" ]]; then
  if [[ -f "${INSTALL_ROOT}/dexmimicgen-main.zip" ]]; then
    echo "[setup] extracting ${INSTALL_ROOT}/dexmimicgen-main.zip"
    rm -rf "${DEXMIMICGEN_DIR}"
    unzip -q -o "${INSTALL_ROOT}/dexmimicgen-main.zip" -d "${INSTALL_ROOT}"
    mv "${INSTALL_ROOT}/dexmimicgen-main" "${DEXMIMICGEN_DIR}"
  else
    git clone --depth 1 https://github.com/NVlabs/dexmimicgen.git "${DEXMIMICGEN_DIR}"
  fi
fi
python -m pip install -e "${DEXMIMICGEN_DIR}"

# Extra deps used by LaWAM eval clients talking to the policy server.
python -m pip install \
  "websockets>=12" \
  "msgpack>=1.0" \
  "json-numpy" \
  "omegaconf" \
  "rich"

echo "[setup] smoke: random actions in TwoArmBoxCleanup (offscreen)"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
# Avoid picking up the repo root as a namespace package.
cd /tmp
python "${DEXMIMICGEN_DIR}/scripts/demo_random_action.py" --env TwoArmBoxCleanup

echo "[setup] done."
echo "  conda activate ${ENV_NAME}"
echo "  export DEXMIMICGEN_HOME=${DEXMIMICGEN_DIR}"
echo "  export DEXMIMICGEN_PYTHON=$(command -v python)"
echo "  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl"
