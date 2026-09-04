#!/usr/bin/env bash
# Full DexMimicGen PandaDex -> LeRobot v3.0 conversion.
#
# Replaces the 2-episode smoke output in dataset/dexmimicgen_pandadex_v0 with the
# full three dual-PandaDex tasks. Only these three are action_dim=24; the other six
# HDF5 files in generated/ are different embodiments and are deliberately excluded.
#
#   two_arm_box_cleanup      1016 demos  ~231 frames/ep
#   two_arm_drawer_cleanup   1026 demos  ~290 frames/ep
#   two_arm_lift_tray        1033 demos  ~500 frames/ep
#   -> ~3075 episodes, ~1.05M frames, x3 cameras = ~3.15M frames to encode
#
# Source images are 84x84; the converter upsamples to 256x256. That adds no
# information, but it matches what the sim eval wrapper renders
# (examples/DexMimicGen/sim/env_wrapper.py defaults camera_heights/widths=84),
# so train and eval stay consistent. Do not "fix" the resolution on one side only.
#
# Run in the libero env: it is the one with h5py + pyarrow + pandas + imageio(libx264)
# + cv2 all present. The converter imports no starVLA code, so this is safe.
set -uo pipefail
cd /9950backfile/zhangyafei/LaWAM
unset LD_LIBRARY_PATH || true

PY=/9950backfile/zhangyafei/envs/libero/bin/python

echo "=== DEX FULL CONVERT START $(date) ==="
"$PY" examples/DexMimicGen/data_tools/convert_hdf5_to_lerobot.py \
  --hdf5-dir /9950backfile/zhangyafei/dexmimicgen_datasets/generated \
  --output-root dataset \
  --tasks two_arm_box_cleanup two_arm_drawer_cleanup two_arm_lift_tray \
  --overwrite
echo "=== DEX FULL CONVERT DONE exit=$? $(date) ==="
