# DexMimicGen × LaWAM

Train LaWAM on DexMimicGen PandaDex demos, then evaluate / visualize in robosuite.

## Scope (v0)

PandaDex only (action_dim=24):

| Env | HDF5 |
|-----|------|
| `TwoArmBoxCleanup` | `two_arm_box_cleanup.hdf5` |
| `TwoArmDrawerCleanup` | `two_arm_drawer_cleanup.hdf5` |
| `TwoArmLiftTray` | `two_arm_lift_tray.hdf5` |

## Layout

```text
examples/DexMimicGen/
  setup_sim.sh                 # install robosuite + dexmimicgen conda env
  data_tools/convert_hdf5_to_lerobot.py
  sim/env_wrapper.py
  eval_files/
    model2dexmimicgen_interface.py
    eval_dexmimicgen.py
    auto_eval_scripts/run_dexmimicgen_eval.sh
starVLA/config/training/train_dexmimicgen_pandadex.yaml
```

## 0) Install simulation env (separate from lawam)

```bash
cd /9950backfile/zhangyafei/LaWAM
bash examples/DexMimicGen/setup_sim.sh
```

Optional playback of an existing demo:

```bash
conda activate dexmimicgen
export MUJOCO_GL=egl
python /9950backfile/zhangyafei/dexmimicgen/scripts/playback_datasets.py \
  --dataset /9950backfile/zhangyafei/dexmimicgen_datasets/generated/two_arm_box_cleanup.hdf5 \
  --n 1
```

## 1) Convert HDF5 → LeRobot

Smoke (4 episodes):

```bash
cd /9950backfile/zhangyafei/LaWAM
# any env with h5py/pandas/pyarrow/imageio|av
python examples/DexMimicGen/data_tools/convert_hdf5_to_lerobot.py \
  --hdf5-dir /9950backfile/zhangyafei/dexmimicgen_datasets/generated \
  --output-root dataset \
  --max-episodes 4 \
  --overwrite
```

Full conversion (all three PandaDex files):

```bash
python examples/DexMimicGen/data_tools/convert_hdf5_to_lerobot.py \
  --hdf5-dir /9950backfile/zhangyafei/dexmimicgen_datasets/generated \
  --output-root dataset \
  --overwrite
```

Output: `dataset/dexmimicgen_pandadex_v0/`

## 2) Train

```bash
conda activate lawam
cd /9950backfile/zhangyafei/LaWAM
bash train_lawam.sh starVLA/config/training/train_dexmimicgen_pandadex.yaml
# or distributed:
# bash train_lawam_distributed.sh starVLA/config/training/train_dexmimicgen_pandadex.yaml
```

## 3) Eval + visualize

Terminal A / script starts the policy server in `lawam`, then runs rollouts.
Prefer using DexMimicGen Python for the env process:

```bash
export LAWAM_PYTHON=/path/to/lawam/bin/python
export DEXMIMICGEN_PYTHON=/path/to/dexmimicgen/bin/python
export MUJOCO_GL=egl
SAVE_VIDEO=1 bash examples/DexMimicGen/eval_files/auto_eval_scripts/run_dexmimicgen_eval.sh \
  results/Checkpoints/dexmimicgen/pandadex/<run>/final_model/pytorch_model.pt \
  TwoArmBoxCleanup \
  10
```

Artifacts:

```text
results/eval_runs/dexmimicgen/TwoArmBoxCleanup/
  eval_report.json
  server.log
  videos/trial_XXX_ok|fail.mp4
```

## Notes

- Action vector is 24-D and padded to LaWAM `flow_cfg.action_dim=32` during training.
- Cameras: `agentview` + both eye-in-hand views, resized to 256².
- GR1 / parallel-gripper DexMimicGen tasks are intentionally out of scope for v0.
