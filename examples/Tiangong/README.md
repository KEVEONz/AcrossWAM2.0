# Tiangong × LaWAM — Month-1 Post-Training

Simulation-first pipeline for three MVP tasks on Tiangong:

| Task | Dataset mix | Train config | MVP (sim) |
|------|-------------|--------------|-----------|
| Gripper pick-place | `tiangong_gripper` | `train_tiangong_gripper.yaml` | SR ≥ 50% |
| Dex blocks (2-stack) | `tiangong_blocks` | `train_tiangong_blocks.yaml` | SR ≥ 25% |
| Precise weighing | `tiangong_weigh` | `train_tiangong_weigh.yaml` | SR ≥ 25%, ±10% mass |

## Quick start

```bash
# 0) From LaWAM repo root, generate scripted LeRobot v3 datasets (bootstrap)
python examples/Tiangong/data_tools/generate_scripted_lerobot_dataset.py --task all --overwrite

# 1) Smoke MuJoCo scenes
python examples/Tiangong/sim/smoke_sim.py --task gripper
python examples/Tiangong/sim/smoke_sim.py --task blocks
python examples/Tiangong/sim/smoke_sim.py --task weigh

# 2) Train (4xA10 recommended)
bash examples/Tiangong/train_tiangong.sh gripper
bash examples/Tiangong/train_tiangong.sh blocks
bash examples/Tiangong/train_tiangong.sh weigh

# 3) Eval
bash examples/Tiangong/eval_files/auto_eval_scripts/run_tiangong_eval.sh \
  results/Checkpoints/tiangong/gripper/<run>/final_model/pytorch_model.pt gripper 50

# 4) Package demos
bash examples/Tiangong/package_month1_demos.sh
```

## Layout

```text
examples/Tiangong/
  data_tools/generate_scripted_lerobot_dataset.py
  sim/                      # MuJoCo XML + env wrappers
  eval_files/               # policy client + eval loop
  train_tiangong.sh
  package_month1_demos.sh
starVLA/config/training/train_tiangong_*.yaml
docs/week1_setup.md
docs/failure_analysis.md
docs/month1_report.md
docs/real_smoke_checklist.md
```

Scripted datasets are for **pipeline bootstrap**. Replace with teleop demos under the same `dataset/tiangong_*_v0` names before claiming production SR.
