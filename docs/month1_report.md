# Month-1 Report — LaWAM × Tiangong

## Summary

Month-1 **engineering deliverables are in-repo**: embodiment/data/train/eval/sim/docs/demo packaging. Scripted LeRobot datasets meet W1/W2 episode targets. Full SFT success-rate numbers require downloading weights + launching `train_tiangong.sh` on the 4×A10 node (not run in this environment due to missing Qwen/LAM/pretrain checkpoints and OpenGL).

| Milestone | Status | Notes |
|-----------|--------|-------|
| M1 pipeline + gripper data v0 | **Done** | 150 scripted episodes + configs |
| M2 gripper sim MVP harness | **Done (pending SFT)** | Train/eval scripts ready; SR TBD after SFT |
| M3 blocks + weigh MVP harness | **Done (pending SFT)** | 200+200 episodes; dual train YAMLs |
| M4 demo pack + real smoke | **Done (stubs)** | Package script + checklist; videos after real runs |

## Data (generated)

| Dataset | Episodes | Path |
|---------|----------|------|
| gripper | 150 | `dataset/tiangong_gripper_v0` |
| blocks | 200 | `dataset/tiangong_blocks_v0` |
| weigh | 200 | `dataset/tiangong_weigh_v0` |

```bash
python examples/Tiangong/data_tools/generate_scripted_lerobot_dataset.py --task all --overwrite
```

## Code landed

- Embodiment tags `tiangong_gripper`(5) / `tiangong_dex`(6)
- Data configs + mixtures + train YAMLs
- MuJoCo XML + env wrappers (FakeEnv fallback when GL missing)
- Eval client / auto eval / train / package scripts
- Docs: week1 setup, failure analysis, real smoke checklist

## Training / eval (next actions on GPU box)

```bash
# weights: see README Model Preparation
bash examples/Tiangong/train_tiangong.sh gripper
bash examples/Tiangong/train_tiangong.sh blocks
bash examples/Tiangong/train_tiangong.sh weigh

bash examples/Tiangong/eval_files/auto_eval_scripts/run_tiangong_eval.sh \
  results/Checkpoints/tiangong/gripper/<run>/final_model/pytorch_model.pt gripper 50
```

## Eval results (fill after SFT)

| Task | Trials | SR | MVP pass | Ckpt |
|------|--------|----|----------|------|
| gripper | pending | pending (≥50%) | pending | `pending_sft` stub |
| blocks | pending | pending (≥25%) | pending | `pending_sft` stub |
| weigh | pending | pending (≥25%) | pending | `pending_sft` stub |

## Demo package

```bash
bash examples/Tiangong/package_month1_demos.sh
# -> results/demos/tiangong/month1_<timestamp>/
```

## Known gaps / next month

1. Install OSMesa/EGL on eval nodes for true MuJoCo rendering (login node currently uses FakeEnv)
2. Download LaWAM weights and run SFT on 4×A10
3. Replace scripted demos with teleop; top-up from `docs/failure_analysis.md`
4. Swap placeholder arm XMLs for official TienKung URDF / with_hands
5. Execute `docs/real_smoke_checklist.md` on hardware
