# Week 1 Setup — LaWAM × Tiangong

## Environment

```bash
cd /path/to/LaWAM
conda create -n lawam python=3.10 -y
conda activate lawam
pip install -U pip
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation || true
pip install -e .
pip install mujoco==3.3.2 av pyarrow pandas pillow
```

## Required weights (paths expected by train YAMLs)

| Asset | Local path |
|-------|------------|
| Qwen3-VL-2B | `results/Checkpoints/qwen3_weights` |
| DINOv3 | `weights/dinov3-vitb16-pretrain-lvd1689m` |
| LAM | `latent_action_model/logs/dino_large_vae/lam_release` |
| LaWAM pretrain | `results/Checkpoints/pretrain/lawam_pretrain` |

See root `README.md` Model Preparation for `hf download` commands.

## GPU allocation (default)

| Node | Role |
|------|------|
| 4×A10 | Primary SFT (`train_tiangong.sh`) |
| 2×4090 #1 | Dataset generation / MuJoCo render / eval |
| 2×4090 #2 | Parallel short SFT / ablations |

## Embodiment registration (done in code)

- Tags: `tiangong_gripper` → projector **5**, `tiangong_dex` → projector **6**
- Robot types: `tiangong_gripper`, `tiangong_dex`, `tiangong_blocks`, `tiangong_weigh`
- Data mixes: `tiangong_gripper`, `tiangong_blocks`, `tiangong_weigh`, `tiangong_dex_mix`

## Dataset bootstrap (W1 deliverable)

```bash
python examples/Tiangong/data_tools/generate_scripted_lerobot_dataset.py \
  --task gripper --num-episodes 150 --overwrite
# Expected: dataset/tiangong_gripper_v0/ with meta/, data/, videos/
```

Targets:

- `dataset/tiangong_gripper_v0/` ≥ 150 episodes
- (W2) `dataset/tiangong_blocks_v0/` ≥ 200
- (W2) `dataset/tiangong_weigh_v0/` ≥ 200

## Smoke checklist

1. Import check: `python -c "import starVLA, torch; print(torch.cuda.device_count())"`
2. Config resolve: `python -c "from starVLA.dataloader.gr00t_lerobot.mixtures import DATASET_NAMED_MIXTURES; print(DATASET_NAMED_MIXTURES['tiangong_gripper'])"`
3. Sim smoke: `python examples/Tiangong/sim/smoke_sim.py --task gripper`
4. Optional 1k-step train smoke:

```bash
bash examples/Tiangong/train_tiangong.sh gripper \
  --trainer.max_train_steps 1000 \
  --run_id gripper_smoke
```

## Notes

- MuJoCo XMLs under `examples/Tiangong/sim/` are **MVP placeholders**. Swap in official TienKung URDF/`with_hands` assets when available; keep observation/action key contracts stable.
- Scripted demos prove the LeRobot ↔ LaWAM path; replace with teleop for real SR claims.
