# Qwen3.5-0.8B Backbone Compression Report

状态截至 2026-08-10。本报告记录 Qwen3.5-0.8B 主干换装、LIBERO 闭环评测和 L1
部署精简的最终结果。这里的实现仍使用 `LaWAMFramework`；“AcrossWAM/AcrossVAM”目前是
项目拟议的新命名，尚未在代码中定义为独立架构，不能把命名本身当作额外方法贡献。

## 1. 结论

Qwen3.5-0.8B 换装达到预设验收目标：在与 Qwen3-VL-2B 基线完全一致的 LIBERO
四套件协议下，新模型成功率为 **97.45%（1949/2000）**，基线为
**98.00%（1960/2000）**。逐 episode 配对差值为 **−0.55 个百分点**，精确 McNemar
检验 **p=0.2664**，没有显著退化。

L1 部署精简后，推理唯一参数量为 **1472.6M**。相对原始 LaWAM 的 2555.2M，累计减少
约 **1082.6M（42.4%）**；相对换装后未精简模型的 1883.8M，L1 继续减少
411.1M（21.8%）。精简 checkpoint 的所有推理可达张量逐比特不变，并已通过生产加载器
的 CPU 物化烟测。

## 2. 实验协议

| 项目 | Qwen3-VL-2B 基线 | Qwen3.5-0.8B |
|---|---|---|
| checkpoint | `20260716_103334+libero_sft_from_pretrain` | `20260808_205112+libero_qwen35_0p8b_sft` |
| 评测套件 | LIBERO-10 / Object / Goal / Spatial | 相同 |
| 每任务 trials | 50 | 50 |
| 每套件 episodes | 500 | 500 |
| seed | 0 | 0 |
| 总 episodes | 2000 | 2000 |

配对键为 `(suite, task_id, episode_idx)`。两个评测使用相同 seed 和 episode 顺序，四个
suite 均为 500/500 完整配对，无缺失样本。

## 3. 闭环结果

| Suite | Qwen3-VL-2B | Qwen3.5-0.8B | 差值 | A-only / B-only | McNemar p |
|---|---:|---:|---:|---:|---:|
| LIBERO-10 | 96.6%（483/500） | 95.0%（475/500） | −1.6 | 22 / 14 | 0.2430 |
| LIBERO-Object | 99.2%（496/500） | 99.4%（497/500） | +0.2 | 2 / 3 | 1.0000 |
| LIBERO-Goal | 96.8%（484/500） | 96.8%（484/500） | 0.0 | 15 / 15 | 1.0000 |
| LIBERO-Spatial | 99.4%（497/500） | 98.6%（493/500） | −0.8 | 7 / 3 | 0.3438 |
| **总体** | **98.0%（1960/2000）** | **97.45%（1949/2000）** | **−0.55** | **46 / 35** | **0.2664** |

机器可读结果见 `docs/metrics/libero_qwen35_0p8b_paired.json`。上述结果说明压缩模型满足
“相对 98.0% 基线下降不超过 2 个百分点”的预设门槛，但不等价于证明两个模型性能完全
相同；目前证据是未检测到显著差异。

## 4. 训练与部署验证

完整 SFT 于 2026-08-09 结束：25,000/25,000 steps，用时约 11h39m，最终
`train_loss=0.01428`，`val_mse_score=0.00231347`。

部署精简验证包含两层：

1. 张量级等价：1078/1078 个保留张量逐比特一致；321 个训练专用 key（411.1M）被删；
   718 个重复别名 key 均可由保留 key 逐比特复现；无无法解释的缺失。
2. 生产加载烟测：`baseframework.from_pretrained` 成功加载精简 checkpoint，实例化
   `LaWAMFramework`；VLM、LAM decoder、VLM-to-LAM、flow head、ACT query 和 flow query
   均存在。结果见 `docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json`。

尚未在 2026-08-10 运行精简 checkpoint 的闭环烟测，因为当时 8 张 GPU 全部处于 100%
利用率。张量等价和 CPU 加载均已通过，但 GPU forward/模拟器链路仍需在空闲卡上完成。

## 5. 复现命令

```bash
PYTHONPATH=tools python -m unittest tools/test_compare_libero_eval.py -v

python tools/compare_libero_eval.py \
  --a results/eval_runs/libero/libero_sft_self/20260719_185241_official \
  --b results/eval_runs/libero/libero_qwen35_0p8b_sft/20260809_160827_official \
  --label-a qwen3_vl_2b --label-b qwen35_0p8b \
  --output-json docs/metrics/libero_qwen35_0p8b_paired.json

/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/verify_deploy_checkpoint.py \
  --src-ckpt results/Checkpoints/libero/20260808_205112+libero_qwen35_0p8b_sft/final_model/pytorch_model.pt \
  --slim-ckpt results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt

/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/smoke_deploy_checkpoint.py \
  --ckpt results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt \
  --output-json docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json
```

有空闲 GPU 后运行一任务、一 episode 的闭环烟测：

```bash
CKPT_PATH=results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt \
STAR_VLA_PYTHON=/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
LIBERO_PYTHON=/9950backfile/zhangyafei/envs/libero/bin/python \
LIBERO_HOME=/9950backfile/zhangyafei/LIBERO \
GPU_ID=0 EVAL_GPU_ID=0 MAX_TASKS=1 NUM_TRIALS_PER_TASK=1 NUM_WORKERS=1 \
SAVE_VIDEOS=False LIBERO_RUN_GROUP=libero_qwen35_0p8b_slim \
RUN_TAG=deploy_smoke \
bash examples/LIBERO/eval_files/auto_eval_scripts/run_libero_suite_benchmark.sh \
  "$CKPT_PATH" libero_10 0
```

## 6. 下一门槛

1. 在空闲 GPU 上完成精简 checkpoint 的单 episode 闭环烟测。
2. 将 Qwen3.5-0.8B 配置迁移到 RoboTwin，先做训练和单任务闭环 smoke，再决定是否启动完整 SFT。
3. 若继续使用 AcrossWAM/AcrossVAM 名称，先给出代码级定义和配置映射；在此之前，实验表中应写
   “LaWAM with Qwen3.5-0.8B backbone”。
