# 实验启动脚本

这些脚本原先散落在 `/tmp`，是 `docs/` 里每一个数字的实际来源。
2026-08-07 迁移打包时收进仓库——`/tmp` 会被清理，其中
`run_placement_topup.sh` 已经丢失，按运行记录重建。

**迁移后必须改的三处**（每个脚本头部都有）：

| 变量 | 本机取值 | 说明 |
|---|---|---|
| `STAR_VLA_PYTHON` | `/public/duyinglong/miniconda3/envs/openltm/bin/python` | 主环境，在别人的 conda 下 |
| `ROBOTWIN_PYTHON` | `/9950backfile/zhangyafei/envs/robotwin/bin/robotwin_python_vk` | Vulkan 包装器，不是裸 python |
| `GPU_IDS` / `CUDA_VISIBLE_DEVICES` | 因当时空闲情况而异 | 见下方"卡的选择不是随意的" |

---

## 语言 grounding 线（对应 `docs/lang_cfg_and_slimming_progress.md`）

按实验顺序，每一行的结论都写在文档对应小节：

| 脚本 | 产出 | 文档 |
|---|---|---|
| `run_stage0_lang_gap.sh` | seen/unseen × clean/randomized 四臂 | §1.1 |
| `analyze_instruction_gap.py` | 量化 unseen 轴为何测不出东西（Jaccard 0.72） | §1.2 |
| `run_stage0b_lang_ablation.sh` | 语言消融臂（−76.4 点） | §1.3 |
| `run_stage0c_mirrored_direction.sh` | 镜像方向探针，首次 | §1.4 |
| `run_stage0d_mirror_100.sh` | 镜像探针补到 100 episodes/任务 | §1.4 |
| `run_stage1_lang_cfg_train.sh` | CFG 微调（20k 步，28h22m） | §2.3 |
| `run_stage1_sweep_primary.sh` | CFG checkpoint 的 4 个 scale 扫描 | §2.4 |
| `run_baseline_cfg_sweep.sh` | **基线**上的同一套扫描（判定微调是否必要） | §2.5 |
| `run_placement_probe.sh` | 基线落点探针（发现指标本身是错的） | §2.6 |
| `run_placement_probe_cfg.sh` | CFG@3.0 落点探针 | §2.7 |
| `run_placement_topup.sh` | 镜像臂补到 300 episodes | §2.8 |
| `run_topup_missing.sh` | 补跑上一步被渲染器崩溃吃掉的部分 | §2.8 |
| `run_slim_verify.sh` | 参数瘦身的张量级等价性验证 | §三 |
| `analyze_vocab_trim.py` | L3 词表裁剪的可行性估算 | §六.11 |

落点主指标已经固化为 `tools/language_placement_metrics.py`。注意基线补跑是按任务拆开的：
left 使用 `topup_mirrored_baseline_20260807_142419`，right 使用
`topup2_mirrored_baseline_20260807_192008`；不要把早期被渲染失败污染的整批汇总重复计入。

```bash
python tools/language_placement_metrics.py --instruction-mode mirrored \
  --arm baseline=results/eval_runs/robotwin/20260717_030940_robotwin_sft_from_pretrain__demo_clean/placeprobe_mirrored_20260806_232747 \
  --arm baseline=results/eval_runs/robotwin/20260717_030940_robotwin_sft_from_pretrain__demo_clean/topup_mirrored_baseline_20260807_142419 \
  --arm baseline=results/eval_runs/robotwin/20260717_030940_robotwin_sft_from_pretrain__demo_clean/topup2_mirrored_baseline_20260807_192008 \
  --arm cfg_s3=results/eval_runs/robotwin/20260729_081520_robotwin_lang_cfg__demo_clean/cfgplaceprobe_mirrored_s3.0_20260807_014918 \
  --arm cfg_s3=results/eval_runs/robotwin/20260729_081520_robotwin_lang_cfg__demo_clean/topup2_mirrored_cfgs3_20260807_192008 \
  --output-json docs/metrics/language_placement_metrics.json
```

## 灵巧手线（对应 `docs/dexmimicgen_setup.md`）

| 脚本 | 产出 |
|---|---|
| `run_dex_full_convert.sh` | HDF5 → LeRobot v3.0 全量转换（3075 episodes，1h48m） |
| `run_dex_usestate_ablation.sh` | `use_state` 双臂训练（各 15000 步） |

闭环判决实验用的是仓库内的
`examples/DexMimicGen/eval_files/auto_eval_scripts/run_usestate_ablation_eval.sh`，
不在这个目录。

## SteerViT 线（早期，已停止）

`run_robotwin_steer_*.sh`、`run_steer_stage*.sh`、`run_rw_*.sh`。
这条线的归因失败（schedule / 步数 / 超参同时变动）正是后来语言 CFG
坚持"scale 只做推理期环境变量"的原因，见 §2.2。

## 参数压缩：Qwen3.5-0.8B 换装

| 脚本 / 配置 | 用途 |
|---|---|
| `smoke_qwen35_0p8b_load.py` | 契约烟测：加载、`<ACT_PH>` resize、hidden=1024、embedding 可训 |
| `run_qwen35_0p8b_smoke_train.sh` | 契约烟测 + LIBERO 30-step 训练烟测 |
| `run_qwen35_0p8b_libero_sft.sh` | 全量 LIBERO 25k SFT（`qwen35vla311`，7 卡） |
| `run_qwen35_0p8b_libero_eval.sh` | 官方 4-suite 闭环评测（50 trials/task，4 卡并行） |
| `starVLA/config/training/train_libero_qwen35_0p8b.yaml` | 完整 25k-step LIBERO SFT 配置 |
| `run_qwen35_0p8b_robotwin_smoke_train.sh` | Qwen 契约 + RoboTwin 30-step 训练门槛 |
| `run_qwen35_0p8b_robotwin_sft.sh` | 通过 smoke 后启动 100k-step RoboTwin SFT |
| `run_qwen35_0p8b_robotwin_eval.sh` | `MODE=smoke/official` 的 RoboTwin 闭环入口 |
| `starVLA/config/training/train_robotwin_qwen35_0p8b.yaml` | 与 RoboTwin 基线只差 7 个归因允许字段 |
| L1 部署导出 | `python tools/export_deploy_checkpoint.py --src-ckpt …/final_model/pytorch_model.pt --out-dir results/Checkpoints/deploy/<name>_slim`；产物示例：`deploy/libero_qwen35_0p8b_sft_slim`（1883.8M→1472.6M） |

必须用 `envs/qwen35vla311`（transformers 5.x）。`openltm` 的 transformers 4.57 没有 `Qwen3_5ForConditionalGeneration`，不要为了这条线去升级 openltm。
RoboTwin 正式脚本固定目标全局 batch=256，并会按 `NUM_PROCESSES` 自动计算梯度累积；
当前支持 1/2/4/8/16 个进程，避免卡数变化成为额外实验变量。

### 已完成结果（2026-08-10）

- 25k SFT 完整结束，最终 `val_mse_score=0.00231347`。
- 官方四套件：Qwen3.5-0.8B **97.45%（1949/2000）**，Qwen3-VL-2B 基线
  **98.0%（1960/2000）**；逐 episode 配对差值 −0.55 点，McNemar p=0.2664。
- L1 精简部署为 **1472.6M**，1078/1078 个保留张量逐比特一致，生产加载器 CPU 烟测通过。
- 完整报告：`docs/qwen35_0p8b_compression_report.md`。

配对统计：

```bash
python tools/compare_libero_eval.py \
  --a results/eval_runs/libero/libero_sft_self/20260719_185241_official \
  --b results/eval_runs/libero/libero_qwen35_0p8b_sft/20260809_160827_official \
  --label-a qwen3_vl_2b --label-b qwen35_0p8b \
  --output-json docs/metrics/libero_qwen35_0p8b_paired.json
```

精简加载烟测：

```bash
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/smoke_deploy_checkpoint.py \
  --ckpt results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt \
  --output-json docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json
```

---

## 环境搭建

| 脚本 | 用途 |
|---|---|
| `build_curobo.sh` | 编译 curobo（CUDA kernel，RoboTwin 依赖） |
| `build_p3d.sh` | 从源码编译 pytorch3d |
| `dl_robotwin_assets.sh` | 下载 RoboTwin 的 30G 资产包（迁移时未打包） |

---

## 卡的选择不是随意的

脚本里的 `GPU_IDS` 反映的是当时哪几张卡空闲，不是需求：
0–5 长期被其他作业占用，6 属于另一位用户，只有 7 稳定空闲
（`docs/dexmimicgen_setup.md` 末节有当时的归属记录）。
后期几个脚本把 `ROBOTWIN_NUM_SLOTS` 从 4 降到 3，也是为了绕开
显存紧张时 Vulkan 渲染器 `cannot create buffer` 的崩溃。
**在新机器上这些值都应该按实际情况重设。**
