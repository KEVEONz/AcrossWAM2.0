# 本机 A100 日程补跑报告（9/30–10/7，2026-10-07）

本报告记录在新主机（8×A100-PCIE-40GB，仅使用物理 GPU4–7，不抢占外部进程）上按
[`acrosswam2_schedule_update_20260922.md`](../acrosswam2_schedule_update_20260922.md) 补跑 9/30–10/7 事项的实绩。
所有 200-step 结果都是**单 seed 冒烟/工程门**，不构成效果结论；mock/fixture 结果未用于任何效果表述。

## 0. 逐日结论

| 日期 | 事项 | 状态 | 关键证据 |
|---|---|---|---|
| 9/30 | WAM1 同协议 LIBERO 复测 | ⛔ BLOCKED | 本机无 WAM1 checkpoint（原在旧主机 `/9950backfile`）；也未安装 LIBERO 仿真器。 |
| 10/1 | Qwen3-VL-2B C2：2-step / 200-step DDP / 断点恢复 / round-trip | ✅ PASS | 四项 round-trip 门全部通过（§2）。 |
| 10/2 | 迁移冒烟：新 core / 复用 core / 仅训练 adapter + 表示对齐 | ✅ PASS（工程门） | 三臂各 200 step；冻结审计通过；CKA 见 §3。 |
| 10/3 | 真实 VAM2 runner / feature taps 联调 | ✅ PASS | 真实 Wan2.2-TI2V-5B + E03 release 权重在子进程中运行；streaming state 未交付（§4）。 |
| 10/5 | Golden request/response + 投影对齐 | ✅ PASS（含一次修正） | 首次 256×256 输入为分布外，修正为 VAM2 原生 480×832 契约后重跑；编码器 parity 相对 L2≈0.17%（§4）。 |
| 10/6 | G4 判定 + E3 200-step | ⚠️ 接口门 PASS / 效果门 NOT MET | E3（VAM2 target）val action MSE 0.111 vs E2R 0.045（同数据同预算，单 seed，200 step）（§5）。 |
| 10/4 | Action Flow 200-step 冒烟（no-world vs direct） | ✅ 冒烟 PASS / 正式 25k 未跑 | 两臂各 200 step 完成（§6）。 |
| 10/7 | RoboTwin E1 200-step、单任务部署 rollout、正式 E1 | ✅ 冒烟 PASS / ✅ 部署链路打通 / 🔄 正式 E1 运行中 | 冒烟 val MSE 0.164→0.023；协议锁定源码下单任务 rollout 0/3（工程门）；正式 E1 已启动，step 2500 自动 rollout 已排队。 |

## 1. 主机、路径与资源约束

- 项目根：`/data/models/AcrossWAM2.0`（`/data/Across/AcrossWAM2.0` 为软链）。WAM 环境 `/root/miniforge3/envs/acrosswam2`（torch 2.6）；VAM2 环境 `/root/AcrossVAM2.0/.venv`（torch 2.4，含 flash-attn/peft）。
- 冻结的历史 YAML 未改动；本机副本均在 `starVLA/config/training/local/`，只替换 `model_path`、target `checkpoint`、`data_root_dir` 等主机路径。
- 队列脚本 `experiments/run_scripts/run_local_a100_schedule.sh`：拒绝 GPU0–3，启动前检查每卡空闲显存（默认 ≥36000 MiB），日志在 `logs/local_a100/`。
- 16:45 起 GPU4 被外部作业（`openpi-fingertip`，约 34.8 GiB）占用；未终止、未抢占。

## 2. 10/1 Qwen3-VL-2B C2

配置 `local/acrosswam2_libero_qwen3vl_c2_a10040_s0.yaml`（VLM 冻结、adapter-only，per-device batch 4）。

| 阶段 | 资源 | 结果 |
|---|---|---|
| 2-step | GPU4 单卡 batch1 | 完成，step1 val MSE 0.246 |
| 200-step DDP | GPU4–7，四卡 | 7.7 it/s；val action MSE 0.154（50）→0.116（100）→0.108（150）→0.105（200） |
| resume→201 | GPU4–7 | 从 `final_step_200` 恢复，第 201 步保存成功 |

Round-trip 审计（`tools/acrosswam2/check_c2_checkpoint_roundtrip.py`，报告 `results/acrosswam2/qwen3vl_c2_ddp200_s0+acrosswam2_libero_qwen3vl_c2_s0/c2_roundtrip_report.json`）：

- `final_model/pytorch_model.pt` 与 accelerate `model.safetensors` 的 774 个公共张量逐位一致；唯一差异 `lm_head.weight` 是与 `embed_tokens` 绑定的别名，被 safetensors 去重，已核验两者逐位相等。
- 保存→重载逐位一致；两份模型在 2 个固定 val batch 上的前向 loss 逐位一致。
- resume 201 vs 200：仅 137/138 个可训练张量变化，冻结 VLM 张量无变化。

## 3. 10/2 Qwen3-VL 迁移冒烟

三臂共用同一配置族（`local/acrosswam2_libero_qwen3vl_transfer_{new,reuse,adapter}_a10040_s0.yaml`）：Qwen3-VL-2B 冻结，单卡 batch16，200 step，seed 0。core 合同改为与 Qwen3.5 E1 a10040 相同（无语言 token、无 FiLM），以便复用 core 时无形状改动。

- **复用 core 初始化**：从 Qwen3.5 E1（本机 5000-step）导出 core-only 检查点 `results/acrosswam2/transfer_init/qwen35_e1_a10040_s0_core_only.pt`（含 manifest/SHA-256）。必须剔除 `policy_backend.adapter.model.*`：relaxed loader 只按名称+形状过滤，否则可能把同形状的 Qwen3.5 视觉塔权重写进 Qwen3-VL。加载日志：仅 `resampler.input_projection.weight`（1024→512 vs 2048→512）因形状不同未迁移；其 bias（512）形状相同被复用。
- **仅训练 adapter**：新增 `trainer.freeze.core_mode: frozen`（`AcrossWAM2Framework.apply_training_freeze_policy`），冻结 `action_expert` 与 `fusion`；默认行为不变。

分析（`tools/acrosswam2/analyze_qwen3vl_transfer.py` → `results/acrosswam2/qwen3vl_transfer_analysis_20261007.json`，128 个 val 样本；两套 loader 逐样本 action/state 一致已断言）：

| 臂 | val action MSE@200 | 与 Qwen3.5 E1 context 的线性 CKA | action_expert 相对初始化漂移 |
|---|---|---|---|
| 新 core | 0.0898 | 0.401 | —（随机初始化） |
| 复用 core | 0.0972 | 0.330 | 0.73% |
| 仅训练 adapter | 0.0985 | 0.352 | 0（84/84 张量逐位不变） |

冻结门：adapter-only 臂 action_expert/fusion 未变、resampler 已训练；复用臂 core 已训练——全部 PASS。三臂之间 context CKA 为 0.83–0.89。200 step 单 seed 下三臂差异很小，不支持“复用 core 更好”的结论；这只是兼容性/迁移通路的工程证据。

## 4. 10/3 + 10/5 C6-REAL：真实 VAM2 runner 与 golden

- 交付权重：Wan2.2-TI2V-5B + S1 flowfix LoRA（r8，q/k/v/o）+ E03 PCGrad seed20260926 step-1000 的 LoRA 与 TrackVisibilityAdapter（block15，gate≈0.025）。
- `tools/acrosswam2/vam2_real/vam2_native_runner.py`（VAM2 解释器）只接受原生 `acrossvam2.interfaces.schema` 的 `VAMInput`、返回 `VAMOutput`（schema `vam2-interface-v0.1`）；`starVLA/model/framework/acrosswam2/vam2_real_bridge.py` 负责 WAM↔native 映射与带硬超时的子进程调用。
- **空间契约修正**：第一次 golden 直接送入 256×256 LIBERO 帧，生成帧与上下文无关（PSNR 8–10 dB）。核对 VAM2 训练配置（structure grid `[5,15,26]`）与 loader `_resize_crop` 后确认为分布外输入。bridge 现在按 VAM2 原生契约“等比放大覆盖 480×832 + 中心裁剪”（PIL Lanczos），crop box 写入请求 metadata；GT/persistence 指标在同一空间计算。
- Golden（`results/vam2_golden_20261007_native480x832/golden_report.json`）：两个不同任务样本；五个门（native import、真实前向、WAM 输出校验、跨进程确定性 max diff=0、负测）全部 PASS。负测：未来帧进入 context、block-causal、双相机、陈旧 episode、目标时间不一致均被拒；state/action 不进入 native 请求；5 s 硬超时生效；改采样 seed 改变请求哈希。
- 时间语义：native 10 fps/17 帧；+0.2 s 只能映射到 RGB 帧，latent 网格（0.4 s 步长）在 +0.2 s 标为无效、在 +0.4 s 有效。
- 诊断 PSNR（480×832 空间，非效果指标）：第 0 帧重建 50.4/52.3 dB；VAM2 +0.2 s 预测 23.4/22.7 dB，低于 persistence 25.8/28.0 dB。
- 单样本前向约 7 s、峰值 31.1 GiB（含 T5）。streaming state 与 block-causal 模式未交付，bridge 对这两项 fail-closed。

## 5. 10/6 G4 与 E3 200-step

**E3 target 编码器**（`starVLA/model/framework/acrosswam2/vam2_target_encoder.py`，`target.encoder_name: acrossvam2_e03_dit_block15`）：帧按原生契约缩放到 480×832 → Wan2.2 VAE → LoRA 合并后的 DiT block0–15（t=0，固定空 prompt T5 context `artifacts/vam2_target/null_text_context_umt5xxl.pt`）→ 加 structure adapter 门控反馈 → 15×26 token 平均池化为 8×8=64 slot，宽 3072，再经固定随机投影到 512。Wan 模块不注册进 `nn.Module`，因此不进 DDP 同步、不写入 WAM checkpoint（E3 与 E2R 的 `final_model` 均为 1.8 GB）。

**Parity**（`tools/acrosswam2/vam2_real/check_target_encoder_parity.py` → `encoder_parity.json`）：与 VAM2 解释器中完整模型 + 原生 hook 相比，余弦≈1.0000、相对 L2 0.17–0.18%（WAM 侧 SDPA 与 VAM2 侧 flash 之间 0.12–0.15%），属 bf16 数值噪声。

**G4 接口门**：golden、版本/权重 hash、representation kind、时间语义、泄漏审计均 PASS → 允许启动 E3 200-step。

**E3 冒烟**（同数据、同预算、仅 target 编码器不同；residual world；2 GPU×batch48=96；200 step；seed 0）：

| 臂 | target | val action MSE@100 | @200 | 速度 | 峰值显存 |
|---|---|---|---|---|---|
| E2R | OpenCLIP ConvNeXt-L | 0.0659 | **0.0449** | 5.1 s/it | ~21 GiB |
| E3 | VAM2 DiT block15 | 0.1215 | 0.1112 | 11.6 s/it | ~27 GiB |

两臂 future/anchor loss 处于不同特征空间，不可直接比较。**G4 效果门（E3 同数据同预算优于 E2R）在本冒烟中不成立**；单 seed 200 step 不足以判负，但不支持把 E3 推进长训，也不得宣称 VAM2 teacher 增益。

## 6. 10/4 Action Flow 冒烟

本机副本 `local/acrosswam2_libero_flow_{no_world,direct}_a10040_s0.yaml`，GPU5/6/7、effective batch 96、`ACROSSWAM2_FLOW_SAMPLE_SEED=20261004`、200 step：

| 臂 | val action MSE@100 | @200 | 速度 |
|---|---|---|---|
| no-world Flow | 0.1602 | 0.1192 | 3.1 s/it，~11 GiB/卡 |
| direct-world Flow | 0.1650 | 0.1151 | 4.2 s/it |

冒烟门通过。冻结协议中的每臂 25k 正式训练（估计每臂 ≥20 h）和 `libero_10` 闭环未执行；后者还需要本机安装 LIBERO 仿真器。

## 7. 10/7–10/11 RoboTwin

- **E1 200-step 冒烟**（`local/acrosswam2_robotwin_e1_smoke_a10040.yaml`，GPU4）：16D action/state、12 步 horizon、episode split manifest；1.3 s/it，峰值约 8.5 GiB；val action MSE 0.164（50）→0.078（100）→0.026（150）→0.023（200）。冒烟门通过。
- **正式 E1**（`local/acrosswam2_robotwin_e1_a10040_s0.yaml`，GPU5/6/7，batch 32×3，25k step，每 2500 step 保存）：16:45 启动，约 3.5 s/it；首个 checkpoint 预计 step 2500（约 2.4 h 后），完整 25k 约 24 h。
- **RoboTwin 仿真器**：RoboTwin 2.0 装在 `/data/models/robotwin`（conda env `robotwin`：sapien 3.0.0b1、mplib 0.2.1、CuRobo v0.7.8、torch 2.4.1；资产经 hf-mirror 下载，安装记录见 `/data/models/robotwin/INSTALL_LOG.md`）。冻结协议锁定的 RoboTwin 源码对应 commit `6e75b8b`（57 个 pinned 文件 SHA-256 全部一致），以 git worktree 放在 `/data/models/robotwin/RoboTwin_protocol`；`main` 分支的 `_base_task.py` 已与协议不一致，不用于评测。
- **GPU 隔离**：NVIDIA Vulkan 驱动会无视 `CUDA_VISIBLE_DEVICES`，在物理 GPU0 上建约 6 MiB 的图形上下文（安装阶段的首次冒烟测试发生过一次）。此后 RoboTwin 进程都在 mount namespace 中以 `/dev/null` 遮蔽 `/dev/nvidia0-3`，并按 UUID 指定 CUDA 设备（`/data/models/robotwin/tools/run_robotwin_bridge_isolated.sh`）；实测 GPU0–3 无本作业占用。
- **单任务部署 rollout**（工程门）：policy server（WAM 环境，bf16，GPU7）加上仓库自带的 `robotwin_batch_bridge.py` 客户端；冒烟 checkpoint；`beat_block_hammer`、`demo_randomized`；协议控制合同为 eef 16D、30 Hz、12 步 replan、无 ensemble；seed 100000–100002。结果 0/3 成功，每回合都跑满 400 步上限，bridge exit 0。视频显示机械臂按策略动作运动（`results/eval_runs/robotwin_deploy_smoke_20261007/episode1_strip.png`）。这证明数据合同、归一化、server/client 和仿真链路已打通；200-step 模型完成不了任务属于预期，**不是策略效果结果**。
- **正式 E1 改为八卡（10/7 17:53 起）**：经用户授权使用全部 8 张卡后，原 3 卡运行（GPU 5–7，每卡 batch 32，3.43 s/step，跑到 step 1048）被停止，部分输出归档在 `results/acrosswam2_robotwin/ABORTED_3gpu_step1048_robotwin_e1_a10040_s0`。新运行从 step 0 开始，配置为 `acrosswam2_robotwin_e1_a10040_8gpu_s0.yaml`：8 卡、每卡 batch 12，effective batch 仍是 96，优化器、调度、数据合同、验证样本数与 run_id 都不变；另外关闭了 gradient checkpointing（只省掉重算，梯度相同，每卡约 33 GB）。速度 1.41 s/step，预计 10/8 约 03:45 完成 25k 步。为避免混合拓扑，没有从 3 卡的 step-1000 checkpoint 续训。
- **正式 E1 完成（10/8 04:13）**：25k 步共 10.2 h；val action MSE 从 step 2500 的 0.0069 降到 best step 22500 的 0.00113，step 25000 为 0.00114。同一单任务 rollout（`beat_block_hammer`、`demo_randomized`、seed 100000–100002）在 step 2500 和 best step 22500 上都是 0/3，每回合跑满 400 步。step 22500 的视频显示左臂移到桌面中央后基本停住，没有去拿右侧的锤子（`results/eval_runs/robotwin_deploy_e1_step22500/episode0_strip.png`）。离线误差很低而闭环为 0，疑点首先是部署合同（ee 动作语义、左右臂顺序、归一化、夹爪取反）或评测配置与训练数据分布不一致，尚未排查，**不能当作策略效果结论**。
- **0/3 的排查结论（10/8–10/10）**：部署合同没有问题。
  - 仿真器 reset 时的末端位姿与数据集首帧逐位一致（`[-0.298,-0.314,0.942,…]`，四元数 0.7/0.714，夹爪 1=张开）；脚本专家轨迹的夹爪范围 0–1、位置范围都落在数据集统计内。
  - 把专家末端位姿轨迹原样用 `take_action(action_type="ee")` 回放，175 步后 `eval_success=True`，跟踪误差均值 1.4 mm、最大 3.2 mm。ee 动作语义、左右臂顺序、四元数顺序、夹爪方向全部正确。
  - 部署链路的开环校验（验证集 12 个 episode × 3 个时刻，三相机帧 + 16D 状态 + 指令经 `ModelClient` 送进 policy server，对比数据集真值）：12 步末端位置误差均值 1.4 cm、末步 2.2 cm，夹爪误差 0.006，四元数 |dot| 最小 0.997。真值位移超过 5 cm 的 15 个窗口里，预测优于“保持不动”的有 14 个。
  - 数据集与仿真的头相机画面同属一套 RoboTwin 场景（`results/eval_runs/robotwin_contract_debug_20261008/dataset_vs_sim_head.png`），分辨率差（480×640 与 240×320）由客户端统一缩放到 256×256。
  - 因此 0/3 是策略在该任务上的真实结果，不是合同 bug。step 22500 在 `beat_block_hammer` 上：`demo_randomized` 0/13、`demo_clean` 0/5；`adjust_bottle` 的 `demo_clean` 也是 0/5，而 `demo_randomized` 1/12；`click_alarmclock` 的 `demo_clean` 0/5、`demo_randomized` 3/16。成功率随任务变化，与是否随机化无关。
- **全量 50 任务评测未完成；“并发互相拖死、加卡不加速”是误判（10/10 更正）**。step 计数用 `\r` 覆盖同一行，回合一结束就归零，60 秒快照经常读到同一个或更小的数字。按 `run.log` 的回合完成时间重算：8 卡、每卡 1 个仿真槽时，400 步任务约 110–140 s/回合，与单卡隔离的 124–165 s 同一量级，卡数近似线性。跑得最久的一次（10/8 22:20–22:50，30 分钟后被中止）每张卡完成 12–16 个短任务回合。照这个速度，50 任务 × 50 回合大约 8 卡 15–20 小时（步数上限 1200 的任务更久）。4–5 天是单卡的时间。中止前的部分结果（`results/eval_runs/robotwin_full50_randomized/ABORTED_*`，每次都从 seed 0 重跑，没有任务跑满 50 回合）：`click_alarmclock` 3/16、`adjust_bottle` 1/12、`click_bell` 1/14，其余已开始的任务为 0。这些数字来自被中止的运行，不能当作协议结果。
- **单回合约两分多钟的原因**：`take_action(action_type="ee")` 对左右臂各调用一次 `plan_path`，即每步一次 CuRobo `plan_single`（`envs/_base_task.py`）。单独进程的 py-spy 里规划占约 55%，取观测占约 18%（同一文件把相机 shader 设为光线追踪，32 spp、路径深度 8、OIDN）。策略推理不是大头。回合之间 `_try_seed_once` 先跑脚本专家 `play_once()`，这个 seed 被专家跑通才接受，这一段没有 step 计数。
- **E1 预备评测（10/10，50 任务 × 10 回合）**：best step 22500，冻结协议的其余设置不变（`demo_randomized`、SEED=0、12 步 replan、BF16、无 ensemble），8 卡、每卡 1 槽，`experiments/run_scripts/robotwin_full50_eval.sh` 设 `ROBOTWIN_TEST_NUM=10`。49 个任务跑满，合计 11/490（2.2%）；`put_object_cabinet` 跑到 0/6 时为让出 GPU 给 flow 训练而中止。结果在 `results/eval_runs/robotwin_full50_randomized_n10/deploy_e1_a10040_s0_step22500__demo_randomized/`。
- **与 WAM1 RoboTwin 配方的差距**（`starVLA/config/training/train_robotwin_qwen35_0p8b.yaml`，公开 randomized 成功率 87–91%）：WAM1 训练 100k 步 × batch 256，E1 为 25k × 96（样本量约 1/10）；WAM1 用 flow matching DiT 动作头（1024 维、16 层、10 步积分、horizon 50 即 1.2 s），E1 用 L1 回归头（512 维、4 层、horizon 12 即 0.4 s）；WAM1 不用状态输入，E1 用。
- **E1-Flow h36（10/10–10/11）**：配置 `local/acrosswam2_robotwin_e1flow_h36_a10040_8gpu_s0.yaml`，相对 E1 同时改变动作头与预测时域：flow（512 维、4 层、4 步积分、训练时间采样 Beta(1.5, 1.5)），horizon 36（1.2 s），部署时每 12 步重规划。训练 10/10 20:54–10/11 07:23，1.51 s/step；validation-best 为 step 24500，val action MSE 0.00244。部署包 `results/acrosswam2_robotwin/deploy_e1flow_h36_a10040_s0_best`（导出 PASS）。同口径 50 任务 × 10 回合：**136/500（27.2%）**，42 个任务有成功；只算与 E1 共同的 452 个 seed 为 28.3% 对 2.4%。回合前的专家 seed 筛选（`_try_seed_once`）不完全确定，因此 23 个任务有一两个 seed 与 E1 不同。这组联合改动对应约 12 倍的成功率差异；由于 L1 使用 horizon 12、Flow 使用 horizon 36，尚不能单独归因于动作头，也不足以验证“L1 回归平均掉多模态示教”的解释；仍为 0 的 8 个任务以长程/多物体为主。结果在 `results/eval_runs/robotwin_full50_randomized_n10/deploy_e1flow_h36_a10040_s0_best__demo_randomized/`。
- **E1-Flow 冻结协议 50 × 50（10/11 13:20 启动）**：同一部署包，结果写入 `results/eval_runs/robotwin_full50_randomized/deploy_e1flow_h36_a10040_s0_best__demo_randomized/e1flow_h36_a10040_s0_best_full50`，日志 `logs/local_a100/robotwin_e1flow_full50.log`。调度偏差：7 卡（GPU4 被他人任务占约 28 GB，避开）、每卡 1 槽。预计 10/12 上午完成。
- **首个正式 checkpoint 的自动 rollout**：`experiments/run_scripts/robotwin_first_ckpt_rollout.sh` 已在后台等待 `steps_2500`。到点后它会导出 validation-best deploy 包（`results/acrosswam2_robotwin/deploy_e1_a10040_s0_step2500`），等到 GPU7 至少有 12 GB 空闲显存（八卡训练期间不够，所以实际会在训练结束后运行，不与训练抢显存），再用同一隔离 rollout 跑 3 回合，状态写入 `results/eval_runs/robotwin_deploy_e1_step2500/status.txt`。

## 8. 回归

`pytest tests/acrosswam2`（CPU）：126 passed、2 failed。两项失败都依赖旧主机产物：`test_action_flow_ablation_contract`（冻结 manifest 记录 `/9950backfile/...` 绝对路径）和 `test_s0_parameter_audit`（缺旧主机 seed-0 mature 结果目录），与本次改动无关。新增 `tests/acrosswam2/test_vam2_real_bridge_spatial.py`（2 passed）。

## 9. 本次新增/修改的代码

- 修改：`starVLA/model/framework/acrosswam2_framework.py`（`freeze.core_mode`）、`starVLA/model/framework/acrosswam2/targets.py`（注册 VAM2 encoder）、`starVLA/model/framework/acrosswam2/vam2_real_bridge.py`（原生空间契约）、`tools/acrosswam2/run_vam2_golden.py`。
- 新增：`starVLA/model/framework/acrosswam2/vam2_target_encoder.py`、`tools/acrosswam2/vam2_real/check_target_encoder_parity.py`、`tools/acrosswam2/check_c2_checkpoint_roundtrip.py`、`tools/acrosswam2/analyze_qwen3vl_transfer.py`、`tests/acrosswam2/test_vam2_real_bridge_spatial.py`、`starVLA/config/training/local/` 下的迁移/E3/RoboTwin 配置。
- 观察：仓库根 `final_model/pytorch_model.pt`（10/5 迁移遗留，350 MB）zip 结构损坏、不可加载，不是 WAM1 权重。
