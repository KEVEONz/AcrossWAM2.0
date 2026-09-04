# LaWAM 交接文档

状态截至 2026-08-10；8 月 7 日迁移打包后补入 Qwen3.5-0.8B 压缩结果。
这份文档是**入口和索引**——每条线的完整论证在各自的专题文档里，
这里只给结论、当前位置、以及"下一个人该从哪儿动手"。

---

## 项目是什么

LaWAM 是一个 VLA 策略：在**冻结的视觉特征空间**（DINOv3）里预测未来观测特征，
把它当作**潜在视觉子目标**来驱动动作生成。基座是 Qwen3-VL-2B-Instruct，
动作头是 conditional flow matching。

三个仿真基准都已打通：RoboTwin（主）、LIBERO、DexMimicGen（灵巧手）。

---

## 五条线的当前状态

| 线 | 状态 | 一句话结论 |
|---|---|---|
| 语言 grounding / CFG | **结论已定，有权衡** | guidance 把冲突指令下的遵循率从 27.4% 提到 50.3%（p=1e-05），代价是约 10% 的非冲突放置做不完 |
| 参数瘦身 L1 | **已交付** | −411.1M（−16.1%），张量级证明零质量损失，可直接投产 |
| Qwen3.5-0.8B 换装 | **LIBERO 判决完成** | 97.45% vs 98.0%，配对 p=0.2664；叠加 L1 后 1472.6M（相对原模型 −42.4%） |
| 参数瘦身 L2/L3 | 未开始 | 组合上限 2555M → 1697M（−34%），L2 需要一次约 3 天的对照 SFT |
| MiniCPM-V 换装 | **已评估，不建议** | 只省 223M，不如 L1 单项，且要付换环境/重训/重验的全部代价 |
| 灵巧手 `use_state` | **判决完成** | 开启本体感受在闭环里**显著有害**（22.7% → 4.0%，p=4.3e-06） |
| SteerViT | 已停止 | 归因失败（多个变量同时变动），教训见下 |

Qwen3.5-0.8B 的完整证据和复现命令见 `docs/qwen35_0p8b_compression_report.md`。它已经达到
旧 L2/L3 组合路线的参数目标且更小，因此除非论文需要同架构剪层消融，不应再把旧主干上的
L2/L3 作为近期主线。

---

## 1. 语言 grounding：这条线的关键在于"指标错了两次"

完整论证：`docs/lang_cfg_and_slimming_progress.md`

这条线值得单独强调，因为**两次结论反转都来自指标而不是模型**：

**第一次**：立项门槛用的是 RoboTwin 自带的 `seen→unseen` 泛化差距。实测只有 +0.5 点，
按门槛这条线该毙掉。但量化后发现 `unseen` 模板与 `seen` 的最近邻 Jaccard 高达 0.72，
且**释义永远不会与画面矛盾**——这个轴在原理上就测不出指令遵循度。
改用自建的"镜像方向探针"（只翻转 left/right 一个词，画面无任何线索）后，
测出策略有约 40% 的 episode 无视指令。缺口是真的，只是原来的尺子看不见。

**第二次**：镜像探针用的是比值式遵循度 `1 − P(成功|镜像)/P(成功|正确)`，
两条曲线都停在 60–68%，看起来像天花板。给评测加上逐 episode 落点记录后发现，
这个比值把"策略在冲突指令下崩溃"计成了"遵循"——**崩溃越多，测出的遵循度越高**。
真实的条件遵循率（完成放置的 episode 中落在被指示一侧的比例）只有 27.4%，
而旧指标报 61.5%。

换成正确指标后，之前"不显著"的结论翻了过来：

| | 完成放置 n | 条件遵循率 | 崩溃率 |
|---|---|---|---|
| 基线 @1.0 | 190 | **27.4%** [21.0, 33.7] | 36.7% |
| CFG @3.0 | 185 | **50.3%** [43.1, 57.5] | 38.3% |

Fisher p = 1.0e-05，CI 不重叠，+22.9 个百分点；**崩溃率纹丝不动**（p=0.74），
所以这不是靠把策略推垮换来的。旧指标在同一组对比上只动了 +4.8 点——
它把要测的效应压掉了约三分之二。

**代价是真实的**：correct 臂崩溃率从 1% 升到 10%。预注册判据"遵循度上升 **且**
不掉点"的前半句显著通过，后半句失败。

> 顺带一个干净的负结果，可单独报告：**CFG 式 guidance 迁移到 VLA 上，
> 若不专门训练无条件分支就会失效**。在未微调的基线上直接加 guidance 只是在砸策略
> （correct 94.9% → 52.0%，不一致对 45:3），遵循度反而非单调。
> `lang_dropout_prob: 0.1` 的作用不是提高遵循度，而是把无条件分支训成校准过的先验，
> 使 guidance 从破坏性操作变成可控旋钮。

### 下一步（按优先级）

1. **用新指标重扫 scale**（1.0/1.5/2.0/3.0）。现有的四点曲线全部基于旧指标，
   其"最优工作点"被崩溃率污染过，scale 3.0 未必最优。**不需要重训，只是评测。**
2. **补 8 任务的不掉点约束臂**。correct 臂 10% 的崩溃率使这一臂比原计划更关键——
   它是唯一能说明 guidance 在非冲突任务上是否安全的证据。
3. **解释崩溃率**。同一策略非冲突指令下崩溃 1%、冲突指令下 37%，
   且对 guidance 强度完全不敏感。这说明它由别的东西决定，与遵循度通路解耦。
   **目前完全未解释，可能比遵循度本身更值得研究。**

### 已知的方法论限制

- 全部 50 个 RoboTwin 任务里**只有 a2b 这一对**能构造"一词冲突"，
  主指标的任务覆盖面只有 2 个，外推能力有限。要让它成为可信主指标，
  需要自建更多"同场景、指令决定目标"的任务。
- 语言消融臂在阶段 1 之后不再可比——微调让模型见过了 `uncond_instruction`。

---

## 2. 灵巧手：一个被闭环推翻的离线 null

完整论证：`docs/dexmimicgen_setup.md`

`use_state`（本体感受）的消融值得记住，因为**离线和闭环给出了完全相反的图景**：

| | 离线 val_mse | 闭环成功率 |
|---|---|---|
| `use_state: false` | 0.01172 | **22.7%** (34/150) |
| `use_state: true` | 0.01187 | **4.0%** (6/150) |
| | 打平，p=0.20 | **p=4.3e-06** |

离线完全测不出差异，闭环相差近 6 倍。这是**因果混淆 / copycat 问题**的典型指纹：
本体感受与上一步动作高度相关，教师强制下"抄状态"是预测下一动作的捷径，
离线误差毫不吃亏；一旦闭环、状态开始漂移，捷径失效且误差自我放大。

**实践结论**：`use_state: false` 保持默认，现在有闭环证据而不只是"省 34.7M 参数"。
若将来要重新引入，必须配套打断捷径的手段（状态 dropout / 加噪 / 只喂与动作弱相关的分量），
不能直接开开关。

**同时也要记住我最初的假设错在哪**：我从"84×84 看不清手指 + 近一半动作方差来自手指"
推出"必须给本体感受"。推理链看着合理，结论是反的。

### 评测保真度上限

用演示真值动作回放只有 **14/25 = 56%**——这套环境只能复现一半多的演示轨迹，
最可能是版本漂移（`env_args` 记录 robosuite 1.5.1，当前是 1.5.2 + MuJoCo 3.3.2）。
所以**绝对成功率被系统性低估，不能与论文数字直接比较**；
但两臂跑在同一环境、同一批布局上，配对比较依然成立。

策略本身是健康的：开环动作预测 nRMSE **0.046**。

---

## 3. 两个影响全局的工程修复

**视频读取（`starVLA/dataloader/gr00t_lerobot/video.py`）**：
`get_frames_by_timestamps` 在 seek 之后逐帧走到目标时间戳，
却对**每一个走过的帧**都调用 `to_ndarray`——而只有最终选中那帧会被用到。
这些 mp4 由 imageio/libx264 默认参数写出，272 帧里只有 2 个关键帧，
等于做了 100 倍多余的 RGB 转换。把转换推迟到选定之后：

| | 每样本耗时 |
|---|---|
| 修复前 | 9.962 s |
| 修复后 | **0.429 s（×23.2）** |

训练从数据饥饿（ETA 200+ 小时，GPU 利用率 0%）变为计算受限（GPU 90–98%）。
**这个 bug 对 RoboTwin/LIBERO 同样存在**，只是那边 episode 更短、症状不明显。

**DexMimicGen 闭环评测脚手架的三个静默 bug**：图像上下颠倒、
`env_configuration` 缺失导致场景几何错误、反归一化用了 q01/q99 而训练用的是 min/max。
三个都表现为"成功率 0%"且**不抛任何错**。修复细节见专题文档。
新增的诊断工具留在 `examples/DexMimicGen/eval_files/`：
`replay_demo_check.py`（判定脚手架是否可信）、
`openloop_action_check.py`（判定策略是否健康）、
`closedloop_from_demo_init.py`（隔离重置分布）。
**遇到 0% 成功率时先跑前两个，能立刻分开"脚手架坏了"和"策略不行"。**

---

## 4. 三条方法论教训

这三条是这几个月里代价最大的经验，值得在开新实验前读一遍：

1. **先验证指标能测到你要测的东西。** 语言线两次结论反转都源于此，
   第一次浪费了立项判断，第二次差点把一个显著的正结果记成"未证明"。
   便宜的做法：先构造一个你**确知**答案的对照臂，看指标动不动。

2. **离线指标看不见闭环失效模式。** `use_state` 在离线上完全打平，
   闭环差 6 倍。凡是涉及"误差累积""分布漂移"的假设，离线 MSE 在原理上就测不了。

3. **一次只动一个变量，且要能证明只动了一个。** SteerViT 那条线之所以废掉，
   是 schedule / 步数 / 超参同时变。语言 CFG 因此坚持把 guidance scale 做成
   **纯推理期环境变量**（`LAWAM_LANG_CFG_GUIDANCE_SCALE`），
   `scale=1.0` 时公式精确退化为 `v_cond`——所以对照臂就是同一份权重换个环境变量，
   不存在任何 schedule 混淆。这是这套设计最重要的方法论优势。
   同理，`use_state` 消融发起前先验证了翻转它只新增 4 个张量、
   不改变任何已有张量形状，两臂从同一 pretrain 载入完全相同的权重集合。

---

## 5. 关键路径速查

```
基线 SFT        results/Checkpoints/robotwin/20260717_030940+robotwin_sft_from_pretrain
语言 CFG        results/Checkpoints/robotwin_lang/20260729_081520+robotwin_lang_cfg
瘦身部署        results/Checkpoints/deploy/robotwin_sft_baseline_slim
Qwen3.5 LIBERO  results/Checkpoints/libero/20260808_205112+libero_qwen35_0p8b_sft
Qwen3.5 精简    results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim
灵巧手 OFF/ON   results/Checkpoints/dexmimicgen/pandadex/20260805_{012513+dex_usestate_off,013603+dex_usestate_on}
pretrain        results/Checkpoints/pretrain/lawam_pretrain
基座 VLM        results/Checkpoints/qwen3_weights          （所有 yaml 按相对路径引用）
DINOv3          weights/dinov3-vitb16-pretrain-lvd1689m

评测原始记录    results/eval_runs/{robotwin,dexmimicgen,libero,tiangong}/
实验启动脚本    experiments/run_scripts/                    （附 README 说明每个数字的来源）
```

工具：

| 文件 | 用途 |
|---|---|
| `tools/export_deploy_checkpoint.py` / `verify_deploy_checkpoint.py` | 瘦身导出与张量级验证 |
| `tools/compare_paired_eval.py` | 两次评测逐 episode 配对 + McNemar |
| `tools/compare_libero_eval.py` | LIBERO 四套件逐 episode 配对 + McNemar + JSON 报告 |
| `tools/smoke_deploy_checkpoint.py` | 用生产加载器物化精简 checkpoint 并核对推理组件 |
| `tools/language_adherence.py` | 从镜像探针算遵循度（**注意：这是旧的比值式指标**） |
| `tools/language_placement_metrics.py` | 正式主指标：按最终落点算条件遵循率、崩溃率、Fisher 检验 |

> `language_adherence.py` 算的是已被证明有偏的比值式指标，保留它只为复现旧结果。
> 新实验应使用 `language_placement_metrics.py`；其正式复算结果保存在
> `docs/metrics/language_placement_metrics.json`，复现了 27.4%→50.3%、Fisher p≈1e-05
> 和崩溃率无显著变化的判决。

---

## 6. 迁移相关

新机部署见 bundle 里的 `MIGRATION.md`。三个最容易让人卡住的点：

1. `HF_HOME` 必须显式设置，否则训练在打印任何日志前就死，**日志 0 字节**。
2. `PATH` 里 openltm 环境必须在最前，否则裸 `accelerate` 解析到 conda base。
3. 评测前 `unset LD_LIBRARY_PATH`。

数据集（88G）、DexMimicGen 源数据（56G）、RoboTwin 资产（30G）**没有打包**，
需在新机重新获取，命令在 `MIGRATION.md` §6。
