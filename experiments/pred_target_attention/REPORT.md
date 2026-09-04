# 预测目标对潜在空间注意力的影响 —— 玩具实验报告

> 在 **冻结 DINOv3** 潜在空间中，保持编码器/预测器结构/数据/种子/优化器完全一致，
> 只改变"预测目标"，考察三种目标学到的 **注意力图 (attention map)** 与预测精度的差异。
> 用于论文插图。

---

## 1. 三种预测目标

| 记号 | 目标 | 形式 |
|---|---|---|
| **direct** | 直接预测下一帧 | $\text{model}(z_t)\to z_{t+1}$（绝对目标） |
| **flow** | 事件光流 / 帧间差分 | $\text{model}(z_t)\to (z_{t+1}-z_t)$（残差，固定单步） |
| **residual (ours)** | 我们的残差目标 | $\text{model}(z_t,h)\to (z_{t+h}-z_t)$，**训练时 $h\sim\mathcal{U}\{1..H\}$（$h<\max$ 随机），推理时 $h=H$（取最大）** |

三者结构完全相同（同一个 horizon-conditioned 预测器），唯一区别是**预测目标**：
- **direct → flow**：从"重建整帧"改为"预测帧间差分"（残差参数化）；
- **flow → residual**：把差分的时间跨度从固定单步改为 **可变、可长程** —— 训练随机采样
  $h$、推理取最大 $h=H$。因为要预测 **长程** 的变化，模型必须**提前关注任务相关的区域**
  （例如夹爪即将去抓的目标物体，虽然它此刻还没动），这正是我们希望在注意力图上看到的行为。

对应的核心预期（与参考视频一致）：
- 直接预测下一帧 → **无法聚焦到相关对象**；
- 预测事件光流 → **只聚焦当前正在运动的部分**（机械臂本身）；
- 预测残差（长程差分）→ **关注与任务相关的部分**，目标物体会被**提前**关注到。

---

## 2. 实验设置

- **数据集**：`LaWAM/dataset/robotwin_merged`（LeRobot v3，双臂 aloha，30 fps），
  `observation.images.cam_high` 主视角。前 48 条 episode（40 训 / 8 验），每条 130 帧。
- **编码器**：`dinov3-vitb16-pretrain-lvd1689m`（HF `DINOv3ViTModel`，**冻结**）。
  每帧 resize 到 $224^2$、ImageNet 归一化，取 `last_hidden_state` 去掉 5 个前缀 token
  （1 CLS + 4 register），得 $14\times14=196$ 个 patch token，维度 768，离线缓存。
- **预测器**：4 层 / 6 头 / `d_model=384` 的 Transformer（约 7.9M 参数），带可学习位置编码
  与 horizon 条件（$h/H$ 经 MLP 注入）。**三种目标共享结构与初始化。**
- **时间刻度**：一"步" = `frame_stride = 6` 帧（≈0.2s）；最大程 `H = max_horizon = 10` 步
  （≈2s，足够夹爪从远处接近并接触目标）。
- **训练**：AdamW，lr=3e-4，cosine + warmup，40 epoch，batch 128，seed=0，单卡。
- **注意力读出**：对预测器做 **attention rollout**（Abnar & Zuidema, 2020），在其
  **推理 horizon** 下（direct/flow 用 $h{=}1$，residual 用 $h{=}H$）得到每个 patch token
  收到的注意力，reshape 到 $14\times14$ 上采样叠加原帧。
- **参考图（真值动态）**：
  - *即时变化* $\lVert z_{t+1}-z_t\rVert$：当前正在运动的区域；
  - *长程变化* $\lVert z_{t+H}-z_t\rVert$：整段任务里会发生变化的区域；
  - *预期性 (anticipation)* $\mathrm{ReLU}(\widehat{\lVert z_{t+H}-z_t\rVert}-\widehat{\lVert z_{t+1}-z_t\rVert})$：
    **未来会变、但此刻还没动**的区域（即"即将被操作的目标物体"）。

---

## 3. 定量结果

**预测精度（验证集）**

| 预测目标 | 1-step MSE ↓ | 1-step cos ↑ | 长程 MSE (h=H) ↓ | 长程 cos (h=H) ↑ |
|---|---|---|---|---|
| Direct next-frame        | 0.0397 | 0.859 | 0.0788 | 0.720 |
| Frame-difference (flow)  | 0.0250 | 0.912 | 0.0721 | 0.749 |
| **Horizon residual (ours)** | **0.0225** | **0.921** | **0.0507** | **0.821** |

**注意力与"动态/任务"的对齐（验证集，值越大越对齐）**

| 预测目标 | Attn 熵 ↓ | Attn~即时变化 corr | **Attn~预期性 corr** | 预期性 Top-25% 重叠 ↑ |
|---|---|---|---|---|
| Direct next-frame       | 0.992 | **−0.098** | −0.013 | 0.231 |
| Frame-difference (flow) | 0.979 | **0.277**（最高）| 0.299 | 0.423 |
| **Horizon residual (ours)** | 0.978 | 0.142 | **0.369**（最高）| **0.452** |

**预测的"任务相关性"图 $|\hat\Delta|$ 与目标残差的对齐（核心，验证集）**

除了 attention rollout，我们还直接可视化模型 **预测残差的逐 patch 幅度** $|\hat\Delta|$
（即"predicted task relevance"，与参考视频一致）：

- direct: $\hat\Delta = \text{model}(z_t)-z_t$；flow: $\hat\Delta=\text{model}(z_t)$；
  residual (ours): $\hat\Delta=\text{model}(z_t,h{=}H)$。
- "真值目标残差" = $\lVert z_{t+H}-z_t\rVert$（长程/任务目标区域）。

| 预测目标 | **$\lvert\hat\Delta\rvert$ 与目标残差 corr ↑**（预判任务目标）| $\lvert\hat\Delta\rvert$ 与即时变化 corr（盯当前运动）|
|---|---|---|
| Direct next-frame       | 0.048 | 0.321 |
| Frame-difference (flow) | 0.436 | **0.537**（最高）|
| **Horizon residual (ours)** | **0.744**（最高）| 0.297 |

即：**ours 预测的任务相关性图与"通向目标的残差"高度一致（0.744）**，远高于 flow（0.436）
与 direct（0.048）；而 flow 的 $|\hat\Delta|$ 最贴合"即时变化"（盯当前运动）。这就是
"ours 提前把注意力压在即将被操作的目标物体上"的直接量化。

![metrics](results/figures/metrics_bars.png)

![taskrel_metrics](results/figures/taskrel_metrics.png)

![curves](results/figures/training_curves.png)

**要点：**
1. **direct**：注意力熵最高（0.992，最弥散），且与真实动态**负相关**（即时 −0.098、长程 −0.106）——
   它把注意力摊到静态背景上"重建整帧"，**无法聚焦相关对象**。
2. **flow**：与"即时变化"的相关性最高（0.277），即它**紧盯当前正在运动的部分**（机械臂），
   但预期性一般。
3. **residual (ours)**：与"预期性"（未来会变、此刻未动）的相关性最高（0.369 vs flow 0.299 vs direct −0.013），
   Top-25% 重叠也最高（0.452）——它把注意力**提前**投向即将被操作的目标区域；
   同时取得**最优的单步与长程预测**（长程 MSE 0.051 远低于 0.072/0.079）。
   > 说明：flow 与"长程变化"的相关性（0.447）略高于 ours（0.396），是因为整段变化被
   > 幅度巨大的机械臂运动主导；一旦剥离掉"当前正在运动"的部分、只看**预期性**区域，
   > ours 明显领先——这正是"提前关注目标物体"的量化体现。

---

## 4. 定性结果

### 4.1 预测任务相关性 $|\hat\Delta|$ 对比（主图，与参考视频一致）

`robotwin_merged` cam_high 上，各目标的**预测任务相关性图** $|\hat\Delta|$ 与真值目标残差对比：

![taskrel](results/figures/taskrel_comparison.png)

列依次为：当前帧 $t$、目标帧 $t{+}H$、GT 目标残差 $\lVert z_{t+H}-z_t\rVert$、以及
Direct / Flow / **Ours** 的 $|\hat\Delta|$。可以看到 **ours 的 $|\hat\Delta|$ 与 GT 目标残差最接近**，
清晰压在机械臂运动路径与**桌面目标物体**上；direct 最弥散、flow 偏向即时运动邻域。

### 4.2 帧 $t$ 与帧 $t{+}H$ 的热力图对比

![t_vs_tH](results/figures/taskrel_t_vs_tH.png)

列依次为：帧 $t$、Ours $|\hat\Delta|$ @ $t$、GT 目标残差、帧 $t{+}H$、Ours $|\hat\Delta|$ @ $t{+}H$。
在帧 $t$ 时 ours 就把相关性投到"即将交互的目标区域"（与 GT 目标残差吻合）；到帧 $t{+}H$
夹爪到达该区域，热力图随之更新——体现了**预期性 + 随时间跟踪**的行为。

### 4.3 随时间演化的对比视频（复现参考视频）

`results/figures/taskrel_video.mp4`：2×3 面板随一整条 episode 演化：
上排 = 当前帧 / GT 目标残差 / 目标帧 $t{+}H$；下排 = Direct / Flow / **Ours** 的 $|\hat\Delta|$。
典型片段（如夹爪从远处接近绿瓶）中，**ours 在夹爪尚远时就点亮了绿瓶及其通路**，
而 direct/flow 主要点亮机械臂当前所在处。

### 4.4 Attention rollout（补充）

![qualitative](results/figures/qualitative_attention.png)

预测器自注意力的 rollout 图（direct 弥散且与动态负相关，flow 盯当前运动，ours 更具预期性），
与 $|\hat\Delta|$ 的结论一致，作为补充证据。

---

## 5. 结论（面向论文）

- **改变预测目标 = 改变模型"往哪看"。**
  - 直接预测下一帧 → 注意力退化为对静态结构的全局重建，与动态区域负相关，**无法聚焦相关对象**；
  - 预测事件光流 → 注意力聚焦到**当前正在运动**的部分；
  - 预测（长程）残差 → 注意力转向**任务相关、且具有预期性**的区域，**目标物体在被接触前就被关注**。
- **我们的 horizon 残差目标**（训练随机 $h$、推理取最大 $h=H$）在三者中：
  **注意力预期性最强**，且**单步与长程预测精度均最好**——最适合作为世界模型/潜在动力学的训练目标。

> 论文用语：*"Predicting absolute next-frame latents spreads attention over static
> structure (negatively correlated with scene dynamics); a frame-difference (flow)
> target focuses attention on the currently-moving region; our horizon-conditioned
> residual target — trained on random horizons and queried at the maximum horizon —
> makes the model anticipate task-relevant regions, attending to the object the
> gripper is about to grasp before it moves, while also giving the best short- and
> long-horizon latent forecasts."*

---

## 6. 复现方式

```bash
cd LaWAM/experiments/pred_target_attention
CUDA_VISIBLE_DEVICES=0 python cache_latents.py   # 1) 冻结 DINOv3 抽取并缓存潜在特征
CUDA_VISIBLE_DEVICES=0 python train.py           # 2) 训练三种目标（结构/数据/种子一致）
CUDA_VISIBLE_DEVICES=0 python analyze.py         # 3) 注意力指标 + 定量图
CUDA_VISIBLE_DEVICES=0 python visualize_taskrel.py  # 4) 任务相关性 |Δ̂| 主图 + t/t+H 对比 + 视频
```

产物：
- `results/figures/taskrel_comparison.png` — **任务相关性 $|\hat\Delta|$ 对比（论文主图）**；
- `results/figures/taskrel_t_vs_tH.png` — 帧 $t$ vs $t{+}H$ 热力图对比；
- `results/figures/taskrel_video.mp4` — 随时间演化的对比视频（复现参考视频）；
- `results/figures/taskrel_metrics.png`、`results/taskrel_metrics.json` — $|\hat\Delta|$ 对齐度；
- `results/figures/metrics_bars.png`、`training_curves.png`、`qualitative_attention.png`、
  `results/metrics_summary.json` — 预测/注意力定量图与数值。

代码：`common.py`（配置/DINOv3 常量）、`cache_latents.py`（潜在缓存）、
`model.py`（带注意力读出的 horizon 预测器）、`rollout.py`（三种预测目标）、
`data.py`（内存潜在 bank + 采样）、`train.py`（训练）、`analyze.py`（注意力指标与作图）、
`visualize_taskrel.py`（$|\hat\Delta|$ 任务相关性图/对比/视频）。
