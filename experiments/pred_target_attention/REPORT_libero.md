# 预测目标对潜在空间注意力的影响 —— LIBERO 数据集结果

> 与 robotwin 相同的实验协议，换到 **`LaWAM/dataset/libero_merged_no_noops_20hz`**
> 的第三人称视角 `observation.images.image`（256×256，franka，20 fps）上复跑，
> 并输出**随时间演化的对比视频**。

三种预测目标（结构/数据/种子/优化器完全一致，仅目标不同）：

- **direct**: $\text{model}(z_t)\to z_{t+1}$（绝对下一帧）
- **flow**: $\text{model}(z_t)\to (z_{t+1}-z_t)$（事件光流 / 帧间差分）
- **residual (ours)**: $\text{model}(z_t,h)\to (z_{t+h}-z_t)$，训练 $h\sim\mathcal U\{1..H\}$、推理 $h{=}H$

数据设置：40 训 / 8 验 episode，每条截取 180 帧；一"步" = 4 帧（≈0.2s），最大程 $H{=}12$ 步（≈2.4s）。
编码器 = 冻结 `dinov3-vitb16-pretrain-lvd1689m`（196 个 patch token，768 维）。

---

## 1. 定量结果

**预测精度（验证集）**

| 预测目标 | 1-step MSE ↓ | 1-step cos ↑ | 长程 MSE (h=H) ↓ | 长程 cos (h=H) ↑ |
|---|---|---|---|---|
| Direct next-frame        | 0.0109 | 0.963 | 0.0382 | 0.870 |
| Frame-difference (flow)  | 0.0096 | **0.968** | 0.0410 | 0.863 |
| **Horizon residual (ours)** | 0.0102 | 0.966 | **0.0235** | **0.920** |

→ 单步三者接近；**长程预测 ours 大幅领先**（MSE 0.024 vs 0.038/0.041，cos 0.920 vs 0.87/0.86）。

**预测任务相关性 $|\hat\Delta|$ 与"目标残差"的对齐（核心）**

| 预测目标 | **$\lvert\hat\Delta\rvert$ ~ GT 目标残差 ↑**（预判任务目标）| $\lvert\hat\Delta\rvert$ ~ 即时变化（盯当前运动）|
|---|---|---|
| Direct next-frame       | 0.628 | 0.762 |
| Frame-difference (flow) | 0.594 | **0.803**（最高）|
| **Horizon residual (ours)** | **0.878**（最高）| 0.570 |

**预测器自注意力（attention rollout）**

| 预测目标 | Attn 熵 ↓ | Attn~即时运动 corr | **Attn~预期性 corr** | 预期性 Top-25% 重叠 ↑ |
|---|---|---|---|---|
| Direct next-frame       | 0.995 | **−0.308** | −0.093 | 0.22 |
| Frame-difference (flow) | 0.979 | **0.708**（最高）| 0.292 | 0.459 |
| **Horizon residual (ours)** | 0.974 | 0.341 | **0.315**（最高）| **0.476** |

![taskrel_metrics](results_libero/figures/taskrel_metrics.png)

![metrics](results_libero/figures/metrics_bars.png)

![curves](results_libero/figures/training_curves.png)

**结论（与 robotwin 一致、且更明显）：**
- **direct**：注意力熵最高、与动态**强负相关（−0.308）**——完全无法聚焦相关对象；
- **flow**：与即时运动相关性最高（0.708 / $|\hat\Delta|$ 0.803）——只盯**当前正在运动**的机械臂；
- **residual (ours)**：$|\hat\Delta|$ 与"通向目标的残差"对齐最高（**0.878**），预期性注意力最高，
  长程预测最准——把相关性**提前**投向即将被操作的目标区域。

---

## 2. 定性结果

### 2.1 预测任务相关性 $|\hat\Delta|$ 对比

![taskrel](results_libero/figures/taskrel_comparison.png)

列：帧 $t$ / 帧 $t{+}H$ / GT 目标残差 / Direct / Flow / **Ours** 的 $|\hat\Delta|$。
**ours 的 $|\hat\Delta|$ 与 GT 目标残差最接近**，覆盖机械臂路径 + 桌面目标物体（如摩卡壶、罐子）。

### 2.2 帧 $t$ 与帧 $t{+}H$ 的热力图对比

![t_vs_tH](results_libero/figures/taskrel_t_vs_tH.png)

Ours $|\hat\Delta|$ @ $t$ 与 GT 目标残差几乎一致（第 2、3 列高度重合），说明它在当前帧就精确
预判了通往目标的变化；到帧 $t{+}H$ 相关性随夹爪到达而更新。

### 2.3 随时间演化的对比视频（重点）

**`results_libero/figures/taskrel_video.mp4`** ：2×3 面板随一整条 episode 演化：
上排 = 当前帧 / GT 目标残差 / 目标帧 $t{+}H$；下排 = Direct / Flow / **Ours** 的 $|\hat\Delta|$。
可见夹爪从远处接近目标时，**ours 提前点亮目标物体与通往它的路径**，
而 direct 弥散、flow 只点亮机械臂当前位置。

---

## 3. 复现

```bash
cd LaWAM/experiments/pred_target_attention
PTA_DATASET=libero python cache_latents.py
PTA_DATASET=libero python train.py
PTA_DATASET=libero python analyze.py
PTA_DATASET=libero python visualize_taskrel.py
```

（`PTA_DATASET=robotwin` 为默认，两套数据集的缓存/权重/结果分别存放于
`cache[_libero]/`、`checkpoints[_libero]/`、`results[_libero]/`，互不覆盖。）
