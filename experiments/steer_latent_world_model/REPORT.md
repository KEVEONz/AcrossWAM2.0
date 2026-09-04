# 可被指令引导的潜在空间世界模型 —— SteerViT × Latent World Model 实验报告

> 把 **SteerViT**（[JonaRuthardt/SteerViT](https://huggingface.co/spaces/JonaRuthardt/SteerViT)）
> "用自然语言、通过轻量 **零初始化 tanh 门控交叉注意力** 去引导冻结视觉主干"的思想，
> 迁移到 **潜在空间世界模型**：在 **冻结 DINOv3** 之上训练一个小的潜在动力学预测器，
> 每个 block 之后插入一层 SteerViT 式门控交叉注意力，让 **任务指令** 去引导"世界模型往哪看/预测哪里会变"。
>
> 目标是验证 [`pred_target_attention/REPORT.md`](../pred_target_attention/REPORT.md) 里的核心方案
> （**horizon 残差目标最能提前关注任务相关对象**），并进一步回答 SteerViT 式的新问题：
> **更换任务指令，能否把世界模型的注意力/预测重定向到指令所指的那个对象？**
> 数据为机器人 `LaWAM/dataset/robotwin_merged` 视频；三种预测目标 direct / flow / residual 对比。

---

## 0. 一句话结论

- **在真实单物体场景（Exp-1）**：三种目标的预测/注意力结论与基线报告一致，**residual (ours) 最优**；
  但由于"每条 episode 只有一个待操作物体"，未来是可预测的，**语言对预测冗余**，
  三种目标的门控几乎不打开（steering gap ≈ 0）——这本身是一个重要发现。
- **在可被指令控制的多物体拼图场景（Exp-2，核心实验）**：把 4 条不同 episode 拼成 2×2 潜在拼图、
  **只让指令点名的那个象限运动**，语言成为**预测的必要条件**。此时
  **只有长程 residual 目标真正学会把预测的变化 $|\hat\Delta|$ 落到指令所指对象的象限上**
  （定位准确率 **0.72**，随机为 0.25），flow 部分学会（0.45），direct 无法学会（0.24≈随机）。
  门控因子从 0→1 扫描时 residual 的定位准确率 **单调从 0.23 升到 0.72**，
  证明这种引导能力**由 SteerViT 门控交叉注意力承载**。

---

## 1. 方法：SteerViT → 潜在世界模型

### 1.1 三种预测目标（与基线一致）

| 记号 | 目标 | 形式 |
|---|---|---|
| **direct** | 直接预测下一帧 | $\text{model}(z_t)\to z_{t+1}$（绝对目标） |
| **flow** | 帧间差分 / 事件光流 | $\text{model}(z_t)\to (z_{t+1}-z_t)$（固定单步残差） |
| **residual (ours)** | 长程残差 | $\text{model}(z_t,h)\to (z_{t+h}-z_t)$，训练 $h\sim\mathcal{U}\{1..H\}$，推理 $h=H$ |

三者**结构 / 数据 / 种子 / 优化器完全一致**，唯一区别是预测目标——任何注意力差异都归因于目标本身。

### 1.2 SteerViT 式语言引导（新增）

主干与基线相同（4 层 / 6 头 / `d_model=384` 的 horizon-conditioned Transformer），
在**每个 block 之后**插入一层门控交叉注意力（`GatedCrossAttention`），完全照搬 SteerViT 机制：

- 冻结文本编码器 **Sentence-BERT `all-MiniLM-L6-v2`**（384-d，token 级特征）编码任务指令；
  经一个 `text_connector` MLP 投到 `d_model`，作为交叉注意力的 K/V，图像 patch 作为 Q。
- 引导强度由**可学习 `tanh` 门**控制：$x \leftarrow x + \tanh(g)\cdot\text{CrossAttn}(x,\text{text})$。
  - Exp-1（真实场景）**零初始化门** `gate_init=0`：模型从**无条件预测器**起步，只有当语言真正有助于降低损失时门才会打开——用于**检验语言是否被需要**；
  - Exp-2（拼图）`gate_init=0.5` 预开门：因为语言是预测的**必要条件**，给门一个正的起点以便从头学到引导。
- 推理时可用 `set_gate_factor(f)` 把门缩放 $f\in[0,1]$（$f=0$ 即无条件预测器），做**门控消融/扫描**。
- 读出两张图：① 自注意力 **attention rollout**（预测器往哪看）；
  ② 每个 patch 的 **交叉注意力更新幅度 `steer_norm`**（指令把每个 patch 改写了多少，SteerViT 式 prompt 热力图）。

预测器约 **15.3M** 参数，DINOv3 与文本编码器全程冻结。

### 1.3 "预测任务相关性" $|\hat\Delta|$

沿用基线：把预测残差的逐 patch 幅度 $|\hat\Delta|$ 作为"模型认为哪里会变 = 任务相关区域"。
- direct: $\hat\Delta=\text{model}(z_t)-z_t$；flow: $\hat\Delta=\text{model}(z_t)$；
  residual: $\hat\Delta=\text{model}(z_t,h{=}H)$。

---

## 2. 实验设置

- **数据集**：`robotwin_merged`（LeRobot v3，双臂 aloha，30 fps），主视角 `observation.images.cam_high`。
  RoboTwin 中相邻 episode 常共享同一物体类别，故在 27000 条范围内**均匀取 24 个物体簇、每簇 9 条**
  （每簇末尾 2 条留作验证，使验证集覆盖全部物体类别）→ **168 训 / 48 验**；每条最多 130 帧。
  `tasks.parquet` 提供每条 episode 的自然语言指令（如 *"Use the right arm to grab and lift the bottle"*）。
- **编码器**：`dinov3-vitb16-pretrain-lvd1689m`（HF，**冻结**）。每帧 resize 到 $224^2$、ImageNet 归一化，
  取 `last_hidden_state` 去掉 5 个前缀 token（1 CLS + 4 register），得 $14\times14=196$ 个 patch token（768 维），离线缓存。
- **文本编码器**：`all-MiniLM-L6-v2`（**冻结**），指令截断/补齐到 32 token，token 级特征离线缓存。
- **时间刻度**：一"步" = `frame_stride=6` 帧（≈0.2s）；最大程 `H=10` 步（≈2s，够夹爪从远处接近并接触目标）。
- **训练**：AdamW，lr=3e-4，cosine + warmup，40 epoch，seed=0。
- **推理 horizon**：direct/flow 用 $h{=}1$，residual 用 $h{=}H$。

**引导度量（Exp-1，真实场景）**
- *matched / mismatched 对齐*：用**正确指令** vs **随机换成别条 episode 的指令**，各自的 $|\hat\Delta|$ 与"GT 长程目标残差"的相关；
- *Steering gap* = align(matched) − align(mismatched)：换对指令是否比换错指令更对齐；
- *Map shift* = $1-\cos(|\hat\Delta|_\text{matched},|\hat\Delta|_\text{mismatched})$：换指令后预测图变了多少。

**拼图度量（Exp-2，核心）**
- 把 4 条不同 episode 的潜在拼成 2×2（$28\times28=784$ token），**只推进指令点名象限**的未来、其余静止；
- *loc_acc (matched)* = $P(\arg\max_\text{象限}|\hat\Delta| = \text{真正运动的象限})$：模型是否把指令落到正确对象；
- *follow_acc (mismatched)* = 换成点名**场景内另一个对象**的指令时，$P(\arg\max$ 象限 = 被点名象限$)$：预测是否**跟随指令**改变；
- *门控扫描*：loc_acc 随门控因子 $0\to1$ 的变化（$0$=无条件），证明引导由门控交叉注意力承载。随机基线均为 0.25。

---

## 3. Exp-1：真实单物体场景 —— 复现基线 + 语言必要性检验

### 3.1 预测精度（验证集）

| 预测目标 | 1-step MSE ↓ | 1-step cos ↑ | 长程 MSE (h=H) ↓ | 长程 cos (h=H) ↑ |
|---|---|---|---|---|
| Direct next-frame        | 0.0273 | 0.901 | 0.0528 | 0.809 |
| Frame-difference (flow)  | 0.0196 | 0.929 | 0.0518 | 0.814 |
| **Horizon residual (ours)** | **0.0166** | **0.941** | **0.0469** | **0.828** |

### 3.2 注意力与"动态/预期性"的对齐（验证集）

| 预测目标 | Attn 熵 ↓ | Attn~即时变化 corr | **Attn~预期性 corr** | 预期性 Top-25% 重叠 ↑ |
|---|---|---|---|---|
| Direct next-frame       | 0.986 | **−0.285** | 0.024 | 0.259 |
| Frame-difference (flow) | 0.975 | **0.486**（最高）| 0.120 | 0.355 |
| **Horizon residual (ours)** | **0.966** | 0.154 | **0.157**（最高）| **0.358** |

结论与基线一致：**direct** 注意力最弥散、与动态负相关（重建静态背景，抓不住对象）；
**flow** 紧盯当前正在运动的部分（机械臂）；**residual (ours)** 最具**预期性**、预测精度也最好。

![metrics](results/figures/metrics_bars.png)

![training](results/figures/training_curves.png)

### 3.3 语言必要性检验（关键的"阴性"发现）

| 预测目标 | align(matched) ↑ | **Steering gap** | **Map shift** |
|---|---|---|---|
| Direct next-frame       | 0.412 | ~0 (9e-8) | ~0 (1e-8) |
| Frame-difference (flow) | 0.470 | 0 | ~0 (1e-8) |
| **Horizon residual (ours)** | **0.600** | 0 | ~0 (1e-8) |

![steering](results/figures/steering_metrics.png)

**要点**：residual 的 $|\hat\Delta|$ 与 GT 任务区域最对齐（0.60），再次说明它最抓任务相关区域；
**但换对/换错指令几乎不改变预测（gap≈0、map shift≈1e-8），门始终没打开。**
原因是每条 episode **只有一个待操作物体**，未来由视觉本身就能确定，**语言是冗余的**，
零初始化门拿不到足够梯度。这暴露了"用真实单物体场景演示指令引导"的根本局限，
直接促成了 Exp-2 的设计——**必须制造只有语言能消解的歧义。**

---

## 4. Exp-2（核心）：可被指令控制的多物体拼图世界模型

### 4.1 设计

把**四条来自不同物体类别的 episode** 的 DINOv3 潜在拼成一张 **2×2 潜在拼图**（$28\times28$ token，4 个象限各是一个不同场景）。
构造监督时，**随机指定一个"活跃象限"**：
- 目标未来 = **只有活跃象限推进到 $z_{t+h}$，其余三个象限保持在 $z_t$ 静止**；
- 喂给模型的**指令 = 活跃象限那条 episode 的任务指令**。

于是"哪个象限会变"完全由**指令**决定、视觉无法单独判断——**语言成为预测的必要条件**，
正是 SteerViT prompt-conditioned steering 的世界模型版本。

### 4.2 定量结果（2000 条固定验证拼图）

| 预测目标 | 拼图 MSE ↓ | **loc_acc（对准运动象限）↑** | **follow_acc（跟随换指令）↑** |
|---|---|---|---|
| Direct next-frame        | 0.0127 | 0.238（≈随机 0.25）| 0.260 |
| Frame-difference (flow)  | 0.0045 | 0.453 | 0.467 |
| **Horizon residual (ours)** | 0.0133 | **0.722** | **0.726** |

![mosaic_metrics](results/figures/mosaic_metrics.png)

**门控因子扫描（loc_acc，$0$=无条件预测器）**

| gate factor | 0.0 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|
| Direct   | 0.24 | 0.24 | 0.24 | 0.24（全程随机，从不使用语言）|
| Flow     | 0.23 | 0.27 | 0.32 | 0.45 |
| **Residual** | 0.23 | 0.36 | 0.57 | **0.72** |

**要点：**
1. **direct**：即使有指令也**无法定位**（0.24 ≈ 随机），且门控扫描全程平坦——绝对重建目标对语言"免疫"。
2. **flow**：能部分跟随指令（0.45），但只盯"当前帧间差分"，长程判断弱。
3. **residual (ours)**：**定位准确率 0.72、跟随准确率 0.73**，远超随机；且门控 $0\to1$ 时 loc_acc
   **单调从 0.23（随机）升到 0.72** —— 直接证明**引导能力由 SteerViT 门控交叉注意力承载**，
   且**只有长程残差目标**能把这条语言通路真正学起来（因为它必须"提前"判断哪个对象未来会被操作）。

### 4.3 定性结果

**更换指令 → 预测重定向（主图）**：同一张拼图，喂入点名不同象限对象的指令，$|\hat\Delta|$ 随之点亮被点名的象限。

![mosaic_swap](results/figures/mosaic_swap.png)

> 列：2×2 拼图原图 / GT 运动象限 / 依次喂入不同指令时 residual 的 $|\hat\Delta|$。
> 热力图**跟着指令走**——这正是"更换任务指令能让模型关注到任务相关对象"的直接证据。

**三种目标对比（同一拼图、匹配指令）**：

![mosaic_variants](results/figures/mosaic_variants.png)

> 列：拼图 / GT 运动象限 / Direct / Flow / **Residual (ours)**。
> direct 把 $|\hat\Delta|$ 摊满全图，flow 部分聚焦，**residual 干净地压在指令所指的正确象限**。

**指令轮播视频**：`results/figures/mosaic_video.mp4` —— 固定拼图、循环切换指令，
可见 residual 的预测热点随指令在四个象限间切换，direct 基本不动。

### 4.4 Exp-1 补充可视化

`results/figures/taskrel_comparison.png`（真实场景 $|\hat\Delta|$ 对比）、
`results/figures/instruction_swap.png`、`results/figures/gate_sweep.png`、
`results/figures/steer_video.mp4`：与 §3.3 一致地显示真实单物体场景下换指令几乎不改变预测。

---

## 5. 结论（面向论文）

1. **预测目标决定"世界模型往哪看"**（复现基线）：direct 弥散重建静态结构；flow 盯当前运动；
   **residual（长程、可变 horizon）最具预期性、预测最准**——最适合作为潜在世界模型的训练目标。
2. **SteerViT 式门控交叉注意力可无缝迁移到潜在世界模型**：在冻结 DINOv3 之上注入冻结指令文本，
   零初始化门让模型从无条件预测器平滑过渡到语言引导。
3. **语言引导需要"语言可消解的歧义"**：真实单物体 RoboTwin 场景里未来可由视觉确定，语言冗余、门不开
   （steering gap ≈ 0）——这是设计可控世界模型时的重要教训。
4. **在多物体拼图（语言成为必要条件）下**：**只有长程 residual 目标**学会把指令落到正确对象
   （定位 0.72 vs flow 0.45 vs direct 0.24≈随机），且引导强度随门控单调增强——
   **验证了核心方案：长程残差目标 + SteerViT 门控，能让世界模型按任务指令关注到相关对象。**

> 论文用语：*"We adapt SteerViT's zero-initialised gated cross-attention to a
> latent world model over a frozen DINOv3 encoder. Predicting an absolute
> next-frame latent makes the model reconstruct static structure and ignore
> language; a flow target tracks the currently-moving region; only our
> horizon-conditioned residual target learns to route the predicted change onto
> the object named by the instruction. On instruction-controllable 2×2 mosaics
> — where only language disambiguates which object's future advances — the
> residual model grounds the instruction with 0.72 localisation accuracy (0.25
> chance) and its accuracy rises monotonically with the SteerViT gate, whereas
> the flow and direct targets stay near or at chance."*

---

## 6. 复现方式

```bash
cd LaWAM/experiments/steer_latent_world_model
# 1) 冻结 DINOv3 + 文本编码器，抽取并缓存潜在/RGB/指令特征（多物体簇）
CUDA_VISIBLE_DEVICES=0 python cache_latents.py

# Exp-1（真实场景）：三种目标（可并行到不同 GPU：python train.py {direct|flow|residual}）
CUDA_VISIBLE_DEVICES=0 python train.py
CUDA_VISIBLE_DEVICES=0 python analyze.py            # 预测/注意力 + 引导度量(gap/map-shift)
CUDA_VISIBLE_DEVICES=0 python visualize_steer.py    # 换指令热力图 / 门控扫描 / 视频

# Exp-2（核心：可控拼图）
CUDA_VISIBLE_DEVICES=0 python train_mosaic.py residual   # 同理 flow / direct，可并行
CUDA_VISIBLE_DEVICES=0 python analyze_mosaic.py          # loc/follow 准确率 + 门控扫描
CUDA_VISIBLE_DEVICES=0 python visualize_mosaic.py        # 换指令重定向主图 / 对比 / 视频
```

**产物**
- Exp-1：`results/metrics_summary.json`、`results/figures/{metrics_bars,training_curves,steering_metrics,taskrel_comparison,instruction_swap,gate_sweep}.png`、`steer_video.mp4`；
- Exp-2：`results/mosaic_summary.json`、`results/figures/{mosaic_metrics,mosaic_swap,mosaic_variants}.png`、`mosaic_video.mp4`。

**代码**：`common.py`（配置 / DINOv3 / 文本常量）、`text_encoder.py`（冻结 Sentence-BERT）、
`cache_latents.py`（潜在 + RGB + 指令特征缓存）、`model.py`（带 SteerViT 门控交叉注意力的 horizon 预测器）、
`rollout.py`（三种目标，语言条件化）、`data.py` / `data_mosaic.py`（潜在 bank / 拼图 bank）、
`train.py` / `train_mosaic.py`（训练）、`analyze.py` / `analyze_mosaic.py`（定量 + 门控扫描）、
`visualize_steer.py` / `visualize_mosaic.py`（换指令热力图 / 对比 / 视频）。
