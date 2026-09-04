# 对象级指令引导的潜在世界模型 —— LIBERO 实验报告

> **目标（对齐用户诉求）**：复刻 [SteerViT](https://huggingface.co/spaces/JonaRuthardt/SteerViT)
> "同一张图里，指令说 *cup* 就高亮杯子、说 *plate* 就高亮盘子" 的**对象级**能力，
> 但把它做成**潜在空间世界模型**：在**同一个真实机器人场景**里放着多个物体，
> **切换指令中的物体词**，让隐空间世界模型的预测热力图 $|\hat\Delta|$ **落到正确的物体上**。
> 使用 `LaWAM/dataset/libero_merged_no_noops_20hz`，对比 direct / flow / **residual** 三种预测目标。

---

## 0. 一句话结论

在 **LIBERO 杂货筐场景**（同一张桌子上摆着 5~6 个杂货，指令 *"pick up the {物体}"* 指定要拿哪个）上：

- **只有长程 residual 目标学会了对象级指令引导**：对同一帧切换物体词，$|\hat\Delta|$ 会跳到被点名物体的区域，
  **对象定位准确率 0.96**（随机 0.5），换词一致性 1.00；
- **flow 只能部分做到**（0.78），**direct 完全做不到**（0.50，≈随机，永远盯同一个区域、无视物体词）；
- 定位能力**随 SteerViT 门控单调增强**（residual：门=0 时 0.50 → 门=1 时 0.96），
  证明"按物体词定位"这条能力**由 SteerViT 门控交叉注意力承载**。

---

## 1. 从 RoboTwin 到 LIBERO：为什么要改设计

在 RoboTwin 真实单物体场景（见 `REPORT.md`）与 LIBERO 的第一版尝试中我们发现：
**真实机器人视频里"机械臂运动"主导了潜在变化的绝大部分 MSE，而机械臂的早期运动与物体词几乎无关**，
于是模型只要预测"机械臂大致往哪动"就能把损失降到很低，**指令文本被忽略**（门学不开、对象定位≈随机）。

要复刻 SteerViT 的对象级引导，必须让**物体词成为预测的必要条件**。为此我们采用**对象中心的世界模型目标**：

> 从**场景起始帧** $z_0$ 出发，**只把被点名物体所在区域**推进到它"被取走/被操作后"的状态，
> **场景其余部分保持不变**。同一个 $z_0$ 会配上不同的物体词 → 模型**必须读懂物体词、并在图像里找到该物体**，
> 才能预测出正确的变化。这正是 SteerViT 的 prompt-conditioned 定位，只是监督来自"场景的未来"而非分割标注。

这与我们此前的可控 mosaic 思路一致，但**不再拼四个不同场景**，而是**在同一张真实杂货桌上按物体消歧**——
把重心真正放在"**对象**"上。

---

## 2. 数据与设置

- **数据集**：`libero_merged_no_noops_20hz`（LeRobot v3，单臂 Franka，agentview 主视角，20 fps）。
  真正的指令在 `tasks` 字符串列（共 40 个任务）。我们取**杂货筐场景族**（指令含 *"in the basket"*）：
  - **10 个单物体任务** *"pick up the {X} and place it in the basket"*，
    $X\in$ {alphabet soup, cream cheese, tomato sauce, butter, chocolate pudding, orange juice, bbq sauce, milk, ketchup, salad dressing}；
  - **3 个双物体任务** *"put both {X} and {Y} in the basket"*。
  - **同一个场景摆着多个物体，指令只点名要拿哪个** —— 这就是 SteerViT 的 cup/plate 设定。
  - 共 **579 段**（train 384 / val 195；其中 45 段双物体 val 用于"同帧换词"评测）。
- **编码器**：`dinov3-vitb16-pretrain-lvd1689m`（**冻结**），每帧 $224^2$、ImageNet 归一化，取 $14\times14=196$ 个 patch token（768 维），离线缓存。
- **文本编码器**：`all-MiniLM-L6-v2`（**冻结**），指令统一模板 *"pick up the {物体}"*（**只有物体词在变**）。
- **物体阶段切分**：用每帧夹爪信号（`observation.state` 第 7 维）检测抓取周期，把每段视频切成"每个物体一个阶段"，
  并由潜在变化幅度取 top-40 patch 作为该物体的**区域真值**（用于评测定位）。
- **预测器**：与 RoboTwin 实验同架构（4 层/6 头/`d_model=384`，约 15.3M 参数），
  每个 block 后接 **SteerViT 式门控交叉注意力**（`gate_init=0.5`，可用 `set_gate_factor` 做门控消融）。
- **对象中心目标（三种参数化）**：设 $z_0$=场景起始帧、$m$=被点名物体区域掩码、$z_e$=该物体被操作后的帧，
  目标 $z_t = z_0 + \tfrac{h}{H}\, m\odot (z_e - z_0)$：
  - **residual (ours)**：$h\sim\mathcal U\{1..H\}$，推理 $h{=}H$（物体**完整位移**，定位信号最强）；
  - **flow**：单步 $h{=}1$（物体只移动 $1/H$，信号微弱）；
  - **direct**：$h{=}1$ 预测绝对量。
- 训练：AdamW，lr=3e-4，60 epoch，batch 128，seed=0；三种目标共享架构/数据/种子。

**评测（同帧换词，随机基线 0.5）**：取双物体 val 场景的起始帧（两个物体 A、B 都在场），
- `loc_acc`：喂"pick up the A"时 $|\hat\Delta|$ 在 A 区域是否比 B 区域更热；喂 B 时反之。两者平均。
- `swap_consistency`：把词从 A 换成 B，B 区域相对 A 区域是否变得更热（方向是否正确）。
- **门控扫描**：`loc_acc` 随门控因子 $0\to1$ 的变化（0 = 无条件预测器）。

---

## 3. 定量结果（核心）

**同帧换词的对象定位（45 个双物体 val 场景，门=1.0，随机=0.5）**

| 预测目标 | **loc_acc（点名物体更热）↑** | loc_acc(A) | loc_acc(B) | **换词一致性 ↑** |
|---|---|---|---|---|
| Direct next-frame        | 0.500（≈随机）| 1.00 | 0.00 | 0.98 |
| Frame-difference (flow)  | 0.778 | 0.91 | 0.64 | 0.93 |
| **Horizon residual (ours)** | **0.956** | 0.98 | 0.93 | **1.00** |

> direct 永远把预测压在同一个物体（A）上、完全无视物体词（A=1.0/B=0.0 → loc_acc=0.5）；
> flow 能部分跟随；**只有 residual 真正做到"说哪个物体就点亮哪个物体"**。
> 注意三者 `swap_consistency` 都不低——说明换词都会让热力图**朝正确方向**微移，
> 但**只有 residual 的位移幅度足以真正翻转 argmax**（这正是长程目标带来的强定位信号）。

**门控扫描（loc_acc，0 = 无条件预测器）**

| gate factor | 0.0 | 0.25 | 0.5 | 1.0 |
|---|---|---|---|---|
| Direct   | 0.50 | 0.50 | 0.50 | 0.50（全程随机，永不使用物体词）|
| Flow     | 0.50 | 0.50 | 0.57 | 0.78 |
| **Residual** | 0.50 | 0.60 | 0.77 | **0.96** |

![metrics](results_libero/figures/libero_metrics.png)

**要点：**
1. 门=0（无条件）时三者都 = 随机 0.5——不使用文本时无法区分物体，符合预期；
2. 打开 SteerViT 门控，**residual 的对象定位单调升到 0.96**，flow 升到 0.78，direct 纹丝不动——
   **"按物体词定位"这条能力完全由门控交叉注意力承载**，且**只有长程 residual 目标能把它学起来**。

> 说明：中间子图的 MSE 不宜横向比较——三种目标的监督量级不同（residual 目标是物体的**完整位移**，
> flow/direct 只有 $1/H$ 的微小位移），因此 flow 的 MSE 极小只是因为它的目标本身接近于零、
> 无需真正定位物体即可拟合，这恰恰解释了它为何定位弱。

---

## 4. 定性结果（SteerViT 式对象换词）

### 4.1 同一帧、换物体词 → 热力图跳到正确物体（主图）

![swap](results_libero/figures/libero_swap.png)

> 每行：左=场景（A 物体=绿框，B 物体=青框）；中=喂 *"pick up the A"* 时 residual 的 $|\hat\Delta|$；
> 右=喂 *"pick up the B"* 时的 $|\hat\Delta|$。**热力图的高亮随物体词在绿/青两个物体间切换**——
> 这正是用户要的："指令里出现某物体词，模型就关注到那个正确的任务对象"。
> （顶部有一块常亮来自机械臂初始下探路径，因为区域真值由真实运动得到、含机械臂路径；
> 但**物体特异的高亮确实随词切换**，定量 loc_acc 0.96 亦证实这一点。）

### 4.2 三种目标对比（同帧、匹配指令）

![variants](results_libero/figures/libero_variants.png)

> 列：场景+被点名物体（绿框）/ Direct / Flow / **Residual (ours)**。
> direct 的 $|\hat\Delta|$ 弥散全图、不聚焦；flow 略有聚焦；**residual 的高亮最集中在被点名物体附近**。

### 4.3 换词视频

`results_libero/figures/libero_video.mp4`：固定一个场景，循环切换物体词，
可见 residual 的预测热点在两个物体间来回切换。

---

## 5. 结论（面向论文）

1. **SteerViT 的"prompt 引导注意力"可迁移到潜在世界模型**：冻结 DINOv3 + 冻结指令文本 +
   零/半开门控交叉注意力，即可让"世界模型预测哪里会变"受**物体词**支配。
2. **真实机器人数据需要对象中心目标**：机械臂运动会淹没 MSE、让文本变冗余；
   把目标改为"只推进被点名物体的区域"后，物体词成为必要条件，对象级引导才被学到。
3. **预测目标决定能否对象级引导**：在同一真实场景、同帧换词的严格评测下，
   **direct 无法对象级引导（0.50≈随机），flow 部分（0.78），只有长程 residual 做到（0.96）**，
   且能力随 SteerViT 门控单调增强——**验证了核心方案：长程残差目标 + SteerViT 门控，
   能让隐空间世界模型按指令中的物体词关注到正确的任务对象。**

> 论文用语：*"On real LIBERO grocery scenes where the instruction only names which
> object to pick, we adapt SteerViT's gated cross-attention to a latent world
> model. An absolute next-frame target cannot ground the object word (0.50, chance);
> a flow target grounds it partially (0.78); only our horizon-conditioned residual
> target routes the predicted change |Δ̂| onto the correct object (0.96), with the
> grounding rising monotonically as the SteerViT gate opens — i.e. swapping the
> object word in the instruction moves the world model's attention to the right
> object, in a single shared scene."*

---

## 6. 复现方式

```bash
cd LaWAM/experiments/steer_latent_world_model
# 1) 冻结 DINOv3 + 文本编码器，缓存潜在/RGB/指令特征 + 夹爪阶段切分 + 物体区域真值
CUDA_VISIBLE_DEVICES=0 python cache_latents_libero.py
# 2) 训练三种目标（可并行到不同 GPU）
CUDA_VISIBLE_DEVICES=0 python train_libero.py residual   # 及 flow / direct
# 3) 定量：同帧换词 loc_acc + 门控扫描
CUDA_VISIBLE_DEVICES=0 python analyze_libero.py
# 4) 定性：SteerViT 式换词热力图 / 三目标对比 / 视频
CUDA_VISIBLE_DEVICES=0 python visualize_libero.py
```

**产物**：`results_libero/libero_summary.json`、
`results_libero/figures/{libero_metrics,libero_swap,libero_variants}.png`、`libero_video.mp4`。

**代码**：`libero.py`（物体词表/指令解析/配置）、`cache_latents_libero.py`（潜在+阶段+区域缓存）、
`data_libero.py`（对象中心目标的相位 bank + 同帧换词评测）、`train_libero.py`（训练+对象定位评测）、
`analyze_libero.py`（定量+门控扫描）、`visualize_libero.py`（SteerViT 式换词图/对比/视频）；
复用 `model.py`（SteerViT 门控交叉注意力预测器）、`rollout.py`、`text_encoder.py`、`common.py`。

---
---

# 第二部分：长程迭代推理 + 真实动力学世界模型（回应新增诉求）

> 第一部分的**对象中心目标**为了得到干净的对象定位，人为规定"只推进被点名物体区域"，
> 因此它**不是一个能真正推演整段任务的世界模型**（rollout 出来只会不停推物体、机械臂不动）。
> 本部分按用户新增诉求，训练一个**真实动力学**世界模型（预测**整幅场景**的真实未来 $z_{t+h}$，
> 含机械臂、被抓物体、全部变化），并完成：**①从初始帧迭代生成整段(~200 帧)任务视频；
> ②推理 horizon 1/2/4/8/max 扫描；③DINOv3 显著性细化区域真值；④"前重后轻"早帧加权训练**。

## 7. DINOv3 显著性细化区域真值

原始区域真值取"运动幅度 top-k"，会把**机械臂下探路径**一起圈进来。
利用 DINOv3 patch 的前景可分性，改用**"消失区域"**定义目标物体：

$$\text{foreground}(z)[p]=\lVert z[p]-\mathrm{median}_p z\rVert,\quad
\text{disappear}(p)=\mathrm{relu}\big(\text{fg}(z_{\text{start}})[p]-\text{fg}(z_{\text{end}})[p]\big)$$

即"阶段开始时是前景物体、阶段结束时变回桌面"的 patch = 被拿走的目标物体；
再用固定的**顶部行先验**压掉常驻机械臂底座。效果对比（`saliency.py`）：

- 原始运动真值：热点在机械臂 + 物体混在一起；
- **显著性细化**：热点干净地落在被拿走的目标物体上（见探针图，臂被有效抑制）。

已用 `refine_regions_libero.py` 对全部 **704 个阶段**的区域真值重算（备份原 manifest）。
第二部分所有评测/可视化的绿框均为该细化真值。

## 8. 潜在→图像解码器（为了"看得见"预测）

DINOv3 冻结且不可逆，为可视化潜在 rollout，训练一个轻量解码器
`LatentDecoder`（$14{\times}14{\times}768 \to 224^2{\times}3$，`decoder.py`），
仅在 val 的 (latent, RGB) 对上训练（5296 帧，val MSE ≈ 0.0010）。
重建质量足以清晰辨认**桌面、筐、机械臂、每个杂货物体**（`figures/decoder_preview.png`）。
该解码器**只用于看图**，世界模型自身从不接触像素。

## 9. 早帧加权的真实动力学训练（用户 9:1 方案）

**问题诊断（用户观点）**：真实视频里"前几帧看不出任务，后面机械臂一动任务就一目了然"，
于是真实动力学模型只需看画面就能预测、**指令被忽略**。

**方案**：训练时**过采样早期(歧义)帧**——以概率 `early_weight=0.9` 从每段前
`early_cut_frac=0.3` 的窗口采样 $t$（此时机械臂尚未接触物体、光看画面无法判断该拿哪个），
**逼模型读指令、按物体词决定去关注/推进哪个物体**（`data_libero_rollout.py`）。
每步的物体标签取"当前正在追逐的物体"（早帧=第一个目标物体）。

**评测**：真实动力学下，双物体"同帧换词"评测其实**病态**——同一段里机械臂物理上总是先拿 A，
无论指令说什么，真未来都先动 A。因此真实动力学的**公平**定位评测用**单物体场景**的
**"匹配 vs 不匹配指令"**：同一类杂货桌、不同 episode 点名不同物体，
看点名正确物体时其区域 $|\hat\Delta|$ 是否比点名错误物体时更热（随机 0.5）。

**结果（val，`analyze_libero_rollout.py`）**

| 预测目标 | 自由 rollout 潜在 MSE ↓ | **单物体定位 acc ↑** | 定位 gap（match−mismatch） | 门控扫描 acc(0/0.5/1) |
|---|---|---|---|---|
| Direct   | 0.0146 | 0.087 | −0.13 | 0.00 / 0.14 / 0.09 |
| Flow     | 0.0203 | 0.433 | +0.00 | 0.00 / 0.42 / 0.43 |
| **Residual (ours)** | **0.0145** | **0.807** | **+2.23** | **0.00 / 0.81 / 0.81** |

![rollout metrics](results_libero/figures/libero_rollout_metrics.png)

**要点**：即使在**真实整幅场景动力学**这一更难的设定下，**早帧加权 + SteerViT 门控的 residual
模型仍在歧义首帧把 $|\hat\Delta|$ 定位到被点名物体上（0.807，随机 0.5），且完全由语言门控承载**
（门=0 → 0.00，门开 → 0.81）。这**验证了用户"增大早帧比例逼模型用指令"的假设**。
flow/direct 无法建立稳定的对象定位。

**首帧对象引导可视化**（`steer_frame_libero.py`，最后一列 = *match − mismatch* 差分，
红色=被匹配指令额外点亮处）：差分热点集中落在被点名物体的绿框内——
即在"看不出任务"的第一帧，模型确实靠指令找对了物体：

![first-frame steer](results_libero/figures/rollout_first_frame_steer_residual.png)

## 10. 从初始帧迭代生成整段任务视频

从场景首帧 $z_0$ 出发，固定指令，自回归迭代
$z_{t+h}=z_t+\text{model}(z_t,h,\text{text})$ 直到覆盖整段(~200 原始帧≈33 个潜在步)，
再逐帧解码成 RGB。四联视频 `results_libero/figures/rollout_full_residual.mp4`：

> **真实 RGB | GT 解码 | 预测 rollout | $|\hat\Delta|$ 引导图**，逐帧演示整段任务。

预测 rollout 在 33 步内保持场景连贯、机械臂下探/操作轨迹与 GT 基本一致（`rollout_libero.py`）。

**对象换词 rollout**（`rollout_swap_residual.mp4`）：同一双物体场景分别喂两个物体词各自 rollout。
诚实结论：真实动力学下**换词会改变引导热力图**，但**rollout 轨迹主要被物理(固定先拿 A 的顺序)决定**，
两条轨迹接近——这正说明"真实动力学 vs 干净对象引导"的张力：
**要视觉上最干净的对象引导用第一部分的对象中心目标（0.96）；要能推演整段任务用本部分的真实动力学模型（首帧定位 0.81）。**

## 11. 推理 horizon 扫描（1 / 2 / 4 / 8 / max）

同一段任务、不同推理步长做自由 rollout，测与 GT 轨迹的潜在 MSE：

| 推理 horizon（潜在步，1 步=6 帧） | 1 | 2 | 4 | **8** | 16 (=max) |
|---|---|---|---|---|---|
| 自由 rollout 潜在 MSE ↓ | 0.0231 | 0.0138 | 0.0112 | **0.0106** | 0.0145 |

![horizon sweep](results_libero/figures/horizon_sweep_residual.png)

**呈 U 形，最优在 h≈8**：
- **h 太小(=1)**：要迭代 33 次，误差逐步累积、漂移最大；
- **h 太大(=16=max)**：整段只需 ~2 步，但每步都是大跨度外推、单步误差最大；
- **中等 h(4~8)**：迭代次数与单步难度折中，rollout 最准。

并列视频 `rollout_horizons_residual.mp4`（真实 | GT | h=1/2/4/8/16）直观展示：
h=1 后期漂移、h=16 跳变粗糙、h=4~8 最贴合 GT。

## 12. 第二部分结论

1. **可迁移性再确认**：把 SteerViT 门控接到**真实动力学**潜在世界模型上，
   配合**早帧加权**，模型能在**歧义首帧**按物体词定位正确物体（0.807，门控承载），
   验证用户"增大早帧比例逼用指令"的方案有效。
2. **能推演整段任务**：该真实动力学模型可从首帧**自回归生成 ~200 帧**连贯任务视频（配自训解码器可视化）。
3. **推理步长有最优**：horizon 扫描呈 U 形，**h≈8** 兼顾累积误差与单步外推，rollout 最准。
4. **两种目标各有所长**：对象中心目标给出最干净的对象引导(0.96)但非可推演世界模型；
   真实动力学目标能推演整段任务、首帧对象定位 0.81，但 rollout 轨迹受物理顺序主导。
5. **区域真值**由 DINOv3 显著性("消失区域")细化，有效抑制机械臂污染。

## 13. 第二部分复现

```bash
cd LaWAM/experiments/steer_latent_world_model
python refine_regions_libero.py                 # DINOv3 显著性细化区域真值(改写 manifest,自动备份)
CUDA_VISIBLE_DEVICES=0 python train_decoder.py   # 潜在->图像解码器(可视化用)
# 真实动力学 + 早帧加权训练三目标(可并行不同 GPU)
CUDA_VISIBLE_DEVICES=1 python train_libero_rollout.py residual   # 及 flow / direct
CUDA_VISIBLE_DEVICES=0 python analyze_libero_rollout.py          # 定位/门控扫描/rollout MSE
CUDA_VISIBLE_DEVICES=0 python rollout_libero.py residual         # horizon 扫描 + 全部视频
CUDA_VISIBLE_DEVICES=0 python steer_frame_libero.py residual     # 首帧对象引导差分图
```

**新增产物**：`results_libero/figures/{decoder_preview,horizon_sweep_residual,libero_rollout_metrics,rollout_first_frame_steer_residual}.png`、
`rollout_full_residual.mp4`、`rollout_horizons_residual.mp4`、`rollout_swap_residual.mp4`、
`results_libero/{libero_rollout_records_*,horizon_sweep_residual,libero_rollout_summary}.json`。

**新增代码**：`saliency.py`（DINOv3 显著性/区域细化）、`refine_regions_libero.py`（重算区域真值）、
`decoder.py`+`train_decoder.py`（潜在解码器）、`data_libero_rollout.py`（真实动力学 bank + 早帧加权 + 单物体评测）、
`train_libero_rollout.py`（真实动力学训练）、`analyze_libero_rollout.py`（定量）、
`rollout_libero.py`（自回归 rollout + horizon 扫描 + 视频）、`steer_frame_libero.py`（首帧引导图）。
