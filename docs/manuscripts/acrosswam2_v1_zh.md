<!--
修改时间：2026-10-04
版本：AcrossWAM2.0 中文论文 v1 草稿
架构：摘要 → 引言与研究问题 → 相关工作 → 方法 → 实验/结果 → 讨论与限制 → 结论 → 复现与证据边界。
图1：实现级数据流；图2：LIBERO-10 三训练seed点图。所有结果来自冻结聚合/报告，不从旧 AcrossWAM1 稿件移植。
英文稿：/9950backfile/zhangyafei/AcrossWAM2.0/iclr2027/acrosswam2_v1.tex
此稿独立于旧 AcrossWAM1.0 稿件；未覆盖或改写旧稿。
-->

# AcrossWAM2：面向机器人策略的轻量适配器式预测接口

> **稿件状态：v1 内部草稿，不是最终投稿稿。** 目前LIBERO三seed主表、特征/持久化比较、文本反事实与参数量证据已写入；同协议WAM1、RoboTwin策略闭环、推理延迟/显存、真实VAM2和第二VLM训练仍缺，不能以计划、fixture或脚本替代结果。

## 摘要

视觉-语言-动作（VLA）策略可以直接根据指令和图像预测机器人动作；世界-动作模型则进一步显式预测场景如何演变。轻量未来特征是否改善闭环控制，以及残差参数化是否优于直接预测，仍需要控制变量实验验证。本文提出 AcrossWAM2，一个模块化策略框架：将不同VLM的原生表示映射到固定的64个、每个512维的策略上下文token，并可选地在0.2秒与0.4秒物理时距上预测冻结的空间视觉特征。模型通过当前特征锚点支持直接预测或残差预测，并以门控融合将预测送入动作分块头。在 LIBERO-10 上，我们比较无世界分支、直接预测、残差预测和近似参数匹配的加宽动作头；每种方法使用三个训练随机种子，每个种子进行100个配对回合。四者平均成功率分别为83.7%、87.7%、85.7%和83.7%。Direct在点估计上最高，但相对无世界方法的配对层次bootstrap区间为[−7.0,+16.7]个百分点，包含零；Residual也未稳定优于Direct或参数匹配对照。因此，我们不声称残差预测已经提升成功率。部署包包含约0.88–0.90B唯一参数，较本地WAM1 slim参数参考少约39–40%，但尚无匹配硬件下的延迟或显存优势证据。本文将AcrossWAM2定位为一个轻量、可审计的接口及预测特征路由受控评估，而不是残差世界建模已改善机器人成功率的证明。

**关键词：** 视觉-语言-动作；预测世界模型；跨VLM接口；机器人模仿学习；闭环评测

## 1. 引言

机器人操作策略需要综合语言意图、视觉场景、机器人状态以及连续动作序列。视觉-语言-动作模型将多模态预训练迁移到动作预测；另一类世界-动作模型则试图在执行前预测未来图像或特征。预测分支可能使策略获得动力学线索，也可能只是增加参数与训练复杂度，而不改变闭环决策。因此，预测损失变低本身并不意味着控制效果提高。

本文聚焦一个可检验的问题：能否在紧凑策略中保留可选的预测特征分支，并通过严格对照判断它是否有益？AcrossWAM2使用固定宽度的策略上下文，把VLM专属处理与后续世界/动作模块隔开。世界分支预测两个物理时距上的冻结空间特征；我们分别测试直接预测与相对学习锚点的残差预测，并设置无世界基线和近似参数匹配的加宽动作头对照。我们把残差优势视为实验假设，而非设计前提：给定固定锚点时，两种参数化预测的是同一个未来目标，优势必须由公平闭环对照证明。

当前结果的边界很明确：Direct三seed平均成功率最高，但差值区间覆盖零；Residual没有稳定超过Direct或加宽动作头。一次seed-0文本干预显示正确文本与打乱/空文本会改变原任务成功；一次seed-0 world-gate归零干预没有改变聚合成功数。参数审计支持模型参数更少，但尚无同硬件runtime比较。真实VAM2运行时、第二VLM训练、RoboTwin策略闭环均不在当前已验证证据中。

本文贡献限于：

1. 实现将不同VLM原生token映射至固定`64×512`策略上下文的适配器边界，供共享的预测世界与动作模块使用；
2. 完成无世界、直接预测、残差预测及近似参数匹配对照的三训练seed配对LIBERO-10评测和层次不确定性分析；
3. 报告残差参数化没有稳定成功率优势这一负结果，并明确Direct只是描述性领先；
4. 固化VAM2 provider fixture、第二VLM能力测试、参数量以及未完成实验的证据等级。

![AcrossWAM2实现级模型数据流](/9950backfile/zhangyafei/AcrossWAM2.0/docs/manuscripts/figures/acrosswam2_architecture_v1.png)

**图1说明：** 实线表示测量过的策略路径，虚线表示训练期特征监督。报告闭环使用masked L1/Smooth-L1动作头；VAM2 fixture仅作为接口合同测试，没有进入报告的模型训练或闭环结果。

## 2. 相关工作

### 2.1 视觉-语言-动作策略

RT-2将机器人动作纳入视觉-语言模型的token生成；OpenVLA与Octo探索可复用策略主干；ACT动作分块和连续动作流模型则代表不同的动作输出接口。AcrossWAM2不提出新的VLM预训练算法，重点是把VLM原生表示统一映射到下游模块可消费的固定接口。

### 2.2 预测世界模型与潜在视觉目标

WorldVLA联合动作生成与未来图像建模，LaWAM研究以潜在视觉子目标替代像素重建。Genie、LAPA、UniVLA等工作从视频中学习紧凑转移变量。AcrossWAM2直接从当前策略上下文预测冻结空间特征，并用配对闭环对照检验特征预测是否转换成控制收益。

### 2.3 冻结图文特征

形式化世界分支采用预训练OpenCLIP ConvNeXt视觉主干作为冻结目标特征编码器。该teacher仅用于训练/验证，不属于部署策略；此配置没有可确定性解码回RGB的分支。

## 3. 方法

### 3.1 问题与固定策略上下文

令`o_t`为当前多视角图像，`ℓ`为语言指令，`s_t`为带有效掩码的可选机器人状态。策略输出归一化动作块。VLM适配器编码图像与语言并产生原生token，再由learned-query resampler变换为：

`C_t = Resample(A_f(o_t, ℓ)) ∈ R^{B×64×512}`。

相机、token类型和时间元数据在适配器/重采样边界表达。世界模型与动作头只消费`C_t`、相应掩码和显式具身/状态信息，不读取tokenizer ID或依赖特定原生hidden width。所有成熟策略比较均使用Qwen3.5-0.8B（Qwen Team, 2026；[官方模型系列说明](https://qwen.ai/blog?id=qwen3.5)）。真实Qwen3-VL-2B前向/接口C1工程测试通过，但没有Qwen3-VL策略训练结果。

### 3.2 冻结空间目标与预测世界学生模型

正式Direct/Residual使用冻结OpenCLIP ConvNeXt-Large-D/320视觉主干。其1536维空间特征池化为64个空间slot，经确定性冻结投影映射为512维。目标帧按物理时间`τ∈{0.2,0.4}`秒选择最近有效帧，并执行有效掩码与时间容差检查；记当前和未来目标为`F_t`与`F_{t+τ}`。

锚点投影器从策略上下文预测当前目标空间特征`F̂_t=A_α(C_t)`。四层预测学生模型由learned spatial queries、时距投影、自注意力、对`C_t`的交叉注意力及输出投影组成。两种参数化为：

- **Direct：** `F̂_direct(t+τ)=G_θ(C_t,τ)`；
- **Residual：** `F̂_residual(t+τ)=F̂_t+G_θ(C_t,τ)`。

锚点在推理时由当前策略上下文预测，不在线调用冻结目标编码器。残差并不引入额外未来观测信息；它只改变目标参数化。

未来损失为有效特征上的MSE与余弦距离之和；锚点损失为当前目标特征MSE。Direct/Residual的总目标为：

`L = L_action + 0.1 L_future + 0.1 L_anchor`。

无世界与容量对照不使用未来特征/锚点损失。

### 3.3 门控融合与动作预测

预测的两个时距特征通过交叉注意力融合进策略上下文：`C'_t=C_t+g·CrossAttn(C_t,F̂_{t+τ})`。标量门`g=σ(γ)`，由`γ=−4`初始化；精确设置`g=0`时执行旁路。动作专家以动作查询为输入，使用融合上下文、可选状态、embodiment ID和动作频率，预测50步归一化动作时域。训练使用有效动作维度上的Smooth-L1损失。无世界基线使用完全一致的动作路径和精确融合旁路。E2W关闭世界分支并扩大/加深动作专家，使部署参数与E2R近似匹配。

本稿正式闭环实验只使用masked L1/Smooth-L1动作头。四步flow matching动作头虽然已有冻结协议和CPU测试，但尚未训练/评测，不计入结果。

### 3.4 训练与信息边界

冻结特征编码器仅生成训练/验证目标。部署输入限于当前图像、指令、可选当前状态与具身/动作频率元数据；真实未来帧、GT动作和冻结teacher均不进入推理。VAM2采用独立版本化provider请求/响应与显式回退合同；目前仅fixture覆盖schema、mask、时间、leakage和会话隔离，真实VAM2运行时没有被调用。

## 4. 实验

### 4.1 研究问题与设置

- **Q1：** 可选预测特征分支是否提高闭环成功率？
- **Q2：** 残差预测是否优于Direct与近似等参数动作头？
- **Q3：** 配对干预下策略行为是否依赖任务语言？

正式训练使用LIBERO no-noops数据的冻结episode manifest：1653个训练episode、40个验证episode（覆盖40个任务），manifest SHA-256为`82606248984134d6e0f8b42f1718bfe7069093b539d38171a287332901ca4be6`。每个成熟实验完整微调Qwen3.5-0.8B 25,000步，effective batch为96，使用同一三卡资源cohort和相同数据清单。随机种子为0、1、2；checkpoint依据固定验证集的`val/action_mse`选择，而不使用测试成功率挑点。

闭环评测采用LIBERO-10：每个训练seed、每种方法在10个任务上各跑10个固定episode，共100回合；simulator seed=0、执行action chunk=8、checkpoint为validation-best。方法之间严格共享episode keys，三个训练seed之间使用共同评测keys。报告各seed等权均值、跨seed样本标准差、seed级配对差和按seed→task→episode共享配对抽样的层次百分位区间（10,000次，seed=20261004）。仅三个训练seed时该区间为描述性不确定性估计，不代替大seed数确认性实验。

### 4.2 LIBERO-10主结果

| 方法 | Seed 0 | Seed 1 | Seed 2 | 三seed均值±样本SD |
|---|---:|---:|---:|---:|
| E1 无世界 | 85% | 79% | 87% | 83.7±4.2% |
| E2D Direct | 86% | 92% | 85% | **87.7±3.8%** |
| E2R Residual | 83% | 89% | 85% | 85.7±3.1% |
| E2W 容量对照 | 78% | 90% | 83% | 83.7±6.0% |

对E1的seed级配对差值依次为：E2D `+1,+13,−2`pp；E2R `−2,+10,−2`pp；E2W `−7,+11,−4`pp。E2D−E1平均为+4.0pp，层次bootstrap 95%区间`[−7.0,+16.7]`；E2R−E1为+2.0pp，区间`[−6.7,+13.7]`。E2R−E2D为`−3,−3,0`pp，均值−2.0pp，区间`[−9.3,+5.3]`。这些区间均覆盖零；bootstrap中差值为正的比例不是p值。当前证据不能证明Direct有稳健的成功率收益，也不支持Residual成功率贡献。

每任务三seed的描述性回合数如下（每格为成功数/30，即该任务在3个seed各10个episode的合计）。完整任务名和按seed拆分的计数见[`libero10_per_task_multiseed.csv`](/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/libero10_per_task_multiseed.csv)。该表用于展示任务异质性，不把30个回合作为30个独立训练复现实验。

| LIBERO-10任务ID | E1 | E2D | E2R | E2W |
|---:|---:|---:|---:|---:|
| 0 | 23/30 | 26/30 | 20/30 | 23/30 |
| 1 | 29/30 | 29/30 | 30/30 | 30/30 |
| 2 | 29/30 | 29/30 | 29/30 | 25/30 |
| 3 | 27/30 | 25/30 | 28/30 | 26/30 |
| 4 | 23/30 | 29/30 | 22/30 | 21/30 |
| 5 | 26/30 | 27/30 | 29/30 | 26/30 |
| 6 | 25/30 | 25/30 | 21/30 | 27/30 |
| 7 | 26/30 | 30/30 | 29/30 | 28/30 |
| 8 | 16/30 | 17/30 | 21/30 | 20/30 |
| 9 | 27/30 | 26/30 | 28/30 | 25/30 |

![LIBERO-10三seed配对闭环结果](/9950backfile/zhangyafei/AcrossWAM2.0/docs/manuscripts/figures/libero10_multiseed_v1.png)

**图2说明：** 彩色点为每个训练seed成功率；菱形和误差线为seed等权均值±样本SD。每方法每seed 100个配对episode。

### 4.3 特征预测与持久化对比

在128个held-out样本（40个任务、17个任务族）上评测冻结OpenCLIP空间特征MSE：

| 方法 | 时距 | 预测MSE | Persistence MSE | MSE降低 |
|---|---:|---:|---:|---:|
| Direct | 0.2s | 0.0657583 | 0.0716530 | 8.23% |
| Direct | 0.4s | 0.0695912 | 0.1032471 | 32.60% |
| Residual | 0.2s | 0.0651263 | 0.0716530 | 9.11% |
| Residual | 0.4s | 0.0694136 | 0.1032471 | 32.77% |

两种预测均在离线特征指标上超过当前特征持久化，但这不是闭环控制收益。在seed-0同keys的world-gate归零干预中，E2D成功数为默认90/100、归零90/100；E2R为83/100与82/100，两者精确检验`p=1.0`。这不能证明当前world route导致成功率提高。OpenCLIP特征无本项目可用的确定性RGB解码器，因此PSNR、SSIM、LPIPS和生成RGB视频指标标为不适用，不能把feature visualization称作生成视频。

### 4.4 语言反事实

| 模型 | 正确文本 | 打乱文本（精确配对p值） | 空文本（精确配对p值） |
|---|---:|---:|---:|
| E1 seed 0 | 88/100 | 73/100（0.00260） | 75/100（0.01062） |
| E2D seed 0 | 92/100 | 75/100（0.000488） | 80/100（0.00418） |

环境目标及success detector在三种文本条件下均保持原任务。因此此实验支持这两个checkpoint的原任务成功对文本条件敏感，但不能证明打乱文本臂成功执行了替代指令；它也不是E1与E2D之间的模型排名结果。

### 4.5 参数量与兼容性边界

E1/E2D/E2R/E2W分别包含880.203M/899.721M/899.721M/899.719M唯一存储参数，部署包为1.690/1.763/1.763/1.763 GiB。与本地WAM1 Qwen3.5 slim参数参考1,472.647M相比，少40.23%/38.90%/38.90%/38.90%。这是参数量对照，不是同硬件延迟、显存或成功率比较；WAM1同协议LIBERO-10重跑缺失。

Qwen3-VL-2B真实C1前向/adapter conformance及checkpoint round-trip通过，C2真实训练/续训未做。VAM2的WAM-owned fixture合同通过，但真实源代码、runner、golden样本缺失，C6-REAL未测。RoboTwin LeRobot-v3数据目录结构审计通过（27,500 episodes、6,077,247帧、相机shard引用完整），但没有AcrossWAM2 RoboTwin训练或随机化闭环结果。

## 5. 讨论与局限

核心观察是预测质量与控制证据并不等价：Direct/Residual离线特征预测优于持久化，但seed-0 gate归零没有改变聚合成功率，三seed结果也不足以确认world route收益。E2D的+4pp均值值得在更多seed和非饱和/随机化任务上复核，但当前区间很宽。Residual没有支持的成功率优势；不能把它作为本文主要贡献。

轻量化仅由唯一存储参数和checkpoint bytes支持。没有同硬件同dtype延迟、峰值显存或控制频率数据；WAM1还没有相同LIBERO-10 episode keys、sim seed、checkpoint选择与执行协议下的基线。因此，本项目最初“超过WAM1成功率”的产品目标并未由这批证据达成；不能把不同benchmark协议的历史总分当作直接对照。

其余局限：所有成熟闭环比较只使用一个主VLM家族Qwen3.5-0.8B；Qwen3-VL仅有C1，不含C2策略训练；OpenCLIP空间目标不可解码为RGB；没有RoboTwin policy rollout；VAM2仅fixture测试而非真实兼容；训练seed只有3个、每seed每臂100回合。

## 6. 结论

本文实现了面向机器人策略的适配器式紧凑预测接口，并对未来特征路由进行了受控评估。固定512维策略上下文将VLM适配、未来特征预测与动作专家解耦；Direct与Residual在三seed闭环中可公平比较。当前结果不支持Residual带来成功率提升；Direct仅在点估计领先且不确定性较大。模型参数量低于0.90B，但推理速度与同协议WAM1成功率优势尚未验证。下一步应完成WAM1和runtime同协议对照、随机化任务评测、第二VLM训练、真实VAM2对接并增加训练seed，而非先扩大当前主张。

## 参考文献（关键工作）

1. Brohan et al. *RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control.* arXiv:2307.15818.
2. Kim et al. *OpenVLA: An Open-Source Vision-Language-Action Model.* arXiv:2406.09246.
3. Octo Model Team et al. *Octo: An Open-Source Generalist Robot Policy.* arXiv:2405.12213.
4. Black et al. *π₀: A Vision-Language-Action Flow Model for General Robot Control.* arXiv:2410.24164.
5. Cen et al. *WorldVLA: Towards Autoregressive Action World Model.* arXiv:2506.21539.
6. Chen et al. *LaWAM: Latent World Action Models for Efficient Dynamics-Aware Robot Policies.* arXiv:2606.15768.
7. Bruce et al. *Genie: Generative Interactive Environments.* arXiv:2402.15391.
8. Ye et al. *Latent Action Pretraining from Videos.* arXiv:2410.11758.
9. Bu et al. *UniVLA: Learning to Act Anywhere with Task-Centric Latent Actions.* arXiv:2505.06111.
10. Cherti et al. *Reproducible Scaling Laws for Contrastive Language-Image Learning.* CVPR 2023; arXiv:2212.07143.
11. Liu et al. *LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning.* NeurIPS 2023; arXiv:2306.03310.
12. Bai et al. *Qwen3-VL Technical Report.* arXiv:2511.21631.
13. Qwen Team. *Qwen3.5: Towards Native Multimodal Agents.* February 2026. https://qwen.ai/blog?id=qwen3.5.

## 可复现产物

- 主结果聚合：`/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`
- 自动主表：`/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/libero10_multiseed_main_tables.tex`
- 每任务/每seed回合数：`/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/frozen_indices/libero10_per_task_multiseed.csv` 和 `.json`
- 架构/结果绘图脚本：`/9950backfile/zhangyafei/AcrossWAM2.0/tools/acrosswam2/render_paper_figures.py`
- 主要实验配置：`/9950backfile/zhangyafei/AcrossWAM2.0/starVLA/config/training/acrosswam2_libero_*_mature_gpu567_s*.yaml`
- 数据manifest：`/9950backfile/zhangyafei/AcrossWAM2.0/manifests/libero_task_stratified_seed2026.json`
- 三seed判决：`/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/G3_FINAL_DECISION_20261004.md`
- 月度验收/待办：`/9950backfile/zhangyafei/AcrossWAM2.0/docs/reports/MONTHLY_ACCEPTANCE_AUDIT_20261004.md`
