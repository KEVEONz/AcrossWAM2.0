<!--
修改时间：2026-10-28
版本：AcrossWAM2.0 中文论文 v1 草稿
架构：摘要 → 引言与研究问题 → 相关工作 → 方法 → 实验/结果 → 讨论与限制 → 结论 → 复现与证据边界。
图1：实现级数据流；图2：LIBERO-10 三训练seed点图。所有结果来自冻结聚合/报告，不从旧 AcrossWAM1 稿件移植。
英文稿：/data/models/AcrossWAM2.0/iclr2027/acrosswam2_v1.tex
此稿独立于旧 AcrossWAM1.0 稿件；未覆盖或改写旧稿。
-->

# AcrossWAM2：面向机器人策略的轻量适配器式预测接口

> **稿件状态：v1 内部草稿，不是最终投稿稿。** LIBERO三seed主表、特征/持久化比较、文本反事实与参数量证据已写入。Qwen3-VL短训、真实VAM2 golden、RoboTwin direct单臂正式50×50与VAM2探索性试评已有记录；同设备固定请求的暖态策略查询延迟和显存已测。同协议WAM1、RoboTwin完整配对结论、端到端控制频率和人工审校仍缺，不能以部分回合或离线MSE代替结果。

## 摘要

视觉-语言-动作（VLA）策略可以根据当前图像和指令预测动作；预测式策略还会表示场景可能的未来。未来特征预测得更准确，只有在帮助策略选择更好的动作时才构成控制收益。本文用 AcrossWAM2 检验这一点：系统将VLM原生表示映射到固定的`64×512`策略上下文，并可选地预测0.2秒和0.4秒后的冻结空间特征。在LIBERO-10上，三个训练随机种子、每方法每种子100个配对回合比较无世界、Direct、Residual与近似参数匹配的加宽动作头。四者平均成功率分别为83.7%、87.7%、85.7%和83.7%。留存的seed-0验证摘要报告称，两种预测器相对于当前特征持久化均降低了离线误差；Direct相对无世界方法的描述性领先对应配对层次bootstrap区间[−7.0,+16.7]个百分点。Residual也未稳定优于Direct或容量对照。因此，在本主干与基准上，特征预测更准尚不能证明闭环决策更好。0.88–0.90B参数的实现提供了可审计的适配器接口；跨家族策略收益及相对本地WAM1 slim的同协议运行优势仍未验证。

**关键词：** 视觉-语言-动作；预测世界模型；跨VLM接口；机器人模仿学习；闭环评测

## 1. 引言

机器人操作策略需要综合语言意图、视觉场景、机器人状态以及连续动作序列。视觉-语言-动作模型将多模态预训练迁移到动作预测；另一类世界-动作模型则试图在执行前预测未来图像或特征。预测分支可能使策略获得动力学线索，也可能只是增加参数与训练复杂度，而不改变闭环决策。因此，预测损失变低本身并不意味着控制效果提高。

本文检验在策略主干、训练数据与评测回合键保持一致时，可选的未来特征预测是否改变闭环成功率。AcrossWAM2使用固定宽度的策略上下文，把VLM专属处理与后续世界/动作模块隔开。世界分支预测两个物理时距上的冻结空间特征；我们分别测试直接预测与相对学习锚点的残差预测，并设置无世界基线和近似参数匹配的加宽动作头对照。给定固定锚点时，两种参数化预测同一未来目标；它们对控制的作用必须经实验检验。适配器边界已在多个VLM家族上实现，但本文成熟闭环比较仅使用Qwen3.5-0.8B。

当前结果的边界很明确：Direct三seed平均成功率最高，但差值区间覆盖零；Residual没有稳定超过Direct或加宽动作头。一次seed-0文本干预显示正确文本与打乱/空文本会改变原任务成功；一次seed-0 world-gate归零干预没有改变聚合成功数。参数审计支持模型参数更少，但尚无同硬件runtime比较。后续Qwen3-VL训练和真实VAM2 golden提供工程可行性证据；RoboTwin已有探索性闭环，却仍缺完整配对的主结果。

本文贡献限于：

1. 实现将不同VLM原生token映射至固定`64×512`策略上下文的适配器边界，供共享的预测世界与动作模块使用；
2. 完成无世界、直接预测、残差预测及近似参数匹配对照的三训练seed配对LIBERO-10评测和层次不确定性分析；
3. 报告残差参数化没有稳定成功率优势这一负结果，并明确Direct只是描述性领先；
4. 区分真实VAM2接口验证、短程教师效果门失败、独立VAM2主干训练与第二VLM工程测试，不把它们并入成熟LIBERO效果结论。

![AcrossWAM2实现级模型数据流](/data/models/AcrossWAM2.0/docs/manuscripts/figures/acrosswam2_architecture_v1.png)

**图1说明：** 实线表示测量过的策略路径，虚线表示训练期特征监督。图示成熟LIBERO对照使用masked L1/Smooth-L1动作头，不调用VAM2；后续真实VAM2接口和独立主干路线另列证据。

## 2. 相关工作

### 2.1 视觉-语言-动作策略

RT-2将机器人动作纳入视觉-语言模型的token生成；OpenVLA与Octo探索可复用策略主干；ACT动作分块和连续动作流模型则代表不同的动作输出接口。AcrossWAM2不提出新的VLM预训练算法，重点是把VLM原生表示统一映射到下游模块可消费的固定接口。

### 2.2 预测世界模型与潜在视觉目标

WorldVLA联合动作生成与未来图像建模。LaWAM以预测的潜在视觉子目标条件化动作：先从视觉转移学习受潜在动作条件控制的前向解码器，再训练策略驱动该解码器。Genie、LAPA、UniVLA等工作从视频中学习紧凑转移变量。AcrossWAM2与LaWAM一样在冻结视觉表示空间中用预测特征条件化动作，但我们的学生模型直接从当前策略上下文回归固定的OpenCLIP未来特征目标，不使用单独预训练的潜在动作解码器。LIBERO-10配对对照检验Direct与Residual目标参数化，以及世界分支是否带来闭环优势；它不证明优于LaWAM的训练流程或基准结果。

### 2.3 冻结图文特征

形式化世界分支采用预训练OpenCLIP ConvNeXt视觉主干作为冻结目标特征编码器。该teacher仅用于训练/验证，不属于部署策略；此配置没有可确定性解码回RGB的分支。

## 3. 方法

### 3.1 问题与固定策略上下文

令`o_t`为当前多视角图像，`ℓ`为语言指令，`s_t`为带有效掩码的可选机器人状态。策略输出归一化动作块。VLM适配器编码图像与语言并产生原生token，再由learned-query resampler变换为：

`C_t = Resample(A_f(o_t, ℓ)) ∈ R^{B×64×512}`。

相机、token类型和时间元数据在适配器/重采样边界表达。世界模型与动作头只消费`C_t`、相应掩码和显式具身/状态信息，不读取tokenizer ID或依赖特定原生hidden width。所有成熟策略比较均使用Qwen3.5-0.8B（Qwen Team, 2026；[官方模型系列说明](https://qwen.ai/blog?id=qwen3.5)）。Qwen3-VL-2B已通过真实C1接口验证、200步训练、恢复至201步和检查点往返核验；这些短程工程结果不证明跨主干策略效果。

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

本稿成熟LIBERO闭环对照使用masked L1/Smooth-L1动作头。另行训练和评测了四步flow matching的RoboTwin策略，其动作时域和预算不同，不能把探索性差异单独归因于动作头，也不能与LIBERO匹配对照合并。

### 3.4 训练与信息边界

冻结特征编码器仅生成训练/验证目标。部署输入限于当前图像、指令、可选当前状态与具身/动作频率元数据；真实未来帧、GT动作和冻结teacher均不进入推理。可选VAM2 provider采用独立版本化请求/响应与回退合同；fixture及两个样本的真实权重golden核验已通过，但成熟LIBERO策略不调用它。另一条RoboTwin实验将冻结VAM2 DiT直接替换Qwen主干，效果必须独立评估。

## 4. 实验

### 4.1 研究问题与设置

- **Q1：** 可选预测特征分支是否提高闭环成功率？
- **Q2：** 残差预测是否优于Direct与近似等参数动作头？
- **Q3：** 配对干预下策略行为是否依赖任务语言？

全文用E1表示无世界基线、E2D表示Direct未来特征预测、E2R表示Residual预测、E2W表示无世界但加宽动作头的容量对照。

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

每任务三seed的描述性回合数如下（每格为成功数/30，即该任务在3个seed各10个episode的合计）。完整任务名和按seed拆分的计数见[`libero10_per_task_multiseed.csv`](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/libero10_per_task_multiseed.csv)。该表用于展示任务异质性，不把30个回合作为30个独立训练复现实验。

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

![LIBERO-10三seed绝对成功率与配对差值](/data/models/AcrossWAM2.0/docs/manuscripts/figures/libero10_paired_comparison_v2.png)

**图2说明：** a面板在0–100%成功率轴上连接同一训练seed的四臂结果，黑色菱形与误差线表示三seed等权均值±样本SD。b面板的彩色点表示同seed配对成功率差，黑色菱形为等权均值，灰线为按seed→task→episode共享配对抽样的描述性95%层次bootstrap区间（10,000次）；虚线为零差值。每方法每seed有100个配对episode。仅三个训练seed，这些区间不是确认性检验。

### 4.3 特征预测与持久化对比

2026年9月20日的seed-0 postflight报告记录了128个验证集held-out样本（40个任务、17个任务族）的特征诊断。E2D和E2R分别使用按`val/action_mse`选出的step 14,000和12,000检查点；评测器从验证集按任务分层选样。原始特征评测JSON及逐样本身份当前主机缺失，以下仅为旧报告保留的四舍五入描述性汇总，不能独立重算配对不确定性，也不是闭环成功率：

| 方法 | 时距 | 预测MSE | Persistence MSE | MSE降低 |
|---|---:|---:|---:|---:|
| Direct | 0.2s | 0.0658 | 0.0717 | 8.2% |
| Direct | 0.4s | 0.0696 | 0.1032 | 32.6% |
| Residual | 0.2s | 0.0651 | 0.0717 | 9.1% |
| Residual | 0.4s | 0.0694 | 0.1032 | 32.8% |

两种预测均在离线特征指标上超过当前特征持久化，但这不是闭环控制收益。在另一次使用seed-0验证集最优检查点、GPU4及配对LIBERO-10回合键的world-gate归零干预中，E2D成功数为默认90/100、归零90/100；E2R为83/100与82/100，两者精确检验`p=1.0`。该干预的默认90/100是E2D检查点的单独复跑；主表86/100来自成熟四臂复跑。不能把两次默认计数混合或视为检查点的确定性结果。这不能证明当前world route导致成功率提高。OpenCLIP特征无本项目可用的确定性RGB解码器，因此PSNR、SSIM、LPIPS和生成RGB视频指标标为不适用，不能把feature visualization称作生成视频。

### 4.4 语言反事实

| 模型 | 正确文本 | 打乱文本（精确配对p值） | 空文本（精确配对p值） |
|---|---:|---:|---:|
| E1 seed 0 | 88/100 | 73/100（0.00260） | 75/100（0.01062） |
| E2D seed 0 | 92/100 | 75/100（0.000488） | 80/100（0.00418） |

环境目标及success detector在三种文本条件下均保持原任务。因此此实验支持这两个checkpoint的原任务成功对文本条件敏感，但不能证明打乱文本臂成功执行了替代指令；它也不是E1与E2D之间的模型排名结果。正确文本条件下E2D的92/100来自这一单独干预复跑，不能替代主表成熟四臂复跑的86/100。

### 4.5 参数量与兼容性边界

E1/E2D/E2R/E2W分别包含880.203M/899.721M/899.721M/899.719M唯一存储参数，部署包为1.690/1.763/1.763/1.763 GiB。与本地WAM1 Qwen3.5 slim参数参考1,472.647M相比，少40.23%/38.90%/38.90%/38.90%。这是参数量对照，不是同硬件延迟、显存或成功率比较；WAM1同协议LIBERO-10重跑缺失。

### 4.6 RoboTwin探索性结果与VAM2状态

独立的Qwen3.5无世界Flow策略训练25,000步、动作时域36步，在RoboTwin 50任务的`demo_randomized`评测中完成648/2,500回合（25.92%）。这是单检查点的描述性结果，没有同协议WAM1或Direct-world完整50任务对照。后续75,000步Flow36对10个选定任务各取2个有效回合，Direct-world为14/20、无世界为6/20，实际接受的环境seed精确配对；样本量和任务选择不足以确立完整基准上的world-route收益。在另行冻结的默认栅格协议下，seed-0的75k Direct-world单臂已完成全部50任务、2,500回合，成功511次（20.44%），postflight审计通过。一次同keys无世界评测因两个已接受种子的专家可行性重放失败而未完成。新的确定性Flow评测正对12步原控制、12步动作融合和24步重规划三臂分别执行50任务×50回合，尚无一臂通过全量postflight。因此这里只报告已完成的Direct单臂率，不声称配对world-route或控制策略因素的效果。

Qwen3-VL-2B已通过真实C1前向验证和C2两步、四卡200步、恢复至201步及检查点往返核验。VAM2原生bridge已通过fixture与两个样本的真实权重golden，包括native import、前向、输出校验、确定性和负测。用VAM2特征作教师目标的200步匹配冒烟未通过效果门：验证动作MSE为0.111，对照OpenCLIP目标为0.045，因此不声称教师增益，也未把E3扩至长训。独立的冻结30层VAM2主干替换加L1动作头路线已在完整RoboTwin训练split上完成75,000步，最优验证动作MSE为0.00602；10个选定任务各2个回合的初筛为3/20，但与Qwen L1初筛使用了不同评测代码版本。另一条VAM2 Flow36 seed-1路线也已完成75k步。在默认栅格协议下，两组不重叠探索性试评覆盖24个任务、每任务2个配对接受种子：VAM2为0/48，同任务同种子的Qwen Direct-world为16/48。固定同一flow采样噪声后，24个验证集专家帧上的训练批次与部署路径动作完全一致，尚不能解释闭环缺口。单个同场景`adjust_bottle`诊断中，VAM2闭爪位姿与成功专家抓取相差23.5厘米、81.8度；保持原末端动作接口、注入专家抓取几何的反事实重放产生了接触和任务成功。这是oracle诊断，不是VAM2策略成功。该48回合不是正式50任务成功率；不同验证样本群也不能用MSE直接排定策略能力。这些证据支持有边界的接口与训练可行性，尚不支持VAM2替换主干带来闭环收益。

这些Flow36初筛没有控制可训练容量和世界分支。VAM2原生DiT与UMT5被冻结，训练的student存储参数为41.1M；Qwen Direct全主干微调，student存储参数为1.154B，且使用direct-world模块。因此探索性成功数之差不能只归因于主干身份。

同为L1-36/无世界、训练75,000步的Qwen策略在这10个选定任务上初筛为6/20；与VAM2 L1-36相比，20个有效任务种子有19个相同。小样本、1个未配对seed及不同评测代码版本仍阻止把差值解释为受控主干效果。

同一台A100-PCIE-40GB上，五个75k validation-best策略使用相同的真实RoboTwin三相机观测、16维状态和缓存命中的指令，以BF16完成3次warmup及各20次查询。Qwen Flow36 Direct、Flow36无世界、L1-36、L1-12和VAM2 L1-36的p95查询延迟分别为96.49、91.30、84.34、77.69和278.65毫秒；对应PyTorch推理峰值分配显存为1.76、1.72、1.72、1.72和12.96 GiB，均通过400毫秒策略查询间隔门。该固定请求的暖态结果不包含取像、原生渲染、WebSocket、规划、冷启动和VAM2文本缓存未命中，不能推断端到端控制频率、跨任务吞吐或相对WAM1的延迟优势。

## 5. 讨论与局限

核心观察是预测质量与控制证据并不等价：Direct/Residual离线特征预测优于持久化，但seed-0 gate归零没有改变聚合成功率，三seed结果也不足以确认world route收益。E2D的+4pp均值值得在更多seed和非饱和/随机化任务上复核，但当前区间很宽。Residual没有支持的成功率优势；不能把它作为本文主要贡献。

轻量化仅由唯一存储参数和checkpoint bytes支持。另有同一A100、同一固定请求的RoboTwin暖态策略查询p50/p95和PyTorch峰值分配显存，但尚无端到端控制频率或完整冷启动成本。WAM1还没有相同LIBERO-10 episode keys、sim seed、checkpoint选择与执行协议下的闭环或运行时基线。因此，本项目最初“超过WAM1成功率”的产品目标并未由这批证据达成；不能把不同benchmark协议的历史总分当作直接对照。

这些结论仍限于成熟LIBERO对照。Qwen3-VL短程训练和真实VAM2接口核验已过工程门，但没有相应多训练seed的匹配闭环比较。OpenCLIP空间目标不可解码为RGB；RoboTwin 75k Direct虽已通过完整单臂审计，新的确定性Flow三臂和配对无世界臂尚未通过全量postflight，world-route与控制策略因素差异仍不能判定。VAM2教师短程效果门未过。单场景专家几何反事实在原动作接口下成功，而VAM2原轨迹抓空，将该例故障收窄到策略生成的抓取路径，但不能证明模型已学会修正，也不能代替全基准率。LIBERO只有3个训练seed、每seed每臂100个配对回合，对小幅效果的估计精度有限。

## 6. 结论

本文实现了面向机器人策略的适配器式紧凑预测接口，并对未来特征路由进行了受控评估。固定512维策略上下文将VLM适配、未来特征预测与动作专家解耦；Direct与Residual在三seed闭环中可公平比较。当前结果不支持Residual带来成功率提升；Direct仅在点估计领先且不确定性较大。模型参数量低于0.90B，且已有同设备固定请求的策略查询测量，但端到端推理速度与同协议WAM1成功率优势尚未验证。第二VLM和真实VAM2工程核验已有证据；下一项能判别效果的工作是完成RoboTwin配对闭环，而非依据探索性初筛扩大成功率主张。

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

- 主结果聚合：`/data/models/AcrossWAM2.0/docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`
- 该聚合引用的12份LIBERO原始回合JSONL已从`/data/models/AcrossWAM2.0/libero10_3seed_4arm_raw_episodes.zip`恢复；逐文件SHA-256与历史记录一致。独立审计从全部1200个回合复算了精确episode keys、成功数、配对汇总和1万次层次bootstrap区间；审计源码及回执列入复现索引。这项恢复不等于重新核验历史checkpoint及仿真资产字节。
- 自动主表：`/data/models/AcrossWAM2.0/docs/reports/frozen_indices/libero10_multiseed_main_tables.tex`
- 每任务/每seed回合数：`/data/models/AcrossWAM2.0/docs/reports/frozen_indices/libero10_per_task_multiseed.csv` 和 `.json`
- 架构/结果绘图脚本：`/data/models/AcrossWAM2.0/tools/acrosswam2/render_paper_figures.py`
- 主要实验配置：`/data/models/AcrossWAM2.0/starVLA/config/training/acrosswam2_libero_*_mature_gpu567_s*.yaml`
- 数据manifest：`/data/models/AcrossWAM2.0/manifests/libero_task_stratified_seed2026.json`
- 三seed判决：`/data/models/AcrossWAM2.0/docs/reports/G3_FINAL_DECISION_20261004.md`
- 月度验收/待办：`/data/models/AcrossWAM2.0/docs/reports/MONTHLY_ACCEPTANCE_AUDIT_20261004.md`
