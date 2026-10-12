# Research Idea Report — AcrossWAM2.0
> 更新时间：2026-09-10 | 状态：EXPERIMENT_DESIGN_FROZEN_FOR_REVIEW
> 依据：`docs/acrosswam2_rebuild_research_20260909.md` 与 `docs/user_requirements.md`

---

# Part 1 — Motivation and Research Questions

## 1. Motivation

AcrossWAM1.0 已证明 latent visual subgoal 能支撑高成功率机器人控制，但其 LAM、占位符注入和 action head 与特定 VLM hidden width 耦合，完整部署体量仍然较大。AcrossWAM2.0 要回答的不是“把 backbone 名字换成 DiT”，而是：能否在固定的小型策略预算下，用一个跨 VLM 的统一控制接口和轻量预测世界分支，得到比 no-world/等参数策略更好的闭环控制，并能够从通用 VAM2 视频教师迁移时序知识，而不把大视频模型带到默认部署路径。

### 1.1 Application Necessity

- 机器人部署需要低延迟、低显存和稳定 fallback；11–12B 通用视频模型不适合作为每个控制周期的强依赖。
- 团队同步研发 VAM2.0，WAM2 若提前冻结输入/输出、版本、时间和视角语义，可降低后续真实接入的返工风险。
- LIBERO 已接近饱和，单纯提高离线动作拟合不足以证明改进；必须在语言门禁、随机化和扰动恢复中寻找闭环证据。

### 1.2 Scientific Necessity

- 固定 anchor 下，预测 residual 与预测 future 的 MSE 代数等价；只有架构归纳偏置、优化条件或融合方式带来公平闭环收益时，residual 才是有效机制。
- 生成式视频先验不天然等于可控世界模型；action-free VAM2 输出可能符合视觉常识却偏离机器人实际动作，需要通过真实轨迹目标、等参数对照和闭环评测证伪。
- VLM adapter、token resampling、未来特征和 flow action head 都有既有工作。研究贡献应落在“预算约束下、跨 VLM、可回退的 teacher-to-student world conditioning 是否稳定提升控制”这一组合问题，而不是模块堆叠本身。

### 1.3 Timing

Qwen3.5-0.8B、本地 LIBERO/RoboTwin 数据和 WAM1 强基线均已存在；StarVLA 新旧两套代码也提供 family wrapper、flow/OFT action head 和训练基础设施。当前最缺的是严格接口和公平实验，而不是继续扩大模型。因此可先在 VAM2 正式 provider 到位前完成 E0–E2，之后只增加教师变量进入 E3。

## 2. Research Questions

**Main RQ.** 在部署参数不超过 1.20B 的条件下，轻量预测世界分支能否跨 VLM 接口稳定提升机器人闭环成功率，并保留从 VAM2.0 蒸馏的能力？

| ID | Research question | Falsification criterion |
|---|---|---|
| RQ1 | 固定 512-D PolicyContext 能否解除 action/world 核心对 VLM native width 的结构耦合？ | 第二 VLM family 需要修改核心模块，或 adapter 后性能显著崩溃 |
| RQ2 | same-horizon residual world prediction 是否优于 direct prediction？ | E2R 未稳定优于 E2D，或收益被等参数 E2W 解释 |
| RQ3 | future conditioning 是否真正帮助动作，而非仅优化辅助 loss？ | future metric 改善但闭环成功率、扰动恢复和语言门禁无提升 |
| RQ4 | VAM2 教师是否提供超出真实轨迹目标的可迁移信息？ | E3 在同数据/同算力口径下不优于 E2R |
| RQ5 | 轻量化是否带来真实部署收益？ | 完整参数超过 1.20B，或 p95 延迟不优于紧凑 WAM1 |

## 3. Key Works

| Work | Relevant mechanism | Boundary for this project |
|---|---|---|
| [StarVLA](https://arxiv.org/abs/2604.05014) | 模块化 VLM/world/action 基础设施 | 复用工程底座不等于已有跨 VLM canonical interface |
| [SmolVLA](https://arxiv.org/abs/2506.01844) | 紧凑 VLM、token 缩减、异步执行 | 小模型不保证 WAM2 数据上的成功率 |
| [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) | 并行连续 action chunk | L1 head 是 flow 的必要强对照 |
| [VLA-Adapter](https://arxiv.org/abs/2509.09372) | 小 backbone 与 action bridge | adapter 本身不是充分创新点 |
| [LaWAM](https://arxiv.org/abs/2606.15768) | latent visual subgoal | 是 WAM1 强基线，新方法需隔离其继承部分 |
| [DreamVLA](https://arxiv.org/abs/2507.04447) | 语义/动态未来预测 | 未来 token 思路已有先例，需证明预算与跨 VLM优势 |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | action-free video pretraining + action adaptation | VAM2 action-free future 不能冒充动作反事实模型 |
| [WorldVLA](https://arxiv.org/abs/2506.21539) | world/action 联合建模 | 联合大模型不是首版轻量路线 |
| [Wan2.2](https://github.com/Wan-Video/Wan2.2) | 通用 Video DiT/VAE 底座 | 官方能力不等于团队 VAM2 provider 已完成 |

> 引用状态：以上为前期报告已登记的一手论文/官方项目；提交论文前需再次核对最终版本、许可和 BibTeX。

---

# Part 2 — Proposed Method

## 4. Introduction

我们提出 AcrossWAM2.0：一个由 VLM family adapter、canonical PolicyContext、轻量 predictive world student、可门控 world-action fusion 和连续动作专家组成的策略。VAM2.0 在首版中是训练期 teacher/provider，而不是默认部署组件。该设计允许用同一 action/world 核心比较多个 VLM，并让 no-world、direct、residual 与 VAM2-distilled 四条路径仅由配置切换。

## 5. Related Works

### 5.1 Vision-Language-Action Policies

StarVLA 提供可组合的 VLM、world model 和 action head；OpenVLA-OFT 表明并行连续 action prediction 是值得保留的轻量强基线。WAM2 复用这些训练和数据基础设施，但把 VLM-native token 先映射到版本化 canonical context，防止核心模块随 VLM family 改写。

### 5.2 Latent Predictive World Models

LaWAM、DreamVLA 和 V-JEPA 2 均支持“预测未来表征可帮助控制”的方向，但监督、条件和部署形式不同。WAM2 的关键对照是：no-world 与等参数 action-only 必须存在；direct/residual 必须在相同未来时距和容量下比较；训练时真实未来只能作为 target，不能作为 action condition。

### 5.3 Video Generation Teachers

Wan2.2/VAM2 属于生成式视频底座。其可提供 clean future、RGB、VAE latent、DiT hidden 或 velocity 等不同语义，不能统一投影后直接当成同一种 token。首版优先将真实未来和 VAM2 生成视频送入同一冻结 target encoder，再比较 teacher supervision；原生 DiT hidden 留作独立 probe。

## 6. Method

### 6.1 VLM Family Adapter and PolicyContext

对 family `f`，adapter 消化该模型的 processor、special token 和 native hidden states，再用 learned-query resampler 输出：

`C = (tokens, valid_mask, language_mask, camera_ids, token_times)`，其中 `tokens ∈ R^(B×N×512)`，首版 `N=64`。

核心 world/action 模块只依赖该 contract。跨 family 允许重新训练 adapter，但不得修改核心层的 shape 或语义。首个 family 为本地 Qwen3.5-0.8B；第二 family 在 E5 冻结。

### 6.2 Same-Horizon Direct and Residual World Student

冻结 target encoder 对当前和未来真实帧分别输出 slot-aligned features `z_t` 与 `z_(t+Δ)`。Direct 变体预测：

`z_hat_(t+Δ) = W_direct(C, q_Δ)`。

Residual 变体预测：

`a_hat_t = A(C)`，`r_hat_Δ = W_res(C, q_Δ)`，`z_hat_(t+Δ) = a_hat_t + r_hat_Δ`。

其中 `A` 是部署期轻量 AnchorProjector，只读取当前 PolicyContext。冻结 target encoder 产生的 `z_t` 仅监督 `a_hat_t`，不进入推理图。Direct 与 Residual 都实例化同规格 `A`、使用相同 `L_anchor`，并保持相同 `K` 个 target times、层数/宽度/token 数和 loss 权重。主 future loss 为 masked normalized feature loss；必要时增加 cosine 项，但不得只给 residual 使用。

### 6.3 Gated World-Action Fusion

动作条件由 canonical context 与 predicted future tokens 通过 gated cross-attention 融合。gate 初值接近 0，配置 `world_mode=none` 时必须完全绕过 world 模块；显式 `gate_override=0` 时，融合输出应在数值容差内等于 context-only 路径。这既支持稳定训练，也构成因果消融。

### 6.4 Lightweight Action Expert

首轮工程调试采用并行 L1 action head，尽快验证数据和闭环链；论文主实验再加入固定 4-step conditional flow，且 direct/residual/no-world 在同一 action head 内比较。state、state mask、embodiment ID、action Hz 与 action mask 通过独立投影注入，不能改变 PolicyContext contract。

### 6.5 VAM2 Teacher Interface

VAM2 provider 消费原始文本和带 camera/time/role 的视频条件，返回带版本与表征语义的响应。首版蒸馏目标优先采用：`VAM2 generated RGB → shared frozen target encoder → teacher tokens`。teacher loss 只影响 world student；动作推理只消费 student prediction。provider 超时或缺失时回退 E2/E1，不中断策略。

### 6.6 Objective

E2 的基础目标为：

`L = L_action + λ_gt L_future_gt + λ_anchor L_anchor + λ_gate L_gate_reg`。

E3 才加入：

`L = L_action + λ_gt L_future_gt + λ_anchor L_anchor + λ_vam L_teacher + λ_gate L_gate_reg`。

`λ_vam=0` 必须精确退化为 E2。GT future 与 teacher sample 不做未经校准的逐 token 强制平均；若存在多 teacher samples，首版先固定 `S=1`，后续再研究集合/分布目标。

---

# Part 3 — Experimental Design

## 0. Baseline Study

### 0.1 Local Strong Baselines

| Baseline | Local evidence | Role |
|---|---:|---|
| WAM1 / Qwen3-VL-2B | LIBERO 1960/2000 = 98.00%; historical full model 2555.2M | 最终成功率参考与回归基线 |
| WAM1 / Qwen3.5-0.8B | LIBERO 1949/2000 = 97.45%; slim artifact 1472.646976M | 直接轻量基线 |
| StarVLA Qwen-OFT style | 本地参考源码可用，未在本协议复测 | no-world L1 action baseline |
| StarVLA Qwen-GR00T style | 本地参考源码可用，未在本协议复测 | no-world 4-step flow baseline |

本地证据来自 `docs/qwen35_0p8b_compression_report.md` 与 `docs/metrics/`。历史成功率和 slim 参数来自不同证据链，正式实验必须统一 checkpoint、部署裁剪和闭环复测后再合并报告。

### 0.2 Field Conventions

- 行为克隆离线 loss 不能替代闭环成功率。
- 轻量化需同时报告完整参数、checkpoint bytes、显存与同硬件 latency。
- 世界模型需和 no-world、等参数 action-only 对照，防止把增加容量误认为未来建模收益。
- 语言条件需做 correct/shuffled/zero 及可执行反事实门禁。
- 生成质量指标需报告 persistence baseline；PSNR/SSIM 偏像素，LPIPS 补充感知质量，但均不能直接等同控制价值。
- 同任务/episode 的策略比较应成对评估，并报告置信区间而非只报单个百分比。

### 0.3 Data and Code Availability

| Asset | Status | Location / action |
|---|---|---|
| AcrossWAM2.0 repository | available | `/9950backfile/zhangyafei/AcrossWAM2.0` |
| Updated StarVLA snapshot | available, no Git commit metadata | `/9950backfile/zhangyafei/starVLA-starVLA_dev`; coding前建立文件 manifest |
| Qwen3.5-0.8B | available | `/9950backfile/zhangyafei/Qwen3.5-0.8B` |
| LIBERO data | available | `/9950backfile/zhangyafei/AcrossWAM/dataset/libero_merged_no_noops_20hz` |
| RoboTwin data | available | `/9950backfile/zhangyafei/AcrossWAM/dataset/robotwin_merged` |
| VAM2 real provider/checkpoint | not locally verified | E3 blocked until team delivery and schema handshake |
| GPU | 8×A800 visible, all occupied at preflight | wait for 4 assigned free GPU IDs; do not disturb existing jobs |

## 1. Datasets and Splits

### 1.1 LIBERO

- 使用已有 no-noops 20Hz 数据与现有 task suite。
- train/validation 按 trajectory/episode 分组，禁止相邻帧跨 split；沿用可复现的 validation manifest，不在每次运行时随机重分。
- 2026-09-11 审计发现：旧 `global_tail@1%` 虽满足 episode 隔离，但 16 个 validation episodes 全部来自 black-bowl-to-plate 语义族（仅 8 条精确指令），不能支撑跨任务语言结论。G1 起改用 `task_stratified@1%`：按规范化精确任务分组，以固定 seed 和稳定哈希为每个至少含 2 个 episode 的任务保留至少 1 个 episode；40 个任务均进入 held-out，train/validation 重新训练，不把旧 checkpoint 与新 split 混用。
- policy input 使用当前帧和可用 wrist views；future target 来自同轨迹未来帧，超出轨迹范围的 target 用 mask 屏蔽。
- 初始 target times 为相对当前观测的固定物理秒数组，例如 `[0.2, 0.4]s`；最终值由数据帧间隔审计后在 config 冻结。

### 1.2 RoboTwin

- 主线稳定后使用相同 action/state 定义复测 randomized setting、遮挡/扰动恢复与语言反事实。
- 禁止用 RoboTwin test 结果回调 LIBERO checkpoint 超参数；每个数据集保留独立 validation selection。

## 2. Main Experiments and Ablations

| ID | World mode | Future target | Action head | Only changed variable | Primary decision |
|---|---|---|---|---|---|
| E0 | none/mock | synthetic | L1 | 工程契约 | shape/mask/leakage/resume 通过 |
| E1-L1 | none | none | parallel L1 | no-world base | 快速确认可学习与闭环接口 |
| E1-F | none | none | 4-step flow | action formulation | 选择论文主 action head |
| E2D | direct | GT same-horizon | fixed chosen head | world parameterization | 与 E2R 比较 |
| E2R | residual | GT same-horizon | fixed chosen head | world parameterization | 核心 residual 假设 |
| E2W | none | none | parameter-matched wider head | capacity only | 排除增参解释 |
| E3 | residual | GT + VAM2 teacher | fixed chosen head | teacher loss/source | 验证 VAM2 迁移价值 |

固定变量：Qwen3.5-0.8B、PolicyContext 512×64、数据 manifest、action horizon、target times、batch/effective batch、optimizer、steps、seed 集合、图像预处理、state 使用方式、评测 episode/seed。

#### E2W capacity matching decision (2026-09-13)

参数匹配以**部署期可达模块**为口径。E2R 与 E2W 都保留同规格 fusion，因此 E2W 的 action head 应匹配 `E2R action head + PredictiveWorldStudent`，而不是重复计入两边共有的 fusion，也不计训练期 OpenCLIP target teacher。固定 E2R action head 为 `17,172,512`、world student 为 `19,517,952`，目标为 `36,690,464`。E2W 使用 9 层 decoder、`dim_feedforward=1885`（配置比率 `1885/512`），action head 预计 `36,688,997`，相对误差约 `0.004%`。E2W 保持 PolicyContext、数据、seed、action horizon、optimizer、step、dropout 和 validation cadence 不变，world mode=`none` 且 future/anchor loss=0；只有 action capacity 改变。

### 2.1 Token and Compute Ablations

主线通过后比较 `N∈{32,64,128}`、world depth `L∈{4,6}`、flow vs L1。每轮只改变一个维度，同时报告参数和 latency。2/1-step sampling 不与 world mechanism 首次对照同时改变。

### 2.2 Text Conditioning Gates

- Training dropout：建议首轮 `p=0.1`，只在 train collator 生效。
- Evaluation：correct、shuffled、zero/default 三臂成对；额外加入方向、对象和目标位置反事实。
- 采样：只从固定 task-stratified validation manifest 取样，按 task/episode 分层、规范化文本精确去重；至少 128 个有效样本并覆盖至少 8 个语义 task family。
- shuffled：使用至少 3 个预注册 permutation seeds；每个映射必须无样本自匹配、无规范化指令相同，且词集合 Jaccard 相似度低于预注册阈值，无法构造则将该样本标记 invalid 而不是悄悄接受近义自匹配。
- 统计：保存逐样本 masked MSE/L1、逐 task 汇总，以及 task-cluster bootstrap 95% CI；正向判据为 correct 同时优于 shuffled/zero，且 paired degradation 的方向在预注册汇总中一致。闭环仍是 grounding 主证据，离线门禁不能替代 success。

#### G1 controlled correction (2026-09-13)

task-stratified 2k 结果显示显式语言结构把平均 validation MSE 从 `0.0519087` 降到 `0.0509487`，但正式 128-sample gate 中 zero 文本反而比 correct 低 `0.229%`，40 个任务仅 16 个对 zero 呈正向退化，因此结构不能冻结。按照预注册 Day 4，只执行一次 **training-time cross-task hard-negative ranking**：保持 56+8 PolicyContext、FiLM、数据 split、seed、LR、训练步数及 action head 不变；对同一 observation/action 构造 batch 内不同规范化任务文本，优化

`L = L_action + λ_rank · mean(max(0, m + MSE_correct - MSE_negative))`。

首轮固定 `λ_rank=0.1, m=0.005`，被 text dropout 替换为 unconditional 的行及无法找到不同任务文本的行不参与 ranking。不得同时解冻 Qwen last-K、修改 dropout、换采样 manifest 或调整结构。唯一修正仍用原 128 样本 manifest 判决；若 zero/shuffled 门仍不通过，则显式语言路线登记为负结果并回退 E1 baseline，不进行第二轮语言调参。

#### G1 final decision (2026-09-13)

唯一 hard-negative 修正版完成同预算 2,000-step 训练，best validation action MSE 为 `0.0530138`。在与 E1/E1-Lang 完全相同的 schema-v2 manifest 上，correct/shuffled/zero MSE 为 `0.0600879 / 0.0602370 / 0.0599283`：shuffled 相对 correct 退化 `0.248%`，但 zero 相对 correct 改善 `0.266%`，因此正式门禁仍为 fail。按照停止规则，G1 冻结为 **E1 baseline canonical context + no explicit-language FiLM/ranking**；显式语言与 hard-negative 路线作为负结果保留，不再进行第二轮语言调参。后续 E2 只改变 world 条件，避免把语言结构变化混入 direct/residual 因果对照。

#### Formal E2 target decision (2026-09-13)

E2D/E2R 的控制表征固定为本地 `convnext_large_d_320.laion2B-s29B-b131K-ft-soup` 的冻结视觉 trunk 空间特征。输入统一从策略视频值域反归一化到 `[0,1]`，resize 到 `320×320` 后按 OpenCLIP checkpoint 的 mean/std 归一化；输出取最后卷积 feature map，展平为空间 tokens，再通过确定性的 `64-slot adaptive average pooling + native-dim→512 frozen projector`。projector 初始化、权重 hash、OpenCLIP checkpoint hash 与 preprocessing 配置必须写入 target manifest。E2D/E2R 共享同一个 encoder/projector 实现与资产，不允许一臂单独微调；该教师只存在于训练/validation，不计入部署图，但训练资源单列。若官方 OpenCLIP 依赖或 checkpoint 严格加载失败，formal E2 fail closed，不回退 `synthetic_patch`。

### 2.3 Required Additional Evaluation A — World Quality

- Persistence：重复当前帧/当前 feature。
- Pixel：PSNR↑、SSIM↑、LPIPS↓；所有指标以相同 crop/range/frame times 计算。
- Feature：masked MSE↓、cosine similarity↑、temporal delta error↓。
- Control relevance：world feature 质量与 episode success 的相关性仅作为分析，不替代闭环因果对照。
- 保存固定 validation samples 的 current/GT/persistence/predicted 视频网格。

### 2.4 Required Additional Evaluation B — VAM2 Compatibility

- mock provider 只测 schema、mask、cache key、timeout/stale fallback。
- real provider 到位后测 golden samples、representation kind、版本 hash、吞吐和至少一个闭环 suite。
- 比较 shared target encoder tokens 与 native DiT hidden probe；二者作为不同实验，不混合命名。

## 3. Metrics and Checkpoint Selection

### 3.1 Offline Validation

- `val/action_mse`、`val/action_l1`：masked normalized action error。
- `val/future_mse`、`val/future_cosine`。
- `val/persistence_psnr/ssim/lpips` 与 `val/pred_psnr/ssim/lpips`。
- checkpoint 主选择指标：`val/action_mse` 最小；预注册 tie-breaker 为 `val/future_mse`。不得使用 test success 选模型。

### 3.2 Closed-loop

- 每 suite/task 成功次数/episode 数、macro/micro success、三训练 seed。
- 相同 episode seed 的成对差值、95% CI；McNemar 为补充，task/seed 层次 bootstrap 为主分析之一。
- latency：warm-up 后 p50/p95、峰值显存、有效 Hz。

## 4. Resource Estimate

### 4.1 Hardware Allocation

- 总预算固定 4×A800 80GB。
- E0/E1 smoke：1 卡 200 steps；通过后 4 卡 DDP 200 steps。
- 正式训练：优先 4 卡 DDP；闭环验证和 teacher cache 分阶段运行，避免隐式使用第 5 张卡。
- VAM2 teacher cache 可在策略训练前离线生成；生成时间、模型版本和缓存大小单列。

### 4.2 Go/No-Go Gates

1. E0 未通过：不启动全量训练。
2. E1 未逼近紧凑 WAM1：先修 action/data core，不增加 VAM2/world loss。
3. E2R 未优于 E2D/E2W：残差不进入主方法，可保留为负结果。
4. real VAM2 provider 未通过 golden/identity/leakage：E3 不启动。
5. LIBERO 的小幅提升若无统计与 RoboTwin 支持：不宣称成功率领先。

## 5. Threats to Validity

- LIBERO 天花板导致 0.xpp 波动可能由 seed 或 simulator variation 引起。
- current/future feature 的 slot 未对齐会让 residual 目标失真。
- future target frame 的物理时距若随 action Hz 漂移，会破坏 direct/residual 公平性。
- teacher 额外数据量、训练 compute 与方法机制容易混淆；必须同时报告 matched-data 与 pretrained-teacher 两种口径。
- Frozen module 仍占部署参数；不得把“不可训练参数”从轻量统计中删除。

## 6. Pending Verification

1. 正式锁定 4 张空闲 A800 GPU IDs。
2. 宿主环境验证 `qwen35vla311` 的 transformers、CUDA、FlashAttention/SDPA 与 deepspeed 组合。
3. 对 LIBERO 实际 trajectory FPS、action Hz、未来帧可用长度生成数据审计报告，冻结 `[0.2,0.4]s` 是否可行。
4. 获取真实 VAM2 provider/checkpoint、schema version、representation semantics 与权重 hash。
5. 提交前重新核验参考文献版本及 WAM1 同口径参数/延迟/闭环结果。
