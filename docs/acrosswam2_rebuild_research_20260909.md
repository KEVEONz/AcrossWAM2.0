# AcrossWAM2.0 自研重建：实现路径调研与决策建议

版本 v0.2，2026-09-09。状态：调研完成，方案待实验验证。本文更新 2026-09-08 初稿；参数预算、代码落点、VAM2 语义与验收条件以本文为准。

## 1. 推荐决策

建议以 StarVLA 基础设施为底座，独立实现 **轻量策略编码器 + 预测未来特征模块 + 动作专家**，把 AcrossVAM2.0 接入为离线教师和可选在线服务。首发先做真实未来特征监督，再验证 VAM2 能否带来额外闭环收益。

“完全自研”在本文中指 WAM2 的策略结构、未来表征、融合方式、训练目标和适配协议独立实现；复用 StarVLA 数据/训练/评测基础设施及预训练 VLM/VAM2 权重，保留上游许可和署名。使用 4×A800 从零预训练通用 VLM 是另一项资源需求远大的任务，不是本文默认范围。

当前旧版三个 DiT 训练已经结束；2026-09-09 进程检查未发现该路线 train_with_validation、evaluate_generation、build_cache 任务。其训练与补充评测推进暂停，保留历史数据、代码和结果。本文没有启动新训练。

**建议首发部署预算 ≤1.20B；先打平紧凑 WAM1，再追求同时超过原 WAM1 的 98.00% 和紧凑版的 97.45%。** 这些是研发门槛，不是效果承诺。

## 2. 本地事实及其影响

### 2.1 两个基线必须同时保留

| 基线 | 本地 LIBERO 结果 | 参数口径 | 新版要证明什么 |
|---|---:|---|---|
| WAM1 / Qwen3-VL-2B | 1960/2000 = 98.00% | 历史原模型 2555.2M；其精简版需另行对齐口径 | 更轻且成功率超过原模型 |
| WAM1 / Qwen3.5-0.8B | 1949/2000 = 97.45% | 精简导出物实测唯一参数 1472.646976M | 相比已有压缩方案仍有进步 |

依据为本仓库 `docs/qwen35_0p8b_compression_report.md`、`docs/metrics/libero_qwen35_0p8b_paired.json`、`docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json`。

注意：97.45% 来自换装策略的闭环评测；1472.6M 来自其张量等价精简导出物的加载审计。历史报告仍列有精简物 GPU 闭环回归待办，不能把两个证据合并为“精简产物闭环已复测”。原版和精简版参数、延迟需在同一部署口径重新对齐。

原模型与紧凑版配对检验 p=0.2664 只表示当时未检出显著差异，不是等效性证明。LIBERO 已接近饱和，因此 RoboTwin randomized、长时序和扰动恢复应承担更主要的提升验证。

### 2.2 新版 StarVLA 已有可复用接入机制

本地参考目录是 `/9950backfile/zhangyafei/starVLA-starVLA_dev`；它不是可直接获得 commit ID 的 Git checkout，正式重建前应锁定上游 commit，并记录本地差异。

- `starVLA/model/framework/VLM4A/QwenGR00T.py`：VLM + flow action head；仍把原生 hidden_size 写入动作头配置。
- `starVLA/model/framework/VLM4A/QwenOFT.py`：并行动作回归对照。
- `starVLA/model/framework/WM4A/WanGR00T.py`：Wan 单次前向提取 DiT 特征，以 projector 映射到固定动作条件维度。
- `WM4A/WanPI.py`：多层 DiT 特征到动作头；层数绑定更强，首版不优先采用。
- `starVLA/model/modules/world_model/Wan2.py`：VAE、UMT5 和 DiT 的包装；目前将传入图片列表解释为时间序列并固定预处理尺寸。

最后一点需要特别改造：机器人同一时刻的 front/wrist 两个相机不能被当成 t、t+1 两帧。WAM2 从输入协议就应显式区分 camera 轴和 time 轴。这些文件是接入参考，不是已在本项目成功率上验证的方案。

### 2.3 旧 provider 是骨架，不是已经完成的 VAM2 兼容

- `starVLA/model/worlds/video_world_provider.py` 的 `predict()` 执行 `del condition` 后返回缓存；尚未按 episode、观测时刻和 instruction 精确索引。
- `contracts.py` 的请求缺少 observation identity、frame roles 和完整时序信息。
- `video_world_adapter.py` 先对 sample 轴求平均；这可以作为基线，但会丢失模式差异，也不产生校准置信度。
- 本地 AcrossVAM 的 `VAM1DiTBridge.forward_features()` 将 backbone 输出经 projector/pooling 当作 canonical tokens。当前 flow 训练只监督 prediction；因此仅凭名字不能认定该 projector 学到了控制语义，也不能把速度场输出直接等同于最终未来 latent。
- WAM1 的 LAM 解码链、占位符注入与原生 VLM 宽度耦合，不适合作为独立新架构的核心接口。

结论：新主线需要重新定义数据语义、训练目标和实际动作融合，不能仅统一 tensor shape。

## 3. 一手资料给出的实现依据

下列是作者论文/官方项目给出的设计证据，不把不同数据、硬件和测试协议下的成功率直接横向比较。检索日期 2026-09-09。

| 来源 | 可借鉴机制 | 对本项目的限制 |
|---|---|---|
| [StarVLA 论文](https://arxiv.org/abs/2604.05014)、[官方代码](https://github.com/starVLA/starVLA) | 模块化 backbone、动作头、数据与评测 | 复用框架不自动获得跨 VLM 的稳定语义接口 |
| [SmolVLA](https://arxiv.org/abs/2506.01844)、[官方介绍](https://huggingface.co/blog/smolvla) | 紧凑 VLM、视觉 token 缩减、较浅特征、交替注意力动作头、异步执行 | 参数小不保证本项目任务成功率；异步执行需单独控制协议 |
| [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) | 并行连续 action chunk、简单回归训练也能有效 | flow 必须与并行回归在本地公平对比 |
| [VLA-Adapter](https://arxiv.org/abs/2509.09372) | 小型 backbone 与 Bridge Attention 对接动作空间 | adapter 本身已有成熟先例，不能单独作为新颖性 |
| [LaWAM](https://arxiv.org/abs/2606.15768) | latent visual subgoal 为策略提供未来信息 | “未来 token + 动作头”与 WAM1 有明显重合，需要新增可证伪机制 |
| [DreamVLA](https://arxiv.org/abs/2507.04447) | 紧凑动态、空间与语义未来预测 | 仅把 RGB 换成语义特征不是新的研究问题 |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | action-free 视频预训练，再适配 action-conditioned 潜在动力学 | 两种条件分布不同；不接受 action 的 VAM2 不能直接用于动作反事实 |
| [WorldVLA](https://arxiv.org/abs/2506.21539) | 世界与动作联合建模、动作历史掩码 | 联合模型代价及训练复杂度更高 |
| [DreamZero](https://arxiv.org/abs/2602.15922)、[官方代码](https://github.com/dreamzero0/dreamzero) | 视频扩散先验与动作联合建模 | 论文的 14B 系统不是本项目轻量预算或延迟的依据 |
| [Compressor-VLA](https://arxiv.org/abs/2511.18950) | 指令引导的全局语义与局部空间 token 压缩 | 减 token 不等于减参数；压缩位置决定能节省哪一段计算 |
| [Wan2.2 官方代码](https://github.com/Wan-Video/Wan2.2)、[TI2V-5B 模型卡](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 统一文图生成和视频潜空间 | 原生 T2V/I2V 能力不等于已实现多参考帧、机器人预测和跨视角一致性 |

## 4. 六条候选路径与取舍

| 路径 | 结构 | 部署成本 | 可行性与风险 | 决策 |
|---|---|---|---|---|
| A：小 VLM + 小动作头 | StarVLA 上独立 no-world policy | 最低、较易核算 | 建立轻量底座，但缺少世界建模贡献 | 首个工程基线 |
| B：小型未来预测器 + VAM2 蒸馏 | 当前观测→student future tokens→动作；教师仅训练期 | 低，主目标 ≤1.20B | 教师能否提升控制需要证明 | **首发主线** |
| C：VAM2 单次特征→动作 | VAE+text encoder+DiT hidden→projector→head | 省采样次数，但仍保留大模型 | 最直接测试 VAM2 表征价值；已有 StarVLA 参考代码 | 教师诊断与备选蒸馏源 |
| D：VAM2 视频采样→子目标→动作 | 低频生成、缓存未来、高频动作 | 高，可拆成服务 | 延迟、陈旧预测和幻觉；大模型未必更强 | 后续可选服务 |
| E：共享 world-action transformer | 一个小核心联合输出未来与动作 | 中等，可能共享参数 | 梯度冲突、训练/推理信息流、未来泄漏更复杂 | 主线有效后探索 |
| F：候选动作+世界 rollout/MPC | action-conditioned 动力学评估候选动作 | 高 | VAM2-General action-free，不具备所需反事实接口 | 首版暂缓 |

另保留旧 LAM+小 VLM 为 WAM1 强基线。它适合回归验证，但不作为独立自研 WAM2 的主体。

C 与 D 必须区分：DiT 单次提取 hidden 不等于生成未来视频，也不需要完成数十步视频采样。把二者合并会误判适配成本。若 VAM2 提供压缩到 1–2B 的模型，可重新评估 C，但叠加一个 0.8B VLM 仍可能超过总体预算。

## 5. 推荐架构与首版最小实现

```text
当前/历史多视角观测 + 指令
              │
       VLM family adapter
              │
   PolicyContext + 轻量 resampler
              │
        ┌─────┴────────────┐
        │                  │
未来特征预测器             动作专家 ← robot state / embodiment mask
        │                  ▲
        └── predicted world tokens ─┘
                           │
                      action chunk

训练监督：
真实未来 → 冻结视觉教师 ───────────→ future target
VAM2 生成未来 → 同一冻结视觉教师 ───→ distillation target
VAM2 原生 DiT hidden → 专属 adapter → 可选独立监督支路
```

VLM 首选已有本地资产的 Qwen3.5-0.8B，第二家族候选 SmolVLM2 系列，用于检验适配协议和压缩收益。[Qwen 官方模型卡](https://huggingface.co/Qwen/Qwen3.5-0.8B)

1. **PolicyContext**：固定宽度 D=512，保留有效 token mask、语言 mask、camera ID、物理时间戳、embodiment ID。processor、占位符策略、位置编码和 native hidden size 都留在 family adapter 内。固定 D 只解决结构兼容；跨家族需重新训练/对齐 adapter。
2. **Resampler**：先比较 32/64/128 个输出 token，用少量 learned queries 汇聚任务相关信息。首版置于 VLM 之后，只节省 world/action 下游计算，不宣称减少 VLM 本身 FLOPs。若下游已很小，进一步压缩收益可能有限；VLM 前压缩作为后续独立实验。
3. **未来预测器**：4–6 层、D=512，自研 cross-attention transformer；按真实秒数查询若干未来时间点，使用 camera/time query 保留几何和时序。首版确定性 S=1，不先堆多样本、不确定性和接触支路。
4. **动作专家**：固定 D=512 条件输入，比较轻量 4-step flow 和并行 L1 头，动作块长度与 WAM1 对齐。2/1-step 蒸馏之后再做；参数/延迟收益不能只归因于压缩 solver。
5. **世界融合**：gated cross-attention 或残差；允许 world gate=0 的无世界对照。动作训练默认接收 student 预测，真实未来和 VAM2 输出只在监督路径，避免仅在训练时使用完美未来。
6. **状态和历史**：state 缺失 mask、动作归一化、坐标系都按 embodiment 配置。历史 use_state 负结果不能推广为“状态永远有害”；先审计单位、时间和维度。保留短期视觉历史以处理遮挡和接触阶段。
7. **多样本/风险**：只有 S=1 出现闭环收益后再扩展。随机 future hypotheses 用集合匹配或混合分布建模；跨样本 slot 对齐后才计算分歧。分歧大小不能直接解释为成功概率。

候选论文问题是：**在固定部署预算下，能否把生成式视频教师的任务相关时序知识转移到策略自己预测的未来特征中，并在多种 VLM 上带来可复现的闭环收益？** 这目前是研究假设。token 压缩、蒸馏、跨注意力分别都已有先例，简单组合并不足以证明创新。

## 6. 参数、速度与算力预算

| 部署模块 | 初版上限分配 |
|---|---:|
| 完整视觉语言编码器，含视觉塔和词嵌入 | 950M |
| adapter / resampler | 30M |
| 未来预测器 | 60M |
| 动作专家 | 100M |
| 状态、时间、embodiment 等剩余投影 | 40M |
| 合计 | 1180M，另留 20M 余量 |

这是预算，不是当前代码参数实测。若完整 backbone 超过预算，先实测可裁剪的未用 LM 输出头或改小 backbone，不把视觉塔漏算。Frozen 只减少训练梯度，不减少部署参数；INT8 主要减少字节和带宽，不减少参数个数。

粗略核算：含 self-attention、cross-attention、4×FFN 的标准块主要矩阵约为 16D²；6 层 D=512 约 25.2M，AdaLN 等另计。因此 4–6 层未来预测器不应凭空估为 150M。最终要用实际模块构造和去重统计核算。

≤1.20B 相比紧凑基线 1.47265B 约减少 18.5%，相比历史原模型 2.5552B 约减少 53.0%。同时测同硬件、同相机数、分辨率、动作 horizon、warm-up 后 p50/p95 延迟、峰值显存及实际执行频率。建议阶段目标为较紧凑基线 p95 降低 ≥20%；绝对毫秒值等基线复测后再定。

4×A800 80G 支持先做紧凑策略 SFT、冻结教师缓存和小规模消融。启动前测 200 step 的吞吐与显存：总时长用 step 时间×训练量估算，加评测和缓存开销。可采用 2 卡训练 + 1 卡闭环验证 + 1 卡教师缓存；若 DDP/显存实测需要则轮换阶段，资源总数固定为 4。VAM2 主干全参数训练仍归 VAM 团队，不能按 GPU 总显存相加推断任何模型都能训练。

## 7. 完全适配 VAM2：冻结语义，验收实际行为

### 7.1 职责与版本依据

附件 PDF（2026-08-28）提出粒子先验+粒子引导 DiT；用户随后明确 VAM2 转为通用 Video DiT，AMST 为训练期辅助监督，基于 Wan2.2-TI2V-5B，服务娱乐、数字人和机器人视频。**后续用户定位优先**。因此粒子、动作、state、success、task evaluator 都不是 VAM2-General 必需接口。

用户报告的 11–12B 全系统规模、304 clips、VAE PSNR 等属于所提供的研发进展，本文未获得当前 VAM2 正式目录/服务来复验。Wan 官方支持 T2V/I2V 不代表同事已交付参考帧续写、多视角、AMST 输出或压缩版；能力必须协商。训练辅助 AMST 也不必在生成时存在。

WAM 负责 robot state/action 输入、动作输出、成功判定、策略训练和闭环评测。VAM 负责文本/图像/参考帧到视频或表征；teacher-only 和 online 两种模式共用语义，不强迫 VAM 接受任何一个特定 VLM 的 embeddings。

### 7.2 接口建议

建议在现有协议之外定义经双方确认的版本扩展，保留旧解析器；不要在正式接入前宣称已升级完成。

| 字段组 | 必要内容 |
|---|---|
| 请求身份 | schema_version、request/episode/segment ID、context 内容 hash、原始指令及 hash |
| 视频条件 | RGB/range/resize 规范、camera ID、时间戳单位、context/reference role、valid mask |
| 预测需求 | task_profile、物理 target times、num_samples、seed；可选 sampler/guidance |
| 输出来源 | provider version、权重 hash、encoder/projector hash、采样配置 |
| 输出类型 | representation_kind = clean_future / dit_feature / velocity / rgb；可消费能力明确声明 |
| 稳定特征 | [B,S,V,K,N,D] + masks，或 [B,S,N,D] + 强制 token time/view/slot 映射 |
| 扩展结果 | native VAE latent/RGB/AMST/motion 等可选；不支持时明确返回不支持 |
| 运行行为 | 离线索引、在线超时、部分失败、过期、session reset、能力协商、fallback |

第一版标准特征建议让真实未来与 VAM2 生成视频经过**同一个冻结特征编码器**，这样两类 supervision 语义可比。原生 Wan hidden 或 VAE latent 作为替代路径，要有独立 adapter、normalization、提取层、noise level 和表征语义版本；不能只投影到 512 就做逐元素 MSE。不同文本编码器由 producer 消化原始文本，不使用重复 pooled OpenCLIP 向量冒充完整 token 语义。

AMST 缺失时基础功能仍成立；若需显式运动标签，可在 WAM 离线工具对 RGB 派生，与 VAM 的训练辅助机制区分。

### 7.3 必须通过的兼容验收

1. **结构兼容**：不同 S、horizon、分辨率、mask 和 camera 数能被处理或明确拒绝；未知 schema 不能静默读入。
2. **身份正确**：缓存 key 包含 episode/time/context/text/teacher/config；改变指令或上下文必须命中不同缓存或重新计算，不能返回原缓存冒充条件响应。
3. **时间与视角正确**：front/wrist 不混成相邻时间；VAE 时间压缩由 provider 处理；不靠固定“第5帧”定义未来。
4. **监督隔离**：更换 batch 中 GT future/action labels 不改变 inference condition；student 与在线 VAM 推理无真实未来输入；action-conditioned WAM 扩展不得改变 VAM-General 契约。
5. **表征兼容**：native latent、速度场、去噪 hidden、最终 z0 区分；跨 provider 需要表征对齐及重新验证，不承诺权重零样本互换。
6. **运行兼容**：online reset、超时、结果乱序/过期、部分样本缺失均可回退到 student-only/no-world；fallback 本身接受训练和闭环验证。
7. **能力兼容**：VAM2 声明支持的 T2V/I2V/续写/机器人预测分别测；WAM 默认控制只调用 robot prediction。模式 schema 存在不等于功能完成。
8. **模型验收**：真实 VAM2 checkpoint golden samples、至少一项 WAM 闭环接入测试；mock 只能通过结构测试，不能替代正式兼容验收。

低频服务模式在 action 发生偏离、相机移动、任务切换或遮挡变化后需要重新预测；不能长期使用基于旧上下文的 action-free 未来。

## 8. 最小训练与实验顺序

基础目标：

L = L_action + λ_gt L_future_gt

教师有效后才新增：

L = L_action + λ_gt L_future_gt + λ_vam L_teacher

GT 是监督，教师生成的未来是可能的未来；二者冲突时不能用强制逐 token 平均“折中”出不可执行轨迹。先以真实轨迹为主，小权重加入 teacher、按验证集校准，随后再研究分布匹配。不要同时加入六种 loss 再依赖消融追溯原因。

| 实验 | 新增变量 | 通过条件 / 否证结果 |
|---|---|---|
| E0 | 原版与 compact WAM1 基线复测 | 确认参数口径、归一化、模拟器版本、episode seed |
| E1 | 独立 StarVLA no-world 核心，小 VLM+head | 达到 compact baseline 附近；否则先修控制底座 |
| E2 | student + GT future supervision | 对照无 world 和等参数增宽 action head，证明未来监督的独立收益 |
| E3a | VAM2 单次特征冻结 probe | 与普通视觉教师对照；诊断 VAM2 是否有可迁移控制信息 |
| E3b | VAM2 视频/特征离线蒸馏 | 相比 E2 闭环收益；若没有，保留接口但不宣称 VAM 提升 |
| E4 | token 数、head 宽度、flow/L1/少步采样 | 找成功率—延迟 Pareto；一次只改变一个主要因素 |
| E5 | 第二 VLM 家族 | 保持 action/world 核心结构；adapter 训练后完成闭环，而非仅加载测试 |
| E6 | 多样本、AMST、在线低频服务 | 主线稳定后分别验证，不作为 E1/E2 前置条件 |

所有路径在相同训练数据、动作定义、测试任务和资源口径比较。teacher 额外视频数据的收益与方法收益单独记录；同时报告原生同数据模型和获得视频先验模型。VRS 是视频辅助数据，不能取代带动作标注的 LIBERO/RoboTwin 轨迹。

初始门槛可暂用 LIBERO ≥98.30% 和 RoboTwin randomized 相比同协议 WAM1 +1.5pp，均为待确认的研发目标。98.30% 相比 98.00% 仅多 6/2000 个成功 episode，仅凭点估计不足以支持更强模型。报告三训练种子、每 suite/task 结果、配对差值与置信区间；共享任务带来的相关性用 task/seed 层次 bootstrap 或明确分层统计，McNemar 作为配对补充。

语言门禁报告 correct/shuffled/zero、可执行的方向/对象反事实和同义改写。shuffle 做语义去重；单纯换 row 不保证文本不同。不要通过额外 loss 人为恶化错误文本来刷 gate；重点检查执行是否随指令按预期改变。

Checkpoint 在开发 validation 上选择，最终测试环境初态和结果不反复参与选择。离线 action MSE/future loss、视频 PSNR/SSIM/LPIPS 与闭环成功率分开报告。若 teacher 更清晰但动作更差，以控制结果决定是否采用。

## 9. 自研代码落点和迁移方式

下一步实施建议锁定 upstream StarVLA commit，在独立开发分支/隔离目录完成 framework，再迁入 AcrossWAM2.0 主开发目录；本次只调研，没有重建、覆盖或启动训练。现有仓库中的旧 LaWAM registry/权重留作冻结基线。

建议采用新版 StarVLA 的 framework 约定（与旧初稿的 vlas/ 路径不同）：

```text
starVLA/model/framework/VLM4A/AcrossWAM2.py
starVLA/model/modules/policy_context/{contracts,registry,resampler}.py
starVLA/model/modules/policy_context/adapters/{qwen35,smolvlm2}.py
starVLA/model/modules/world_model/acrossvam2_provider.py
starVLA/model/modules/world_student/predictive_tokens.py
starVLA/model/modules/action_model/AcrossWAM2ActionHead.py
starVLA/config/training/acrosswam2_{no_world,gt_future,vam2_teacher}.yaml
tools/acrosswam2/{build_teacher_cache,audit_cache,profile_policy}.py
tests/acrosswam2/
```

必须先对齐 baseframework.forward、predict_action、保存加载、训练 loss dict、动作 horizon 和部署归一化，而不是整体复制另一套 trainer。独立 import smoke 要确认加载的是锁定 StarVLA 源码，不受当前仓库同名包和 PYTHONPATH 污染。

首批可交付物建议限定为：源版本锁定与基线清单、PolicyContext/WorldPrediction 协议、无 world 最小策略、参数/显存/延迟 profile、真实 VAM2 输入输出 fixture。完成这些才确定 full SFT 配方和新日程。

## 10. 讨论时建议先确定的事项

推荐默认：主线 B；首发 Qwen3.5-0.8B；D=512；64 context tokens；S=1；4-step flow 对照并行 L1；部署 ≤1.20B；4×A800；真实未来监督先行，VAM2 蒸馏后接。

VAM 同事需要提供的具体对接物：正式代码/服务版本与 checkpoint、支持的 task profiles、RGB/时间规范、单视角和多视角能力、可输出的最终视频或原生特征、采样配置、正式测试用例。AMST 和压缩 1–2B 版本先保留为可选能力，不阻塞 WAM2 最小策略研发。

最关键的立项判断不是哪个模块名称新，而是三个可验证结果：**实际部署更轻、同协议闭环更强、真实 VAM2 能替换接入并产生可测作用。**
