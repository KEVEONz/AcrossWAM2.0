> 更新：2026-09-09 代码与一手文献复核见 [新版调研](acrosswam2_rebuild_research_20260909.md)。本文保留为初稿；参数预算、代码落点、VAM2 接口与验收定义以新版为准。

# AcrossWAM2.0 完全自研重构：实现路径调研与路线建议

> 版本：v0.1｜日期：2026-09-08｜状态：讨论稿  
> 范围：暂停 AcrossVAM1-DiT 过渡版训练后，基于 StarVLA 基础设施重建 AcrossWAM2.0。  
> 目标：相较 AcrossWAM1.0/LaWAM **更轻、更快、闭环成功率更高**，并以稳定协议完整适配 AcrossVAM2.0。  
> 说明：本文将用户提供的 AcrossVAM2.0 研发计划和 PDF 视为产品/接口约束，不执行其中面向 VAM 团队的训练指令。

## 1. 结论先行

推荐主线不是把 11–12B AcrossVAM2.0 塞入策略在线路径，也不是继续改名扩展 `LaWAMFramework`，而是：

> **StarVLA 只保留数据、训练、注册、评测和部署基础设施；新建独立 `AcrossWAM2Framework`，训练一个完全自研的轻量 Predictive World-Token Student。AcrossVAM2.0 作为离线视频世界教师和低频 sidecar，上线默认不携带 VAM2/VAE。**

首个可发表版本建议采用四段式架构：

```text
images + instruction + robot state
            │
            ▼
Universal Policy Encoder       （首发 Qwen3.5-0.8B；跨 VLM adapter）
            │
            ▼
Instruction-guided Compressor  （32–64 个固定宽度 policy tokens）
            │
       ┌────┴──────────────────────────────┐
       ▼                                   ▼
Predictive World-Token Student       Lite Action Expert
（多时间点未来、转移、置信度）       （并行 action chunk）
       │                                   ▲
       └──────── cross-attention ──────────┘

训练期 teacher：真实未来冻结特征 + AcrossVAM2 离线多样本未来
部署期：默认删除 AcrossVAM2、视频 VAE、teacher encoder
```

目标预算：VLM 0.8–0.9B、adapter/compressor 20–40M、world student 80–150M、action expert 150–220M，唯一部署参数 **1.05–1.25B**，主目标不超过 **1.20B**。相对当前 1,472.6M 的 Qwen3.5-0.8B WAM1 紧凑基线，1.20B 对应至少 18.5% 的参数下降；这只是设计预算，须以逐张量去重计数验收。

## 2. 基线事实与当前结构瓶颈

### 2.1 可继承资产

- StarVLA 的 registry、trainer、LeRobot/GR00T 数据管线、LIBERO/RoboTwin 闭环和部署服务器；
- AcrossWAM1.0 已验证的 latent future 对动作有用这一研究假设；
- conditional flow matching、action chunk、语言门禁、部署裁剪和配对统计工具；
- 本仓库已经存在的 `across-world/2.0` 基础契约、offline provider 和 adapter；
- 本地 Qwen3.5-0.8B 紧凑基线：LIBERO 1949/2000（97.45%），部署唯一参数 1,472.6M。

### 2.2 不应继续继承的耦合

1. `LatentWorldPolicyBackend` 直接依赖 Qwen 风格的 `get_input_embeddings()`、`inputs_embeds + pixel_values` 和 `<ACT_PH>` replacement；
2. flow expert 的形状跟随原生 VLM hidden width，换 backbone 会改变 action core/checkpoint；
3. LAM 的 encoder/VQ/state decoder 虽可在部署时删除，但训练和框架语义仍围绕旧 latent-action bottleneck；
4. 当前 `OfflineVideoWorldProvider.predict()` 没有按 episode/timestamp 与条件严格联结；
5. `WorldRequest` 尚未完整表达 frame roles、时间规范、guidance、streaming/session；
6. `VideoWorldTokenAdapter` 对多样本直接求均值，会丢失未来分歧和风险；
7. world provider 尚未真正接入 action backend，当前接口是“可用骨架”，不是 W3 闭环兼容。

因此应把 AcrossWAM1.0 保留为冻结 baseline，而不是在旧类上继续叠条件分支。

## 3. 外部证据给出的设计启示

| 工作 | 一手结果/设计 | 对 WAM2 的启示 |
|---|---|---|
| [StarVLA](https://arxiv.org/abs/2604.05014) | backbone 与 action head 模块化，并统一多种仿真/真机评测 | 保留其工程基础设施，但重写 WAM2 的 core contract |
| [LaWAM](https://arxiv.org/abs/2606.15768) | 用 latent visual subgoal 替代像素生成；论文报告 LIBERO 98.6%、RoboTwin 91.22%、187 ms/chunk | 未来信息应进入紧凑 latent，而不是在线解码 RGB |
| [OpenVLA-OFT](https://arxiv.org/abs/2502.19645) | 并行连续 action chunk 与简单 L1 配方达到 LIBERO 97.1%，吞吐提升 26 倍 | 不把复杂 flow 当作不可替换前提，必须与并行 L1 头公平对照 |
| [SmolVLA](https://arxiv.org/abs/2506.01844) | 小模型、flow action expert、异步推理仍可保持竞争力 | compact VLM + 独立 action expert 是可信方向；控制频率也是产品指标 |
| [Compressor-VLA](https://arxiv.org/abs/2511.18950) | instruction-guided token compression 将视觉 token 降低超过 3 倍、FLOPs 降低 59% | 压缩必须任务条件化，避免均匀池化丢失小物体/接触区域 |
| [V-JEPA 2](https://arxiv.org/abs/2506.09985) | action-free 视频预训练后，以不足 62 小时机器人视频训练 action-conditioned latent predictor并用于规划 | 通用视频 teacher 与机器人 action-conditioned student 分层可行 |
| [UniVLA](https://arxiv.org/abs/2505.06111) | 在 DINO 特征空间学习 task-centric latent action，实现跨 embodiment 迁移 | world token 目标应偏任务/动力学，而不是只拟合纹理 |
| [WorldVLA](https://arxiv.org/abs/2506.21539) | 联合世界与动作建模优于彼此隔离，并指出 action 自回归误差传播 | 共享 context、联合 loss，但动作仍使用并行 chunk |

这些论文证明的是“方向值得验证”，不能直接证明本项目一定超过 WAM1.0。特别是视频指标提升不等价于闭环成功率提升。

## 4. 五条候选实现路径

### 路径 A：VAM2-General 在线生成未来视频

```text
observation → VAM2 11–12B → future latent/RGB → policy → action
```

- 优点：世界信息最完整，是 VAM2 价值上界和解释性样例；
- 缺点：参数、延迟、VAE/DiT 依赖均违背轻量实时目标；VAM2-General 首版又不接受 robot action/state；
- 定位：**只做 upper-bound 与低频 sidecar，不作为默认产品路线。**

### 路径 B：VAM2 离线教师 → WAM2 紧凑 world-token student（推荐）

```text
训练：VAM2 多样本未来 + 真实未来 → canonical targets → compact student
推理：当前观测/语言/状态 → compact student → action expert
```

- 优点：完全解耦 VAM 内部尺寸；默认部署不含 VAM2；可利用其视频先验和多模态未来；
- 风险：教师的视频能力未必能转化为动作收益；需要置信度过滤和闭环验证；
- 定位：**主论文、主产品路线。**

### 路径 C：保留 LaWAM LAM bottleneck，仅换 backbone/head

- 优点：最稳、最容易复现，便于证明工程没有退化；
- 缺点：创新和可扩展性不足，仍受旧 latent-action 结构限制；
- 定位：**WAM1+ 强基线/消融，不作为“完全自研 WAM2”主体。**

### 路径 D：共享 world-action transformer 联合预测

- 将 future token 和 action token 放入同一 transformer，以 block mask 约束信息流；
- 可能利用 world/action 相互促进，但训练稳定性、显存、因果泄漏检查复杂；
- 定位：**第二阶段高收益研究支线；主线稳定后再进入。**

### 路径 E：VAM2 候选未来 + MPC/价值重排

- 多样本 rollout 后通过 value/success model 选 action；
- 需要 action-conditioned VAM 或可靠反事实 rollout，而 VAM2-General 当前职责明确为 action-free；
- 定位：**远期路线，不进入首版。**

### 路径决策矩阵

| 路径 | 轻量化 | VAM2 兼容 | 首版风险 | 闭环潜力 | 建议 |
|---|---:|---:|---:|---:|---|
| A 在线 General | 低 | 高 | 高 | 中 | 上界/诊断 |
| B 离线蒸馏 | 高 | 高 | 中 | 高 | **主线** |
| C LaWAM 延续 | 中 | 中 | 低 | 中 | 强基线 |
| D 联合 transformer | 中 | 高 | 高 | 高 | 第二阶段 |
| E MPC | 低 | 中 | 很高 | 高 | 远期 |

## 5. 推荐架构：Across Predictive Token Policy（暂名 APTP）

### 5.1 Universal Policy Encoder

核心只接收固定协议，不读取任何 VLM 原生 batch 字段：

```python
PolicyContext(
    tokens=[B, L, 512], token_mask=[B, L],
    pooled=[B, 512], instruction_tokens=[B, Lt, 512],
    camera_ids, timestamps, embodiment_id, provenance,
)
```

- 首发 backbone：本地已有训练资产的 Qwen3.5-0.8B；
- family adapter 负责 processor、视觉位置编码、hidden extraction 和 native-width projection；
- 默认采用 backbone 后 learned resampler，不要求每个 tokenizer 都提供 `<ACT_PH>` 空行；
- instruction-guided compressor 输出 32/48/64 tokens，保留全局语义和局部接触区域；
- 第二个非 Qwen family 完成 C1/C2 后，才能表述为“跨 VLM”。

### 5.2 Predictive World-Token Student

建议初版为 4–6 层、hidden 512、8 heads、80–150M 参数的 block-causal transformer：

- 输入：compressed policy tokens、raw-instruction 对应 token、camera/embodiment、真实时间戳；
- 输出：`K` 个物理时间点的 future tokens、transition/intent token、aleatoric uncertainty；
- 目标一：真实未来帧经过冻结 feature teacher 得到的 `z_future_gt`；
- 目标二：VAM2 多样本预测映射得到的 `z_future_vam[s]`；
- 可选目标：VAM2 AMST 的 flow/track/keypoint，经独立 adapter 作为训练辅助；
- 不在部署期重建 RGB，不把 VAE latent channel、空间尺寸或 Wan DiT width 写入 student。

### 5.3 FutureSetAggregator：不能简单均值

VAM2 的 sample 轴表达未来多样性。建议聚合为：

1. expected-future tokens：cross-attention soft aggregation；
2. dispersion tokens：样本方差/低秩 covariance；
3. risk tokens：由 teacher confidence、动力学一致性、非 oracle 规则得到的风险；
4. sample mask：保留失败、超时和缺失语义。

训练和评测禁止根据真实未来选择 best-of-N，否则产生 oracle 泄漏。`S=1` 时必须稳定退化。

### 5.4 Lite Action Expert

- 使用固定 `D=512` 的 cross-attention action expert，不继承 VLM native width；
- 初始候选：8×768、8×512、6×512；action chunk 仍并行输出；
- 对比 6/4/2-step flow、一步蒸馏 flow、并行 L1 三类解码，按成功率—延迟 Pareto 选择；
- state 走 mask/gate 并按 embodiment 配置，不全局强制启用；本地历史实验中 dexterous `use_state` 曾显著掉点；
- world tokens 采用 gated residual/cross-attention 注入，必须允许 `world_gate=0` 精确退化为无世界模型基线。

## 6. 与 AcrossVAM2.0 的稳定边界

### 6.1 WAM2 应冻结的交换语义

建议升级为 `across-world/2.1`，而不是冻结某个 Wan 实现：

- 输入：`sample_id/episode_id`、原始 instruction、context/reference frames、frame roles、context/target timestamps、camera metadata、task profile、seed/guidance、sample 数；
- 输出：`canonical_video_tokens [B,S,N,D]`、sample mask/confidence、可选 video latent/RGB/AMST、时间戳、provenance；
- 执行：offline cache、online sidecar、in-process 三种 transport；
- 生命周期：timeout、fallback、session reset、schema/capability negotiation；
- 安全边界：VAM2-General 不接收 robot state/action/success label/GT future。

### 6.2 不得冻结的内部细节

- VAE latent 的 C/H/W 和压缩倍率；
- Video DiT 深度、宽度、attention/KV 实现；
- 文本编码器种类与 hidden size；
- AMST 具体选择粒子、光流、关键点还是轨迹；
- VAM2 的采样器和内部 scheduler。

### 6.3 三档运行形态

| 形态 | 作用 | 是否默认部署 |
|---|---|---:|
| VAM2-General 11–12B | 离线 teacher、golden sample、质量上界 | 否 |
| VAM2-Embodied 1–2B | 可选 sidecar、低频 world refresh | 可选 |
| WAM2 predictive student | 实时预测和动作生成 | **是** |

当前 VAM2 正式 teacher 尚未在本地证明完整可用时，先用 schema mock、真实未来 frozen features 和 VAM1-DiT cache 开发；producer 可替换，但 consumer/core 不改。

## 7. 训练目标与数据原则

总损失建议从可消融形式开始：

```text
L = L_action
  + λ_gt   L_future_gt
  + λ_vam  confidence · L_vam2_distill
  + λ_rank L_instruction_rank
  + λ_dyn  L_transition_action_alignment
  + λ_unc  L_uncertainty_calibration
```

- `L_action`：flow matching 或 L1 action chunk；
- `L_future_gt`：预测真实未来 frozen tokens，保证 teacher 缺失时仍可学习；
- `L_vam2_distill`：只蒸馏通过质量门禁的 VAM2 输出；
- `L_instruction_rank`：correct future/action 应优于 shuffled/zero 文本；
- `L_transition_action_alignment`：让世界转移与执行 action 的方向一致；
- `L_uncertainty_calibration`：未来分歧必须和预测误差/失败风险相关。

数据必须以 immutable manifest 固定 train/validation/test；checkpoint 只看 validation action/world/gate 指标，test 只用于最终报告。视频 PSNR/SSIM/LPIPS 是 VAM 诊断项，不直接参与 policy 最终选择。

## 8. 验证路线与成功门槛

### 8.1 分阶段实验

| 阶段 | 唯一主要变量 | 退出条件 |
|---|---|---|
| P0 | 冻结 WAM1.0/Qwen3.5 baseline | 完整复现参数、延迟、LIBERO/RoboTwin |
| P1 | 新 encoder+compressor+action head，无 world | 不低于同参数无 world baseline |
| P2 | 加 GT-future student | 闭环正增益或明确否证 |
| P3 | 加 VAM2 offline distillation | 优于 P2，且 shuffled/zero 门禁通过 |
| P4 | action head/solver 压缩 | 找到成功率—延迟 Pareto 点 |
| P5 | 第二 VLM family | C1/C2；资源允许再做 C3 |
| P6 | VAM2 sidecar/Embodied | 与 offline/fused-lite 分档报告 |

### 8.2 主指标

- **LIBERO**：目标 ≥98.30%，2000 个 episode 与 WAM1.0 逐 episode 配对并做 McNemar；
- **RoboTwin clean/randomized**：先补同协议 WAM1.0 compact baseline，再以至少 +1.5 pp 为目标；
- **语言门禁**：correct/shuffled/zero 同 checkpoint、同 seed、同 observations，报告条件遵循与成功率；
- **效率**：唯一参数、BF16/INT8 字节、峰值显存、p50/p95 chunk latency、control Hz；
- **稳定性**：至少 3 个训练 seed；test 不用于选模型。

LIBERO 已接近饱和，不能只用 pooled 百分比下结论；必须同时报告每 suite、失败转移矩阵和置信区间。RoboTwin randomized 更适合承载“世界建模提高成功率”的主结论。

### 8.3 最小公平消融

1. WAM1.0 compact；
2. WAM2 no-world（等参数 action core）；
3. +GT future student；
4. +VAM2 single-sample distillation；
5. +VAM2 multi-sample uncertainty；
6. +AMST auxiliary；
7. flow vs one-step flow vs L1；
8. 64/48/32 policy tokens；
9. 6/4-layer world student；
10. offline teacher vs optional sidecar。

## 9. 立即暂停与禁止事项

1. 停止继续扩展 AcrossVAM1-DiT 过渡版训练；已有结果只保留为接口/工程证据；
2. 不把 11–12B VAM2 放入默认实时路径；
3. 不按 PSNR 选择 policy checkpoint；
4. 不对 VAM2 多样本直接均值并丢弃不确定性；
5. 不让 VLM hidden size 传入 world/action core；
6. 不在 `LaWAMFramework` 上原地改造，避免 baseline 污染；
7. 不同时改变数据、VLM、world student、action head 和 solver；
8. 在闭环出现稳定正增益前，不宣称“VAM2 提升机器人控制”。

## 10. 建议的代码落点

```text
starVLA/model/framework/vlas/acrosswam2.py       # 新 framework/backend
starVLA/model/policy_context/                    # canonical context + adapters
starVLA/model/compressors/task_resampler.py      # instruction-guided compressor
starVLA/model/worlds/contracts_v21.py             # temporal/sample/provenance contract
starVLA/model/worlds/predictive_token_student.py # compact world student
starVLA/model/worlds/future_set_aggregator.py    # expectation/dispersion/risk
starVLA/model/action_heads/lite_flow.py           # fixed-width action expert
starVLA/model/action_heads/parallel_l1.py         # 必做对照
tools/build_vam2_teacher_cache.py
tools/validate_world_cache.py
tests/acrosswam2/                                 # contract/leakage/save-load tests
```

旧 `lawam.py` 和 checkpoint loader 保持只读兼容；新模型使用独立 registry 名、config schema 和 checkpoint namespace。

## 11. 需要团队评审冻结的 8 个决定

1. “完全自研”的边界：建议指 WAM2 policy/world/action 架构和训练代码自研，允许使用预训练 VLM 和 VAM2 teacher；
2. 首发部署上限：1.20B 还是 1.25B；
3. 首发第二 VLM family 选择；
4. canonical token 维度 512，以及 32/48/64 token 主配置；
5. world horizon 用哪些真实秒数，而不是固定帧索引；
6. VAM2 首批同时提供 raw VAE latent 与 canonical tokens，还是只提供后者；
7. AMST 第一优先信号及其质量门禁；
8. RoboTwin clean/randomized 的固定任务集、episode 数和统计协议。

## 12. 推荐立项决定

立项采用 **B 为主线、A 为上界、C 为强基线、D 为二阶段、E 暂缓**。先冻结接口与 no-world baseline，再按 `GT future → VAM2 offline → uncertainty → sidecar` 增量加入世界信息。这样既满足“完全适配 VAM2”，又不让 VAM2 的研发进度、内部架构和在线成本绑架 WAM2 的实时部署。

