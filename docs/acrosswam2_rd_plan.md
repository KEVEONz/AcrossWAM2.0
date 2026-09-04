# AcrossWAM2.0 研发方案与执行计划

> 2026 年 9 月 4 日补充：针对 4×A800 80GB、9 月 30 日完成论文的压缩冲刺安排，见 `docs/acrosswam2_daily_plan_202609.md`。该逐日计划收缩了本月论文范围；本文件的 16 周路线仍作为完整产品研发路线，而不是九月必须全部完成的承诺。

> 版本：v0.3 | 日期：2026-09-02 | 状态：PENDING_REVIEW  
> 基线仓库：`/9950backfile/zhangyafei/AcrossWAM`  
> 强制兼容项目：`/9950backfile/zhangyafei/AcrossVAM`（兼容 1.0，并为同步研发的 AcrossVAM2.0 冻结前向接口）  
> 研发策略：在 AcrossWAM1.0/LaWAM 强基线上渐进改造，不从头重写

## 0. 执行摘要

AcrossWAM2.0 的核心目标是把 AcrossWAM1.0 从“可换两个 Qwen 尺寸的紧凑 LaWAM 配置”升级为一个真正的**跨 VLM、跨世界表征、可审计部署**的通用框架，同时在 LIBERO、RoboTwin 等仿真闭环任务上取得比 AcrossWAM1.0 更好的效果。

方案采用三层结构：

1. **Universal Policy Backbone Layer**：用显式协议隔离 tokenizer、processor、图像 metadata、query 注入方式和 hidden-state 提取，使核心策略不再依赖 `Qwen` 的 `inputs_embeds + pixel_values` 调用习惯。
2. **Canonical World Interface**：统一 LaWAM 的 DINO patch subgoal、AcrossVAM1.0 的粒子/背景 latent，以及 AcrossVAM2.0 通用 Video DiT 的未来 video latent、RGB 和可选运动结构。V2 接口以视频预测为主，粒子/关键点/光流/轨迹只作为 optional motion structure，不再成为强制瓶颈。
3. **Teacher–Embodied–Lite 三层压缩**：11–12B 的 VAM2-General 作为通用视频 teacher；后续蒸馏出 1–2B VAM2-Embodied 供具身研究在线接入；WAM2 默认发布仍可进一步把动作相关未来蒸馏进内部轻量 world student，部署时不强制携带完整 Video DiT。

本方案将“兼容”分成可测试的四级证据，而不是用“支持任意 VLM”作无法验证的泛化表述：

| 等级 | 含义 | AcrossWAM2.0 验收证据 |
|---|---|---|
| C0 配置兼容 | 能解析模型、processor 和能力清单 | manifest + config contract test |
| C1 执行兼容 | forward/backward/inference 均可执行 | 每个 VLM adapter 的 conformance suite |
| C2 训练兼容 | 能在同一数据配方上稳定收敛 | 固定小规模 SFT，loss/gradient/保存加载检查 |
| C3 闭环兼容 | 完整训练后保持或提升控制效果 | LIBERO 配对评测；至少两个 VLM 家族完成闭环 |

AcrossVAM 的“完全兼容”要求达到 C0–C3 之外的 W0–W3：schema 读写、离线 teacher cache、在线 sidecar rollout、world-to-policy 闭环增益均必须通过。

| 等级 | AcrossVAM 兼容含义 | 验收证据 |
|---|---|---|
| W0 Schema | V1 particle/dense 与 V2 video-latent/RGB/optional-motion future 可无损映射到 canonical schema | V1/V2 golden sample round-trip、shape/dtype/hash 检查 |
| W1 Offline | AcrossWAM2 可按 episode/timestamp 消费 AcrossVAM teacher cache | cache join 完整率、错位/损坏 fail-fast 测试 |
| W2 Online | sidecar 与同进程 provider 返回等价 canonical 输出 | 固定输入数值对齐、timeout/fallback/reset 测试 |
| W3 Policy | AcrossVAM 输出能进入 world fusion 和 action expert 并完成训练、推理、闭环 | loss/gradient 检查和 LIBERO/RoboTwin rollout；正增益属于效果目标 |

其中 W0–W2 是**接口承诺**，不得依赖 AcrossVAM2.0 最终网络内部形状；W3 是联合研究目标，不把视频生成指标的提升自动等价为控制提升。

## 1. 基线事实与问题定义

### 1.1 AcrossWAM1.0 的现状

AcrossWAM1.0 已具备以下可复用资产：

- `LaWAMFramework` 与 `LatentWorldPolicyBackend` 的训练/推理闭环；
- 32-D latent action、DINOv3 future-feature decoder、Flow-DiT action expert；
- Qwen3-VL-2B 与 Qwen3.5-0.8B 的加载经验；
- LIBERO 2,000 episode 配对评测和 McNemar 统计；
- 训练专用 LAM teacher 的部署移除与 checkpoint 逐张量验证；
- RoboTwin、LIBERO、DexMimicGen 数据和评测管线。

但当前代码仍存在四个结构性耦合：

1. `LatentWorldPolicyVLMAdapter` 名义上是 VLM adapter，实际入口仍为 `build_qwenvl_inputs()`；
2. core backend 直接假设模型支持 `get_input_embeddings()`、`inputs_embeds` 和 `pixel_values` 共存；
3. `<ACT_PH>` 必须进入 tokenizer vocabulary，冻结 embedding、无空余词表行等行为会随 VLM 改变；
4. flow head 直接消费原始 VLM hidden width，导致 VLM 变化会传导到动作专家参数形状和 checkpoint。

因此 AcrossWAM1.0 目前证明的是 Qwen 家族内的 scaling，而不是通用跨 VLM。

### 1.2 AcrossVAM1.0 的真实接口

AcrossVAM1.0 是文本条件的视频世界模型，而不是 VLA/VLM policy。其主要输入输出为：

```text
输入：4 个上下文 RGB 帧 + instruction + camera/clip metadata
  → SAM3-DLP particle codec
      particle = position + scale + depth + presence + appearance + valid/id
      background = spatial latent
  → TextFiLM particle dynamics
  → dense appearance prior / residual refiner
输出：5 个未来帧、未来粒子轨迹、foreground alpha、背景/稠密 latent
```

它与 AcrossWAM 的主要差异是：

| 维度 | AcrossWAM1.0 | AcrossVAM1.0 |
|---|---|---|
| 任务 | 当前观测到连续动作 | 上下文视频到未来视频 |
| 世界表征 | DINOv3 dense patch tokens | 语义粒子 + background/dense latent |
| 时间输入 | 通常当前帧；训练时含未来目标 | 4 context + 5 future |
| 文本条件 | VLM contextual tokens | frozen OpenCLIP + FiLM |
| 默认输出 | action chunk | future frames/particles |
| 环境 | Transformers 4/5 + StarVLA | Lightning 1.9 + diffusers 0.24 + SAM3-DLP |

因此“完全兼容 AcrossVAM”必须解决表征、时间、环境和 checkpoint 四类问题，不能只写一个 import。

### 1.3 AcrossVAM2.0 同步研发约束

AcrossVAM2.0 的最新定位是**通用 Video DiT 视频生成底座**，对标 Wan2.2/MiniWorld，同时覆盖娱乐视频、数字人和机器人视频。它不是机器人 policy：机器人动作控制、proprioceptive state 输入、action condition 和任务成功评价均由 WAM2.0 或其他上层系统实现。

```text
文本 / 首帧 / 多参考帧 / 历史视频（按 task profile 选择）
  → 文本编码器 + Wan2.2 Video VAE
  → Wan2.2-TI2V-5B 初始化的通用 Video DiT
  → 未来 video latents / RGB
训练期旁路：AMST（粒子、关键点、光流或轨迹）辅助运动结构监督
推理期：标准 Video DiT 直接生成，不依赖粒子或 AMST 重建画面
```

可从 AcrossVAM1.0 继承的是运动结构建模、时序一致性约束和机器人视频评价思路，而不是把粒子 representation 固化为 V2 通用生成 bottleneck。否则会限制娱乐/数字人的纹理、人物细节与整体画质。

第一阶段基座为 `Wan2.2-TI2V-5B`。当前已知 DiT 配置为 48-D latent、30 层、hidden 3072、24 heads；加 VAE 和文本编码器后完整 VAM2-General 预计约 11–12B。后续验证四类能力：text-to-video、image-to-video、reference-frame continuation、robot-video prediction。

WAM2.0 必须提前适配以下特性：

- 以 `task_profile` 区分 T2V、I2V、reference continuation 与 robot prediction，而不是在 WAM core 写模型分支；
- 核心返回 future video latent/RGB；AMST motion structure 只作为可选训练/诊断载荷，provider 不得要求推理时存在；
- sample 数、上下文/预测长度、FPS 和分块方式显式传递，不硬编码旧版 `C=4,H=5` 或某一新版 horizon；
- 支持 reference frames、frame roles、camera/time metadata 与 optional streaming/session；
- 不把 Wan2.2 VAE latent shape、DiT block、文本编码器 hidden size写入公共 schema；
- WAM 消费 VAM2 预测时不得使用 GT future 或 best-of-N 真值选择动作。

职责边界：VAM2 负责通用视频生成与机器人未来视频预测；WAM2 负责机器人 state/action 接入、世界信息到动作的融合、具身闭环训练和任务评价。首版接口**不要求 VAM2 接收机器人 state 或候选动作**。未来如需 action-conditioned rollout，必须作为 optional extension，而不是改变 VAM2-General 的产品定位。

### 1.4 VAM2 当前工程进展快照（截至 2026-09-01）

- 17 个机器人原始视频均可解码；按 17 帧、10 FPS 形成 304 个确定性 clips；
- 8×NVIDIA A100 40GB 环境可用；Codex 沙箱本身不能默认访问 GPU；
- Wan2.2 VAE 已在 3 个机器人 clips 完成真实 GPU 编解码：平均 PSNR 34.39 dB、MAE 0.007894、时序差分误差 0.006661、峰值显存约 4.06 GiB；
- block-causal reference-frame attention mask 已实现并通过基础单测；
- Wan2.2 官方代码已拉取，并整理了初始化映射；
- 约 29.04 GiB 主权重文件已接近完成，但首个 DiT 分片仍有下载状态，尚未完成 hash、safetensors header 和 shard-index 最终校验；
- 已建立权重大小、SHA-256、safetensors header、tensor 数量和分片索引检查工具。

这意味着 WAM2 当前不应阻塞在 VAM2 完整推理可用性上：先用契约 mock、VAE latent 和固定 cache 开发接口；待权重校验和 E01 baseline 完成后再接真实 provider。

### 1.5 AcrossWAM2.0 的研究问题

**RQ1：如何让不同 VLM 在不修改 world/action core 的情况下接入同一策略？**

> 目标是把 backbone 差异限制在 adapter 内，core 只依赖固定维度的 canonical policy context。

**RQ2：AcrossVAM 的对象运动与稠密未来信息能否提升 latent-subgoal policy 的闭环控制？**

> 不能只报告视频 PSNR；必须证明信息进入动作通路后提升 LIBERO/RoboTwin success。

**RQ3：能否让丰富 world teacher 只存在于训练期，同时得到更小、更快的部署模型？**

> 轻量化必须同时报告唯一参数、checkpoint 字节、峰值显存、延迟和闭环性能。

**RQ4：跨 VLM 的共享 world intent 是否具有可迁移性？**

> 使用相同 world-token schema 对齐不同 VLM 的 query 输出，测试换 backbone 后 world/action heads 的复用程度。

## 2. 研发目标、非目标与验收门槛

### 2.1 必达目标

| 目标 | 最低门槛 | 目标值 | 挑战值 |
|---|---:|---:|---:|
| VLM 执行兼容 | 3 个架构家族通过 C1 | 3 个家族通过 C2 | 2 个家族通过 C3 |
| AcrossVAM 兼容 | W0/W1/W2 全通过 | W3 在 LIBERO 有正增益 | LIBERO+RoboTwin 均有显著增益 |
| LIBERO pooled success | 不低于 97.45% | ≥98.30% | ≥98.70% |
| RoboTwin clean | 不低于同协议 AcrossWAM1.0 | 相对提升 ≥1.5 pp | ≥94.0% |
| RoboTwin randomized | 不低于同协议 AcrossWAM1.0 | 相对提升 ≥1.5 pp | ≥91.5% |
| WAM2-Lite policy-core 唯一部署参数 | ≤1.30B | ≤1.20B | ≤1.05B |
| VAM2-Embodied 蒸馏模型 | ≤2.0B | 1.5–2.0B | 约 1.0B 且 world 指标达标 |
| WAM2 + VAM2-Embodied 可选联合栈 | 分模块准确计数 | ≤3.2B | ≤2.5B |
| 同硬件模型延迟 p50 | 比 1.0 降低 ≥20% | ≤120 ms/chunk | ≤90 ms/chunk |
| BF16 部署 checkpoint | ≤2.8 GiB | ≤2.5 GiB | ≤2.2 GiB |
| INT8/混合量化 checkpoint | 可加载且掉点 ≤1 pp | ≤1.5 GiB | ≤1.2 GiB |

说明：

- LIBERO 的 98.30% 是研发目标，不是对当前结果的承诺；最终必须报告置信区间和原始计数。
- RoboTwin 必须先用同一评测脚手架补齐 AcrossWAM1.0 compact baseline，再判断 2.0 增益。
- 参数量和文件大小分开报告，不能用量化后的字节数冒充参数减少。
- 11–12B VAM2-General、1–2B VAM2-Embodied 与不携带 VAM runtime 的 WAM2-Lite 是三种不同产品形态，参数/延迟不得混报。
- 所有延迟必须固定 GPU、dtype、batch、图像数、action horizon、warm-up 和 integration steps。

### 2.2 明确非目标

- 不要求 WAM2 重新训练 VAM2 的 Video VAE、通用 Video DiT 或 AMST head；先把 AcrossVAM 作为冻结 provider/teacher。
- 不要求所有 VLM 共享完全相同的 tokenizer 或 query 注入方式。
- 不把视频生成 PSNR 改善直接解释为控制性能改善。
- 不在没有闭环结果时宣称 universal performance portability。
- 不把 11–12B VAM2-General 完整视频生成栈放进默认实时部署路径。
- 不在第一阶段同时改数据、backbone、world model、flow schedule；每个主结论必须有单变量对照。

## 3. 总体架构

### 3.1 三平面设计

```text
Data Plane
  RawExample / ObservationHistory / instruction / state / action
      ↓
Policy Plane
  VLMProcessorAdapter → PolicyBackboneAdapter → PolicyContext[D_c]
      ↓                                      ↘
World Plane                                 Action Plane
  WorldProvider → WorldPrediction[D_w]       Lite Flow Expert
      ↓                                      ↑
  WorldFusion / WorldDistillation ───────────┘
```

设计原则：

1. **核心维度固定**：VLM native hidden size 仅存在于 adapter 内；输出统一投影到 `context_dim=512/768`。
2. **原始文本保留**：AcrossVAM、VLM 和语言 CFG 分别决定如何编码文本，禁止把来源不明的 embedding 当作可互换语义。
3. **时间戳优先**：以秒和真实 timestamp 描述 horizon，不用固定 frame index 暗示相同物理时间。
4. **provider 可缺省**：纯 LaWAM、AcrossVAM teacher、hybrid world 均实现同一协议。
5. **训练与部署图显式分离**：配置和 manifest 必须列出 training-only 与 inference-reachable 模块。

### 3.2 Canonical Policy Context

新增协议对象：

```python
@dataclass
class PolicyContext:
    tokens: Tensor              # [B, Lc, Dc]
    token_mask: BoolTensor      # [B, Lc]
    latent_queries: Tensor      # [B, Qz, Dc]
    action_queries: Tensor      # [B, Qa, Dc]
    pooled: Tensor              # [B, Dc]
    native_hidden_size: int
    adapter_name: str
    capabilities: BackboneCapabilities
```

核心模块只能读取 `PolicyContext`，不得读取 `input_ids`、`image_grid_thw`、`target_sizes` 或具体 HF output 类型。

### 3.3 VLM adapter 分层

每个 VLM family adapter 由四部分组成：

1. `ProcessorAdapter`：raw images/text → family-native batch；
2. `QueryInjector`：决定 query 如何进入模型；
3. `BackboneRunner`：调用模型并提取 canonical hidden；
4. `ContextProjector`：native width → fixed `Dc`。

支持三种 query 策略：

| 策略 | 适用条件 | 实现 |
|---|---|---|
| embedding replacement | 支持 `inputs_embeds` 与视觉输入共存 | 保留 AcrossWAM1.0 行为 |
| special-token hidden selection | tokenizer 可安全 resize | 令 token embedding 正常前向，再取对应 hidden |
| post-backbone learned resampler | 不支持前两者 | 对视觉语言 hidden 做 Perceiver/Q-Former resampling，不修改词表 |

`BackboneCapabilities` 至少记录：

```text
supports_inputs_embeds
supports_joint_pixel_values
supports_vocab_resize
exposes_last_hidden_state
vision_metadata_keys
max_images
padding_side
requires_generation_prompt
supports_gradient_checkpointing
```

禁止在 core 中新增 `if model_type == ...`。模型特例只能出现在对应 adapter。

### 3.4 Canonical World Interface

```python
@dataclass
class TemporalSpec:
    context_timestamps: Tensor   # [B, Tc], seconds
    target_timestamps: Tensor    # [B, Tp], seconds
    action_hz: Tensor            # [B]
    reset_mask: BoolTensor       # [B]
    chunk_size: int | None       # VAM2 block-causal chunk；None 表示非流式
    latent_fps: float | None     # 仅描述时间映射，不规定 VAE 形状

@dataclass
class WorldCondition:
    frames: Tensor               # [B, Tc, V, 3, H, W]
    frame_mask: BoolTensor       # [B, Tc, V]
    frame_roles: list[list[str]] # context/reference/first_frame；禁止靠位置猜语义
    instruction: list[str]
    policy_context: PolicyContext | None
    state: Tensor | None         # 仅 WAM native provider 使用，不传入 VAM2-General
    camera_ids: Tensor
    embodiment_id: Tensor
    temporal: TemporalSpec

@dataclass
class ObjectWorldState:
    # AcrossVAM1 legacy 或 AMST diagnostic；VAM2 推理不得依赖此字段
    geometry: Tensor             # [B, S, T, K, 6]: pos/scale/depth/presence
    appearance: Tensor | None    # [B, S, T, K, Da]；可无 sample 变化
    valid: BoolTensor            # [B, S, T, K]
    ids: LongTensor | None       # [B, S, T, K]

@dataclass
class GuidanceSpec:
    text_scale: float = 1.0
    image_scale: float = 1.0
    motion_structure_scale: float | None = None # 仅 provider 声明支持时启用

class GenerationTaskProfile(str, Enum):
    TEXT_TO_VIDEO = "text_to_video"
    IMAGE_TO_VIDEO = "image_to_video"
    REFERENCE_CONTINUATION = "reference_continuation"
    ROBOT_VIDEO_PREDICTION = "robot_video_prediction"

@dataclass
class WorldRequest:
    task_profile: GenerationTaskProfile = GenerationTaskProfile.ROBOT_VIDEO_PREDICTION
    num_samples: int = 1
    return_video_latents: bool = True
    return_rgb: bool = False
    return_motion_structure: bool = False # AMST/评测旁路，不是 V2 必需输出
    return_aux_maps: tuple[str, ...] = ()
    future_timestamps: Tensor | None = None
    chunk_size: int | None = None
    guidance: GuidanceSpec = field(default_factory=GuidanceSpec)
    seed: int | None = None

@dataclass(frozen=True)
class WorldProviderCapabilities:
    schema_versions: tuple[str, ...]
    max_context_frames: int
    max_future_frames: int
    supports_multisample: bool
    supports_streaming: bool
    supported_task_profiles: tuple[GenerationTaskProfile, ...]
    supports_motion_structure: bool
    supports_particles: bool    # 仅 V1 legacy capability
    supports_video_latents: bool
    supports_rendered_frames: bool
    supports_aux_maps: tuple[str, ...]
    supports_counterfactual_text: bool
    supports_action_condition: bool = False

@dataclass
class WorldPrediction:
    tokens: Tensor               # [B, S, Nw, Dw]；action expert 前由聚合器变为 [B,Nw,Dw]
    token_mask: BoolTensor       # [B, S, Nw]
    dense_features: Tensor | None
    objects: ObjectWorldState | None # V1/AMST optional，不是 V2 主输出
    video_latents: Tensor | None # [B, S, Tv, Cv, Hv, Wv]，Cv/Hv/Wv 不进公共常量
    rendered_frames: Tensor | None # [B, S, T, V, 3, H, W]
    motion_structure: dict[str, Tensor] # keypoint/flow/track/particle 等 optional AMST 输出
    aux_maps: dict[str, Tensor]  # foreground/occlusion 等可选字段
    uncertainty: Tensor          # [B,S,Nw]、[B,S,1] 或聚合后的 [B,1]
    sample_log_weights: Tensor | None # [B,S]；无校准权重时为 None
    temporal: TemporalSpec
    condition_provenance: dict[str, str] # task profile、text/VAE/DiT、reference roles、guidance
    provider_name: str
    schema_version: str
```

所有 provider 实现：

```python
class WorldProvider(Protocol):
    def capabilities(self) -> WorldProviderCapabilities: ...
    def encode_current(self, condition: WorldCondition) -> WorldPrediction: ...
    def predict(self, condition: WorldCondition, request: WorldRequest) -> WorldPrediction: ...
    def loss(self, prediction: WorldPrediction, target: WorldTarget) -> dict[str, Tensor]: ...
    def inference_manifest(self) -> dict[str, Any]: ...
```

公共 envelope 固定为 `across-world/2.0`，VAM2 字段采用 additive optional extension；消费者先查询 capability，再决定 request。禁止把 `S=1`、固定 horizon、特定 VAE latent channel 或特定文本编码器维度写死在 WAM core 中。`AcrossVAM2Provider` 必须构造只含 RGB/reference/text/time 的 `VAMGenerationCondition`，不得把 `WorldCondition.state`、action 或 success label 透传给 VAM2-General。

### 3.5 AcrossVAM 兼容桥

AcrossVAM bridge 分为三种运行模式：

#### 模式 A：离线 teacher cache（默认训练方式）

AcrossVAM 在自己的环境中批量处理训练集，输出版本化 `safetensors + json`：

```text
episode_id / frame_index / timestamps
task_profile / frame_roles / fps / resolution
video_latents / canonical_video_tokens
predicted_future_frames（可选）
motion_structure（可选：keypoint/flow/track/particle）
V1 particle/background latent（legacy 可选）
uncertainty / provider_checkpoint_hash / schema_version
```

AcrossWAM2.0 dataloader 只读 cache，不 import AcrossVAM，从根源上隔离 Lightning、diffusers、transformers 版本冲突。

#### 模式 B：在线 sidecar

AcrossVAM 在独立进程/conda 环境中运行，使用本机 Unix socket 或共享内存传输 tensor。用途：

- 小规模在线 rollout 验证；
- 可视化和失败分析；
- CEM/planning 研究；
- 与 distilled student 做逐 episode 对照。

sidecar 不是默认实时控制路径，任何延迟比较必须单独报告。

#### 模式 C：同进程 provider

仅用于依赖版本完全满足的研究环境。通过 optional package 导入，不允许污染生产 Qwen 环境。功能必须与离线/sidecar schema 一致。

#### AcrossVAM2 流式 session 扩展

若 VAM2 的 block-causal Video DiT 后续启用 rolling KV，在线协议可提供 opaque session，WAM 不读取其内部结构：

```python
class StreamingWorldProvider(WorldProvider, Protocol):
    def open_session(self, spec: SessionSpec) -> WorldSessionHandle: ...
    def predict_chunk(
        self,
        session: WorldSessionHandle,
        condition: WorldCondition,
        request: WorldRequest,
    ) -> WorldPrediction: ...
    def reset_session(self, session: WorldSessionHandle, reset_mask: BoolTensor) -> None: ...
    def close_session(self, session: WorldSessionHandle) -> None: ...
```

`WorldSessionHandle` 只能由 provider 创建和销毁；episode reset、camera-set 改变、时间倒退或 checkpoint 切换都必须强制 reset。离线 cache 与非流式 provider 不实现此 capability。

### 3.6 时间和视角适配

AcrossVAM 需要 4 帧上下文，而现有 policy server 常只接收当前帧。新增 `ObservationHistory`：

- 每个环境实例、每个 camera 独立维护 ring buffer；
- reset 时清空，并用首帧补齐但将补齐位置标为 invalid；
- 每帧保留真实 timestamp；
- 缺腕部相机时只屏蔽该 view，不复制 main view；
- `TemporalResampler` 将 AcrossVAM1 的 5 个预测时刻或 VAM2 的 8/16/32 帧、分块时间戳对齐到动作 chunk 的物理时间。

如果 context 不足，AcrossVAM provider 必须输出较高 uncertainty，fusion gate 自动回落到 native LaWAM student。

### 3.7 VAM2 视频未来到动作条件的聚合

VAM2 返回的 `S` 个 future 不直接把 sample 轴展平塞给 Flow-DiT。新增 `FutureSetAggregator` 形成三类固定宽度信号：

1. `expected_world_tokens`：对 future video latent/视觉特征按校准权重或等权汇总；
2. `diversity_tokens`：视频 latent、视觉语义和 optional motion structure 的跨样本离散度；
3. `risk_tokens`：时序漂移、目标区域偏离、身份/主体一致性和 provider 置信度。

默认部署使用蒸馏后的单次 student 预测，同时显式输出 uncertainty。在线研究档可比较 `mean`、`risk_aware`、`text_consistent` 三种聚合；其中 `text_consistent` 只能使用 instruction-consistency model 等**推理时可得信号**。禁止用 GT future、任务成功标签或 best-of-N oracle 挑选样本后再报告控制结果。VAM2 的多样性是风险感知和蒸馏监督，不是隐蔽的测试集 oracle。

为保持轻量化，WAM 默认 request 为 `video_latents=True, rgb=False, motion_structure=False`；优先让 VAM 侧直接导出压缩后的 canonical video tokens，避免反复保存/传输完整 RGB。VAM2-General 约 11–12B，只允许离线 teacher 或低频诊断；1–2B VAM2-Embodied 才进入在线联合栈候选。二者的参数、显存和延迟必须单独报告，均不计入“不携带 VAM runtime”的 WAM2-Lite 部署图。

## 4. 提升闭环效果的方法设计

### 4.1 Multi-Source World Tokenizer

将三类信号映射到统一 world tokens：

- native DINO current/future features；
- AcrossVAM1 particle geometry/identity/foreground motion（legacy）；
- VAM2 video latent、canonical video tokens 或 rendered future 的冻结视觉 features（V2 主通路）；
- AMST keypoint/flow/track/particle（仅在 exporter 提供时作为辅助通路）；
- VAM2 future-set diversity/uncertainty，经独立 risk tokens 注入。

初始推荐：

```text
256 DINO tokens → learned resampler → 48 dense tokens
optional motion structure → type-specific encoder → 0–8 motion tokens
1 global transition latent → 8 transition tokens
总计固定 64 world tokens，维度 Dw=512
```

这比直接给 Flow-DiT 512 个 current+future vision tokens 更轻，同时保留对象运动的显式通路。

### 4.2 AcrossVAM-to-Policy 蒸馏

训练期损失：

$$
L_{world}=L_{DINO}+\lambda_vL_{video}+\lambda_mL_{motion}+\lambda_cL_{consistency}+\lambda_uL_{uncertainty}+\lambda_dL_{distribution}
$$

- `L_DINO`：student future tokens 对齐真实未来 DINO tokens；
- `L_video`：student world tokens 对齐 VAM2 future video latent/canonical video tokens；
- `L_motion`：可选对齐 AMST keypoint/flow/track/particle 或 motion-region feature；
- `L_consistency`：不同 VLM 对同一 transition 预测的 shared intent 保持一致；
- `L_uncertainty`：学习何时不信任 AcrossVAM teacher。
- `L_distribution`：匹配 VAM2 多样本视频语义、跨样本方差或分位数，不强迫 student 复制 RGB 像素细节。

AcrossVAM1 在部分机器人、文本 LORO 和静态背景上存在已知短板；VAM2 的 E01 尚未完成，因此两代 teacher 都不能无条件蒸馏。teacher confidence 由以下信号组成：

- VAE 重建质量、生成有效帧比例和时序一致性；
- rollout variance 或多模型 disagreement；
- VAM2 多样本 coverage/diversity、video diffusion seed 间一致性；
- foreground alpha 面积；
- 与真实未来 DINO feature 的误差；
- 首帧补齐、缺 view、跨机器人 OOD 标记。

### 4.3 闭环友好的 scheduled rollout

保留 teacher-forced → predicted-world 的单变量 schedule：

1. 前 10% steps：flow 只接真实未来 world tokens，确认动作专家健康；
2. 10%–50%：按线性概率混入 student prediction；
3. 后 50%：以 student prediction 为主，保留少量 teacher anchor；
4. flow 进入 student world 的梯度默认截断，单独消融 end-to-end gradient。

关键点：离线 world loss 只能筛除坏配置，最终模型选择必须以闭环 success 为准。

### 4.4 跨 VLM world-intent 对齐

使用一个冻结 teacher backbone 和一个待接入 backbone，对相同样本生成 `PolicyContext`。只对齐 32/64-D shared intent 与 world tokens，不强迫不同 VLM 的完整 token 序列一致。

训练顺序：

1. 冻结 world/action core，只训练新 VLM adapter 和 projector；
2. 解冻 mapper/world-tokenizer；
3. 必要时解冻 VLM 顶部若干层或 LoRA；
4. 最后小学习率联合调 flow，避免换 backbone 后从零训练全部 action head。

这条路线同时验证“模块复用”是否真实：如果每换 VLM 都必须重训全部 world/action core，则只能称接口兼容，不能称知识迁移。

## 5. 轻量化设计

### 5.1 默认 Lite 结构

| 模块 | AcrossWAM1.0 compact | AcrossWAM2.0 Lite 初始方案 |
|---|---|---|
| VLM | Qwen3.5-0.8B，全量 SFT | 0.5–0.9B 级 VLM，adapter/LoRA 优先 |
| context width | native 1024 | canonical 512/768 |
| DINO/world tokens | current+future 各约 256 | resample 后总计 64 |
| world decoder | 12 blocks | 4–6 blocks student |
| Flow-DiT | 16 layers, hidden 1024 | 8–10 layers, hidden 768 |
| flow steps | 10 | 4–6，使用 trajectory/velocity distillation |
| AcrossVAM | 不支持 | 11–12B General 离线 teacher；1–2B Embodied 可选在线；默认 Lite 删除 |

所有缩减必须逐项消融，禁止同时缩 decoder、Flow-DiT 和采样步数后再归因。

### 5.2 VAM2 面向具身智能的压缩路线

VAM2 的 1–2B 压缩不是简单把 checkpoint 量化到更小字节，而是独立模型形态 `VAM2-Embodied`：

1. **Teacher**：冻结 11–12B VAM2-General，在机器人 clips 上生成 video latent、去噪轨迹抽样、文本/参考条件响应和 optional AMST targets；
2. **Architecture distillation**：优先缩 DiT depth/width/head，保留兼容 VAE/tokenizer；必要时再蒸馏小 VAE，避免第一轮同时改变 latent space；
3. **Objective distillation**：组合 flow/velocity、final latent、冻结视觉 feature、temporal difference、motion-region 和 condition-consistency loss；
4. **Domain curriculum**：通用视频保持 → 机器人视频增强 → WAM 所需 reference continuation/robot prediction profile；
5. **Deployment validation**：1–2B student 必须单独报告机器人未来质量、娱乐/数字人遗忘、显存、吞吐与 WAM 闭环增益。

WAM2 提供三种消费档位：

| 档位 | VAM runtime | 用途 |
|---|---|---|
| Teacher Offline | VAM2-General 11–12B | cache、蒸馏、失败分析，不进实时闭环 |
| Embodied Online | VAM2-Embodied 1–2B | 低频 world refresh、研究型联合部署 |
| Fused Lite | 无独立 VAM runtime | VAM 信息再次蒸馏进 WAM internal student，默认发布 |

### 5.3 Action expert 蒸馏

以 AcrossWAM1.0/2.0 大模型作为 action teacher：

- 相同初始噪声和 time grid；
- student 回归 teacher velocity 与 ground-truth velocity；
- 对 10-step teacher 轨迹做 4/6-step consistency distillation；
- 保留真实 action flow loss，防止只复制 teacher 偏差；
- 多 embodiment 的 category-specific encoder/decoder 保持不变，先缩 DiT 主体。

### 5.4 参数高效训练与量化

优先级：

1. 冻结 VLM vision tower，只训练 projector/query/LoRA；
2. 解冻 vision merger 和 LLM 顶层作为性能恢复臂；
3. optimizer state 仅为 trainable parameters 创建；
4. 完成 BF16 闭环后再做 INT8/混合 INT4 weight-only；
5. world decoder/flow 中对误差敏感的 norm、time embedding、action decoder 保持 BF16；
6. 每次导出继续执行 reachable-graph 和 alias 去重审计。

### 5.5 部署档位

- `AcrossWAM2-Lite`：默认研究/边缘部署，目标 ≤1.20B unique params；
- `AcrossWAM2-Base`：保留更大 Flow/world capacity，作为效果上界和蒸馏 teacher。

两个档位共享 schema、adapter、数据和评测代码，不能维护两套分叉实现。

## 6. 数据集与实验设计

### 6.1 数据集角色

| 数据集 | 类型 | 主要用途 | 必做原因 |
|---|---|---|---|
| LIBERO 四套件 | 仿真闭环 | 快速主实验、配对统计、VLM 横向比较 | 已有完整 AcrossWAM1.0 baseline |
| RoboTwin 2.0 clean/randomized | 双臂仿真闭环 | 跨任务、跨外观、长动作 chunk | 检验 world/object motion 是否带来真实收益 |
| DexMimicGen/PandaDex | 灵巧手仿真 | 状态捷径和细粒度控制边界 | 作为附加闭环，不作为早期 gate |
| VAM2 当前 304 clips（17 帧/10FPS） | 机器人视频 smoke | VAE/cache/schema/E01 联调 | 已确定性切分，可立即形成 golden set |
| AcrossVAM VRS | 真实视频预测 | bridge/schema/teacher 质量 | 证明完全兼容，但不直接替代闭环评测 |
| AcrossVAM PushT/DINO-WM 子集 | 仿真世界预测 | world-token 与 planning 诊断 | 隔离 world prediction 能力 |

娱乐视频和数字人数据由 VAM2 团队用于通用生成质量与遗忘评测；WAM2 不复制其训练管线，但接收对应 profile 的 conformance samples，确保接口没有被机器人场景写窄。

### 6.2 参与模型

| 编号 | 模型 | 与 AcrossWAM2.0 的区别 | 纳入意义 |
|---|---|---|---|
| B0 | LaWAM Qwen3-VL-2B | 原始大骨干 | 原始性能/参数参考 |
| B1 | AcrossWAM1.0 Qwen3.5-0.8B | 无通用 adapter、无 AcrossVAM teacher | 紧凑主 baseline |
| B2 | AcrossWAM2-Base native world | 新 adapter，但不接 AcrossVAM | 隔离框架重构是否无损 |
| M1 | AcrossWAM2 + AcrossVAM1 world distill | 增加对象/稠密 teacher | V1 兼容基线 |
| M1v2 | AcrossWAM2 + VAM2-General video distill | 11–12B teacher 的 future latent/tokens | 验证通用视频 teacher 的控制价值 |
| M1v2-AMST | M1v2 + optional AMST distill | keypoint/flow/track/particle 辅助监督 | 验证运动监督而非粒子瓶颈的贡献 |
| M1v2-E | AcrossWAM2 + VAM2-Embodied online | 1–2B 具身蒸馏模型 | 验证在线联合栈收益/成本 |
| M2 | AcrossWAM2-Lite | 缩 world/flow/steps | 验证轻量化 |
| M3 | AcrossWAM2-Lite + AcrossVAM distill | 完整默认方法 | 最终主模型 |
| X1/X2 | 其他两个 VLM family adapters | 仅替换 policy backbone | 验证 C1–C3 |
| O | AcrossVAM online provider | 推理携带重视频模型 | 只作联合栈上界和失败分析；不得 oracle 选样本 |

### 6.3 主实验 E1：跨 VLM 兼容与闭环效果

在 LIBERO 上固定数据、动作头尺寸、world provider、训练步数和 seed，逐一替换 VLM adapter。

报告：

- C0/C1/C2/C3 状态；
- unique/trainable parameters；
- pooled 和每 suite success；
- exact paired McNemar；
- 三训练 seed 的 task-level mean/std；
- tokenizer resize、query mode、native hidden、context projector 信息；
- 训练吞吐、显存和模型延迟。

> 为什么这样设计：只有保持 world/action core 和评测 episode 不变，才能把差异归因到 VLM/adapter，而不是整个系统重新训练的混合效应。

### 6.4 主实验 E2：AcrossVAM 兼容与控制增益

实验臂：

1. native DINO world；
2. + AcrossVAM1 object teacher（legacy reference）；
3. + VAM2-General video-latent/canonical-token teacher；
4. + AMST motion auxiliary（keypoint/flow/track/particle 分项）；
5. + multi-sample video diversity-aware fusion；
6. online 1–2B VAM2-Embodied 联合栈；
7. online 11–12B VAM2-General 仅作低频 teacher upper bound。

LIBERO 先筛选，RoboTwin 完成最终验证。主指标为闭环 success；辅助指标包括 object-motion error、future DINO cosine/MSE、motion-region feature error。

> 为什么这样设计：AcrossVAM 的价值必须分解为对象信息、稠密信息和在线上界，避免“加了大量 teacher 模块所以更好”但无法解释来源。

### 6.5 主实验 E3：轻量化 Pareto

逐轴实验：

- world tokens：256/128/64/32；
- world decoder layers：12/8/6/4；
- Flow-DiT：16×1024、12×768、8×768、8×512；
- inference steps：10/6/4/2；
- VLM tuning：full、top-N、LoRA、adapter-only；
- precision：BF16、INT8、mixed INT4。

输出 success–latency–memory–parameter Pareto frontier，不用单一综合分数掩盖权衡。

### 6.6 必做消融

| 消融 | 目的 | 必须保持不变 |
|---|---|---|
| w/o object tokens | 验证粒子运动贡献 | dense teacher、训练步数、seed |
| w/o dense teacher | 验证外观/场景信息贡献 | object teacher 不变 |
| w/o uncertainty gate | 检验坏 teacher 是否会污染策略 | teacher cache 不变 |
| w/o cross-VLM intent loss | 验证共享 intent 的迁移价值 | adapter/backbone 不变 |
| teacher-forced only | 暴露闭环 exposure bias | world/action architecture 不变 |
| no flow distillation | 验证少步采样训练的必要性 | student 结构和 steps 不变 |
| full tokens vs resampler | 验证 token 压缩损失 | world decoder/flow 不变 |
| AcrossVAM online vs distilled | 测量蒸馏差距 | episode、VLM、action head 不变 |
| VAM2 S=1 vs S=4/8 | 验证多未来视频是否提供有效风险信号 | checkpoint、seed pool、聚合器不变 |
| Video-only vs +AMST | 验证训练期运动结构辅助价值 | Video DiT teacher、future timestamps、student capacity 不变 |
| AMST signal type | particle/keypoint/flow/track 横向比较 | 主 Video DiT 与生成路径不变 |
| mean vs risk-aware aggregation | 验证不确定性决策价值 | 相同多样本 cache，不使用真值选样本 |
| 17-frame/10FPS 基线 vs 长时域 | 验证长时域条件是否改善闭环 | context、动作 horizon 和样本集固定 |

### 6.7 附加实验

- 指令冲突/镜像方向探针：确认换 VLM 和 world teacher 没有靠忽略语言换成功率；
- camera dropout：随机缺 main/wrist view，验证 `frame_mask`；
- temporal jitter：改变 frame interval，验证 timestamp contract；
- embodiment hold-out：按机器人类型留一评估；
- corrupted AcrossVAM cache：错位 timestamp、frame-role 错误、latent shard 损坏、低 confidence，验证 gate 和 schema fail-fast；
- reset/history test：首帧补齐不能被解释为静止运动证据；
- long rollout diagnostic：只作为 world failure analysis，不作为 policy 主指标。
- VAM2 condition controls：correct/shuffled/counterfactual text、correct/shuffled reference frames，以及有/无 AMST auxiliary；
- no-future-leak audit：逐字段证明 provider 推理输入只有文本、首帧/参考帧/历史 RGB、时间配置和 session state，不含机器人 state/action/success 或 GT future。

### 6.8 统计协议

- 每个最终模型至少 3 个训练 seed；早期筛选可用 1 seed，但不得进入最终结论；
- LIBERO 每 policy 2,000 episode，使用完全相同 episode key；
- RoboTwin clean/randomized 使用相同布局、seed 和任务顺序；
- 同 episode 二元结果：exact McNemar；
- 跨训练 seed：task-level hierarchical bootstrap 或 seed×task 汇总 CI；
- 多个 adapter/消融同时比较时报告 Holm 校正；
- 同时报 raw count、collapse/failure category，不只报均值；
- “不显著”不得写成“等价”，如需等价结论应预注册 margin 并做 TOST/非劣检验。

### 6.9 阶段验收 Gate

| Gate | 条件 | 未通过处理 |
|---|---|---|
| G0 Baseline lock | B1 可复现；episode manifest 固化 | 禁止开始方法主实验 |
| G1 Contract | 3 VLM adapters C1；V1 legacy + V2 multisample/streaming W0/W1 | 修 adapter/schema，不调模型效果 |
| G2 Smoke train | 每 adapter 500–2k step 稳定，保存加载一致 | 淘汰不稳定 adapter |
| G3 World value | AcrossVAM distill 至少改善 world + 一个闭环方向 | 若仅 world 指标变好，停止扩大训练 |
| G4 Lite | ≤1.30B 且 LIBERO ≥97.45% | 回退最近 Pareto 点 |
| G5 Main claim | 目标模型达到性能/效率门槛，多 seed 完整 | 未通过则降级论文主张 |
| G6 Deploy | tensor audit、GPU forward、模拟器 smoke 全过 | 不发布 checkpoint |

## 7. 文件级实现方案

以下均为拟新增/修改路径；实际编码前需再次确认命名。

### 7.1 AcrossWAM 仓库新增文件

| 文件 | 职责 | 核心接口 |
|---|---|---|
| `starVLA/model/backbones/contracts.py` | VLM canonical types/capabilities | `PolicyContext`, `BackboneCapabilities`, `BackboneBatch` |
| `starVLA/model/backbones/base.py` | adapter 抽象类 | `prepare()`, `forward_context()`, `freeze_policy()` |
| `starVLA/model/backbones/registry.py` | capability-based registry | `register_backbone_adapter()`, `build_backbone_adapter()` |
| `starVLA/model/backbones/adapters/qwen.py` | Qwen3-VL/Qwen3.5 adapter | 三种 query 策略中的 embedding replacement |
| `starVLA/model/backbones/adapters/minicpm.py` | MiniCPM family adapter | target_sizes、词表 resize 规则 |
| `starVLA/model/backbones/adapters/hf_image_text.py` | 标准 HF fallback | post-backbone resampler |
| `starVLA/model/worlds/contracts.py` | world canonical schema | `WorldCondition`, `WorldPrediction`, `TemporalSpec` |
| `starVLA/model/worlds/lawam_provider.py` | 现有 LAM decoder wrapper | DINO future → canonical world tokens |
| `starVLA/model/worlds/acrossvam_provider.py` | cache/sidecar/in-process bridge | `predict()`, schema validation |
| `starVLA/model/worlds/vam2_types.py` | VAM2 additive extension 与 request/session 类型 | task-profile/frame-role/sample/capability contract |
| `starVLA/model/worlds/vam2_provider.py` | VAM2-General/Embodied cache/在线协议适配 | video latent、optional AMST、provenance |
| `starVLA/model/worlds/fusion.py` | object+dense+native fusion | `MultiSourceWorldTokenizer`, `UncertaintyGate` |
| `starVLA/model/worlds/future_set.py` | 多未来聚合 | `FutureSetAggregator`, oracle guard |
| `starVLA/model/worlds/student.py` | 轻量 world student | 4–6 block future token predictor |
| `starVLA/model/action/lite_flow.py` | 缩小 Flow-DiT | teacher/student velocity interface |
| `starVLA/model/framework/vlas/acrosswam2.py` | 2.0 backend | 仅依赖 canonical policy/world contracts |
| `starVLA/model/framework/acrosswam2_framework.py` | registry/framework wrapper | `AcrossWAM2Framework` |
| `starVLA/dataloader/world_cache.py` | AcrossVAM cache join | episode/time keyed lookup |
| `starVLA/dataloader/vam2_cache.py` | profile/sample/chunk-aware VAM2 cache | frame-role/seed/provenance/no-leak audit |
| `starVLA/deployment/history.py` | 多环境观测历史 | `ObservationHistory.push/reset/build()` |
| `starVLA/deployment/acrossvam_client.py` | sidecar client | timeout、schema negotiation、fallback |
| `starVLA/deployment/vam2_session.py` | rolling-KV session 生命周期 | open/reset/predict_chunk/close |
| `tests/compat/test_vam2_contract.py` | VAM2 producer/consumer conformance | legacy/long-horizon/multisample/reset |
| `tools/export_acrosswam2_checkpoint.py` | reachable export | manifest、alias dedup、quantization metadata |
| `tools/verify_acrosswam2_checkpoint.py` | 部署验证 | tensor/accounting/forward equivalence |

### 7.2 AcrossWAM 现有文件修改

| 文件 | 修改点 |
|---|---|
| `starVLA/model/framework/base_framework.py` | 将 latent-world checkpoint 规则从硬编码 `lawam` 改为 framework capability；支持 schema version |
| `starVLA/model/framework/latent_world/runtime/components.py` | 保留 1.0 builder；2.0 使用独立 components builder，避免破坏旧 checkpoint |
| `starVLA/dataloader/__init__.py` | 用 `is_latent_world_framework()` 代替字符串等于 `lawam` |
| `starVLA/dataloader/lerobot_datasets.py` | 同上；挂载 world cache key 和 timestamps |
| `starVLA/training/train_starvla.py` | 支持分阶段 freeze plan、teacher cache loss、distillation metrics |
| `deployment/model_server/server_policy.py` | history、adapter manifest、provider fallback、延迟分项 |
| `starVLA/config/training/*.yaml` | 新增 `backbone`, `world_provider`, `world_student`, `distillation`, `deployment` 分组 |

禁止直接重命名或删除 `LaWAMFramework`，以保证 1.0 checkpoint 继续加载。

### 7.3 AcrossVAM 仓库新增文件

| 文件 | 职责 |
|---|---|
| `src/integration/schema.py` | 与 AcrossWAM 同版本的纯 dataclass/schema，不依赖重模型 |
| `src/integration/export_teacher_cache.py` | 将 V1 legacy 与 V2 video latent/render/AMST 导出为标准 cache |
| `src/integration/provider.py` | V1 pipeline 与 V2 Wan2.2 Video DiT 的统一 wrapper |
| `src/integration/sidecar.py` | Unix socket/shared-memory 服务端 |
| `src/integration/checkpoint_manifest.py` | 记录 Video-DiT/VAE/text/AMST checkpoint hash、shard 和 shape |
| `tests/test_acrosswam_contract.py` | golden sample 与 schema round-trip |
| `pyproject.toml` | 形成可选安装包；不强迫 AcrossWAM 安装完整依赖 |

AcrossVAM 输出不得只保存拼接后的匿名 `z_obj`；manifest 必须说明每一段维度的语义和归一化方式。

### 7.4 关键函数签名

```python
def build_backbone_adapter(
    model_id: str,
    adapter_name: str | None,
    context_dim: int,
    query_spec: QuerySpec,
    config: Mapping[str, Any],
) -> PolicyBackboneAdapter

def validate_backbone_contract(
    adapter: PolicyBackboneAdapter,
    sample: RawMultimodalBatch,
) -> ContractReport

def load_world_provider(
    provider_cfg: WorldProviderConfig,
    schema_version: str,
) -> WorldProvider

def align_acrossvam_prediction(
    prediction: AcrossVAMPrediction,
    temporal: TemporalSpec,
    camera_map: CameraMap,
) -> WorldPrediction

def negotiate_world_request(
    capabilities: WorldProviderCapabilities,
    desired: WorldRequest,
    deployment_budget: DeploymentBudget,
) -> WorldRequest

def aggregate_future_set(
    prediction: WorldPrediction,
    mode: Literal["mean", "risk_aware", "text_consistent"],
    inference_signals: InferenceAvailableSignals,
) -> AggregatedWorldCondition

def compute_world_distillation_loss(
    student: WorldPrediction,
    teacher: WorldPrediction,
    target: WorldTarget,
    weights: DistillationWeights,
) -> dict[str, Tensor]

def export_reachable_checkpoint(
    model: AcrossWAM2Framework,
    output_dir: Path,
    quantization: QuantizationSpec | None,
) -> ExportManifest
```

### 7.5 Tensor 逻辑校验

默认 shapes：

```text
PolicyContext.tokens        [B, Lc, Dc]
latent_queries              [B, 8, Dc]
action_queries              [B, 8, Dc]
pred_intent                 [B, 1, 32 or 64]
native DINO                 [B, 256, Ddino]
AcrossVAM1 object geometry  [B, S, Tp, K, 6] (legacy optional)
VAM2 video latents          [B, S, Tv, Cv, Hv, Wv] (provider-defined spatial shape)
VAM2 motion structure       dict[keypoint|flow|track|particle, Tensor] (optional)
canonical world tokens      [B, S, 64, 512]
aggregated world tokens     [B, 64, 512]
action noisy trajectory     [B, Hmax, 32]
action output               [B, Hvalid, 32]
```

必须在启动时验证：

- `sec_chunk == flow.horizon_sec`；
- target timestamp 覆盖 action chunk；
- VLM projector 输出 `Dc`；
- world provider 输出 `Dw=512`；
- object ids/valid/geometry shape 一致；
- `num_samples` 与所有含 sample 轴载荷一致，`S=1` 也不得隐式 squeeze；
- chunk timestamps 单调、无重叠泄漏，rolling session reset 与 episode reset 一致；
- provider 未声明 capability 时，consumer 不得请求 video latent/RGB/streaming；
- cache 的 checkpoint hash 与配置匹配；
- reset 后 history 不跨 episode 泄漏；
- quantized checkpoint 的 manifest 与实际 dtype 一致。

## 8. 配置设计

示例：

```yaml
framework:
  name: AcrossWAM2
  backbone:
    model_id: results/Checkpoints/qwen35_0p8b_weights
    adapter: auto
    context_dim: 768
    query_injection: auto
    num_latent_queries: 8
    num_action_queries: 8
  world:
    provider: hybrid_distilled
    schema_version: across-world/2.0
    canonical_dim: 512
    num_tokens: 64
    native_lawam:
      lam_checkpoint: ...
    acrossvam:
      mode: offline_cache
      cache_root: ...
      required: false
      fallback: native_lawam
      protocol: auto             # vam1 | vam2 | auto
      request:
        task_profile: robot_video_prediction
        num_samples: 4
        return_video_latents: true
        return_rgb: false
        return_motion_structure: false
        return_aux_maps: [foreground, occlusion]
        chunk_size: 8
        guidance:
          text_scale: 1.0
          image_scale: 1.0
      streaming:
        enabled: false
        reset_on_camera_change: true
    student:
      layers: 6
      hidden_dim: 512
  action:
    expert: lite_flow
    hidden_dim: 768
    layers: 8
    inference_steps: 6
  deployment:
    include_training_teacher: false
    include_acrossvam_runtime: false
    quantization: none
```

配置解析必须 fail-fast，不允许未知 key 静默忽略。

## 9. Checkpoint、cache 与结果格式

### 9.1 AcrossWAM2 checkpoint

```text
<run_dir>/
  config.yaml
  dataset_statistics.json
  model_manifest.json
  backbone_manifest.json
  world_schema.json
  final_model/model.safetensors
  training_state/                 # deploy export 不包含
```

`model_manifest.json` 必须记录：

- git commit/dirty status；
- adapter/provider class；
- tokenizer/processor/config hash；
- native/canonical hidden dims；
- training-only 与 inference-reachable prefixes；
- unique/trainable/serialized parameter count；
- dtype/quantization；
- source teacher checkpoints；
- compatibility schema version。

### 9.2 AcrossVAM teacher cache

每个 shard：

```text
shard-00000.safetensors
shard-00000.index.json
```

index key 为 `(dataset, episode_id, frame_index, camera_id, target_timestamp)`，禁止依赖遍历顺序对齐。

VAM2 cache 还必须记录：

- `task_profile`、frame roles、sample id、diffusion seed 和有效 sample 数；
- context/future timestamps、chunk boundaries、context mask 与 reset id；
- text/image guidance scale 及各类 condition dropout metadata；
- Video DiT、VAE、文本编码器、optional AMST head 各自的 checkpoint/config hash；
- video latent 的轴语义和 VAE provenance；不允许只凭 tensor shape 猜测；
- `inference_inputs_only=true` 审计标志，确认没有 GT future RGB/latent/mask、机器人 state/action/success 泄漏。

默认 cache 优先保存 canonical video tokens、多样性统计；原始 video latents 按实验 shard 保存，AMST/RGB 仅诊断抽样保存，避免长时序多样本 cache 无界膨胀。

### 9.3 评测输出

```text
run_meta.json
episode_manifest.jsonl
episode_results.jsonl
summary.json
latency.json
memory.json
compatibility_report.json
failure_taxonomy.json
```

每个 episode 至少记录模型 hash、task、seed、初始条件 key、成功/失败、动作步数、provider fallback 次数和分项延迟。

## 10. 执行计划与里程碑

整体按 16 周规划。资源允许时可以并行准备数据/cache，但 Gate 顺序不能跳过。

WAM2 与 VAM2 不要求训练节奏完全绑定，但设置五个同步接口点：

| 同步点 | VAM2 侧可用产物 | WAM2 必须完成 | 允许的 mock |
|---|---|---|---|
| IF-A 契约冻结 | task profiles、frame roles、VAE latent manifest proposal | envelope/capability/request 定稿 | 合成 video-latent tensors |
| IF-B E01 Baseline | 完整权重校验、TI2V-5B 最小推理、17-frame baseline | video-latent cache reader、provenance/no-leak audit | 已验证 VAE latent/persistence latent |
| IF-C AMST | particle/keypoint/flow/track auxiliary exporters | optional motion-structure adapter 与消融接口 | 从 GT/离线 estimator 导出的 motion labels |
| IF-D General Teacher | T2V/I2V/reference/robot profiles 可用 | VAM2-General 离线蒸馏与 multi-future 聚合 | 固定生成 cache |
| IF-E Embodied Distill | 1–2B VAM2-Embodied candidate | online sidecar、联合栈与 Fused-Lite 对比 | replay provider |

接口点只交换版本化 tensor 和 manifest，不要求两个仓库共享 Python 环境或互相 import。

在 IF-B 正式 VAM2-General 可用前，先插入 `AcrossVAM1-DiT-Bridge` 过渡交付：复用 VAM1 数据/评价和仓库已有 NanoWM 时空 DiT，以 video-first contract 导出 canonical tokens；粒子/轨迹仅作为 optional AMST。WAM2 先完成该 provider 的离线 cache 接入，再用 provider-swap test 保证后续替换正式 VAM2 无需修改 WAM core。具体见 `docs/vam1_dit_bridge_execution_plan.md`。

### Phase 0：基线锁定与契约冻结（第 1–2 周）

任务：

- 固化 AcrossWAM1.0 LIBERO/RoboTwin baseline checkpoint 和 episode manifest；
- 冻结 `PolicyContext`、`WorldPrediction`、`TemporalSpec` v2.0 envelope，以及 VAM2 task-profile/frame-role/request/capability 扩展（IF-A）；
- 制作 Qwen3.5、MiniCPM 和 HF generic 三个最小 golden batch；
- 制作 AcrossVAM1 golden particle/dense rollout，以及 VAM2 VAE latent、multisample 和 frame-role golden；
- 建立测试和结果目录规范。

交付：`contracts.py`、schema 文档、golden tensors、B1 baseline report。  
退出条件：G0 通过。

### Phase 1：Universal VLM Adapter（第 3–5 周）

任务：

- 从现有 `vlm_auto.py` 抽出 model loading 与 capability probe；
- 实现三个 family adapter；
- 实现三种 query injection；
- fixed-width context projector；
- conformance tests：forward/backward/save/load/padding/multi-image；
- 对 Qwen3.5 做张量/动作回归，确保重构本身不掉点。

交付：C1 compatibility matrix、adapter smoke checkpoints。  
退出条件：G1/G2 的 VLM 部分通过。

### Phase 2：AcrossVAM1/2 Bridge（第 4–7 周，可与 Phase 1 后半并行）

任务：

- 在 AcrossVAM 增加同时覆盖 V1 与 V2 的 provider wrapper 和 cache exporter；
- 统一 task profile、frame roles、video latent provenance、camera/time metadata；
- 完成 sample axis、capability negotiation、权重/分片 manifest 对接（IF-B）；
- 将 AMST 定义为 optional motion-structure extension，不成为 provider 必选输入/输出（IF-C）；
- AcrossWAM cache reader、temporal alignment、history；
- sidecar 最小 forward 与 VAM2 session lifecycle；
- corrupted cache、future leakage、chunk reset 和 condition-control 测试。

交付：W0/W1/W2 report、VRS/仿真小子集 cache。  
退出条件：V1 legacy 与 V2 `robot_video_prediction` golden sample 在三种模式下 canonical 输出一致；T2V/I2V/reference profiles 能协商但 WAM 不误传 state/action；reset 后无跨 episode history/session 泄漏。

### Phase 3：World Fusion 与闭环增益（第 8–10 周）

任务：

- Multi-Source World Tokenizer；
- video/native/VAM2-distribution losses 与 optional AMST loss；
- FutureSetAggregator 与 video-only/+AMST 联合消融（IF-D）；
- confidence/uncertainty gate；
- LIBERO E2 全消融；
- 只将通过 world+closed-loop 双门槛的配置送往 RoboTwin。

交付：E2 表格、失败分析、AcrossVAM value/no-value 判决。  
退出条件：G3 通过；若不通过，保留兼容层但不把 AcrossVAM 写成性能贡献。

### Phase 4：Lite Student 与 Flow Distillation（第 11–13 周）

任务：

- world token resampler sweep；
- 将 VAM2-General 多样本视频分布蒸馏为 expected/diversity/risk tokens；
- 接入并评估 1–2B VAM2-Embodied candidate（IF-E）；
- 6/4-layer student；
- 8-layer Flow-DiT；
- 10→6→4 step distillation；
- BF16 Pareto，随后 INT8/INT4；
- reachable export 和 alias audit；
- 完成 reference continuation/robot prediction 的长时域与 optional streaming 兼容。

交付：E3 Pareto、AcrossWAM2-Lite candidate。  
退出条件：G4 通过。

### Phase 5：完整主实验与发布（第 14–16 周）

任务：

- 三训练 seed；
- LIBERO 2,000 episode/seed；
- RoboTwin clean/randomized；
- 至少两个 VLM 家族 C3；
- latency/memory/profile；
- GPU forward、模拟器 smoke、tensor audit；
- README、迁移指南、模型卡、失败案例。

交付：AcrossWAM2.0 release candidate、完整 experiment report。  
退出条件：G5/G6 通过。

## 11. 工作包与依赖

| WP | 工作包 | 依赖 | 可并行项 |
|---|---|---|---|
| WP1 | baseline/episode manifest | 无 | schema 设计 |
| WP2 | VLM contract + adapters | WP1 部分 | AcrossVAM exporter |
| WP3 | AcrossVAM schema/cache/sidecar | schema freeze | adapter 实现 |
| WP4 | world tokenizer/fusion | WP2+WP3 | cache 扩展 |
| WP5 | closed-loop world experiments | WP4 | Lite 原型 |
| WP6 | world/flow lightweight | WP5 teacher | 量化准备 |
| WP7 | cross-VLM full SFT | WP2+稳定 WP4 | RoboTwin baseline |
| WP8 | deploy/export/release | WP6+WP7 | 文档和模型卡 |

关键路径：`WP1 → WP2/WP3 → WP4 → WP5 → WP6 → WP8`。

## 12. 资源预估（参考，不构成实验删减依据）

| 阶段 | GPU 类型/数量建议 | 单组粗估 | 主要存储 |
|---|---|---:|---:|
| adapter smoke | 1–2×80GB | 2–8 h | <100 GB |
| AcrossVAM cache | 1–4×80GB | 1–3 d/数据集 | 1–5 TB，取决于是否存 rendered frames |
| LIBERO full SFT | 4×80GB | 12–24 h/seed | 20–40 GB/run |
| RoboTwin full SFT | 4–8×80GB | 4–6 d/seed | 50–100 GB/run |
| Lite sweeps | 4×80GB | 0.5–2 d/arm | 0.5–1 TB 总计 |
| 闭环评测 | 4–8 GPUs + simulator slots | 0.5–3 d/model | 视频按需保存 |

降低 cache 成本的优先顺序：只存 canonical tokens → 只存 particles/dense latent → rendered frame 使用抽样诊断。不得为了省空间用无版本的有损格式覆盖原始 teacher 输出。

## 13. 风险、监控信号与回退方案

| 风险 | 早期信号 | 回退方案 |
|---|---|---|
| adapter 名义通用、实际满是 model-type 分支 | core 出现 VLM family 名称 | 强制 code review，特例移回 adapter |
| AcrossVAM world 指标提高但控制不提高 | future PSNR/feature loss 好，success 不变 | 降级为诊断 provider，停止扩大训练 |
| teacher 在跨机器人场景错误 | invalid particle/高 disagreement | uncertainty gate + native fallback |
| 4 帧 history 增加控制延迟 | sidecar p95 超预算 | 默认离线蒸馏，部署删除 AcrossVAM |
| hidden-width 固定导致语义瓶颈 | larger VLM 也无法提升 | 512/768/1024 projector 消融 |
| 少步 flow 崩溃 | offline MSE 正常、闭环抖动 | 回退 6/10 steps，增加 trajectory distill |
| 量化破坏 action precision | 离线小差异、闭环大掉点 | 保留 action decoder/norm/time embedding BF16 |
| schema/cache 静默错位 | loss 突降或 particle 对不上画面 | episode/time key + hash +可视化抽检 |
| VAM2 多样本被当作 oracle | best-of-N 闭环异常高、线上不可复现 | 只允许推理可得聚合信号，评测脚本加 oracle guard |
| rolling KV 跨 episode 泄漏 | reset 后结果依赖上一 episode | session reset golden test，异常时禁用 streaming |
| VAM2 长时序 cache/在线栈过重 | 存储、显存或 p95 超预算 | canonical video-token cache + 离线蒸馏；raw latent/RGB 仅抽样诊断 |
| WAM/VAM 同步开发发生 schema 漂移 | 同名字段语义或轴顺序变化 | envelope 冻结、capability negotiation、双仓 conformance CI |
| 跨 VLM 仍需全量重训 | frozen core 无法收敛 | 如实降级为执行兼容，不宣称知识迁移 |
| 多变量实验不可归因 | 同臂改 backbone/world/flow | 实验登记表拒绝启动 |

## 14. 工程质量与审计要求

- 所有 adapter/provider 必须有 unit、shape、dtype、device、serialization tests；
- 所有 registry key 唯一，未知模型必须 fail-fast 或显式选择 generic adapter；
- 所有 cache/checkpoint 写入 schema version 和 hash；
- 训练日志记录每个 loss 的实际分母、有效 token/particle 数；
- DDP 下 training-only 分支不能造成 unused parameter 随机变化；
- 评测前验证 action normalization、horizon、camera order 和 reset；
- deploy export 必须同时通过：key accounting、bitwise/容差验证、CPU load、GPU forward、模拟器 smoke；
- 不提交数据、权重、环境 cache 和生成视频；
- 当前 AcrossWAM 工作区已有未提交论文/训练改动，实现时必须在独立 branch/worktree 中开展。

## 15. 实验登记模板

每次启动训练前填写：

```text
Experiment ID:
Hypothesis:
Single changed variable:
Parent checkpoint:
Dataset/episode manifest hash:
Backbone adapter + query mode:
World provider + schema/hash:
Action expert + inference steps:
Train seed / eval seed:
Primary metric and acceptance gate:
Expected artifacts:
Rollback checkpoint:
```

## 16. 实现与实验覆盖校验

### 16.1 实验要求覆盖

✅ 通过。

- E1 由 `backbones/*`、compatibility report 和统一训练入口支撑；
- E2 由 AcrossVAM exporter/provider、world fusion、cache dataloader 支撑；
- E3 由 world student、lite flow、export/profile 工具支撑；
- 每个消融均可由独立 config 控制，不要求复制模型实现；
- LIBERO/RoboTwin/DexMimicGen 均沿用现有数据与闭环框架。

### 16.2 逻辑一致性

✅ 设计层通过，编码期必须用 contract tests 固化。

- native VLM width 被 adapter 投影为固定 `Dc`；
- 所有 world provider 保留 `[B,S,Nw,Dw]`，经统一聚合后才输出固定 `[B,Nw,Dw]` 给动作头；
- AcrossVAM1 particle/dense 与 VAM2 video-latent/optional-motion 时序通过 `TemporalSpec` 对齐动作物理 horizon；
- action 输出继续使用 `[B, H, 32]` 多 embodiment 统一槽位；
- 离线、sidecar、同进程三种 AcrossVAM 模式共享同一 schema。
- VAM2 原始文本编码 provenance 与 WAM VLM token 分离，不能默认为可互换 embedding；
- VAM2 不输出动作，WAM 不要求其接收动作；多未来只能通过非 oracle 聚合或训练期蒸馏进入 action expert。

### 16.3 文件完整性

✅ 通过。

架构、数据、训练、评测、部署、AcrossVAM 端、cache 与结果格式均有对应文件和交付物。

## 17. 编码前确认清单

开始实现前需确认：

- [ ] 首批三个 VLM family 的准确名单和本地权重路径；
- [ ] `context_dim` 首选 512 还是 768；
- [ ] AcrossVAM 首批 cache 使用 VRS、LIBERO 录像还是 RoboTwin 录像；
- [ ] AcrossVAM2 接口负责人，以及 IF-A/IF-B/IF-C/IF-D/IF-E 的预计交付日期；
- [ ] VAM2 robot-video profile 的 context/reference 定义、17-frame 内输入/目标切分及首批 `S`；
- [ ] 首批接口接 raw VAE latent、canonical video tokens，还是二者都接；
- [ ] AMST 首批 signal 选 keypoint、flow、track、particle 中哪一种，以及是否导出到 WAM；
- [ ] VAM2 VAE/video-latent manifest 的轴语义、时间压缩率和 checkpoint 是否可提供；
- [ ] 是否允许在 AcrossVAM 仓库新增 `pyproject.toml` 和 integration package；
- [ ] baseline RoboTwin compact run 的最终状态和可用 checkpoint；
- [ ] 独立 worktree/branch 名称；
- [ ] 可用 GPU 队列与 simulator slot；
- [ ] 最终发布是否需要 INT4，还是 INT8 即可；
- [ ] 是否将 MiniCPM 作为必做 C3，还是仅保留 C1/C2；
- [ ] 参数、延迟和成功率的最低门槛是否接受本文件默认值。

在以上清单确认前，可以实现纯 contract/schema/unit test，但不应启动完整训练。

## 18. AcrossVAM2.0 前向兼容接口冻结清单

本节是 WAM2/VAM2 双方在编码前共同签字的最小契约。设计依据为《AcrossVAM2.0 DiT 技术方案与评测建议》，但本节仅抽取 WAM 消费方需要的边界，不干预 VAM2 内部模型实现。

### 18.1 必须冻结

| 项目 | 冻结内容 | 可演进方式 |
|---|---|---|
| Envelope | `across-world/2.0`、轴名、mask、timestamp、dtype/device 规则 | 只加 optional field |
| Task profile | T2V/I2V/reference continuation/robot prediction 与 frame roles | capability 协商新增 profile |
| Video latent | 显式 `B,S,T,C,H,W` 轴语义、时间戳、VAE provenance | 空间尺寸由 manifest 描述 |
| Motion structure | AMST 为 optional dict，推理不得依赖 | 新增 keypoint/flow/track/particle 类型 |
| Request | profile、sample 数、返回载荷、未来时间、chunk、guidance、seed | capability 协商 |
| Provenance | DiT/VAE/text/AMST hash、reference roles、diffusion seed、no-leak 标志 | manifest 新增键 |
| Session | open/predict_chunk/reset/close 与 reset 触发条件 | opaque handle 内部自由变化 |
| Error | unsupported capability、schema mismatch、timeout、invalid reset | 版本化 error code |

### 18.2 明确不冻结

- Wan2.2 VAE 或其他 VAE 的 latent channel/spatial compression；
- Video DiT 层数、宽度、attention 实现、LoRA 位置和 KV 内部布局；
- 文本编码器的类型与 hidden size；
- AMST 内部 estimator/head、loss 权重和是否随发布模型保留；
- VAM2 的训练 curriculum、oracle 训练臂和内部 loss 权重。

### 18.3 双仓 Conformance Matrix

| Case | 输入/模式 | 必查断言 |
|---|---|---|
| Legacy | AcrossVAM1 `C=4,H=5,S=1` | V1 adapter 继续可读，不约束 V2 主架构 |
| T2V | text-only profile | WAM 拒绝透传 state/action；输出 latent provenance 完整 |
| I2V | first-frame role | 首帧角色、mask、时间零点明确 |
| Reference | 多 reference frames | frame role/camera/timestamp 不靠数组位置猜测 |
| Robot | 17-frame/10FPS baseline profile | context/target split、sample 轴、latent 时间一致 |
| Streaming | 两 episode 连续 predict | reset 后结果不依赖前一 episode KV |
| Partial capability | latent-only、无 AMST provider | WAM 正常消费，不要求 motion structure |
| Negative controls | shuffled text/reference、AMST on/off | provenance 正确，WAM 不静默替换条件 |
| No leakage | robot prediction inference | 无 GT future、state/action/success 输入 |
| Multi-future | S=4/8 aggregation | 不调用 GT/best-of-N selector，输出固定动作条件宽度 |
| Serialization | cache↔sidecar↔in-process | metadata/hash/数值在容差内一致 |
| Failure | timeout/schema mismatch | session 可关闭，策略回落 native student |

### 18.4 首版建议决策

1. 先以已通过验证的 Wan2.2 VAE latent/cache 打通 IF-A/IF-B，不等待 AMST 完成；
2. WAM 首批只要求 robot-video prediction profile，但协议保留 T2V/I2V/reference profile，避免把 VAM2 再次做窄；
3. 11–12B VAM2-General 只作离线 teacher；完成 1–2B VAM2-Embodied 后再决定在线刷新频率；
4. 先蒸馏 expected/diversity/risk tokens，不把生成 RGB 当作动作头的强制输入；
5. 双仓各自维护相同 golden tensors 与 schema JSON，CI 通过 hash 和 round-trip 检测漂移。

## 19. 同事讨论版对齐议题

建议评审会不要讨论“WAM 是否复用 VAM 全部内部结构”，而围绕以下七个需要拍板的问题：

| # | 议题 | 建议默认结论 | 需要 VAM2 提供 | 需要 WAM2 提供 |
|---|---|---|---|---|
| D1 | 产品边界 | VAM2 通用视频生成；WAM2 state/action/闭环 | 四类 task profile 定义 | robot profile 消费规范 |
| D2 | 主交换载荷 | canonical video tokens 为主，raw VAE latent 为可选 | token exporter + VAE manifest | token resampler/adapter |
| D3 | AMST 边界 | 训练期辅助，非 VAM2 推理依赖、非 WAM 强依赖 | signal schema 与 on/off 实验 | optional motion loss |
| D4 | 模型规模 | General 11–12B 离线；Embodied 1–2B 可在线 | teacher/student 压缩目标 | 联合栈预算与闭环 gate |
| D5 | 输入边界 | VAM2 不接 state/action/success | RGB/text/reference API | adapter 过滤与 no-leak test |
| D6 | 首个联调样本 | 17-frame、10FPS 机器人 clips | 5–10 个 golden cache | round-trip + temporal test |
| D7 | 联调时点 | 权重完整校验和 E01 后接真实 DiT | checkpoint manifest/E01 输出 | mock→真实 provider 回归 |

### 19.1 建议本周共同交付

**VAM2 同事：**

1. 完成首个 DiT 分片收尾、SHA-256、safetensors header、tensor/shard-index 校验；
2. 在隔离环境完成 Wan2.2-TI2V-5B 最小推理；
3. 固化 17-frame/10FPS clip manifest 和 context/target/frame-role 约定；
4. 导出 5–10 个 `video_latent + metadata` golden samples；
5. 给出 AMST 首选信号及其是否只在训练期存在。

**WAM2 同事：**

1. 固化 `GenerationTaskProfile`、frame roles、`WorldRequest/Prediction` schema；
2. 实现不依赖真实 5B DiT 的 mock provider 和 cache reader；
3. 完成 latent axis/time/provenance/no-state-action-leak contract tests；
4. 明确 General Offline、Embodied Online、Fused Lite 三档资源记账方式；
5. 准备 VAM2 video-only 与 `video+AMST` 的闭环消融配置。

### 19.2 会议退出条件

会议结束时至少形成一页 joint decision record，写明：schema owner、首批 golden sample 日期、robot profile 输入输出、VAE/token manifest、AMST 第一信号、1–2B 蒸馏负责人、IF-A 至 IF-E 日期，以及接口变更的审批方式。未决定的项目必须标 owner/deadline，不能用“后续兼容”代替接口定义。
