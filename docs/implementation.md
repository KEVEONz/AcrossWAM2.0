# Implementation Guide — AcrossWAM2.0 First Experimental Version
> 生成时间：2026-09-10 | 策略：Strong Baseline Refactor | 状态：PENDING_REVIEW
> 关联实验设计：`docs/idea_report.md` Part 3
> Extended: Contract tests, leakage audit, VAM2 provider protocol, validation-selected checkpoints

---

## 0. Original Project Information

### 0.1 Reused Repository

- 实现仓库：`/9950backfile/zhangyafei/AcrossWAM2.0`
- 基础框架：当前仓库 StarVLA/LaWAM 训练、数据和部署基础设施。
- 参考实现：`/9950backfile/zhangyafei/starVLA-starVLA_dev` 中的 registry、Qwen3.5 wrapper、QwenOFT、QwenGR00T 和 Wan world-action 接法。
- 首个 VLM：`/9950backfile/zhangyafei/Qwen3.5-0.8B`。
- 首个数据集：现有 LIBERO no-noops 20Hz 数据。

> 采用“强 baseline 改写”而非另建孤立训练项目：当前训练器已经具备 validation、日志和周期 checkpoint，collator 已保存完整 temporal `primary_video`，这些均应复用。核心 WAM2 模块新建，旧 LaWAM 路径保留为回归基线。

### 0.2 Current Gaps

1. 当前 `base_framework.py` 的 checkpoint 规则面向 LaWAM，不是通用 WAM2 contract。
2. `lawam.py` 依赖 LAM 和 VLM-native hidden flow path，不能作为跨 VLM 核心。
3. 现有 validation 指标偏 LaWAM，缺少通用 `total/action/future` 聚合和 best-checkpoint selection。
4. collator 虽保留 `[B,T,C,H,W]` primary video，但 future index 没有按物理 target time 形成显式 batch contract。
5. 缺少 VAM2 schema/capability/cache identity、timeout/fallback 与 leakage tests。

## 1. Refactor Scope

### 1.1 Principles

- **Additive first**：新增顶层 `acrosswam2_framework.py` 和 `framework/acrosswam2/`；不修改 WAM1 数学逻辑。
- **One canonical boundary**：VLM family 只在 adapter 内不同；下游统一 `D=512`。
- **One-variable experiments**：`none/direct/residual` 由 config 切换，action core 和数据不变。
- **Same-horizon fairness**：E2D/E2R 使用完全相同的物理 target times、目标编码器、token 数、容量、优化配置与 action head。
- **No target leakage**：GT future/teacher output 只进入 loss target；`predict_action()` 的签名根本不接受这些字段。
- **Fail closed**：未知 schema、无效 mask、相机/时间混淆、stale provider response 均报错或显式 fallback，不静默接受。
- **Measurable deployment**：参数统计以 unique storage 为准，同时给出总参数/可训练参数/checkpoint bytes。

### 1.2 Deferred Work

- 第二 VLM family、VAM2 native DiT hidden probe、随机多未来、AMST、多步 MPC、1/2-step flow 蒸馏。
- 这些能力保留接口，不在 E0–E2 的代码路径中预先增加复杂 loss。

## 2. Target Directory Tree

```text
AcrossWAM2.0/
├── docs/
│   ├── user_requirements.md
│   ├── idea_report.md
│   ├── implementation.md
│   └── dev_log.md                              # Phase E 建立并持续更新
├── starVLA/
│   ├── config/training/
│   │   ├── acrosswam2_libero_common.yaml
│   │   ├── acrosswam2_libero_no_world.yaml
│   │   ├── acrosswam2_libero_direct.yaml
│   │   └── acrosswam2_libero_residual.yaml
│   ├── dataloader/
│   │   └── acrosswam2_train_collator.py
│   ├── model/framework/
│   │   ├── acrosswam2_framework.py              # registry-visible wrapper
│   │   ├── base_framework.py                    # extend checkpoint contract only
│   │   └── acrosswam2/
│   │       ├── __init__.py
│   │       ├── config.py
│   │       ├── types.py
│   │       ├── policy_context.py
│   │       ├── adapters/
│   │       │   ├── __init__.py
│   │       │   ├── base.py
│   │       │   └── qwen35.py
│   │       ├── targets.py
│   │       ├── residual_world.py
│   │       ├── fusion.py
│   │       ├── action_head.py
│   │       ├── vam2_provider.py
│   │       ├── backend.py
│   │       └── runner.py
│   └── training/
│       └── train_starvla.py                     # generic validation + best checkpoint
├── tests/acrosswam2/
│   ├── test_contracts.py
│   ├── test_policy_context.py
│   ├── test_future_targets.py
│   ├── test_world_modes.py
│   ├── test_leakage.py
│   ├── test_vam2_provider.py
│   └── test_checkpoint_resume.py
├── tools/acrosswam2/
│   ├── audit_dataset.py
│   ├── run_contract_smoke.py
│   ├── profile_model.py
│   ├── evaluate_offline.py
│   ├── evaluate_text_gates.py
│   └── render_world_samples.py
├── experiments/run_scripts/
│   ├── run_acrosswam2_libero_smoke.sh
│   ├── run_acrosswam2_libero_train.sh
│   └── run_acrosswam2_libero_ablation.sh
└── results/                                      # gitignored
    └── acrosswam2/{run_id}/...
```

## 3. File Responsibilities

| File | Responsibility | Input | Output | Caller |
|---|---|---|---|---|
| `acrosswam2_framework.py` | 注册 StarVLA framework，统一 train/infer/checkpoint API | cfg, train batch/examples | loss dict/actions | trainer/deployment |
| `config.py` | 解析并验证所有 WAM2 配置 | OmegaConf subtree | frozen dataclasses | framework |
| `types.py` | 定义 canonical typed contracts | tensors/metadata | dataclass instances | all WAM2 modules |
| `policy_context.py` | learned-query resampler 与 metadata embedding | native VLM tokens/masks | PolicyContext | family adapters |
| `adapters/base.py` | VLM family 抽象接口 | observations/instructions | PolicyContext | backend |
| `adapters/qwen35.py` | Qwen3.5 processor/model 封装 | tokenized batch | PolicyContext | backend |
| `targets.py` | frozen target encoder、时间索引、direct/residual target | temporal video | FutureTarget | backend/collator |
| `residual_world.py` | none/direct/residual 可切换的轻量 predictor | PolicyContext, target times | WorldPrediction | backend |
| `fusion.py` | gated world-action cross-attention | context, prediction | ActionCondition | backend |
| `action_head.py` | L1/4-step flow 的统一适配接口 | condition/state/action labels | action loss/prediction | backend |
| `vam2_provider.py` | VAM2 schema、mock、cache identity 与 fallback | request | response/status | backend/offline cache |
| `backend.py` | 完整数据流和 loss composition | canonical batch | standardized outputs | framework |
| `runner.py` | raw examples→batch→predict 与 aligned validation | examples/train batch | normalized actions/targets | framework/trainer |
| `acrosswam2_train_collator.py` | 复用当前 processor 逻辑并增加时距/帧 mask | raw dataset samples | AcrossWAM2TrainBatch | dataloader |
| `train_starvla.py` | 通用 validation 指标、best checkpoint、完整 resume | model/loaders/config | artifacts | launcher |
| `tests/acrosswam2/*.py` | shape、等价性、无泄漏、schema、resume 回归 | synthetic fixtures | pytest assertions | CI/manual |
| `tools/acrosswam2/audit_dataset.py` | 生成 FPS/horizon/split 数据审计 | dataset path | JSON report | preflight |
| `tools/acrosswam2/run_contract_smoke.py` | CPU/small-model E0 | config | smoke JSON | smoke launcher |
| `tools/acrosswam2/profile_model.py` | 参数/显存/延迟统计 | checkpoint/config | profile JSON | evaluation |
| `tools/acrosswam2/evaluate_offline.py` | action/world validation 与图像指标 | checkpoint/dataset | metrics JSONL/summary | evaluation |
| `tools/acrosswam2/evaluate_text_gates.py` | correct/shuffled/zero 成对门禁 | checkpoint/manifest | gate JSONL/summary | evaluation |
| `tools/acrosswam2/render_world_samples.py` | persistence/prediction/GT 视频网格 | sample bundle | MP4/PNG manifest | evaluation |

## 4. Canonical Data Contracts

### 4.1 `types.py`

**`PolicyContext` dataclass**

- Fields:
  - `tokens: Tensor` — `[B,N,512]`, float。
  - `valid_mask: Tensor` — `[B,N]`, bool，True 表示有效。
  - `language_mask: Tensor` — `[B,N]`, bool；不得与 `valid_mask` 冲突。
  - `camera_ids: Tensor` — `[B,N]`, int64；非视觉 token 用 `-1`。
  - `token_times_s: Tensor` — `[B,N]`, float32，相对当前 observation 的秒数。
  - `family: str`、`adapter_version: str`。
- `validate(self) -> None`：检查 rank、shape、dtype、有限值、mask 子集和固定宽度。
- `to(self, device: torch.device | str, dtype: torch.dtype | None = None) -> PolicyContext`：保持整数/bool metadata dtype，只转换 float tensor。

**`FutureTarget` dataclass**

- `tokens: Tensor` — `[B,K,Nw,512]`。
- `valid_mask: Tensor` — `[B,K,Nw]`。
- `target_times_s: Tensor` — `[B,K]`；严格大于 0 且单调。
- `current_anchor: Tensor` — `[B,K,Nw,512]`，由当前特征对齐复制/查询得到并 stop-gradient。
- `validate() -> None`：检查 K、Nw、D、时间及 mask。

**`WorldPrediction` dataclass**

- `future_tokens`、`residual_tokens`、`predicted_anchor`、`valid_mask`、`target_times_s`、`mode`。
- direct 模式的 `residual_tokens` 可由 `future-anchor` 计算；none 模式为 `None`，不得伪造零 target。

**`AcrossWAM2TrainBatch` TypedDict**

- 沿用当前 `pixel_values/input_ids/attention_mask`、vision metadata、`primary_video [B,T,C,H,W]`、state/masks、embodiment、action Hz、actions/mask。
- 新增 `video_valid_mask [B,T]`、`video_times_s [B,T]`、`camera_ids` 和保留的原始 `instructions: list[str]`。
- 原始 instruction 用于 text gate 与 VAM2 provider identity；tokenized prompt 只用于本地 VLM。

> 相机和时间不可复用同一维索引。首版 target encoder 只对 primary temporal stream 建 future target；wrist 作为当前观测条件，直到数据提供 wrist temporal stream 后再扩展。

## 5. Detailed Implementation

### 5.1 `config.py`

**`AcrossWAM2Config.from_omegaconf(cfg: Any) -> AcrossWAM2Config`**

1. 读取 `vlm/context/world/fusion/action/target/vam2/loss` 分组。
2. 填默认值：`context_dim=512`、`context_tokens=64`、`world_depth=4`、`world_mode=none|direct|residual`。
3. 验证部署预算、正 target times、dropout 范围和 action head 枚举。
4. residual/direct 的 world capacity 参数必须相同；E2W 通过独立 `capacity_match_target_params` 配置构造。
5. 计算 `config_fingerprint() -> str`，对排序后的语义配置做 SHA-256；输出到 checkpoint/provider cache。

`target` 分组必须显式记录 `encoder_name`、`checkpoint`、`encoder_dim`、`num_slots` 与 `max_time_error_s`。`synthetic_patch` 只允许 E0/non-formal smoke；formal direct/residual 必须使用可追溯的 pretrained target encoder。

首个 formal encoder 名称固定为 `openclip_convnext_large_d_320`。构造器使用本地 `open_clip_config.json` 与 `open_clip_pytorch_model.bin`，按 OpenCLIP `TimmModel` 的同规格参数直接创建 `convnext_large` visual trunk，并严格加载 `visual.trunk.*` 权重；这样不构造未使用的 text tower。adapter 的 `forward()` 必须返回最后卷积 feature map 的空间 tokens，禁止使用 global pooled CLIP embedding 复制成伪 slots。预处理固定为 checkpoint 中的 `image_size=320`、mean `[0.48145466, 0.4578275, 0.40821073]`、std `[0.26862954, 0.26130258, 0.27577711]`；数据输入的原始值域必须经测试确认后再归一化。若 native channel 不是 512，使用冻结的、seed 固定且写入 manifest/hash 的线性 projector；同一 projector 必须被 direct/residual 共用。

**`validate_experiment_contract(cfg: AcrossWAM2Config) -> None`**

- 若 E2D/E2R 的 registered comparison group 中 target times、world depth/width、action head 或 dataset manifest 不同则报错。
- `world_mode=none` 时强制 `future_loss_weight=0`。
- `vam2.enabled=true` 但无 provider schema/endpoint/cache manifest 时，仅允许 mock/smoke，不允许正式 run tag。

### 5.2 `policy_context.py`

**`LearnedQueryResampler(nn.Module)`**

- `__init__(input_dim: int, output_dim: int=512, num_queries: int=64, num_layers: int=2, num_heads: int=8, dropout: float=0.0, num_language_tokens: int=0)`。
- `forward(native_tokens: Tensor, native_mask: Tensor, token_type_ids: Tensor, camera_ids: Tensor, token_times_s: Tensor) -> PolicyContext`。
- 兼容逻辑（`num_language_tokens=0`）：native projection → metadata embedding → learned queries 对全部有效 token 做 cross-attention → FFN → LayerNorm；输出 query mask 与汇聚后的语言贡献 mask。
- 显式语言逻辑（`num_language_tokens>0`）：固定总 token 数不变，内容 queries 只读取非语言 token，语言 queries 只读取语言 token，拼成稳定的 canonical layout；首轮使用 56 content + 8 language。任何启用分支缺少有效 source token 时 fail closed。
- 所有 attention 使用 padding mask；全空视觉或语言输入明确报错。

**`build_metadata_embeddings(...) -> Tensor`**

- 将 camera、token type、clipped physical time 分别嵌入并相加；非视觉 camera id 使用专用 unknown slot。

> 首版 resampler 位于 VLM 后，只减少下游 FLOPs；profile 报告不得把它描述成降低 VLM 自身计算。

### 5.3 `adapters/base.py`

**`VLMFamilyAdapter(ABC, nn.Module)`**

- `encode_train(batch: AcrossWAM2TrainBatch) -> PolicyContext`。
- `encode_inference(examples: Sequence[AcrossWAM2InferExample]) -> PolicyContext`。
- `native_hidden_size() -> int`。
- `family_metadata() -> dict[str, str]`，至少包含 model path/revision、processor hash 和 adapter version。
- 抽象层不暴露 tokenizer special-token IDs 给核心模块。

### 5.4 `adapters/qwen35.py`

**`Qwen35PolicyAdapter(VLMFamilyAdapter)`**

- `__init__(model_path: str, context_cfg: ContextConfig, freeze_vision: bool, freeze_text: bool, gradient_checkpointing: bool)`。
- 复用/抽取当前 Qwen processor message 构造，但不要求旧 LAM 的 ACT/FLOW placeholder 数量。
- `encode_train(...)`：运行 Qwen3.5，提取指定层 hidden states 及有效视觉/语言 token mask，送入 `LearnedQueryResampler`。
- `encode_inference(...)`：与训练使用完全相同的 resize/chat/template 语义；不接受 future/action labels。
- `_extract_native_tokens(outputs, encoded_inputs) -> NativeTokenBatch`：集中处理 family-specific token 对齐，并用 unit test 固定。
- `set_trainable_policy(mode: str) -> None`：支持 frozen、adapter-only、last-k；记录实际 trainable parameter names。

### 5.5 `targets.py`

**`FrozenFutureTargetEncoder(nn.Module)`**

- `__init__(encoder_name: str, checkpoint: str, output_dim: int=512, num_slots: int=64, freeze: bool=True)`。
- `encode_frames(frames: Tensor, frame_mask: Tensor) -> tuple[Tensor, Tensor]`：输入 `[B,F,C,H,W]`，输出 `[B,F,Nw,512]` 与 `[B,F,Nw]`。
- `forward(primary_video: Tensor, video_times_s: Tensor, video_valid_mask: Tensor, target_times_s: Tensor) -> FutureTarget`。
- 根据每个 sample 的物理时间选择最近合法 frame；最大误差超过 `max_time_error_s` 时 mask，而不是偷偷换 horizon。
- 当前 anchor 与 future 使用同一 encoder/normalization；anchor alignment 对 direct/residual 一致且 stop-gradient。
- `OpenCLIPConvNeXtSpatialEncoder` 只封装视觉 trunk：输入 `[BF,3,H,W]`，内部确定性 resize/normalize，输出 `[BF,HW,C]`；不调用 text tower，不使用 stochastic augmentation。checkpoint 必须报告 SHA-256、视觉 missing/unexpected keys 与 native output shape，任何未解释的视觉权重不匹配都 fail closed。

**`select_future_frame_indices(video_times_s: Tensor, valid_mask: Tensor, target_times_s: Tensor, tolerance_s: float) -> tuple[Tensor, Tensor]`**

- 返回 `[B,K]` index 和 validity；单元测试覆盖不同 FPS、padding、轨迹尾部和非单调时间报错。

**`build_world_target(target: FutureTarget, mode: str) -> Tensor`**

- direct 返回 future tokens；residual 返回 `future-current_anchor`；不在此函数改变 loss scale 或 mask。

### 5.6 `residual_world.py`

**`PredictiveWorldStudent(nn.Module)`**

- `__init__(dim: int=512, depth: int=4, num_heads: int=8, ffn_ratio: float=4.0, num_world_tokens: int=64, max_targets: int=4, mode: str)`。
- `forward(context: PolicyContext, target_times_s: Tensor) -> WorldPrediction`。
- learned world/time queries 先做 self-attention，再对 PolicyContext 做 cross-attention；输出 `[B,K,Nw,512]`。
- 内部 `AnchorProjector` 仅从当前 `PolicyContext` 预测 `[B,Nw,512]` current anchor，再按 K 扩展；它不读取 GT future、GT action 或冻结 target encoder 输出。
- direct：world head 直接输出 future tokens；residual：`future = predicted_anchor + predicted_delta`。Direct 与 residual 均实例化相同规格 `AnchorProjector` 并接受相同 `L_anchor`，避免把额外参数或 current-feature supervision 只给 residual。
- 冻结 target encoder 仅在训练/validation 产生 `current_anchor` 监督；`predict_action()` 和部署图不实例化、不调用该教师。
- AcrossWAM2 framework 的 checkpoint `state_dict` 必须排除 `policy_backend.target_encoder.*`；resume/load 时先按配置从外部不可变资产重建教师，再把当前教师权重补入严格加载集合。optimizer 不含冻结教师参数，因此该省略不改变可训练状态恢复；checkpoint 同时记录外部权重/config/projector hash，hash 不一致时 fail closed。禁止每次 validation 保存约 1.4GB 的重复教师副本。
- `mode=none` 不实例化 transformer，以减少真实部署参数。

**`compute_future_loss(prediction: WorldPrediction, target: FutureTarget, loss_kind: str) -> dict[str, Tensor]`**

- 对 joint valid mask 计算 sum/count，返回 `future_loss_sum`、`future_loss_count`、`future_mse`、`future_cosine`。
- 同时用 `FutureTarget.current_anchor` 监督 `predicted_anchor`，返回 `anchor_loss_sum/count`；E2D/E2R 使用相同权重。
- DDP 聚合使用 numerator/denominator，禁止平均各 rank 平均值。
- direct/residual 用相同 reconstructed-future 空间报告主指标；可额外报告 residual-space debug metric。

### 5.7 `fusion.py`

**`GatedWorldFusion(nn.Module)`**

- `__init__(dim: int=512, num_heads: int=8, gate_init: float=-4.0, dropout: float=0.0)`。
- `forward(context: PolicyContext, world: WorldPrediction | None, gate_override: float | None=None) -> ActionCondition`。
- world 为 None 或 override=0 时，返回 context-only condition；override=0 必须绕过 cross-attention，避免数值噪声。
- 其余情况执行 world-to-context cross-attention，`output = base + sigmoid(gate) * delta`。
- `ActionCondition` 必须原样保留 `language_mask`，world fusion 不得擦除 canonical token 类型。
- 输出 gate mean/distribution 供日志使用，不把 gate 大小解释为置信度。

### 5.8 `action_head.py`

**`ActionExpertAdapter(nn.Module)`**

- `compute_loss(condition: ActionCondition, state: Tensor, state_mask: Tensor, actions: Tensor, actions_mask: Tensor, embodiment_id: Tensor, action_hz: Tensor) -> dict[str, Tensor]`。
- `predict(condition: ActionCondition, state: Tensor, state_mask: Tensor, embodiment_id: Tensor, action_hz: Tensor, generator: torch.Generator | None=None) -> Tensor`，返回 `[B,H,A]` normalized actions。

**`ParallelL1ActionExpert(ActionExpertAdapter)`**

- 2–4 层 lightweight transformer/MLP，一次输出 H×A。
- masked smooth-L1/L1；E1 smoke 默认使用此头。
- E2W 只扩展此 action head，使部署期可达参数与 E2R 接近（目标误差 ≤1%）。首个冻结配置为 depth=9、FFN dim=1885，action head `36,688,997` 参数；匹配目标是 E2R 的 action+world=`36,690,464`，相对误差约 `0.004%`。fusion 在两臂共有，不重复纳入目标；训练期 OpenCLIP 不计部署参数。
- `ActionConfig` 新增 `ffn_ratio`、`capacity_match_target_params`、`capacity_match_tolerance`。普通 E1/E2D/E2R 的 `ffn_ratio=4.0` 保持原数值路径；仅 E2W 设置 `ffn_ratio=1885/512` 与 target。backend 构造后必须重新计数，超出 tolerance 立即报错，不能只相信手工表格。
- 可选 `language_fusion=film`：对 `language_mask` 指定的 canonical slots 做 masked pooling，以 scale/shift 调制 action queries；该逻辑位于 family-neutral action head，不依赖 Qwen token ID，方便后续 AcrossVAM2/VLM adapter 直接复用。

**`FourStepFlowActionExpert(ActionExpertAdapter)`**

- 包装当前 GR00T flow head，但 condition input 固定 512，不读 VLM native width。
- 训练 time/noise schedule、inference steps=4、seed/generator 明确入 config。
- 对 E1-F/E2D/E2R 复用同一实现和 schedule。

### 5.9 `vam2_provider.py`

**`VAM2Request` / `VAM2Response` dataclass**

- Request 字段遵循 `docs/user_requirements.md` §5；`validate()` 检查 schema、camera/time/role 和 target times。
- Response 的 `representation_kind` 枚举：`clean_future_rgb|shared_encoder_tokens|vae_latent|dit_hidden|velocity`；不同 kind 不允许进入错误 adapter。

**`VAM2Provider(Protocol)`**

- `capabilities() -> VAM2Capabilities`。
- `predict(request: VAM2Request, timeout_s: float) -> VAM2Response`。
- `reset(session_id: str) -> None`。

**`build_cache_key(request: VAM2Request, capabilities: VAM2Capabilities) -> str`**

- hash 包含 episode/time/context bytes hash/instruction/teacher weights/sampler/target times/schema，不包含不稳定 Python repr。

**`MockVAM2Provider`**

- 只用于 contract、stale/timeout/partial tests；response metadata 必须标记 `mock=true`，正式结果汇总器拒绝将其计入 E3。

### 5.10 `backend.py`

**`AcrossWAM2Backend(nn.Module)`**

- `__init__(cfg: AcrossWAM2Config)`：构造 adapter、target encoder、可选 world、fusion、action expert、可选 provider；打印分模块参数预算。
- `forward(batch: AcrossWAM2TrainBatch) -> dict[str, Tensor]`：
  1. adapter 编码当前观测与指令；
  2. `world_mode!=none` 时，从 temporal primary video 构建 future target；
  3. world student 仅由 current context 预测；
  4. fusion 生成 action condition；
  5. action head 计算 masked loss；
  6. 按配置组合 loss，返回 standardized sums/counts 和标量。
- 必须返回：`total_loss`、`action_loss`、`action_loss_sum/count`；world 开启时增加 `future_loss`、`future_loss_sum/count`、`future_cosine`、`world_gate_mean`。
- `predict_actions(examples, generator=None) -> Tensor`：不接受 GT future/actions；VAM2 在线模式未显式启用时只用 student。
- `parameter_report() -> dict[str, int]`：total/trainable/unique-storage 及分模块统计。

**Loss composition**

- `total_loss = action_loss + λ_gt*future_loss + λ_anchor*anchor_loss + λ_vam*teacher_loss + λ_gate*gate_reg`。
- 所有 λ 和启用状态写入 run manifest；无对应分支时 loss 必须为未注册/None，而不是有梯度的伪零。
- `λ_anchor`、AnchorProjector 结构和 current-anchor target 在 E2D/E2R 中必须一致；冻结 target encoder 不计入部署参数，但训练资源单列。

### 5.11 `runner.py`

**`AcrossWAM2Runner`**

- `train_step(batch: AcrossWAM2TrainBatch) -> dict[str, Tensor]`：薄封装 backend forward。
- `predict_action(examples: Sequence[AcrossWAM2InferExample], generator=None) -> dict[str, np.ndarray]`：batch builder → backend → CPU float32 actions。
- `infer_step_with_aligned_targets_from_train_batch(batch) -> tuple[Tensor, Tensor, Tensor]`：返回 prediction、actions、mask，供 trainer 计算通用 val action metric。
- `build_text_gate_examples(examples, mode: Literal['correct','shuffled','zero'], permutation: Tensor | None) -> Sequence[...]`：保持 observation 和 episode identity 不变，只替换文本。

### 5.12 `acrosswam2_framework.py`

**`AcrossWAM2(baseframework)`**

- 使用当前 registry decorator，文件放在 framework 顶层以确保 auto-import 可见。
- `forward(examples) -> dict[str, Tensor]`：接受 collated batch，调用 runner；不保留 LaWAM-only alias。
- `predict_action(examples) -> dict[str, np.ndarray]`：返回 `normalized_actions`，兼容现有 deployment server。
- 暴露 `policy_backend`、`policy_runner`、`policy_action_head`，保持 trainer validation hook 兼容。
- `allowed_checkpoint_prefixes() -> tuple[str,...]`：仅列 WAM2 已实例化模块；strict load 对 missing/unexpected keys 默认失败。

### 5.13 `acrosswam2_train_collator.py`

**`AcrossWAM2TrainCollator`**

- 基于 `LatentWorldTrainCollator` 的图像 processor、shared augmentation、action/state align 工具组合实现，不通过继承偷偷保留 ACT/FLOW placeholder 假设。
- `__call__(features: Sequence[RawSample]) -> AcrossWAM2TrainBatch`：
  1. 验证 `[V,T,C,H,W]`；显式选择 primary temporal view，保留当前 wrist views；
  2. 只在 train mode 以 `lang_dropout_prob` 替换 instruction；
  3. 构造原始 instruction 列表和 Qwen inputs；
  4. 优先读取 sample 的显式 frame timestamps；若当前 loader 只暴露确定性 `video_delta_indices`，则由 dataset 的 `sec_chunk` 与实际采样位置构造 `video_times_s`，并保存 valid mask；
  5. 对 action/state 进行现有 dimension/time mask 对齐；
  6. 返回 typed batch。
- `train()` / `eval()` 控制 augmentation/dropout；验证时必须调用 `eval()`。

> 数据审计若发现数据只保存 action Hz 而无视频 FPS，先从 metadata 或 loader 已冻结的 `video_delta_indices/sec_chunk` 恢复并写 manifest；不得未经证据默认视频 FPS 与 action Hz 相等。

### 5.14 `train_starvla.py`

保留当前 Accelerate/DeepSpeed 主循环，做以下最小通用化修改：

**`_accumulate_model_metrics(output: Mapping[str, Any], accumulators: dict[str, MetricAccumulator]) -> None`**

- 识别 `*_sum/*_count`；不再硬编码 `loss_perceptual/loss_distill`。
- DDP 结束后 all-reduce numerator 和 denominator。

**`eval_action_model(step_metrics: dict | None=None) -> dict[str,float]`**

- 保留 aligned action inference；增加 backend forward 的通用 metric 聚合。
- validation collator 切 eval，结束后无论异常与否恢复 train/eval mode。
- 输出 `val/action_mse`、`val/action_l1`、可选 `val/future_mse/cosine`。

**`_is_better_checkpoint(metrics: Mapping[str,float]) -> bool`**

- config：`selection_metric='val/action_mse'`、`selection_mode='min'`、`min_delta=0`。
- tie-breaker 为注册好的 `val/future_mse`；缺失时不报错但记录原因。

**`_save_checkpoint(kind: Literal['periodic','best','final']) -> Path`**

- 保存模型权重、Accelerator state、optimizer/scheduler/scaler、completed_steps、best metric、RNG、sampler epoch、resolved config 与 run manifest。
- 先写临时目录，`fsync` 后原子 rename；写 `checkpoint_complete.json` 后才允许 resume。
- `best/` 使用实际目录或原子更新的相对 symlink；同时写 `best_checkpoint.json`。

**`_resume_checkpoint(path: str) -> None`**

- 校验 complete marker、config fingerprint、dataset manifest、world mode 和 shape-critical fields。
- 恢复 Accelerator state/RNG/sampler/global step；不兼容时 fail closed，除非显式 `weights_only=true`，且 run id 标记为新实验。

> test success 不进入 `_is_better_checkpoint`。周期 checkpoint 用于容灾，best checkpoint 用于离线/闭环正式评估。

### 5.15 `base_framework.py`

- 不扩大 LaWAM 的宽松 prefix 白名单。
- 增加 framework-specific `allowed_checkpoint_prefixes()` hook；默认沿用严格规则。
- `_validate_checkpoint_keys(state_dict, strict_contract=True)` 对 WAM2 missing/unexpected/shape mismatch 分别报告；仅允许配置中声明的 frozen optional branch 缺失。

## 6. Data Preparation

### 6.1 Audit Before Training

`tools/acrosswam2/audit_dataset.py`：

- CLI：`--dataset-root --output --target-times 0.2 0.4 --split-manifest`。
- 检查 episode 数、帧数、video FPS、action Hz、action horizon、相机数、state/action dims、future coverage、NaN/constant channels。
- 输出 `results/data_audit/libero_audit_<hash>.json`，包含数据根目录、样本 manifest hash、可用 future 比例和建议 tolerance。

### 6.2 Split Policy

- 使用 episode-level deterministic manifest：`train_episode_ids`、`val_episode_ids`、`test由官方评测环境定义`。
- manifest hash 写入所有 checkpoint；不同 hash 的 run 不进入同一公平 comparison group。
- 数据不复制到新仓库；launcher 接收 `DATA_ROOT`，默认指向旧仓库只读路径。

### 6.3 Tensor Flow

```text
LeRobot trajectory / raw sample
  → [V,T,C,H,W] primary videos + current wrist views + instruction/state/action
  → AcrossWAM2TrainCollator
      VLM input: current images + instruction
      target input: primary temporal video + physical timestamps
      labels: normalized action chunk + masks
  → Qwen35PolicyAdapter
      native tokens → [B,64,512] PolicyContext
  → PredictiveWorldStudent (optional)
      [B,K,64,512] predicted future
  → GatedWorldFusion
      [B,N_action_condition,512]
  → ActionExpert
      [B,H,A] normalized action chunk
```

## 7. Configuration Plan

### 7.1 `acrosswam2_libero_common.yaml`

集中包含：绝对 model/data path、split manifest、image transform、context D/N、target times、action horizon/dim、state dim、optimizer、effective batch、eval interval/batches、selection metric、checkpoint interval、seed、4-GPU launcher、logging 与 result schema version。

### 7.2 Variant Overrides

- `no_world.yaml`：`world.mode=none`、`loss.future_weight=0`。
- `explicit_language.yaml`：在 no-world 基线上只启用 56+8 canonical layout 与 action-query FiLM，用固定文本门禁决定是否保留。
- `direct.yaml`：`world.mode=direct`，其余继承 common。
- `residual.yaml`：只覆盖 `world.mode=residual`。
- E2W 必须显式设置 `action.capacity_match_target_params=36690464` 与 `capacity_match_tolerance=0.01`，不得修改 common 中其他训练超参。

启动时保存 fully resolved YAML；脚本拒绝未展开的缺失环境变量。

## 8. Tests and Validation Gates

### 8.1 Unit/Contract Tests

- `test_contracts.py`：错误 rank/dtype/mask/time 必须失败。
- `test_policy_context.py`：不同 native width 映射到同一 `[B,64,512]`；padding 不影响有效输出。
- `test_future_targets.py`：20Hz/10Hz target index、尾部 mask、camera/time 分离。
- `test_world_modes.py`：direct/residual shape；gate=0/no-world 等价；相同 prediction 重构指标一致。
- `test_leakage.py`：固定 inference input，更改 batch GT future/action 后 `predict_action` 不变；训练 loss target 相应变化。
- `test_vam2_provider.py`：schema、cache key、instruction/context change、timeout/stale/partial fallback。
- `test_checkpoint_resume.py`：连续 N+1 step 与 N step save/resume 后一步的权重、optimizer/global step 在确定性容差内一致。

### 8.2 Smoke Gates

1. CPU synthetic forward。
2. 单 GPU 2 batch forward/backward。
3. 单 GPU 200-step tiny split，无 NaN/OOM。
4. 4 GPU DDP 200-step，记录吞吐/显存并完成 resume。

#### G2 resume+1 实验合同（2026-09-13）

- E2D/E2R/E2W 均从各自完整的 `checkpoints/steps_200` 恢复，不从仅含模型权重的导出目录恢复；启动前必须存在 `checkpoint_complete.json`、`trainer_state.json`、model、optimizer、scheduler/custom state 和四个 rank RNG 文件。
- 恢复运行只增加到 optimizer step 201，使用独立 `LAWAM_RUN_TIMESTAMP` 输出目录，禁止覆盖源 checkpoint；保持原模型、数据、seed、effective batch 和 warmup 设置，仅将 `max_train_steps/eval_interval/save_interval` 改为 201，并把 `eval_batches` 缩为 1 以进行工程门禁。
- 通过标准：日志明确显示从 step 200 恢复、实际完成 step 201、产生 complete periodic/final checkpoint，且无 missing/unexpected key、NaN、OOM 或 DDP 错误。OpenCLIP 教师必须按配置重建而不是从 checkpoint 重复存储。
- Accelerate 的 safetensors loader 会在 DDP wrapper 层自行执行 key 检查，不能依赖 framework 覆写的 `load_state_dict` 自动补教师。trainer 因此在 `Accelerator.load_state` 前注册一次性 load pre-hook：仅当 checkpoint 明确省略了全部允许缺失前缀时，直接对 unwrapped framework 做 strict compact load，并从 Accelerate 默认 model load 列表移除该模型；optimizer、scheduler、sampler/RNG 与 custom state 仍由 Accelerate 原路径恢复。任何非允许缺失或 unexpected key 必须 fail closed。
- safetensors 会合法地只保存 tied tensors 的一个别名（例如 Qwen input embedding 与 `lm_head.weight`）。compact key audit 只允许从当前模型中证明为同 storage/offset/shape/stride/dtype 且 checkpoint 中已有对应键的 alias 缺失，并在 strict load 前把该 alias 指向已保存张量；除此之外的 deployable key 缺失仍立即失败。

#### Formal E2 dataset/run freeze（2026-09-13）

- 数据 manifest 固定 `libero_merged_no_noops_20hz` 的全部 meta/data/video 文件相对路径、bytes、SHA-256，以及每个 episode 的 ID、规范化任务、长度、全局 frame range、train/validation 身份；split 算法固定 `task_stratified_sha256_v1`、ratio=0.01、seed=2026。manifest 自身采用排除 `manifest_sha256` 字段后的 canonical JSON hash。
- `formal_run=true` 时配置解析即要求 manifest 路径存在、schema 正确且自校验 hash 一致；null、缺文件或内容漂移均在构建模型前拒绝启动。
- Formal E2D/E2R/E2W 使用独立 YAML：`formal_run=true`、seed=0、2,000 optimizer steps、200 warmup、每250步20个 validation batches、每500步周期保存，selection 仍仅为 `val/action_mse`。三臂 comparison group、dataset manifest、OpenCLIP target、effective batch、optimizer 和 cadence 完全一致。
- smoke checkpoint 只用于工程门禁，不作为 formal 初始化；三臂均从相同 pretrained Qwen 资产和 seed=0 scratch 初始化，以免 200-step 结果泄入正式比较。

#### Feature-world offline evaluator（2026-09-13）

- 对固定 task-stratified validation sample IDs，同时计算预测 future feature 与 GT 的 masked MSE/cosine、current-feature persistence 与 GT 的同口径指标，并按 0.2s/0.4s horizon 分解；报告 `relative_mse_gain_vs_persistence`，不得只报模型绝对误差。
- 固定样例输出为明确标注的 OpenCLIP feature-norm 三联图（current persistence / predicted future / GT future），只用于排查时空对齐。由于冻结 OpenCLIP feature 无可逆像素 decoder，PSNR/SSIM/LPIPS 与采样视频在该支路必须记录为 `not_applicable` 及原因，禁止把 feature 可视化伪称生成视频；待 VAM2/VAE provider 接入后再启用像素指标。
5. 只有以上通过才启动 LIBERO 全量 E1。

## 9. Evaluation Tools

### 9.1 Offline Metrics

`evaluate_offline.py` 精确输出 masked action MSE/L1、future feature MSE/cosine、persistence 与 prediction 的 PSNR/SSIM/LPIPS。图像值域统一 `[0,1]`；PSNR 单位 dB，SSIM `[0,1]`，LPIPS 非负且越低越好。

### 9.2 Text Gates

`evaluate_text_gates.py` 使用同一 manifest 和 seed 生成三臂：

- `correct`：原始 instruction。
- `shuffled`：batch/episode 内预生成、无自匹配 permutation。
- `zero`：固定 unconditional/default instruction；不是空 token 导致 tokenizer 异常。

G1 使用 schema `acrosswam2-text-gate/2.0`，实现约束如下：

- dataset split 由 `val_split_strategy=task_stratified`、`val_tail_ratio` 与 `val_split_seed` 唯一确定；精确任务内以 SHA-256 稳定排序，至少保留 1 个 episode，同时保证每个任务仍有训练 episode。
- evaluator 先扫描 validation 的轻量 sample identity，不解码视频；按规范化 task、episode、step 建立候选池，再以 round-robin 方式分层选择固定 manifest。
- `shuffled` 对每个 permutation seed 构造约束匹配：source index 不等于 target index、规范化指令不同、语义相似度不超过阈值；构造失败即 fail closed。
- 模型推理按小 batch 执行，保存逐样本有效 action 值上的 MSE/L1，避免 128 样本一次性加载导致 OOM。
- 输出 checkpoint/config/data/split hash、sample identity、三组 permutation、每 task 指标、micro 指标和 task-cluster bootstrap 95% CI；门禁默认要求有效样本 `>=128`、语义 family `>=8`，且 correct MSE 小于 shuffled 和 zero。

每条记录保留 observation/episode/action seed identity，输出三臂 action distance；闭环 bridge 复用相同 manifest 记录 task success。schema v1 结果只作为历史工程记录，不与 v2 新 split 数值直接比较。

**G1 hard-negative correction contract**：仅 training collator 在显式启用时生成 `negative_input_ids`、`negative_attention_mask`、`negative_instructions` 和 `language_rank_mask`；图像、state、action、episode identity 与 correct 分支完全相同。负文本来自同一 local batch 的不同规范化任务，不能构造时 mask=false；text-dropout 行同样 mask=false。backend 对 correct/negative 两个 context 复用同一 action expert，以逐样本 masked action MSE 计算 margin ranking。配置字段为 `datasets.vla_data.lang_hard_negative`、`loss.language_rank_weight`、`loss.language_rank_margin`；weight=0 时不得产生第二次 VLM forward，保证旧 E1/E2 路径数值与成本不变。首轮只支持 deterministic L1 head，避免把 flow sampling noise 混入 ranking。

### 9.3 Video Samples

`render_world_samples.py` 固定 sample IDs，输出 current、persistence、prediction、GT，帧上标注 episode、target seconds 和 model hash。若 feature predictor 无 RGB decoder，只输出 nearest/probe visualization，并明确标记为 feature visualization，不伪称生成视频质量。

## 10. Results Format

```text
results/acrosswam2/{run_id}/
├── resolved_config.yaml
├── run_manifest.json
├── train_metrics.jsonl
├── val_metrics.jsonl
├── checkpoints/
│   ├── steps_{N}/...
│   ├── best/...
│   └── best_checkpoint.json
├── offline/
│   ├── per_sample.jsonl
│   └── summary.json
├── text_gates/
│   ├── per_episode.jsonl
│   └── summary.json
├── closed_loop/
│   ├── per_episode.jsonl
│   └── summary.json
├── profiles/model_profile.json
└── samples/{sample_id}.mp4
```

### 10.1 `run_manifest.json`

- `schema_version`、run/comparison group/experiment ID。
- Git commit、dirty diff hash、source manifest hash、environment lock hash。
- dataset/split/model/teacher/provider/config hashes。
- GPU IDs/type/count、seed、start/end time、resume ancestry。

### 10.2 Metric Records

- JSONL 每行：`step`、`epoch_fraction`、`split`、metric numerators/denominators/value、wall time、lr、throughput、peak memory。
- `closed_loop/per_episode.jsonl`：suite/task/episode seed、instruction arm、success、steps、failure category、checkpoint hash。
- `summary.json`：macro/micro mean、per-task、per-seed、95% CI、paired delta、统计方法和 excluded samples。

### 10.3 `model_profile.json`

- total/trainable/unique-storage params、parameter bytes、checkpoint bytes。
- 各模块参数；frozen 仍计入 total/deployment。
- batch=1 固定输入下 warm-up 次数、重复次数、p50/p95 latency、peak allocated/reserved memory、effective Hz。

## 11. Implementation Order

| Step | Deliverable | Test/exit condition |
|---:|---|---|
| 0 | source/environment/data manifest | hashes complete; 4 GPU IDs pending may remain blocked |
| 1 | config + types | contract unit tests pass |
| 2 | collator + future time selection | dataset audit and target-index tests pass |
| 3 | Qwen35 adapter + PolicyContext | CPU/mock and single-GPU shape smoke pass |
| 4 | L1 no-world backend/framework | E1 200-step smoke and action overfit pass |
| 5 | generic validation/best checkpoint/resume | deterministic resume regression passes |
| 6 | direct/residual world + fusion | gate=0, fairness, leakage tests pass |
| 7 | offline/text/video evaluators | fixed tiny fixtures produce schema-valid outputs |
| 8 | 4-GPU E1 then E2D/E2R/E2W | pre-registered configs and manifests frozen |
| 9 | VAM2 provider mock | contract/fallback tests pass |
| 10 | real VAM2 E3 | real checkpoint golden sample and identity audit pass |

> 不允许为了赶进度跳过 E1：如果小型 action core 尚未学会控制，加入 world/VAM2 会让失败无法归因。

## 12. Coding Preflight Checklist

| Item | Status on 2026-09-10 | Required action |
|---|---|---|
| PyTorch/StarVLA choice | confirmed | reuse current repository infrastructure |
| User constraints | recorded | `docs/user_requirements.md` |
| Experiment design | prepared | `docs/idea_report.md` |
| Qwen3.5-0.8B weights | available | load smoke in host CUDA environment |
| Python env | candidate available | verify transformers/CUDA/deepspeed compatibility |
| LIBERO data | available in old repo | generate read-only path + split manifest |
| 4×A800 IDs | blocked: all 8 currently occupied | obtain four free assigned IDs before GPU launch |
| VAM2 real provider | unavailable/unverified | E3 remains blocked; implement protocol/mock only |
| Updated StarVLA revision | snapshot lacks Git metadata | record file manifest or pin upstream commit |
| Current dirty files | architecture figures/scripts only | preserve; do not mix into model commit accidentally |

## 13. Design Validation

校验时间：2026-09-10。静态检查脚本读取 `docs/user_requirements.md`、`docs/idea_report.md` 与本文件并执行断言。

| Check | Result | Evidence |
|---|---|---|
| Experimental coverage | **PASS** | E0/E1/E2D/E2R/E2W/E3 均同时出现在需求、实验设计和实现方案；correct/shuffled/zero、persistence、PSNR、SSIM、LPIPS、validation selection 与 resume 均有落点 |
| Logical and shape consistency | **PASS** | canonical shapes `[B,N,512]`、`[B,K,Nw,512]`、`[B,T,C,H,W]`、`[B,H,A]` 闭合；明确 inference leakage guard、gate=0 等价和 camera/time 分离 |
| Implementation completeness | **PASS** | 16 个核心/改写文件均有职责和函数级说明；Data Preparation、Results Format、Implementation Order、Coding Preflight 均完整 |

### 13.1 Remaining External Blocks

- 设计校验通过不代表 GPU smoke 已通过。当前分配的四张空闲 A800 ID 尚未确定，不能启动训练。
- 真实 VAM2 provider/checkpoint 尚未在本地验证，因此 E3 只能保留协议和 mock，不能产生模型效果结论。
- 进入编码阶段前需要用户确认本实现方案；确认后按 §11 Step 0–4 完成 E0 与 E1 smoke。
# G3 LIBERO closed-loop bring-up contract (2026-09-13)

Before formal closed-loop evaluation, AcrossWAM2 must pass a deployment-only interface gate:

1. Load a compact `final_model/pytorch_model.pt` without materializing or moving the training-only OpenCLIP target encoder.
2. Read AcrossWAM2 action horizon from `framework.acrosswam2.action.horizon`; legacy frameworks continue using their existing config paths.
3. Accept the existing LIBERO request schema (`primary_image`, optional `wrist_image`, normalized `state`, `lang`, `embodiment_id`, `action_hz`) and return finite `[B, 50, 32]` normalized actions.
4. Client-side unnormalization uses the frozen `franka` dataset statistics and truncates the 32-D universal action vector to the 7-D LIBERO control space.
5. Run one task / one episode first. Only after server load, request/response, action-shape, reset/cache, simulator stepping, and result persistence pass may the paired screen start.
6. Closed-loop comparisons must use the same suite/task/initial-state seed, trial count, action chunk execution length, and simulator settings. Existing jobs are never terminated; evaluation uses only approved GPU IDs 0–3 once the selected GPU has sufficient free memory.

The one-episode gate is an engineering check and must not be reported as success-rate evidence. G3 requires paired E1/E2D/E2R/E2W outcomes, then non-saturated expansion and multiple training seeds.

Checkpoint configuration identity is part of the same gate. `config.yaml` and `config.json` are immutable full merged snapshots; access-tracker diagnostics must be written to `accessed_config.yaml` and may never overwrite the reload source. The deployment loader prefers the immutable JSON snapshot and falls back to YAML only for legacy runs. This rule is required because an action-only access trace can omit the complete `framework.acrosswam2` section while the model weights still contain world-module tensors.

The first paired screen is pre-registered as `libero_spatial`, tasks 0–1, episodes 0–4, simulator seed 0, one serial worker per arm, and an execution chunk of 8 actions. E1/E2D/E2R/E2W run concurrently on physical GPUs 0/1/2/3 with identical settings and distinct ports. This 10-episode-per-arm screen is diagnostic: it tests pairing and saturation and cannot satisfy G3. If all arms are at 0% or 100%, the next setting must be changed identically for every arm and recorded as a protocol screen rather than selected as a favorable result.

## Seed-0 world-use causal audit (2026-09-14)

Because E2D/E2R can reduce offline action MSE without actually using predicted future tokens, Day-12 causal evaluation is frozen to five inference arms on the same 128 stratified validation samples: `default`, `gate_zero`, `future_zero`, `future_batch_shuffle`, and `future_time_swap`. All arms reuse identical context, state, masks, action target, checkpoint, batch order, and deterministic L1 action head. `gate_zero` invokes the exact fusion bypass; the other arms alter only `WorldPrediction.future_tokens` immediately before fusion. The report must include action MSE/L1 and prediction MSE versus the default arm. A negligible prediction delta means the world path is not causally active even if world reconstruction loss decreases.

For closed-loop confirmation, `ACROSSWAM2_WORLD_GATE_OVERRIDE=0` is the only allowed runtime intervention. It is validated in the production server and never changes training. The override must be written into server metadata/logs and applied to both Direct and Residual under the same episode protocol if used for a claim.

## E1 mature-control recovery contract (2026-09-14)

The 2,000-step E1/E2 screen is reclassified as a **mechanism screen**, not a mature policy comparison. Its 1--2% `libero_spatial` success is near the task floor and is not comparable to the historical compact WAM1 recipe, which used 25,000 optimizer steps, effective batch 128, and full Qwen3.5 backbone fine-tuning. Adding more world-model variants before the action core learns control would violate the implementation order in Section 11.

The next formal run is therefore `E1-MATURE-S0`, with the following frozen contract:

1. no world branch, no future target, deterministic L1 action head, canonical `PolicyContext=[B,64,512]`, action horizon 50;
2. frozen task-stratified dataset manifest `manifests/libero_task_stratified_seed2026.json`, held-out validation, text-conditioning dropout 0.1 on train only;
3. seed 0, 4-GPU DDP, per-device batch 32 (effective batch 128), 25,000 optimizer steps, 1,500-step warm-up, full Qwen3.5-0.8B fine-tuning;
4. validation every 500 steps and checkpoint selection only by minimum `val/action_mse`; periodic complete checkpoints every 2,500 steps support strict resume;
5. a batch-32 steady-state throughput GPU probe must pass before the formal launch; resource admission requires sufficient free memory on GPUs 0--3 but does **not** require zero utilization or exclusive idleness, and no foreign process may be terminated.

The first batch-32 observation (`86.79s`) mixed one-time kernel/compiler initialization with training and was not a valid steady-state projection. A dedicated three-step probe separated the costs: step 1 was `21.67s` data + `25.92s` model, while steps 2--3 were `6.54--7.48s` data + `0.73--0.75s` model with zero data workers. The formal run therefore restores effective batch 128 and uses four workers per rank to prefetch decoding. Its actual DDP steady-state throughput and ETA must be recorded after launch; if data loading remains the bottleneck, only loader/prefetch tuning that preserves sample identity is permitted.

`E1-MATURE-S0` is a control-maturity localization run, not a residual ablation. If it fails to leave the closed-loop floor, the next action is to audit action representation, normalization, execution horizon/chunking, and L1-vs-flow capacity. If it succeeds, E2D/E2R/E2W must be retrained under the same mature data exposure and backbone policy before any structural comparison. The 2,000-step results remain preserved as negative/diagnostic evidence and are never overwritten.

### Best-checkpoint deployment handoff

The trainer's `final_model/pytorch_model.pt` contains the last training step and must not be used merely because it is convenient. Post-training deployment and closed-loop evaluation must follow `checkpoints/best_checkpoint.json`, verify that the referenced directory is inside the same run and has `checkpoint_complete.json`, then convert its `model.safetensors` into a standalone PyTorch deploy package. The package copies the immutable `config.json/config.yaml` and `dataset_statistics.json`, records source and output SHA-256 plus the validation selection metric/step, and is idempotent only when the source identity matches. A stale package, path traversal, incomplete checkpoint, or missing immutable metadata fails closed.

The canonical E1 mature postflight order is: best-pointer export -> inference-only deployment smoke -> 128-sample correct/shuffled/zero text gate -> one-episode LIBERO engineering gate -> frozen paired/closed-loop screen. Neither `final_model` nor test success may replace validation-based checkpoint selection.

## Second-backbone compatibility contract (2026-09-14)

The first additional local asset is `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/qwen3_weights` (`Qwen3VLForConditionalGeneration`, native text width 2048). It is a materially different model/processor architecture from the Qwen3.5-0.8B primary backbone, but remains in the Qwen lineage. Passing it therefore demonstrates multi-architecture adapter execution, not vendor-diverse or universally cross-VLM performance; a non-Qwen family is still required before making the stronger claim.

Implementation is constrained as follows:

1. Add `Qwen3VLPolicyAdapter` under `framework/acrosswam2/adapters/`. Processor construction, special token IDs, vision metadata, hidden extraction and trainability rules remain entirely inside the family adapter.
2. Replace the backend's Qwen3.5-only branch with an adapter factory/registry. `backend.py`, world student, fusion and action expert must not contain Qwen3-VL token IDs, native widths or processor branches.
3. Both adapters emit exactly the configured canonical `PolicyContext`, normally 56 content plus 8 language slots at width 512. Qwen3-VL image-placeholder runs are mapped to per-example camera IDs from the canonical batch; run-count mismatch fails closed rather than silently collapsing all cameras.
4. Qwen3-VL training forward accepts only the canonical batch plus its adapter-owned `image_grid_thw`; inference uses the same chat-template path. Future frames, actions and labels never enter the VLM backbone.
5. C0 requires local-only config/processor/model resolution plus a capability manifest. C1 requires canonical shape/mask/dtype checks, real processor preprocessing, forward/backward, freeze policy and save/load conformance. C2 requires a real LIBERO 2-step, 200-step and resume+1 run with checkpoint round-trip; mock-module tests alone never satisfy C1/C2.
6. Asset identity records config, processor and checkpoint hashes. The current 4.25 GB weight may be hashed with low-I/O priority while E1 trains, but real GPU loading waits only for the adapter's safe free-memory threshold, not complete device idleness.

The C2 smoke configuration is frozen as `QWEN3VL-C2-S0`: no world branch, 56/8 explicit language context, family-neutral FiLM L1 action head, strict task-stratified LIBERO split, adapter-only VLM policy, per-device batch 4 on GPUs 0--3, 200 optimizer steps, validation every 50 steps and complete saves at 100/200. A single-GPU two-step preflight must complete first. Resume validation starts from the complete step-200 checkpoint and executes exactly one additional optimizer step in a distinct run directory. This is an execution/convergence gate, not a performance comparison with the 25k mature primary backbone.

## Mature formal training on GPU 5/6/7 (2026-09-17)

Latest user allocation supersedes GPU0–3. E1-MATURE finished 25,000 updates and its validation-best checkpoint (step11000, MSE0.0248466) passed spatial100-episode screening at100/100. This proves control maturity only on that screen, not full LIBERO superiority.

Start a new three-card comparison group: per-device batch32, world size3, effective batch96, full Qwen3.5 fine-tuning, seed0, 25k updates, warmup1500, strict unchanged dataset manifest, validation500 and saves2500. E2R/E2D keep the prior OpenCLIP teacher/time/slot/loss contract; E2W keeps the audited capacity match; E1 is rerun with batch96. None resumes a four-card run. Old batch128 E1 is reference evidence only.

Launcher `run_e2_mature_gpu567.sh` runs a200-step full-recipe three-card resource/gradient preflight, then automatically trains E2R → E2D → E2W → matching E1. It requires each assigned card to have≥36GiB free, never zero-utilization; it uses aqueue lock, per-arm logs/status and resumes only complete checkpoints from the same three-card run. The no-world reference uses the same OpenCLIP target config without materializing ateacher, so the only differences are the registered world/capacity/loss ablations. Stop on first failed phase; do not quietly reduce batch or change any arm alone.

## Mature GPU567 validation-best postflight contract (2026-09-20)

The completed three-card comparison must never evaluate `final_model` merely because it is convenient. E1/E2D/E2R/E2W are exported independently from each run's immutable `checkpoints/best_checkpoint.json`; every export records the source and output SHA-256, selected step and `val/action_mse`. The four deployment packages are the only checkpoints accepted by the mature closed-loop launcher.

Before closed-loop rollout, E2D and E2R run the same 128-sample, 17-family held-out feature-world and causal-gate audits. The feature audit compares each horizon against current-feature persistence and reports cosine/MSE. OpenCLIP has no deterministic pixel decoder, so PSNR/SSIM/LPIPS and RGB sample video remain explicitly `not_applicable` rather than being fabricated from feature heatmaps. The causal audit fixes observations, actions and sample identities while changing only the world route (`gate_zero`, `future_zero`, batch shuffle and time swap).

The first mature paired rollout uses the exact same `libero_spatial` task/episode protocol for all four validation-best packages: 10 tasks × 10 trials, seed 0, one worker, execution chunk 8. Physical GPUs 5/6/7 run at most three policy/evaluator pairs concurrently; the fourth arm executes in a second wave. Concurrency order cannot change episode seeds or checkpoint selection. The launcher skips only an arm with a complete `summary.json`, never a partial directory, writes immutable protocol/checkpoint hashes, and compares every method against E1 after all four arms finish. This screen establishes the mature closed-loop baseline but cannot by itself satisfy G3 if it is saturated; a non-saturated suite/perturbation is then mandatory.

Closed-loop aggregation must consume `episodes.jsonl`, require the exact same episode-key set across all methods, and fail closed on duplicates or incomplete pairing. It reports micro success with Wilson 95% intervals, task-macro success with a task bootstrap interval, per-task counts, and exact paired McNemar tests. Pairwise significance is descriptive at seed 0 and does not replace the planned multi-seed hierarchy. Missing manual failure labels remain explicitly unavailable rather than being inferred from filenames.

## Qwen3.5 primary backbone and VAM2 native bridge (2026-09-22 clarification)

The first paper/mainline backbone is **Qwen3.5-0.8B**. `Qwen3VLPolicyAdapter` is a secondary cross-VLM conformance branch, not a switch of the primary trained policy. AcrossVAM2.0's Wan2.2 Video DiT/UMT5/VAE stack is an optional **teacher/provider** behind a versioned bridge, not a replacement VLM backbone and not a default online dependency. All mature E1/E2D/E2R/E2W comparisons continue to use Qwen3.5 and the current `PolicyContext[64,512]` contract.

The user-supplied 2026-09-21 VAM2 report states that VAM-side `VAMInput`/`VAMOutput`, `AMSTBatch` and `AttentionMode` schema exist. This is enough to begin WAM adapter work on 2026-09-22/23, but it is not evidence that the actual source has been imported here: the report's `/root/AcrossVAM2.0` reference is inaccessible in this workspace, and it explicitly says a complete `vam.forward()` runner and frozen feature-tap/streaming formats are not yet available. Our current `vam2_provider.py` implements WAM metadata identities and mock responses, not native VAM tensor payload translation. The first implementation target is a WAM-owned `WAMInput/WAMOutput` v0.1 plus a native bridge that maps versioned VAM output video latents, optional RGB, AMST with validity/confidence/types, named feature taps, streaming state and metadata to train-time WAM projector inputs. Robot action/proprio/embodiment/value are never concatenated into VAM's 48-channel visual latent.

Gate C6 requires fixture/mock path equivalence with the original VAM route, input/output shape and time/view assertions, cache and session identity, unsupported/timeout/stale/partial fallback, and a future-video/state perturbation test proving present action invariance. It establishes schema-level safety, **not** real VAM effect. A real-source import/forward and golden checkpoint sample are separate later gates; E3 remains blocked until those gates and matched-baseline training are complete. The concrete gap matrix and dated handoff are in `docs/reports/VAM2_NATIVE_INTERFACE_GAP_20260922.md`.

## GPU 4/5/6/7 resource override (2026-09-22)

The user's latest allocation makes physical GPUs **4, 5, 6, 7** available; it supersedes the earlier 5/6/7-only whitelist. GPUs 0–3 remain outside the current allocation. A real `nvidia-smi` snapshot at 2026-09-22 11:06 CST showed all four as A800-SXM4-80GB, with 81,219/81,220/81,220/81,221 MiB free and 0% utilization. This is a point-in-time observation, not a reservation: every launch must recheck free memory and existing processes, meet that job's safety threshold, and never terminate or preempt another user's process.

The completed seed-0 E1/E2D/E2R/E2W comparison is immutable at three-card DDP, per-card batch 32 and effective batch 96. The default continuation for its seed-1/2 *matched comparison cohort* remains GPUs 5/6/7 with the same batch/resource contract; GPU4 is an independent lane for VAM2 bridge checks, language/world evaluations or other isolated work. This uses the newly available fourth card without injecting a resource or exposure confound into the existing cohort. If the team elects to run four-card DDP on 4/5/6/7, register a **new** resource-mode/cohort before launch, match all arms and effective batch under that mode, and report it separately from the three-card seed-0 group; changing only one arm or treating it as an equivalent resume is forbidden. No additional training was launched by this documentation update.
