# User Requirements — AcrossWAM2.0
> 更新时间：2026-09-10 | 状态：CONFIRMED_FROM_CONVERSATION

## 1. Product Goal

AcrossWAM2.0 是基于 StarVLA 基础设施重新实现的轻量机器人策略底座。首要目标不是继续旧版 AcrossVAM1.0-DiT 替换实验，而是在独立的 WAM2 核心中同时满足：

1. **成功率更高**：至少打平并最终超过 WAM1.0；LIBERO 的历史参考点为原版 98.00%（1960/2000），紧凑 Qwen3.5-0.8B 方案为 97.45%（1949/2000）。
2. **更加轻量**：首版部署参数预算不超过 1.20B，参数统计必须包含视觉塔、词嵌入、adapter、world module、action head 和所有推理期模块。
3. **通用跨 VLM**：Qwen3.5-0.8B 作为首个 family，模型核心不得依赖某个 VLM 的 tokenizer、占位符、层数或 native hidden size；后续至少接入第二个 VLM family 做验证。
4. **完整适配 AcrossVAM2.0**：预留版本化 teacher/provider 接口；首版以离线教师蒸馏为主，默认部署不得依赖 11–12B VAM2 在线运行。
5. **论文可验证**：所有核心主张必须对应公平对照、闭环指标、资源指标和可复现实验记录。

## 2. Scope and Ownership

### 2.1 WAM2.0 Responsibilities

- 接收多视角机器人图像、自然语言指令、可选状态、embodiment ID 与 action frequency。
- 预测轻量未来特征，并输出连续 action chunk。
- 负责 action/state 归一化、缺失 mask、闭环执行、成功率评测和失败分析。
- 负责 correct/shuffled/zero 文本门禁、模型 checkpoint 选择和部署回退。
- 消费 VAM2 的视频或表征输出，但不得把 GT future 或 GT action 泄漏进推理路径。

### 2.2 VAM2.0 Responsibilities

- VAM2.0 定位为通用 Video DiT 视频生成底座，基于 Wan2.2-TI2V-5B 路线，面向娱乐、数字人和机器人视频。
- 粒子、关键点、光流或运动轨迹属于训练期 AMST 辅助监督，不作为通用视频生成的推理瓶颈。
- VAM2.0 不负责机器人 action/state、策略成功判定或闭环任务评价。
- VAM2.0 对 WAM2 提供版本化视频/特征 provider；不要求接受 WAM2 的某个专用 VLM embedding。

### 2.3 Explicitly Out of Scope for First Version

- 从零预训练通用 VLM 或全参数训练 VAM2.0。
- 在线执行完整 11–12B VAM2 视频采样作为默认控制依赖。
- action-conditioned MPC、随机多未来 rollout、AMST 多任务损失和 1/2-step flow 蒸馏。
- 恢复已暂停的 AcrossVAM1.0-backbone-to-DiT 全量训练路线。

## 3. First Experimental Contract

### 3.1 Dataset Order

1. **LIBERO first**：用于接口联调、快速闭环和与 WAM1 历史结果对齐。
2. **RoboTwin randomized second**：LIBERO 接近饱和，主要增益结论必须在随机化、长时序或扰动场景复核。
3. DexMimicGen 等数据仅在主线稳定后扩展。

数据默认只读使用现有资产：

- `/9950backfile/zhangyafei/AcrossWAM/dataset/libero_merged_no_noops_20hz`
- `/9950backfile/zhangyafei/AcrossWAM/dataset/robotwin_merged`
- `/9950backfile/zhangyafei/AcrossWAM/dataset/dexmimicgen_pandadex_v0`

不得复制大数据进入 Git；配置使用显式绝对路径或本地 gitignored symlink。

### 3.2 Required Initial Experiments

| ID | Variant | Purpose |
|---|---|---|
| E0 | contract/unit/synthetic smoke | 验证 shape、mask、时间、视角、无泄漏、断点续训和指标链 |
| E1 | no-world policy | 建立小 VLM + 轻量 action head 的独立控制底座 |
| E2D | direct future prediction | 同预测时距、同 token 数、同主干容量下直接预测未来特征 |
| E2R | residual future prediction | 只把预测参数化改为 `future - current_anchor` |
| E2W | wider action-head control | 参数量匹配 E2R，但不使用 future supervision |
| E3 | VAM2 teacher distillation | 真实 provider/checkpoint 到位后验证教师增益；mock 不计效果结论 |

Direct 与 residual 必须使用相同 target encoder、物理预测时距、token 数、训练数据、optimizer、step 数、随机种子和 action head。固定 anchor 时，residual MSE 与 future reconstruction MSE 在代数上等价，因此不得仅凭 loss 下降宣称 residual 创新有效。

2026-09-10 实现修正：推理期不得调用冻结 OpenCLIP/DINO 来生成 residual anchor。锚点由只读取当前 `PolicyContext` 的轻量 `AnchorProjector` 预测；冻结视觉教师仅提供训练/validation 的 current-anchor target。Direct 与 residual 必须使用同规格 AnchorProjector 和相同 anchor loss。

### 3.3 Input and Output Semantics

- 相机轴与时间轴必须显式分开；front/wrist 不能当作相邻视频帧。
- 未来目标按真实秒数配置，再结合 sample FPS/action Hz 映射到 frame index；不得硬编码“第 5 帧”。
- 核心跨 VLM 接口为固定宽度 `D=512` 的 `PolicyContext`，首版默认 `N=64` tokens。
- action horizon 与现有数据和 WAM1 对齐；首轮 LIBERO 默认 50 steps，必须在结果中同时报告 action Hz 和对应物理时长。
- 推理只允许使用当前/历史观测、指令、可选状态和 embodiment 元数据。
- 输出为归一化 action chunk，并通过原有 embodiment-specific unnormalization 后交给环境。

## 4. Training and Evaluation Requirements

以下能力为首版硬要求：

1. 训练中实时 validation；验证数据与训练数据按 episode/trajectory 隔离。
2. `text-conditioning dropout`，仅训练集生效，validation 和测试禁止随机 dropout。
3. correct/shuffled/zero 文本门禁；同一 observation/seed/action protocol 下成对评估。
4. 基于 validation metric 选择 checkpoint，而不是默认最后一步。
5. 完整断点续训：模型、optimizer、scheduler、AMP scaler、global step、sampler/RNG 状态均可恢复。
6. world prediction 报告 persistence、PSNR、SSIM、LPIPS，并保存定量表与采样视频。
7. policy 报告 action MSE/L1、闭环成功率、每任务结果、三种训练 seed、置信区间和配对差异。
8. 同硬件报告唯一参数量、checkpoint bytes、峰值显存、warm-up 后 p50/p95 latency 和实际控制频率。
9. 每次训练写出解析后的完整配置、Git commit/diff、环境、数据清单 hash 与随机种子。

Checkpoint 默认选择原则：开发阶段用 `val/action_mse` 最小；未来特征模型用包含 action 与 future 的预注册组合分数作辅助，不允许用 test success 选择 checkpoint。闭环 validation 成本可控后，可将固定小规模 `val/success_rate` 作为二级 tie-breaker。

## 5. VAM2 Compatibility Requirements

Provider 请求至少携带：`schema_version`、request/episode/segment ID、context hash、原始 instruction 及 hash、camera ID、时间戳、frame role、target times、num samples、seed 与 task profile。

Provider 响应至少携带：provider/weight/encoder/projector hash、sampling config、`representation_kind`、tensor、valid mask、camera/time/slot 映射、可选 RGB/VAE latent/AMST，以及明确的 unsupported/timeout/partial 状态。

必须通过：

- schema/version 与 capability negotiation；未知 schema 明确拒绝。
- cache identity；改变 instruction/context/time/config 后不得错误命中旧缓存。
- 多视角与时间语义验证。
- GT future/action leakage audit。
- online timeout/stale/partial result 回退到 student-only 或 no-world。
- 真实 VAM2 checkpoint golden sample 和至少一项机器人闭环接入测试。

首版 `VAM2Provider` 只定义协议、mock 与缓存校验；在同事提供真实服务/权重前，不声称“已完全兼容”或“VAM2 带来成功率提升”。

## 6. Engineering Constraints

- Framework：PyTorch，复用当前仓库 StarVLA/Accelerate/DeepSpeed 基础设施。
- Hardware budget：4 × NVIDIA A800 80GB；不得占用或终止其他用户进程。
- First VLM asset：`/9950backfile/zhangyafei/Qwen3.5-0.8B`。
- Candidate environment：`/9950backfile/zhangyafei/envs/qwen35vla311`；启动前必须在宿主 GPU 环境完成 import/CUDA smoke。
- Development repository：仅在 `/9950backfile/zhangyafei/AcrossWAM2.0` 下开发。
- Git identity：`KEVEONz <1367975718@qq.com>`。
- 保留现有未提交的架构图和生成脚本，不覆盖、不删除。
- 模型核心、数据协议和 checkpoint contract 使用类型注释与 shape assertion；关键 mask/时间映射必须有单元测试。
- 不在依赖文件中新增 PyTorch pin；PyTorch/CUDA 由目标环境独立管理。
- 大模型权重、数据、cache、logs、results 均不得提交 Git。

当前资源事实（2026-09-10）：服务器 8 张 A800 均有其他训练/评测进程占用；本项目只获 4 卡预算，因此训练启动前必须确认具体空闲 GPU IDs。

## 7. Acceptance Criteria

### 7.1 Engineering Gate

- E0 全部单元/契约测试通过。
- 单卡 forward/backward 200 steps 无 NaN/OOM，断点恢复后的下一步与连续训练数值在容差内一致。
- 4 卡 DDP 200-step smoke 通过，吞吐和显存有记录。
- no-world、direct、residual 可由配置切换，接口和 action head 不变。
- gate=0 时 world 分支不会影响 action logits，达到数值等价容差。

### 7.2 Model Gate

- 首先逼近紧凑 WAM1 97.45%；最终目标超过原 WAM1 98.00%，暂定 LIBERO 研发门槛 98.30%，但必须报告置信区间，不能只比较点估计。
- RoboTwin randomized 在同协议下相对 WAM1 暂定提升至少 1.5pp；数值需在数据/评测协议复核后冻结。
- 部署参数 ≤1.20B，较紧凑基线 p95 latency 暂定降低至少 20%。
- E2R 必须同时优于 E1 和等参数 E2W，且在至少一个非饱和闭环 setting 中稳定优于 E2D，才能归因于 residual world modeling。
- E3 必须优于 E2R 的同数据对照，才能宣称 VAM2 教师有效。

## 8. Document Preferences

- 语言：中文正文 + English technical titles。
- Introduction：工程执行文档采用精炼但可追溯版本；论文正文另行扩写。
- Data Format：生成。
- Ablation Tables：单表，按实验 ID 明确只改变一个主要变量。
- 所有本地文件引用使用绝对路径；文档内代码路径可使用仓库相对路径。
- 区分“已本地验证”“用户/同事报告”“待真实 checkpoint 验证”三类证据。

## 9. Phase E Coding Confirmation

用户于 2026-09-10 确认按 `docs/implementation.md` 开始编码，并指定可使用 GPU `0,1,2,3`。

- 运行环境：优先复用 `/9950backfile/zhangyafei/envs/qwen35vla311`；缺失依赖单独补齐，不重装 PyTorch/CUDA。
- 设备：4×A800 80GB，`CUDA_VISIBLE_DEVICES=0,1,2,3`；不得访问 4–7 卡或终止既有进程。
- 数据：只读复用 `/9950backfile/zhangyafei/AcrossWAM/dataset/` 下现有 LIBERO/RoboTwin/DexMimicGen 资产。
- 运行策略：快速 unit/contract/smoke 自动运行；全量长训练仅在 E0 与 200-step GPU smoke 通过后自动启动，并持续记录日志。
- 资源门禁补充（2026-09-14）：不要求 GPU 完全空闲；只要 GPU `0,1,2,3` 的可用显存达到对应实验的安全阈值且不会影响/终止其他用户进程，即可启动训练或评测。门禁以可用显存为准，不以“无进程”或“利用率为零”为准。
- Git：现有 GitHub 仓库 `git@github.com:KEVEONz/AcrossWAM2.0.git`，整个项目为推送范围；身份 `KEVEONz <1367975718@qq.com>`。
- README：使用项目根目录 `/9950backfile/zhangyafei/AcrossWAM2.0/README.md`。
- 大文件：数据、权重、cache、checkpoint、日志和采样视频继续排除，不提交 Git。

## 10. GPU Allocation Override — 2026-09-17

用户最新指示：使用物理 GPU `5,6,7` 三卡启动训练，不再等待 `0,1,2,3`。该指示替代第9节的旧设备限制；本轮只使用5–7卡，不终止其他用户进程。显存满足安全阈值即启动，不要求完全空闲。三卡实验使用独立run目录，不将四卡checkpoint当作严格等价断点恢复；有效batch变化必须记录并匹配所有公平对照。

## 11. Backbone and VAM2.0 Interface Clarification — 2026-09-22

用户明确确认：AcrossWAM2.0 **首版/论文主模型 backbone 固定为 Qwen3.5-0.8B**。后续适配 AcrossVAM2.0 是附加的视频世界模型/教师接口，不替换 Qwen3.5-0.8B，也不把 Wan2.2 Video DiT、UMT5 或 VAM2 11–12B 全量模型算作 WAM2 在线主干。Qwen3-VL-2B 的 C0/C1/C2 仅属于跨 VLM 工程扩展与消融，不改变主模型定义。

用户提供的《VAM2.0创新性_继承关系及WAM2.0接口汇报》（2026-09-21）表明 VAM2 侧已有 `VAMInput`/`VAMOutput` 等 schema，因此不能把接口适配推迟到真实 checkpoint 到位后。2026-09-22 启动字段对照与缺口审计，2026-09-23 开始 WAM 侧 adapter/schema 编码，2026-09-24 做 mock/fixture C6 连通和防泄漏门；真实 forward/feature tap/streaming/golden sample 联调仍以 VAM2 可调用运行器、权重及可访问代码交付为前提。该 PDF 是对接口现状的报告，不等于已在本仓库验证跨项目运行时兼容。

## 12. GPU Allocation Override — 2026-09-22

用户最新指示：物理 GPU **`4,5,6,7` 四卡可用**，取代第10节“仅5/6/7”的设备白名单；0–3仍不在本轮授权范围。每次作业启动前以实时剩余显存和外部进程检查为准，不要求完全空闲，不终止/抢占其他用户作业。

已完成的 seed-0 E1/E2D/E2R/E2W 三卡、effective batch96 比较组保持不可变。为尽量保持多 seed 严格同资源合同，后续同组正式训练**默认仍用5/6/7三卡**（32样本/卡、effective batch96），新增GPU4可用于隔离的VAM2接口smoke、语言/世界评测和其他不与训练共享同卡的作业；四卡均可投入项目。若改用4/5/6/7作单个四卡DDP训练，必须预先注册独立resource-mode/cohort、匹配所有对照臂及有效batch，并说明与三卡seed-0的不可直接合并边界；不得悄然把一个arm切成四卡或伪称同配置续训。
