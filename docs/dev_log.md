# Development Log — AcrossWAM2.0
> 创建时间：2026-09-10 | 最后更新：2026-09-10
> 关联实现指南：`docs/implementation.md`
> ⚠️ 本文件只追加，不删除；每次代码修改均追加记录。

## Project Overview

| 项目 | 内容 |
|---|---|
| 研究方向 | 轻量、跨 VLM、VAM2-compatible predictive world-action policy |
| 实现策略 | 在现有 StarVLA 强基线上新增独立 WAM2 核心 |
| 框架 | PyTorch 2.6 / Accelerate / StarVLA |
| 首个 VLM | Qwen3.5-0.8B |
| 首个数据集 | LIBERO no-noops 20Hz |
| 设备 | `CUDA_VISIBLE_DEVICES=0,1,2,3`，4×A800 80GB |
| Git 仓库 | `git@github.com:KEVEONz/AcrossWAM2.0.git` |
| 推送范围 | 整个项目；大文件保持 gitignored |

## Implementation Progress

| 模块 | 文件 | 状态 | 完成时间 | 备注 |
|---|---|---|---|---|
| 约束与实验设计 | `docs/user_requirements.md`, `docs/idea_report.md`, `docs/implementation.md` | ✅ Done | 2026-09-10 | 三项设计校验通过，用户已确认 |
| 初始化 | `docs/dev_log.md`, requirements/config | 🔄 WIP | 2026-09-10 | Phase E 已启动 |
| Canonical contracts | `starVLA/model/framework/acrosswam2/types.py` | ⬜ TODO | — | |
| Config validation | `starVLA/model/framework/acrosswam2/config.py` | ⬜ TODO | — | |
| PolicyContext | `policy_context.py`, adapters | ⬜ TODO | — | |
| Future target/world | `targets.py`, `residual_world.py` | ⬜ TODO | — | |
| Fusion/action | `fusion.py`, `action_head.py` | ⬜ TODO | — | |
| Framework/backend | `backend.py`, `runner.py`, wrapper | ⬜ TODO | — | |
| Data collator | `acrosswam2_train_collator.py` | ⬜ TODO | — | |
| Training/resume | `train_starvla.py` | ⬜ TODO | — | |
| Contract/unit tests | `tests/acrosswam2/` | ⬜ TODO | — | |
| Evaluation tools | `tools/acrosswam2/` | ⬜ TODO | — | |
| Launch scripts | `experiments/run_scripts/` | ⬜ TODO | — | |
| Root README | `README.md` | 🔄 WIP | 2026-09-10 | 现有 README，完工后同步命令 |

状态：⬜ TODO / 🔄 WIP / ✅ Done（已运行验证）/ ❌ Blocked

## Development Entries

### 2026-09-10 — Phase E initialized

- **完成内容**：记录用户对 implementation 的确认、GPU 0–3、现有环境/数据/Git/README 和自动运行策略；建立只追加开发日志。
- **遇到的问题**：GPU 0–3 当前各有约 10GB 的其他任务显存占用。
- **解决方案**：只使用用户指定卡，不终止既有进程；先完成 CPU E0，再以小 batch 做 GPU smoke。

### 2026-09-10 — Added canonical tensor contracts

- **完成内容**：新增 `acrosswam2/types.py`，实现 `PolicyContext`、`FutureTarget`、`WorldPrediction`、`ActionCondition`、train/infer batch contract 及 shape/dtype/mask/time 校验。
- **遇到的问题**：无。
- **解决方案**：状态暂保持 WIP，待对应 pytest 通过后标记 Done。

### 2026-09-10 — Added typed configuration and experiment guards

- **完成内容**：新增 `acrosswam2/config.py`，实现 dataclass 配置解析、固定 512-D contract、world/action/loss/VAM2 合法性校验、实验 ID 与 world mode 门禁及稳定 SHA-256 fingerprint。
- **遇到的问题**：需同时兼容 mapping、OmegaConf 和 namespace 风格配置。
- **解决方案**：集中通过 `_plain()` 转为基础容器，禁止 mock provider 进入 formal E3。

### 2026-09-10 — Added fixed-width PolicyContext resampler

- **完成内容**：新增 `policy_context.py`，实现 native-width projection、camera/type/physical-time embedding、learned-query self/cross attention 和固定 `[B,64,512]` 输出。
- **遇到的问题**：resampled query 混合多种 source token，不能伪造单一 camera identity。
- **解决方案**：query camera 标记为 `-1`（mixed），保留 attention-weighted time 与语言贡献 mask。

### 2026-09-10 — Added contract and PolicyContext tests

- **完成内容**：新增 `test_contracts.py` 与 `test_policy_context.py`，覆盖 mask/time/config 门禁、64/1024/1536 native widths、padding invariance 和空输入拒绝。
- **遇到的问题**：无。
- **解决方案**：待 pytest 实跑后更新进度状态。

### 2026-09-10 — E0 contracts/resampler test gate passed

- **完成内容**：在 `qwen35vla311` 环境运行两组测试，结果 `10 passed, 2 warnings in 74.23s`；`types.py`、`config.py`、`policy_context.py` 与对应测试现标记为 ✅ Done。
- **遇到的问题**：测试收集会触发现有 `starVLA.model.framework` 包级自动导入，首次启动约 1 分钟。
- **解决方案**：功能正确；后续评估是否将低依赖 contract 移到更浅包层，当前不为性能问题改动架构。

### 2026-09-10 — Added physical-time future target builder

- **完成内容**：新增 `targets.py`，实现按秒选择最近合法未来帧、轨迹尾部 mask、共享 current/future 编码、direct/residual target 和 E0 deterministic synthetic patch encoder。
- **遇到的问题**：真实训练 target encoder 尚未冻结为最终 OpenCLIP/DINO 选择。
- **解决方案**：synthetic encoder 明确限制为 E0；非 synthetic 名称必须注入真实 pretrained encoder，避免随机特征误入正式训练。

### 2026-09-10 — Added future-target tests

- **完成内容**：新增 `test_future_targets.py`，覆盖 20Hz/10Hz frame index、轨迹尾部 mask、target shape 与 direct/residual 重构恒等式。
- **遇到的问题**：无。
- **解决方案**：待与核心测试一起实跑。

### 2026-09-10 — Future-target test gate passed

- **完成内容**：`test_future_targets.py` 实跑 `4 passed, 2 warnings in 25.24s`；physical-time target builder 标记为 ✅ Done。
- **遇到的问题**：仅有现有第三方 SWIG 类型弃用 warning，不影响测试。
- **解决方案**：保留 warning 记录，不屏蔽真实错误。

### 2026-09-10 — Corrected residual-anchor deployment design

- **完成内容**：经用户确认，将 residual anchor 改为轻量 `AnchorProjector(PolicyContext)`；Direct/Residual 共用同规格 anchor branch 与 `L_anchor`，冻结视觉教师只在训练/validation 提供 target。同步更新 requirements、idea 与 implementation，静态校验通过。
- **遇到的问题**：原 implementation 的 residual 重构若在部署期调用冻结 OpenCLIP/DINO，会破坏 ≤1.20B 预算。
- **解决方案**：教师退出部署图，预测锚点只依赖当前 canonical context；后续代码以该修正版为准。

### 2026-09-10 — Synchronized anchor contract into code

- **完成内容**：`WorldPrediction` 新增并强校验 `predicted_anchor`；loss config 新增非负 `anchor_weight`，no-world 模式强制 future/anchor 权重均为零。
- **遇到的问题**：无。
- **解决方案**：待 world-mode 测试覆盖新字段。

### 2026-09-10 — Added direct/residual predictive world student

- **完成内容**：新增 `residual_world.py`，实现 deployable AnchorProjector、物理时间 query、4–6 层可配 self/cross-attention world student、direct/residual 重构以及 masked future/cosine/anchor loss。
- **遇到的问题**：Direct 也必须保留同规格 anchor 支路以保证公平。
- **解决方案**：两种 mode 始终构造并监督同一个 AnchorProjector；区别仅为输出参数化。

### 2026-09-10 — Added gated world-action fusion

- **完成内容**：新增 `fusion.py`，实现 world-to-context cross-attention、可学习 gate 和显式 override。
- **遇到的问题**：gate=0 若仍执行 attention 会引入不必要计算并可能传播 NaN。
- **解决方案**：`world=None`、none mode 或 override=0 时直接返回原 context tensor，实现精确旁路。

### 2026-09-10 — Added world/fusion fairness tests

- **完成内容**：新增 `test_world_modes.py`，检查 Direct/Residual 参数量一致、输出 shape、gate=0 指针级旁路和 masked future/anchor loss。
- **遇到的问题**：无。
- **解决方案**：立即执行 CPU test gate。

### 2026-09-10 — World/fusion test gate passed

- **完成内容**：`test_world_modes.py` 实跑 `3 passed, 2 warnings in 57.79s`；Direct/Residual 公平性、AnchorProjector 和 gate=0 旁路标记为 ✅ Done。
- **遇到的问题**：CPU attention 测试较慢，但无数值或逻辑失败。
- **解决方案**：保留小 shape；GPU smoke 再测真实吞吐。

### 2026-09-10 — Added unified L1 and four-step flow action experts

- **完成内容**：新增 `action_head.py`；两个动作头共享固定 512-D ActionCondition、state/mask、embodiment 与物理 action Hz 接口。L1 一次输出 action chunk；flow 学习 rectified-flow velocity 并固定 4-step Euler 采样。
- **遇到的问题**：旧 GR00T head 与 VLM native width 和大 DiT 配置绑定，不适合直接作为首版轻量核心。
- **解决方案**：实现 dependency-light 统一接口；后续再做与旧 GR00T 数值/性能对照，不影响 E1/E2 公平切换。

### 2026-09-10 — Added action expert tests

- **完成内容**：新增 `test_action_head.py`，覆盖 L1/flow 前反向、输出 shape、action mask 和 flow seed 可复现性。
- **遇到的问题**：无。
- **解决方案**：使用极小 horizon/depth 做 CPU gate，真实 50-step 性能留给 GPU smoke。

### 2026-09-10 — Action expert test gate passed

- **完成内容**：`test_action_head.py` 实跑 `3 passed, 2 warnings in 27.65s`；L1 与 4-step flow core 标记为 ✅ Done。
- **遇到的问题**：无功能错误。
- **解决方案**：下一步组合 synthetic adapter/backend 做端到端 leakage smoke。

### 2026-09-10 — Added VLM adapter boundary and Qwen3.5 implementation

- **完成内容**：新增 `adapters/base.py`、`adapters/qwen35.py` 与 package export。核心仅见 `PolicyContext`；Qwen family 内封装模型/processor、hidden 提取、token type、freeze policy 和 learned-query resampler。
- **遇到的问题**：首版 processor 尚不能精确恢复每个 image token 对应的 front/wrist camera slot。
- **解决方案**：视觉 token 暂标 camera 0、混合 resampled query 标 `-1`；camera-aware token mapping 列为真实数据 smoke 前的待完善项，不将多相机几何作为当前已完成能力。

### 2026-09-10 — Added versioned VAM2 provider protocol

- **完成内容**：新增 `vam2_provider.py`，定义 `across-vam/2.0` request/response/capabilities、representation kind、稳定 cache key、identity/stale 检查和强制 `mock=true` 的测试 provider。
- **遇到的问题**：真实 VAM2 endpoint/checkpoint 尚未交付。
- **解决方案**：正式 E3 禁止 mock；当前只验证协议、超时和 fallback 所需状态。

### 2026-09-10 — Added VAM2 provider contract tests

- **完成内容**：新增 `test_vam2_provider.py`，覆盖 text/context/teacher cache identity、mock 标识、显式 timeout、未知 schema 与错误 instruction hash 拒绝。
- **遇到的问题**：无。
- **解决方案**：立即运行 E0 provider gate。

### 2026-09-10 — VAM2 provider gate passed

- **完成内容**：provider tests 实跑 `4 passed, 2 warnings in 26.31s`；mock/schema/cache identity 标记为 ✅ Done。
- **遇到的问题**：无功能错误。
- **解决方案**：真实 provider 仍保持 Blocked，不将 mock 结果计入 E3。

### 2026-09-10 — Added explicit target-encoder configuration

- **完成内容**：补齐 implementation 已要求的 `target` 配置 dataclass，锁定 encoder/checkpoint/dim/slots/time tolerance；formal world run 禁止 synthetic target。
- **遇到的问题**：初版 config 实现遗漏了独立 target section。
- **解决方案**：先同步 implementation 再改代码；这是既定设计的字段补全，不改变实验变量。

### 2026-09-10 — Added end-to-end backend and runner

- **完成内容**：新增 `backend.py`、`runner.py` 与 package exports，串联 VLM adapter→world→fusion→action；实现统一 loss、训练专用 target encoder、无 future/action 输入的 inference、text gate example builder 和部署参数审计。
- **遇到的问题**：训练 batch 含 future/action label，容易在 validation helper 中形成隐式泄漏。
- **解决方案**：`predict_from_train_batch()` 明确只消费 tokenized current observation、state 与 metadata；后续 leakage test 直接扰动 labels/future 验证输出不变。

### 2026-09-10 — Registered AcrossWAM2 framework and strict checkpoint contract

- **完成内容**：新增顶层 registry wrapper `acrosswam2_framework.py`，兼容现有 trainer/deployment 的 `forward`、`predict_action` 和 policy hooks；扩展 `base_framework.py` 对 WAM2 adapter/fusion/action 必需前缀做严格加载校验，仅允许部署 checkpoint 省略训练专用 target encoder。
- **遇到的问题**：首次组合 patch 因 `base_framework.py` 上下文位置不匹配而未应用。
- **解决方案**：确认无部分写入后拆成两个精确 patch；未覆盖或删除既有 LaWAM 路径。

### 2026-09-10 — Added end-to-end world-mode and leakage tests

- **完成内容**：新增 `test_leakage.py`，用 synthetic family adapter 对 none/direct/residual 做完整 forward/backward，扰动 future/action labels 验证 inference 不变，并检查训练专用 target encoder 从部署参数中剔除。
- **遇到的问题**：无。
- **解决方案**：先跑 CPU 组合 gate，再加载真实 Qwen3.5。

### 2026-09-10 — End-to-end synthetic backend gate passed

- **完成内容**：`test_leakage.py` 实跑 `3 passed, 2 warnings in 25.91s`；三种 world mode 前反向、无 future/action 泄漏与部署参数剔除均通过。
- **遇到的问题**：无功能错误。
- **解决方案**：进入真实 Qwen3.5 adapter import/load smoke 前先补 collator/config。

### 2026-09-10 — Added AcrossWAM2 temporal collator and dataloader routing

- **完成内容**：新增 `acrosswam2_train_collator.py`，保留 `[V,T,C,H,W]` 的时间语义、只将当前多视角送入 VLM、按显式 timestamps 或冻结 `sec_chunk` 构造物理时间，并实现 train-only text dropout、action/state masks。更新 dataloader factory 与 LeRobot resize 路由识别 `AcrossWAM2`。
- **遇到的问题**：现有 raw sample 没有通用逐帧 timestamp 字段。
- **解决方案**：有显式时间则优先使用；否则依据 loader 已知的确定性采样窗口 `sec_chunk` 线性恢复，绝不未经证据将 action Hz 当视频 FPS。

### 2026-09-10 — Added collator tests

- **完成内容**：新增 `test_collator.py`，检查 camera/time 轴分离、0/0.2/0.4s 时间恢复、action/state pad mask 和 text dropout 仅训练生效。
- **遇到的问题**：无。
- **解决方案**：用 fake processor 隔离数据契约，真实 processor 另做 GPU smoke。

### 2026-09-10 — Collator contract gate passed

- **完成内容**：`test_collator.py` 实跑 `2 passed, 2 warnings in 22.74s`；temporal collator 标记为 ✅ Done。
- **遇到的问题**：无功能错误。
- **解决方案**：准备 YAML 与 contract smoke 工具。

### 2026-09-10 — Added E0/E1/E2D/E2R training configurations

- **完成内容**：新增四份 standalone YAML，固定 Qwen3.5、512×64 context、50-step action、0.2/0.4s targets、text dropout、validation cadence、selection metric 与 resume 字段。
- **遇到的问题**：E2D/E2R 尚未选择真实 pretrained target encoder。
- **解决方案**：两份 config 显式标记 smoke/non-formal；config validator 会拒绝 synthetic target 进入 formal world run。

### 2026-09-10 — Added reproducible contract-smoke tool

- **完成内容**：新增 `tools/acrosswam2/run_contract_smoke.py`，验证四份 YAML、E2D/E2R 除 mode 外完全一致，并写出核心源码 SHA-256 manifest。
- **遇到的问题**：无。
- **解决方案**：结果写入 gitignored `results/acrosswam2/e0_contract_smoke.json`。

## Runbook Update — E0 contract smoke

```bash
source /9950backfile/zhangyafei/envs/qwen35vla311/bin/activate
cd /9950backfile/zhangyafei/AcrossWAM2.0
python tools/acrosswam2/run_contract_smoke.py
```

- `--config PATH`：可重复指定待验证 YAML；省略时检查 common/no-world/direct/residual 四份配置。
- `--output PATH`：JSON 结果路径，默认 `results/acrosswam2/e0_contract_smoke.json`。
- 输出包含 config fingerprint、Direct/Residual 公平性状态和核心源码 hash manifest。

## Known Issues

- [ ] 真实 AcrossVAM2.0 provider/checkpoint 尚未在本地验证，E3 暂不可启动。
- [ ] `/9950backfile/zhangyafei/starVLA-starVLA_dev` 不是 Git checkout，需要建立 source manifest。
- [ ] GPU 0–3 与既有任务共享，正式训练前需以 smoke 实测剩余显存和稳定性。

## Runbook

### Environment

```bash
source /9950backfile/zhangyafei/envs/qwen35vla311/bin/activate
cd /9950backfile/zhangyafei/AcrossWAM2.0
export CUDA_VISIBLE_DEVICES=0,1,2,3
```

- 使用现有 PyTorch/CUDA 环境，不通过项目 requirements 重装 PyTorch。
- 后续新增的 smoke/train/evaluate 命令将在相应代码完成时追加。

### E0 Contract Smoke

```bash
python tools/acrosswam2/run_contract_smoke.py
```

- `--config PATH`：可重复指定待验证 YAML；省略时检查 common/no-world/direct/residual。
- `--output PATH`：JSON 输出，默认 `results/acrosswam2/e0_contract_smoke.json`。
- 运行后验证配置与公平性，并记录核心源码 SHA-256 manifest。

### 2026-09-10 — Fixed direct script import path

- **完成内容**：`run_contract_smoke.py` 在导入项目包前将 repository root 加入 `sys.path`。
- **遇到的问题**：首次直接执行报 `ModuleNotFoundError: starVLA`，因为 Python 只把脚本子目录加入搜索路径。
- **解决方案**：使用由 `__file__` 推导的固定仓库根目录，不依赖调用者手动设置 `PYTHONPATH`；运行命令不变。

### 2026-09-10 — Fixed OmegaConf ListConfig conversion

- **完成内容**：配置 `_plain()` 优先通过 `OmegaConf.to_container(resolve=True)` 处理 DictConfig/ListConfig。
- **遇到的问题**：首次 contract smoke 将 `target_times_s` 的 ListConfig 错当带索引的 mapping，产生伪 0 秒并触发正时间门禁。
- **解决方案**：保持 YAML 数组语义后再递归标准化；门禁本身正确，无需放宽。

### 2026-09-10 — Configuration contract smoke passed

- **完成内容**：四份 YAML 与 E2D/E2R 公平性校验通过，结果写入 `results/acrosswam2/e0_contract_smoke.json`，并包含核心源码 SHA-256 manifest。
- **遇到的问题**：matplotlib 默认配置目录不可写，只影响首次 import cache。
- **解决方案**：smoke 时设置 `MPLCONFIGDIR=/tmp/matplotlib-acrosswam2`；训练脚本将同步该环境变量。

### 2026-09-10 — Full CPU E0 regression passed

- **完成内容**：运行 `python -m pytest -q tests/acrosswam2`，结果 `29 passed, 2 warnings in 19.23s`。
- **遇到的问题**：仅保留第三方 SWIG 弃用 warning。
- **解决方案**：CPU contract/unit/synthetic gate 完成；进入真实 Qwen GPU load smoke。

### 2026-09-10 — Added real Qwen3.5 GPU smoke

- **完成内容**：新增 `smoke_qwen35_adapter.py`，在真实模型上检查 native hidden→PolicyContext、语言 mask、adapter-only backward、峰值显存和耗时并输出 JSON。
- **遇到的问题**：GPU 0 有既有进程，因此不做全 VLM backward。
- **解决方案**：首个 smoke 冻结 Qwen backbone，仅训练 resampler/action probe；通过后再评估真实 E1 batch。

## Runbook — Current

### Qwen3.5 GPU smoke

```bash
CUDA_VISIBLE_DEVICES=0 MPLCONFIGDIR=/tmp/matplotlib-acrosswam2 \
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
tools/acrosswam2/smoke_qwen35_adapter.py --device cuda:0
```

- 固定只暴露物理 GPU 0；进程内部 `cuda:0` 即该卡。
- 默认输出 `results/acrosswam2/e0_qwen35_gpu_smoke.json`。

### 2026-09-10 — Fixed Qwen BF16 to FP32 adapter boundary

- **完成内容**：`LearnedQueryResampler` 在 native token 进入 projection 前显式对齐 projection dtype，时间 metadata 同步对齐。
- **遇到的问题**：首次真实 GPU smoke 加载成功，但 Qwen hidden 为 BF16、resampler 初始化为 FP32，Linear 报 dtype mismatch。
- **解决方案**：在唯一 family→canonical 边界做 dtype 规范化，不把 BF16 假设泄漏到 world/action core。

### 2026-09-10 — Real Qwen3.5 GPU adapter smoke passed

- **完成内容**：物理 GPU 0 上真实 Qwen3.5-0.8B 加载、视觉语言 forward、`[1,16,512]` PolicyContext 和 action probe backward 全部通过；结果写入 `results/acrosswam2/e0_qwen35_gpu_smoke.json`。
- **实测结果**：native hidden 1024；load 5.40s；forward 13.91s（首次、128px、无 fast FLA）；peak allocated 1.903GiB；trainable adapter 4,761,088 参数。
- **遇到的问题**：环境缺少 flash-linear-attention/causal-conv1d，自动回退 torch path。
- **解决方案**：正确性 smoke 通过；吞吐数据不作为最终 latency，后续在固定依赖/预热后重测。

### 2026-09-10 — Added generic validation, best checkpoint, and full resume

- **完成内容**：改写 `train_starvla.py`：通用 action/future/anchor validation 聚合；`val/action_mse` best selection；Accelerator model/optimizer/scheduler/RNG state、trainer step/best/epoch 状态、complete marker 和原子目录 checkpoint；resume dataloader position；final full-state checkpoint。同步扩展新 action/future/anchor 训练日志。
- **遇到的问题**：首次增量 patch 将原 `_init_checkpointing` 的 logger/else 留在错误缩进位置。
- **解决方案**：在运行前通过源码检查发现并恢复正确控制流，随后 `py_compile` 全部通过；未启动受影响训练。

### 2026-09-10 — Added checkpoint/resume regression tests

- **完成内容**：新增 `test_checkpoint_resume.py`，覆盖 selection direction、complete marker、trainer state 和模型权重恢复；trainer 显式向 Accelerator 注册 scheduler，确保其进入 state checkpoint。
- **遇到的问题**：原训练器创建 scheduler 后未交给 `accelerator.prepare`，默认不会自动纳入 `save_state`。
- **解决方案**：调用 `register_for_checkpointing(lr_scheduler)`，保持现有 scheduler stepping 逻辑不变。

### 2026-09-10 — Checkpoint/resume regression passed

- **完成内容**：运行 `tests/acrosswam2/test_checkpoint_resume.py`，结果 `2 passed, 3 warnings in 53.80s`。
- **遇到的问题**：沙箱环境仅出现 NVML 不可用及第三方 SWIG 弃用 warning，不影响 checkpoint 语义。
- **解决方案**：complete marker、trainer state、模型恢复与 best direction 门禁均通过；继续执行全量 E0 回归与真实数据链路检查。

### 2026-09-10 — Full E0 regression after trainer integration passed

- **完成内容**：重新执行全目录语法编译及 `tests/acrosswam2`，结果 `31 passed, 3 warnings in 39.18s`。
- **遇到的问题**：无功能失败；warning 与专项 checkpoint 测试一致。
- **解决方案**：锁定当前 CPU contract、泄漏门禁、world/action 单测与 checkpoint/resume 为 200-step 前基线。

### 2026-09-10 — Real LIBERO batch audit passed

- **完成内容**：从完整 LIBERO no-noops 20Hz 数据恢复 273,465 个 train/all steps 与 1,941 个 validation steps，实际解码一批并通过 `AcrossWAM2TrainBatch` contract；观测视频为 `[1,3,3,256,256]`，物理时间为 `[0.0,0.2,0.4]`，动作原始有效 horizon 为 8（56 个有效标量），再按统一 50×32 contract mask/pad。
- **遇到的问题**：首次预检未初始化 Accelerate logger；第二次因默认 Hugging Face cache 指向只读 `~/.cache` 失败。
- **解决方案**：预检工具初始化 `PartialState(cpu=True)`，并要求 `HF_HOME`/`HF_DATASETS_CACHE` 显式指向数据盘可写 cache。

### 2026-09-10 — Added reproducible dataset audit and GPU smoke launcher

- **完成内容**：新增 `tools/acrosswam2/audit_dataset.py`，记录 config fingerprint、数据 metadata hash、split 数量和真实 batch 张量；新增 `run_acrosswam2_libero_smoke.sh`，提供单卡 2-step 与 0–3 卡 200-step 两级门禁。
- **训练策略**：门禁固定 `adapter-only`，避免用首次端到端连通性测试无必要地更新完整 Qwen；正式 E1 的 full/last-K 选择仍由独立实验决定。
- **接口修正**：AcrossWAM2 framework 实现通用 trainer freeze hook，将 `trainer.freeze.vlm_mode` 转发给 family adapter。

### 2026-09-10 — Single-GPU real-data 2-step gate passed

- **完成内容**：在物理 A800 GPU 0 上完成真实 Qwen3.5-0.8B + LIBERO 两次 optimizer step、逐步 validation、best/periodic/final checkpoint；总参数 880.203M，adapter-only 可训练参数 27.217M。
- **实测结果**：train action loss `0.2162 → 0.1662`；单批 validation action MSE `0.5344 → 0.4262`、L1 `0.6872 → 0.5986`。这些仅证明链路可训练，不作为模型效果结论。
- **checkpoint**：best selection 正确更新到 step 2；完整运行约 3 分 57 秒，其中大部分为首次内核探测及多份 1.8GB checkpoint I/O。

### 2026-09-10 — Reduced checkpoint duplication before DDP gate

- **完成内容**：full-state checkpoint 只保留 Accelerate 已写入的 `model.safetensors`，不再额外重复写同内容 `pytorch_model.pt`；新的 best 完整落盘并更新 pointer 后，自动删除旧 best snapshot。独立 `final_model/pytorch_model.pt` 仍保留用于部署兼容。
- **遇到的问题**：2-step 极限频率门禁在每个 step 同时产生 best/periodic，并在 final 再保存，累计约 20GB；同时 AcrossWAM2 无 perceptual/distill 指标却出现 legacy warning。
- **解决方案**：消除 resume checkpoint 内重复模型副本与过期 best，并仅在对应 metric 实际出现时记录 legacy validation 指标。

### 2026-09-10 — Closed no-world DDP unused-parameter gap

- **完成内容**：`world.mode=none` 时冻结完全旁路的 fusion 分支；增加反向测试，要求 no-world 所有仍标记 trainable 的参数均获得梯度。
- **遇到的问题**：单卡不会暴露 dormant fusion 参数，但 4 卡配置使用 `ddp_find_unused_parameters=false`，会在 DDP reduction 时失败。
- **解决方案**：保持 no-world 数值路径完全等价，同时把不可达参数从 optimizer/DDP trainable 集合移除。

### 2026-09-10 — Four-GPU 200-step DDP gate passed

- **完成内容**：在物理 A800 0–3 上以 effective batch 8 完成 200 optimizer steps、4 次实时 validation、step 100/200 periodic checkpoint、best selection 和 final checkpoint；全程无 NaN、OOM 或 DDP reduction 错误。
- **实测结果**：validation action MSE `0.21658@50 → 0.15446@100 → 0.14615@150 → 0.13842@200`，L1 `0.32527 → 0.30066 → 0.29472 → 0.27961`；steady-state model time 约 `0.18–0.33 s/step`，总 wall time 4 分 15 秒（包含首次编译、validation 与 checkpoint I/O）。
- **checkpoint**：best 指向 `best_step_200`；修正后的 run 总占用约 9.3GB，旧 best 已被自动回收。

### 2026-09-10 — Added resume gate and CUDA peak-memory logging

- **完成内容**：smoke launcher 新增 `resume201`，从 4-GPU complete checkpoint 恢复并执行第 201 step；训练日志新增 rank-0 CUDA peak allocated/reserved GiB。
- **目的**：用真实模型、真实 optimizer/scheduler/RNG 和数据跳过路径验证 200→201 断点续训，而不只依赖 CPU 单元测试。

### 2026-09-10 — Four-GPU real checkpoint resume passed

- **完成内容**：从 `steps_200` 恢复 4 卡模型、optimizer、scheduler、四 rank RNG 和 trainer state，日志确认 `completed_steps=200`、每 rank 跳过 200 个 micro-batches，并成功完成 step 201、validation、periodic/final checkpoint。
- **实测结果**：step 201 train loss `0.08396`，validation MSE `0.14151`，未优于原 best `0.13842@200`，因此 checkpoint selection 正确地没有误覆盖 best；rank-0 peak allocated/reserved 为 `3.521/3.633 GiB`。
- **注意**：恢复后的首步仍包含一次内核/依赖探测，`model_time=32.50s` 不代表 steady-state 吞吐。

### 2026-09-10 — Preserve best-checkpoint ancestry across resume

- **完成内容**：trainer state 新增 `best_checkpoint_path`；恢复旧 checkpoint 时从同目录 pointer 兼容推断，并在新 run 写入带 `inherited_on_resume=true` 的 best pointer。
- **原因**：若恢复后的 validation 未改善，不能让新 run 丢失之前真正最优的 checkpoint 身份。

### 2026-09-10 — Added paired text-conditioning gate evaluator

- **完成内容**：新增 `evaluate_text_gates.py`，从同一批 validation observations 构造 correct、无自匹配 shuffled 和固定 unconditional zero 三臂；输出 masked action MSE/L1、相对 correct 的 prediction MSE、样本索引、permutation 与 checkpoint SHA-256。
- **门禁判据**：只有 correct action MSE 同时低于 shuffled 与 zero 才标记 pass；fail 作为真实负结果保留，不通过调换样本或 test tuning 隐藏。

### 2026-09-10 — Fixed safetensors shared-module checkpoint loading

- **完成内容**：将 framework 的 `policy_action_head` 从第二次模块注册改为只读 property，checkpoint 只保留 canonical `policy_backend.action_expert` 路径；评测加载器对 Qwen tied `lm_head.weight` 的 safetensors 去重做唯一白名单并重新 tie weights。
- **遇到的问题**：首轮 text gate 加载 step-200 checkpoint 时，严格加载报告重复 action-head alias 和 tied LM head 缺失。
- **解决方案**：消除模型图中的重复注册；加载仍实行 fail-closed，除已知 tied key 外任何 missing/unexpected key 都报错。

### 2026-09-10 — First paired text gate failed (retained as negative result)

- **结果**：8 个配对 validation 样本上 correct/shuffled/zero action MSE 分别为 `0.1540816 / 0.1540778 / 0.1541351`；correct 未同时优于两种反事实，gate fail。correct 与 shuffled prediction MSE 仅 `1.73e-7`，说明 200-step adapter-only 工程基线几乎忽略文本。
- **结论边界**：该 checkpoint 只证明训练链路，不支持语言 grounding 或成功率提升结论；结果保存在 `results/acrosswam2/e0_ddp200_text_gate.json`。

### 2026-09-10 — Enforced held-out train/validation isolation

- **完成内容**：四份 AcrossWAM2 配置统一改为 `train_split_all=false`，严格排除 validation 尾部 episode，并增加配置回归测试。
- **影响**：此前 200-step run 使用 all split，只保留为 E0 工程门禁，禁止作为 held-out 论文结果。后续所有有效实验必须使用修正后的 config fingerprint 和 split audit。

### 2026-09-10 — Strict held-out 200-step baseline completed

- **完成内容**：按 1,677 train / 16 validation episode 隔离，在 A800 0–3 完成 200-step adapter-only baseline；validation MSE `0.24666@50 → 0.16471@100 → 0.13809@150 → 0.13278@200`，best 为 step 200。
- **资源**：rank-0 peak allocated/reserved `2.631/3.535 GiB`；steady-state `0.10–0.23s/step`，含 validation/checkpoint 总 wall time 3 分 33 秒。
- **扩大文本门禁**：固定 32 样本 correct/shuffled/zero MSE 为 `0.1322373 / 0.1321989 / 0.1321117`，gate fail；200 step 不足以形成可靠语言依赖。

### 2026-09-10 — Scheduled one-variable 2,000-step language baseline

- **设计**：保持 held-out split、模型、adapter-only 冻结、text dropout=0.1 与 effective batch=8 不变，只把训练延长到 2,000 steps；warmup 200、validation 250、checkpoint 500。
- **判决**：结束后复用相同 32 样本门禁；若仍 fail，不再盲目延长，转向显式语言融合或 last-K 解冻消融。

### 2026-09-10 — Strict held-out 2,000-step E1 baseline completed

- **完成内容**：在物理 A800 0–3 上按 1,677 train / 16 validation episode 严格隔离完成 2,000-step、adapter-only、text dropout=0.1 的单变量延长实验；进程正常退出，final、periodic 与 best checkpoint 均完整落盘。
- **验证结果**：best 随 step 250/500/750/1000/1500/1750/2000 的 validation MSE 依次为 `0.15367 / 0.11658 / 0.11211 / 0.08860 / 0.07876 / 0.07592 / 0.07402`，最终 L1 为 `0.18500`；相对严格 held-out 200-step baseline 的 `0.13278`，MSE 下降约 44.3%。
- **资源结果**：rank-0 peak allocated/reserved 为 `2.631/3.633 GiB`；4 卡 effective batch 8，总 wall time 11 分 21 秒（包含实时 validation 与 checkpoint I/O）。
- **结论边界**：action regression 改善尚不等价于语言 grounding 或闭环成功率提升；必须由固定 32 样本 correct/shuffled/zero 门禁继续判决。

### 2026-09-10 — Added text-gate effect-size reporting

- **完成内容**：保持预注册的顺序判据不变，额外输出 shuffled/zero 相对 correct 的 action MSE 绝对差与相对退化比例。
- **目的**：避免只因浮点级排序就把门禁解释为有意义的语言依赖；统计 pass 与实际效应强度分开报告。

### 2026-09-10 — Strict held-out 2,000-step text gate failed

- **结果**：固定 32 个 validation 样本上 correct/shuffled/zero action MSE 分别为 `0.0729093 / 0.0728983 / 0.0729145`，预注册判据 fail；shuffled 与 zero 相对 correct 的 prediction MSE 仅 `1.216e-6 / 3.714e-6`。
- **解释**：2,000-step 将动作回归 MSE 大幅降低，但模型输出对文本反事实仍近乎不变；不能把离线回归改善表述为语言 grounding 或闭环成功率提升。
- **判决**：停止继续延长相同 adapter-only 配方，下一轮保持数据、训练预算、动作头和优化设置不变，只引入可审计的显式语言融合路径。
- **产物**：`results/acrosswam2/e1_heldout_ddp2000_text_gate_n32.json`（包含 checkpoint SHA-256、固定样本索引、无自匹配置换与效应量）。

### 2026-09-11 — Implemented family-neutral explicit language fusion

- **完成内容**：canonical `PolicyContext` 新增可选固定语言槽；首轮 E1-Lang 保持总数 64 不变，划分为 56 content + 8 language，两个分支共享 resampler block 参数但使用互斥 source mask。`ActionCondition` 现在跨 world fusion 保留 `language_mask`。
- **动作路径**：通用 action decoder 新增可选 masked language pooling + FiLM，对 action queries 做 scale/shift；实现只依赖 canonical mask，不依赖 Qwen token ID，因此后续 VLM/AcrossVAM2 adapter 可复用。
- **兼容性**：默认 `num_language_tokens=0`、`language_fusion=none`，旧 no-world/direct/residual 配置保持原数值路径；显式分支缺少内容或语言 token 时 fail closed。
- **实验配置**：新增 `acrosswam2_libero_explicit_language.yaml` 和 `lang_single2/lang_ddp2000` launcher stage；与 E1 2k 基线保持 held-out split、预算、dropout、batch、optimizer、validation 和 checkpoint 设置一致。

### 2026-09-11 — Explicit-language CPU regression passed

- **完成内容**：launcher shell 语法与改动模块 Python 编译通过；定向契约测试 `19 passed`，随后 `tests/acrosswam2` 全量回归 `37 passed, 4 warnings in 43.94s`。
- **覆盖范围**：显式槽位类型与隔离、padding、语言 FiLM 敏感性、L1/flow backward、world/no-world、leakage、checkpoint/resume、held-out config gate 均通过。
- **warning**：两条 SWIG deprecation 与 sandbox 内 NVML 初始化 warning，未出现功能失败。

### 2026-09-11 — Explicit-language real-data single-GPU smoke passed

- **完成内容**：在物理 A800 GPU 0 上完成真实 Qwen3.5-0.8B + held-out LIBERO 2 次 optimizer step、逐步 validation、best/periodic/final checkpoint。
- **实测结果**：train loss `0.21851 → 0.15579`，单批 validation MSE `0.60740 → 0.29142`；第二步 steady-state model time `0.288s`，peak allocated/reserved `2.144/2.203 GiB`。
- **轻量性**：总参数 `880.729M`、可训练 `26.690M`；相对旧 E1 baseline 总参数只增加约 `0.526M`。2-step 数值只作为连通性证据，不作为效果结论。

### 2026-09-11 — Explicit-language 2,000-step controlled run completed

- **完成内容**：在 A800 0–3 上完成与旧 E1 完全同预算的 2,000-step run；strict held-out split、effective batch 8、text dropout 0.1、optimizer、schedule、validation 与 checkpoint cadence 均不变。
- **验证曲线**：step 250/500/750/1000/1500/1750/2000 的 best MSE 为 `0.14617 / 0.12019 / 0.10014 / 0.08652 / 0.07787 / 0.07644 / 0.07403`；最终 L1 `0.18577`。
- **受控比较**：旧 E1 最终 MSE `0.0740186`，显式语言版 `0.0740320`，差约 `+0.018%`，动作回归基本严格持平；总 wall time 9 分 41 秒。
- **资源**：peak allocated/reserved `2.633/3.643 GiB`，相对旧版约增加 10 MiB reserved；总参数只增加约 0.526M。
- **结论边界**：是否保留结构仍由固定 32 样本 correct/shuffled/zero 门禁决定，不能只依据持平的平均 action MSE。

### 2026-09-11 — Explicit-language fixed 32-sample text gate passed, with caveat

- **结果**：correct/shuffled/zero action MSE 为 `0.0815586 / 0.0816160 / 0.0827004`，满足预注册的 correct 同时优于 shuffled 与 zero 判据，status=pass。
- **效应量**：shuffled 相对 correct 退化 `0.0704%`（绝对 `+5.743e-5`），zero 退化 `1.4000%`（绝对 `+1.142e-3`）；prediction MSE vs correct 为 `4.043e-6 / 2.146e-4`，显著高于旧结构但 shuffled 效应仍弱。
- **重要限制**：固定等距索引抽到的 32 条 instruction 全部属于 black-bowl-to-plate 任务族，且含大量重复/近义文本；derangement 虽无索引自匹配，却可能发生语义自匹配。因此本结果证明显式路径已产生文本依赖，但还不是强跨任务 grounding 证据。
- **判决**：允许进入下一实验阶段，同时必须先把门禁升级为跨任务/语义去重的 stratified shuffle，并保留当前结果与规则，禁止覆盖或事后隐藏。
- **产物**：`results/acrosswam2/e1_lang_ddp2000_text_gate_n32.json`，checkpoint SHA-256 `d218c6d0d56eb12e79e78da4b1bef90682e218c2ac09f59aa93e5f11181f2324`。

### 2026-09-11 — Replanned the next 30 days from verified E1 evidence

- **完成内容**：新增 `docs/acrosswam2_month_plan_20260911_20261010.md`，逐日覆盖语言门禁、formal target、E2D/E2R/E2W、公平闭环、多seed、flow、第二VLM、VAM2握手、RoboTwin、部署审计和论文v1。
- **计划原则**：以当前已验证E1/E1-Lang结果为起点；为语言、formal E2、Residual与VAM2分别设置Go/No-Go；保留三条诚实收敛路线，失败不通过延长训练或删除负结果掩盖。
- **文档迁移**：旧九月计划标记为历史计划；README更新为已完成4卡E1训练且跨任务/闭环仍待验证的真实状态，并指向新权威计划。

### 2026-09-11 — G1 cross-task language gate redesign frozen before coding

- **诊断**：LIBERO metadata 含 1,693 episodes、40 条精确任务；旧 `global_tail@1%` 的 16 个 validation episodes 虽覆盖 8 条精确 instruction，但全部属于 black-bowl-to-plate 单一语义族。旧 E1/E1-Lang checkpoint 保留为工程结果，不再作为跨任务 grounding 冻结证据。
- **设计变更**：在 `docs/idea_report.md` 与 `docs/implementation.md` 预注册 `task_stratified` episode split、128 样本/8 family 门槛、精确去重、语义非自匹配、3 permutation seeds、逐任务指标和 task-cluster bootstrap 95% CI。
- **公平性决定**：新 split 需要从头重训 E1 与 E1-Lang；不允许用旧 global-tail checkpoint 在新 held-out 上选择结构，也不将两种 split 的 validation 数值直接比较。

### 2026-09-11 — Implemented deterministic task-stratified episode split

- **代码**：`LeRobotSingleDataset` 新增 `val_split_strategy`/`val_split_seed`，实现基于 SHA-256 的每任务稳定 episode 选择；每个至少含 2 个 episode 的任务最少保留 1 个 validation episode并至少保留 1 个训练 episode。旧 `tail` 模式保持兼容。
- **可评测身份**：single/mixture dataset 新增 decode-free `sample_identity`，供门禁先扫描 task/episode/step 再选择样本，避免为建立 manifest 解码全量视频。
- **配置**：全部 AcrossWAM2 LIBERO 配置统一切换到 `task_stratified@1%, seed=2026`；后续 E1/E2 不得回退到 global-tail。
- **测试**：新增稳定性、task coverage、train/validation 保留和 tail 向后兼容测试；待执行专项与真实 metadata 审计。

### 2026-09-11 — Real LIBERO task-stratified split audit passed

- **专项测试**：`tests/acrosswam2/test_dataset_split.py` 为 `3 passed`；稳定哈希、每任务 coverage、train 保留和 tail 兼容均通过。
- **真实数据**：task-stratified split 得到 train `1,653 episodes / 266,574 steps`、validation `40 episodes / 6,891 steps`，episode overlap 为 0；40 条精确任务各贡献 1 个 held-out episode。
- **真实解码**：`tools/acrosswam2/audit_dataset.py` 在新 split 上通过一批真实视频/action contract，输出 `/tmp/acrosswam2_stratified_dataset_audit.json`。下一步实现 schema-v2 文本门禁，再用该 split 重训公平 E1/E1-Lang。

### 2026-09-11 — Implemented schema-v2 stratified text gate

- **采样与manifest**：新增纯函数工具 `text_gate_utils.py`，实现文本规范化、LIBERO语义 family、task-balanced round-robin、sample identity 去重和独立 manifest hash；evaluator 默认固定 128 样本、至少 8 families。
- **反事实约束**：3 个独立 permutation seeds 通过二分匹配构造一一 semantic derangement，禁止索引自匹配、规范化文本相同、同 family 及 token Jaccard 超阈值映射；不能完全匹配时 fail closed。
- **统计**：推理改为可控小 batch；输出逐样本/逐task masked MSE/L1、3-seed shuffled 汇总、prediction delta、task-cluster bootstrap 95% CI、checkpoint/config/manifest hash。
- **验证**：相关语法编译通过；`test_text_gate_utils.py + test_dataset_split.py` 合计 `7 passed`。下一步先在新 split 上做小规模真实 checkpoint end-to-end dry run，再启动公平重训。

### 2026-09-11 — Schema-v2 end-to-end dry run and full regression passed

- **dry run**：旧 E1-Lang checkpoint 在新 task-stratified split 上完成 16 样本/16 exact tasks/9 semantic families、3 permutation seeds 的全链评测；所有 semantic derangement 合法，模型加载、分批推理、逐样本统计、manifest 和 bootstrap 输出均成功。
- **非效果结论**：dry run correct/shuffled/zero MSE 为 `0.0424209 / 0.0431301 / 0.0422410`，status=fail；旧 checkpoint 训练时见过新 held-out 中的部分 episode，因此该数值仅验证工具，不进入论文表。
- **回归**：launcher shell syntax、Python compile 通过；`tests/acrosswam2` 全量 `43 passed, 2 warnings in 101.05s`。
- **执行入口**：新增 `strat_ddp2000` 与 `strat_lang_ddp2000`，固定 4 卡、2,000 steps、250-step validation、20 validation batches 和新 split。

### 2026-09-11 — Prepared sequential G1 paired training job

- **脚本**：新增 `run_g1_stratified_pair.sh`，严格限制 `CUDA_VISIBLE_DEVICES=0,1,2,3`，先运行 E1 baseline，只有成功退出后才运行 E1-Lang；两臂使用各自固定 run timestamp 和独立日志。
- **失败语义**：`set -euo pipefail` 保证 baseline/DDP/tee 任一失败都会停止，不会在基线损坏时继续语言臂。

### 2026-09-13 — Formal schema-v2 cross-task text gates completed

- **共同协议**：E1 与 E1-Lang 使用同一 manifest SHA-256 `c9b959367befaaf29012397ea80677984361f38ae1b34fed6f72e672432e4b48`，覆盖 128 samples、40 exact tasks、17 semantic families 和 3 个完全合法的 semantic derangements。
- **E1 baseline**：correct/shuffled/zero MSE `0.0582261 / 0.0584070 / 0.0583558`，相对退化 `+0.311% / +0.223%`；形式 status=pass，但 zero task-bootstrap CI `[-3.75e-6, 2.509e-4]` 跨 0，statistically_supported=false。
- **E1-Lang**：correct/shuffled/zero MSE `0.0586384 / 0.0588268 / 0.0585040`；shuffled 退化 `+0.321%`，zero 反而改善 `0.229%`，status=fail。40 tasks 中 shuffled/zero 仅 18/16 个呈正向退化，不能冻结显式语言结构。
- **产物**：`results/acrosswam2/g1_text_gates/e1_baseline_text_gate_v2_n128.json` 与 `e1_lang_text_gate_v2_n128.json`，均保留逐样本、逐任务、checkpoint/config/manifest hash 和 bootstrap 结果。

### 2026-09-13 — Pre-registered the single allowed G1 language correction

- **范围**：已先更新 `docs/idea_report.md` 与 `docs/implementation.md`，仅加入训练期 cross-task hard-negative margin ranking；不改结构、split、seed、LR、2k steps、dropout 或评测 manifest。
- **固定超参**：`language_rank_weight=0.1`、`language_rank_margin=0.005`；text-dropout 行及 batch 内无不同规范化任务来源的行 mask 掉。
- **停止规则**：修正版若仍不能使 correct 稳定优于 shuffled/zero，则回退 E1 baseline 并记录显式语言负结果，不再进行第二次语言超参搜索。

### 2026-09-13 — Implemented the single G1 hard-negative correction

- **Collator**：显式启用时复用同一批图像，生成不同规范化任务的 `negative_input_ids/attention_mask/instructions`；text-dropout 行及无可用不同任务的行通过 `language_rank_mask` 排除。validation 不生成负分支。
- **Backend**：仅 `language_rank_weight>0` 时执行第二次 text-conditioned context/action forward，计算逐样本 masked-MSE margin ranking；weight=0 的既有路径不增加计算。无 active row 时保留零值可导图，避免 DDP unused parameter。
- **配置**：新增唯一修正配置 `acrosswam2_libero_explicit_language_hard_negative.yaml`，固定 weight `0.1`、margin `0.005`，其余结构/split/seed/LR/2k steps 与 E1-Lang 一致；新增 single2 与 4-card launcher stage。
- **测试**：相关 Python compile 通过；collator/leakage/contracts/split 专项 `17 passed`，覆盖 train-only、dropout mask、negative batch contract 和 ranking backward。

### 2026-09-13 — Hard-negative 2-step smoke exposed and closed an eval-only gap

- **训练门禁**：真实 LIBERO/Qwen 单卡 2-step forward/backward/checkpoint 成功；step 1 `total_loss-action_loss=5.11e-4`，证明 weighted ranking loss 实际进入优化图，峰值显存约 `2.155 GiB`。
- **发现**：validation collator 按设计不产生 negatives，但 backend 在 eval mode 仍尝试 ranking，导致 forward loss metrics 被 warning 跳过；独立 action MSE 未受影响。
- **修复**：ranking 现仅在 `self.training` 且 weight>0 时执行；eval 保持纯 correct action/world forward。补充 eval-without-negative 回归测试，待专项测试结果确认后启动 2k。

### 2026-09-13 — Hard-negative correction regression passed and safe GPU queue prepared

- **修复验证**：eval-without-negative 专项 `9 passed`；全量 `tests/acrosswam2` 为 `45 passed, 2 warnings in 36.75s`，launcher/waiter shell syntax 与 Python compile 均通过。
- **可观测性**：trainer 新增 rank loss、active fraction、margin satisfaction 和 negative action MSE 的稳定日志键。
- **资源安全**：GPU 1/2 当前由 `/opt/onevl-env-v1/bin/python` 占用约 9.4 GiB 且利用率约 43–46%，不抢占、不终止。新增安全队列脚本，要求 GPU 0–3 连续三次低于 1 GiB 且利用率≤5% 才启动 4-card 2k；最长等待 12 小时。
- **自动收尾**：训练成功后脚本从 best pointer 读取 checkpoint，并自动运行同一 128-sample schema-v2 manifest 门禁；任一环节失败即停止。

### 2026-09-13 — Two-GPU 200-step hard-negative DDP gate passed

- **协议**：仅使用空闲 GPU 0/3，per-device batch 2、gradient accumulation 2，保持 effective batch 8；该 run 只作工程门禁，不进入效果表。
- **结果**：完成 200 optimizer steps、4 次实时 validation、best/periodic/final checkpoint，无 NaN/OOM/DDP reduction error；validation best MSE 从 `0.126836@50` 改善到 `0.112476@200`。
- **ranking 可观测性**：有效 batch 中 `language_rank_active_fraction` 为 `0.5–1.0`，ranking loss 约 `0.0022–0.0056`；随机同任务或 dropout batch 会按设计显示 active=0 而非构造伪负例。
- **资源**：峰值 allocated/reserved 约 `2.633/3.602 GiB` 每卡。正式 4-card 2k 仍在安全队列等待 GPU 1/2 释放。

### 2026-09-13 — Formal hard-negative correction completed; G1 closed negative

- **训练**：安全队列在 GPU 条件满足后自动完成 4-card、2,000-step hard-negative run；best checkpoint 为 step 2000，task-stratified validation action MSE/L1 `0.0530138 / 0.157391`，峰值 allocated/reserved `2.633/3.686 GiB`。
- **门禁**：复用共同 manifest SHA-256 `c9b959367befaaf29012397ea80677984361f38ae1b34fed6f72e672432e4b48`，覆盖 128 samples、40 exact tasks、17 families、3 semantic derangements。correct/shuffled/zero MSE `0.0600879 / 0.0602370 / 0.0599283`；zero 仍比 correct 低 `0.266%`，status=fail、statistically_supported=false。
- **停止判决**：唯一预注册修正未通过，按计划回退 task-stratified E1 baseline，显式语言 FiLM 与 ranking 登记为负结果；不再进行第二轮语言超参搜索。后续 E2 固定 canonical no-explicit-language 接口，只改变 world mode。
- **资源策略更新**：用户确认后续无需等待 GPU 完全空闲；只要限定使用 0–3、单卡剩余显存达到预设安全阈值且不终止/抢占其他任务，即可启动本项目实验。

### 2026-09-13 — Formal OpenCLIP target adapter design frozen before implementation

- **诊断**：E2D/E2R 当前仍配置 `synthetic_patch`，formal contract 会拒绝启动；本地 OpenCLIP checkpoint 及 `open_clip_config.json` 完整存在，但 `qwen35vla311` 尚无 `open_clip` Python 包。
- **设计**：formal target 固定为 `openclip_convnext_large_d_320` 的 spatial feature map；使用 checkpoint 指定的 320 分辨率与 mean/std，固定 64 spatial slots、512 canonical dim，direct/residual 共用相同冻结视觉 trunk 和确定性 projector。
- **边界**：教师只用于训练/validation target，不进入部署推理；严格视觉权重加载、预处理/权重/projector hash 与 golden tensor 是 G2 前置门。失败时禁止回退 synthetic target 生成正式结果。

### 2026-09-13 — Implemented and audited the formal OpenCLIP spatial target

- **实现**：新增 `OpenCLIPConvNeXtSpatialEncoder`，直接以 timm 构造 OpenCLIP checkpoint 对应的 `convnext_large@320` visual trunk，严格加载 `visual.trunk.*` 全部权重；输入强制有限 `[0,1]`、按 checkpoint mean/std 归一化，最后 feature map 做确定性 8×8 pooling，输出 64×1536 spatial tokens。
- **canonical projection**：`FrozenFutureTargetEncoder` 新增固定 seed `20260913` 的 row-normalized 1536→512 projector，使用 `fork_rng` 不污染训练 RNG；配置维度与 native dim 不一致时 fail closed。projection SHA-256 为 `c7b641a16c957bd17c2e9e80fcc544b3375dc02bcc3e5e810b029cbaebce624c`。
- **资产审计**：checkpoint/config SHA-256 分别为 `4572137af44b2e26f01f638337a59688ec289e9363e15c08dde16640afb86988` / `d90f9366b9ef73c1cc1d8c6ecadbd91ce1f4b421a6b15ed3428d0720a613040c`；golden 输出 `[1,1,64,512]`、finite、重复运行 bit-exact，双前向 `0.719s`、峰值 `0.798 GiB`。
- **配置/工具**：新增公平的 E2D/E2R OpenCLIP 配置、资产审计器和基于 free-memory≥16GiB 的 launcher；资源门不再要求 GPU 完全空闲或低利用率，但始终只使用获批 0–3 且不抢占现有进程。

### 2026-09-13 — E2D/E2R real-target two-step smoke passed; compact teacher checkpoint fixed

- **E2D**：真实 LIBERO + OpenCLIP 两步 forward/backward/validation 通过；step-1 action/future/anchor validation 为 `0.37227 / 1.35122 / 1.94937`，峰值 allocated/reserved `3.250/3.357 GiB`。两步数字仅为连通性证据。
- **诊断与修复**：首个 E2D run 把外部冻结 OpenCLIP 教师重复写入 best/periodic/final/final_model，产物约 12GiB。先更新设计，再让 AcrossWAM2 `state_dict` 排除 `policy_backend.target_encoder.*`，严格 resume 时从配置重建的外部教师补齐；target 不在 optimizer 中，因此训练状态不丢失。
- **E2R复验**：修复后 E2R 两步训练/validation/checkpoint 全链通过；step-1 action/future/anchor validation 为 `0.83139 / 2.40254 / 2.00845`，峰值 allocated/reserved `3.250/3.357 GiB`。best checkpoint 含 723 tensors、0 个 target teacher tensor；单 model snapshot 由包含教师时约 2.69GiB 降至 1.89GiB。
- **测试**：target 专项 `6 passed`；compact strict-load 专项通过。E2D/E2R 两步因不同随机初始化/样本顺序不可作效果比较，下一门是同 seed 的 4-card 200-step paired smoke。

### 2026-09-13 — G2 OpenCLIP contract/regression passed; paired DDP smoke launched

- **公平性合同**：`e2_openclip_contract_smoke.json` 通过；E2D/E2R 除 `experiment_id` 与 `world.mode` 外的模型合同完全一致，共用 comparison group、OpenCLIP target、时距 `[0.2,0.4]s`、64×512 slots、action head、split、seed、optimizer 与 200-step 预算。
- **回归**：`tests/acrosswam2` 全量 `48 passed, 2 warnings in 47.27s`；覆盖 target 时间/值域/确定性 projector、compact checkpoint strict load、world modes、泄漏、语言门、split 与 resume。
- **启动**：在 GPU 0–3 均远高于 16GiB free-memory 门槛时，启动 tmux `acrosswam2_g2_e2_paired`；按固定顺序先 E2D 后 E2R，各 4-card DDP 200 steps，日志写入 `logs/g2/e2_openclip_paired_ddp200.log`。资源门只检查安全剩余显存，不要求独占或利用率为零。
- **依赖卫生**：PyPI SSL 不可用时下载的 OpenCLIP/ftfy/wcwidth 源码仅用于诊断；正式 adapter 只依赖环境已有 `timm`，三份临时 source fallback 已加入 `.gitignore`，不会误传到项目 Git。

### 2026-09-13 — E2D/E2R OpenCLIP 4-card 200-step paired smoke completed

- **完整性**：两臂均完成 200 optimizer steps、4 次实时 validation、best/periodic/final checkpoint 与 final model；无 NaN、OOM、DDP reduction error，结束后 GPU 0–3 全部释放。
- **E2D Direct**：best=`step 200`，validation action MSE/L1 `0.147957 / 0.246572`，future MSE `0.627473`，anchor MSE `0.754390`；rank-0 peak allocated/reserved `3.501/5.283 GiB`，steady model time `0.193s`。
- **E2R Residual**：best=`step 200`，validation action MSE/L1 `0.110737 / 0.242134`，future MSE `0.614682`，anchor MSE `0.758104`；rank-0 peak allocated/reserved `3.502/5.139 GiB`，steady model time `0.188s`。
- **初步信号**：同合同 smoke 中 E2R 相对 E2D 的 action MSE 低 `25.16%`、future MSE 低 `2.04%`，但 anchor MSE 高约 `0.49%`。这是 200-step 工程/方向信号，不是成功率结论；尚缺 E2W 等参数容量对照、完整 validation、闭环与多 seed，禁止据此宣称 residual 已成立。
- **资源策略验证**：启动门只要求每卡 free-memory≥16GiB，实际峰值 reserved≤5.3GiB；无需等待完全空闲的策略在本轮稳定完成。

### 2026-09-13 — E2W capacity control frozen before implementation

- **参数审计**：固定 L1 action head depth=4 为 `17,172,512` 参数，E2R world student 为 `19,517,952`，两臂共有 fusion=`1,053,697`，因此 E2W action-only target 固定为 `36,690,464`，不重复计 fusion、不计训练期 OpenCLIP。
- **配置决定**：E2W 采用 depth=9、FFN dim=1885（ratio=`1885/512`），预计 action head `36,688,997`，相对 target 误差 `0.004%`；满足 ≤1% 的预注册门槛。
- **单变量边界**：E2W world=`none`、future/anchor loss=0；除 action capacity 外，PolicyContext、VLM、split、dropout、action horizon、batch、optimizer、seed、steps 和 validation cadence与 E2D/E2R 一致。backend 将运行时复算参数并 fail closed。

### 2026-09-13 — E2W parameter-matched control implemented and real-data smoke passed

- **实现**：action expert 新增可配置 `ffn_ratio`，E2W 固定 depth=9、FFN dim=1885；配置合同要求声明 `capacity_match_target_params=36,690,464` 与 tolerance=1%，backend 启动时复算并 fail closed。
- **公平性审计**：新增 `tools/acrosswam2/audit_e2_fairness.py`；E2W action head 实测 `36,688,997`，对 E2R 的 action+world target 相对误差 `0.003998%`，受控可部署子系统总参数相对误差 `0.003887%`，审计通过并写入 `results/acrosswam2/g2/e2_fairness_audit.json`。
- **回归**：E2W/contract/leakage 专项 `19 passed, 2 warnings`；补齐 E2W 必须指定参数目标、参数不匹配必须拒绝启动、精确参数计数等覆盖。
- **真实数据 smoke**：单卡真实 LIBERO 两步 forward/backward、实时 validation、best/periodic/final checkpoint 全链通过；step-2 action MSE/L1=`0.455803/0.639636`，峰值 allocated/reserved=`2.501/2.598 GiB`。该两步结果只证明工程连通，不参与效果比较。

### 2026-09-13 — E2W 4-card smoke completed; compact-teacher DDP resume gap found

- **E2W结果**：200-step 4卡 smoke 完成，best=`step 200`，validation action MSE/L1=`0.111024/0.238449`；峰值 allocated/reserved=`2.705/3.744 GiB`，best/periodic/final checkpoint 均完整，无训练期 NaN/OOM/DDP 错误。
- **三臂早期对照**：E2R `0.110737` 与等参数 E2W `0.111024` 基本持平（E2R仅低约 `0.26%`），因此 residual 的 200-step 信号尚不能排除容量解释；仍禁止成功率/核心贡献宣称。
- **resume失败定位**：E2D resume+1 在加载 step-200 时 fail closed。原因不是 checkpoint 损坏，而是 Accelerate safetensors loader 在 DDP wrapper 层先把被有意省略的外部 OpenCLIP teacher 判为 missing，未进入 framework 的 strict compact-load 补齐路径。E2R/E2W未继续启动。
- **修复边界**：采用一次性 Accelerate load pre-hook，对 unwrapped AcrossWAM2 做允许前缀受限的 strict compact load；其他 training state 继续走 Accelerate 原生恢复。不得用全局 `strict=False` 掩盖真实 checkpoint 缺项。

### 2026-09-13 — Compact resume fixed, all E2 resume gates passed, G2 signed

- **严格修复**：load pre-hook 对 compact keys 做集合审计，并只恢复能由相同 storage/offset/shape/stride/dtype 证明的 safetensors tied alias（Qwen `lm_head.weight`）；其他缺失/多余键仍 fail closed。专项测试覆盖外部模块省略和 tied alias。
- **三臂 resume+1**：E2D/E2R/E2W 均从完整 `steps_200` 恢复，日志确认 `completed_steps=200` 与 skipped micro-batches=200；完成 step 201，并生成 complete `steps_201`、`final_step_201`。compact OpenCLIP teacher 恢复峰值仍低于 4.9 GiB reserved。
- **正式数据冻结**：生成强内容 manifest `manifests/libero_task_stratified_seed2026.json`，自哈希 `82606248984134d6e0f8b42f1718bfe7069093b539d38171a287332901ca4be6`；覆盖 15 个 meta/data/video 文件及 1,693 episode 的 split 身份。formal config 现强制 manifest 存在/schema/hash 正确。
- **persistence链**：固定16样例、两个 horizon 的 feature-world evaluator 可运行并生成三联图。200-step E2D/E2R future feature MSE 仍显著差于 persistence，登记为早期负信号；OpenCLIP 无可逆像素 decoder，因此 PSNR/SSIM/LPIPS/RGB sampling 明确 N/A，等待 VAM2/VAE provider。
- **G2**：formal seed-0 三配置公平性审计通过，E2W与E2R受控部署子系统参数误差 `0.003887%`；全量 `53 passed, 2 warnings`。已形成 `docs/reports/G2_FORMAL_E2_READINESS_20260913.md` 并签署 G2，允许按 E2D→E2R→E2W 启动 2,000-step formal 训练；G3仍关闭。

### 2026-09-13 — Formal E2 seed-0 completed; offline residual claim remains unproven

- **训练完整性**：E2D/E2R/E2W 均完成 4-card、2,000-step 正式训练与 8 次实时 validation，三臂 best 均为 step 2000；best/periodic/final/final_model 产物完整，无 NaN、OOM 或 DDP 错误。
- **动作指标**：E2D/E2R/E2W validation action MSE 为 `0.0527082 / 0.0513415 / 0.0513983`。E2R 比 E2D 低 `2.59%`，但只比等参数 E2W 低 `0.11%`；E2R/E2W 相对 canonical E1 分别低约 `1.09% / 0.98%`。因此 residual 贡献未从容量解释中分离。
- **世界指标**：固定 16 样本上，E2D 与 E2R 在 0.2/0.4 秒的 future-feature MSE 均明显差于 persistence；E2D (`0.1892/0.1884`) 反而好于 E2R (`0.2116/0.2119`)，但动作 MSE 略差，暴露世界预测与控制收益解耦。
- **文本门禁**：128 samples、40 exact tasks、17 families、3 permutations 下，E2D raw fail，E2R/E2W raw pass，但三者 `statistically_supported=false`，prediction delta 仅 `1e-6–1e-5` 量级；不作 grounding 声明。
- **评价边界**：OpenCLIP feature branch 不可逆，RGB sample/PSNR/SSIM/LPIPS 继续登记为 N/A，等待 VAM2/VAE。形成 `docs/reports/E2_SEED0_OFFLINE_20260913.md`；G3 仍关闭，下一步仅进入 LIBERO 部署接口与单 episode smoke。

### 2026-09-13 — AcrossWAM2 production deployment and one-episode LIBERO gate passed

- **发现并修复 checkpoint 配置身份缺陷**：access tracker 曾在每次存档后用访问子集覆盖 `config.yaml`，导致已有 E2R 权重加载成默认 `E0/world=none` 并严格报 world keys unexpected。现冻结 `config.json/config.yaml` 为完整不可变 reload source，访问诊断改写 `accessed_config.yaml`；framework/server client 两条读取链均优先完整 JSON。
- **轻量部署**：生产 loader 新增 AcrossWAM2 `inference_only` 构造，E2R 不再实例化或搬运训练期 OpenCLIP teacher。GPU smoke 返回有限 `[1,50,32]` 动作，部署参数 `899,720,801`，峰值 allocated `1.980 GiB`，加载 `19.86s`、首个随机图像请求 `20.61s`；CPU 同链亦通过。
- **协议修复**：LIBERO client 可从 `framework.acrosswam2.action.horizon` 读取固定 50-step horizon；AcrossWAM2 runner 接受共享 websocket 的 `return_intermediates` 参数。首轮闭环暴露该参数缺口后 fail closed，修复并保留失败日志。
- **单回合门禁**：修复后 E2R 在 `libero_spatial/task0/episode0` 完成服务器加载、metadata 一致性、状态归一化、图像+文本请求、32→7D 动作截取、50-step cache、250 simulator steps、结果 JSONL 与失败视频落盘。回合 success=0 只表示工程门通过，不作为效果结果。
- **回归**：新增 inference-only、完整配置优先级、action horizon 与 websocket 参数测试；AcrossWAM2 全量回归在部署首轮修改后为 `56 passed`，后续定向修复测试继续通过。

### 2026-09-13 — First paired LIBERO screen completed without residual separation

- **协议**：`libero_spatial` tasks 0–1、每任务 episodes 0–4、seed 0、每臂单 worker、统一 execution chunk=8；E1/E2D/E2R/E2W 分别共享容量运行在 GPU 0/1/2/3，episode keys 完全配对。
- **结果**：E1/E2D/E2R/E2W 分别为 `1/10、1/10、1/10、0/10`，即 `10%/10%/10%/0%`。三种成功发生在不同 episode；E1 vs E2D/E2R McNemar p 均为 1，E2R 未显示优于 E1 或 Direct。
- **边界**：样本量只有每臂10回合，结果用于证明闭环链、配对协议和非完全饱和，不满足 G3。已冻结下一轮为同 suite 全10任务×10 episodes 的扩大 screen，不根据单个成功案例调参。

### 2026-09-13 — Expanded paired LIBERO screen launched under shared-memory policy

- **执行**：已在 tmux `g3_screen` 启动 `libero_spatial` 全10任务×每任务10 episodes、seed 0、execution chunk=8 的 E1/E2D/E2R/E2W 四臂配对 screen；四臂分别使用物理 GPU 0/1/2/3 和独立端口。
- **资源条件**：启动时 GPU 0–3 free memory 分别约 `80.2/38.9/50.7/64.2 GiB`，均超过 12 GiB 门槛；不要求完全空闲，也未终止或抢占任何既有进程。
- **可恢复观测**：主日志 `logs/g3/e2_libero_spatial_t10e10.log`，退出状态 `logs/g3/e2_libero_spatial_t10e10.status`，run tag `20260913_paired_screen_spatial_t10e10_chunk8`。确认四个 policy server 进程均已存活后才登记启动。
- **回归**：checkpoint/config identity、inference-only target omission、LIBERO horizon 与 websocket 参数修复后的 `tests/acrosswam2` 全量为 `58 passed, 5 warnings`；warnings 为 SWIG deprecation 与 sandbox NVML 初始化，不影响功能。

### 2026-09-14 — Expanded paired screen completed at floor; G3 provisional NO-GO

- **完整配对结果**：`libero_spatial` 全10任务×10 episodes、seed 0、execution chunk=8，共100个完全配对 episode/臂。E1/E2D/E2R/E2W 分别为 `1/100、2/100、1/100、1/100`，即 `1%/2%/1%/1%`。
- **统计结论**：E1 vs E2D/E2R/E2W 的 exact McNemar p 均为 `1.0`；成功发生在不同 episode，E2R 没有同时超过 E1、E2D 与等参数 E2W。当前 setting 近地板，不能支撑 residual 成功率主张。
- **证据路径**：原始运行与配对汇总位于 `results/eval_runs/libero/acrosswam2_e2_paired_screen/20260913_paired_screen_spatial_t10e10_chunk8/`。该结果保留为2,000-step机制筛查负证据，不删除、不挑选成功回合。

### 2026-09-14 — World-use causal audit shows near-inactive world route

- **协议**：E2D/E2R best checkpoint 在同一128个 task-stratified validation 样本上运行 `default/gate_zero/future_zero/future_batch_shuffle/future_time_swap` 五臂，固定 observation、state、action target 与 L1 推理路径。
- **E2D**：learned gate=`0.017801`；default action MSE=`0.0637626`，gate-zero 相对 default 的 prediction MSE 仅 `2.26e-6`，future-zero/batch-shuffle 更低至 `3.74e-7/1.42e-7`。
- **E2R**：learned gate=`0.017785`；default action MSE=`0.0610471`，gate-zero prediction MSE 仅 `2.85e-6`，future-zero/batch-shuffle 为 `4.52e-7/1.45e-7`。
- **解释**：gate 基本停留在 sigmoid(-4) 初始化附近，动作预测对 world token 干预几乎不敏感，因此 offline MSE 小幅变化不能归因于未来条件。`future_time_swap` 仅重排展平 token，在当前无显式时间位置编码的 cross-attention 中具有集合置换不变性，结果约 `4e-15` 属预期结构诊断而非时序鲁棒性证据。
- **证据路径**：`results/acrosswam2/formal_e2/world_causal_e2d_s0.json` 与 `results/acrosswam2/formal_e2/world_causal_e2r_s0.json`。

### 2026-09-14 — Mature E1 recovery run frozen and queued

- **决策**：暂停直接扩展2k多seed。历史紧凑WAM1使用25k steps、effective batch 128与full-backbone SFT，而当前2k screen只有effective batch 8且adapter-only；闭环地板首先说明控制底座未成熟，不构成世界结构公平结论。
- **新合同（初稿）**：增加 `E1-MATURE-S0`，world=none、L1 head、seed0、4卡DDP、25k steps、full Qwen3.5 fine-tuning、held-out stratified validation、validation选best、2,500步完整断点。
- **资源策略**：GPU 0–3 满足安全剩余显存即可启动，不等待利用率归零，也不终止其他用户进程；正式训练前自动执行同batch的2-step smoke。
- **实现**：配置 `starVLA/config/training/acrosswam2_libero_e1_l1_mature_formal_s0.yaml`，可恢复启动器 `experiments/run_scripts/run_e1_mature_formal.sh`。只有E1脱离闭环地板后，才在同一成熟合同下重训E2D/E2R/E2W。

### 2026-09-14 — E1 batch-32 throughput gate aborted before formal launch

- **实测**：单GPU full-backbone、per-device batch32的首个optimizer step耗时 `86.79s`（data=`14.35s`，model=`72.44s`），显存仍安全但25k投影约25天，超过剩余月度窗口。
- **处置**：只终止本项目的tmux smoke；未进入4卡formal、未生成可用于效果选择的checkpoint，也未影响其他用户作业。失败/中止目录和日志原样保留。
- **合同修订**：E1-MATURE-S0改为per-device batch2、4卡effective batch8、full-backbone、25k updates，资源门槛回到每卡16GiB。该实验定位“更多updates + full fine-tuning能否使控制底座脱离地板”，不宣称与历史WAM1具有相同sample exposure。

### 2026-09-14 — Throughput projection corrected; effective batch 128 restored

- **纠错**：上一条将batch32首步 `86.79s` 直接外推25k是错误的，因为它混入一次性编译/初始化。按append-only原则保留原记录，并以本条覆盖其决策含义。
- **专用探针**：在不每步validation的三步single-GPU探针中，step1=`21.67s data + 25.92s model`；step2=`6.54s + 0.748s`；step3=`7.48s + 0.729s`。显存峰值约9.24GiB reserved，batch32计算路径可行。
- **最终冻结**：恢复per-device batch32、4卡effective batch128、full-backbone、25k steps，正式run timestamp改为 `e1_mature_bs128_s0`，避免与已中止的batch2局部目录混淆。formal使用每rank 4个data workers缓解解码开销；启动后以真实DDP稳态重新估算ETA。

### 2026-09-14 — E1-MATURE-S0 formal 25k launched on shared-capacity GPUs

- **启动条件**：GPU 0–3 启动前free memory为 `80.7/81.2/81.2/81.2 GiB`，全部超过24GiB门槛；门禁只看安全容量，不要求完全空闲或零利用率，也未终止任何外部进程。
- **正式合同**：4卡DDP、per-device batch32、effective batch128、25,000 updates、1,500 warmup、full Qwen3.5-0.8B fine-tuning、held-out task-stratified validation、`val/action_mse`选best、每2,500步完整断点。
- **健康检查**：四rank均完成加载，无OOM、NaN或DDP错误。首步含一次性初始化为 `42.40s model`；step2以后稳态model time约 `0.75--0.79s/step`，prefetch后rank-0 data time约 `0.001--0.002s`，峰值显存约 `14.8 GiB/card`，预计纯训练约5--6小时（另加validation/checkpoint I/O）。
- **可恢复入口**：tmux socket/session=`/tmp/acrosswam2.sock:e1_mature`；日志 `logs/g3/e1_mature_bs128_s0.log`；状态 `logs/g3/e1_mature_bs128_s0.status`；run目录 `results/acrosswam2/e1_mature_bs128_s0+acrosswam2_libero_e1_l1_mature_formal_s0/`。launcher会在失败后从最高完整checkpoint恢复，不接受临时目录。

### 2026-09-14 — Validation-best deployment export and postflight queue implemented

- **缺口修复**：trainer的`final_model/pytorch_model.pt`是last-step，而闭环合同要求validation-best。新增 `tools/acrosswam2/export_best_deploy.py`，严格读取同run内 `checkpoints/best_checkpoint.json`，要求complete marker，并将选中的safetensors转换为独立`.pt`部署包，同时复制immutable config与dataset statistics、记录输入输出SHA-256和选择指标。
- **tied-weight处理**：safetensors合法省略Qwen `lm_head.weight`别名；exporter从同storage语义的`embed_tokens.weight`恢复别名后再torch.save，使production loader的strict deploy-key audit保持成立而不复制底层storage。
- **自动后处理**：新增 `experiments/run_scripts/run_e1_mature_postflight.sh`。仅当训练状态=0且`final_step_25000`完整后，按顺序执行best export、inference-only deployment smoke、128样本correct/shuffled/zero门禁、单episode LIBERO工程门、全10任务×10 episodes闭环。各阶段只在GPU0可用显存≥12GiB时进入，不要求完全空闲。
- **队列状态**：postflight已在tmux `/tmp/acrosswam2.sock:e1_postflight`等待训练；日志/状态为 `logs/g3/e1_mature_postflight.log/.status`。训练失败会fail closed，不会误评残缺权重。
- **回归**：新增best-pointer路径逃逸、incomplete checkpoint、幂等hash、tied alias测试；AcrossWAM2全量 `61 passed, 2 warnings`。

### 2026-09-14 — E1-MATURE first live validation checkpoint

- **step 500**：train action L1 loss=`0.0267895`，held-out `val/action_mse=0.0398408`、`val/action_l1=0.139507`；best pointer指向complete `best_step_500`。相较旧2k adapter-only E1的约`0.0519` validation MSE，早期离线指标已有明显下降，但尚未做闭环，不能推断成功率。
- **实际吞吐修正**：batch128 DDP在形状warm-up后多数step约`1.0--2.0s`，偶有新形状编译尖峰；首500步连同首次validation和best checkpoint写盘约13分钟。最终wall-time预计更接近10--12小时而非启动时的5--6小时，postflight队列无需人工介入。
- **资源健康**：训练峰值模型侧reserved约10.67GiB/rank；best checkpoint保存期间rank0临时显存升高但仍远低于80GiB容量，无OOM/NaN/DDP错误。

### 2026-09-14 — GPU admission policy clarified

- **用户确认**：后续训练/评测不等待GPU完全空闲；只要指定GPU `0,1,2,3` 的可用显存达到实验安全阈值，且不终止、不抢占其他用户进程，即可进入实验。
- **当前实现**：正式E1训练按每卡free memory `>=24 GiB`门禁，postflight单卡评测按GPU0 free memory `>=12 GiB`门禁；两者均不检查“零进程/零利用率”。本轮无需重启正在运行的E1。

### 2026-09-14 — Second architecture C0 and adapter fixture conformance

- **候选决策**：选择本地 Qwen3-VL-2B-Instruct (`/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/qwen3_weights`) 作为第二架构。完整权重SHA-256=`7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0`；625个BF16 tensors、2,127,532,032 elements。由于它与Qwen3.5同属Qwen lineage，只能证明多架构兼容，不能单独支撑跨厂商通用性。
- **C0**：本地 `transformers==5.3.0` 成功解析 `Qwen3VLConfig`、`Qwen3VLProcessor` 和模型类；真实双图processor smoke得到`input_ids=[1,144]`、`pixel_values=[512,1536]`、两个`image_grid_thw=[1,16,16]`、128个image placeholders。能力与hash清单位于 `manifests/qwen3vl_2b_backbone_capabilities_20260914.json`，结论位于 `docs/reports/SECOND_VLM_CAPABILITY_AUDIT_20260914.md`。
- **实现**：新增 `Qwen3VLPolicyAdapter`，把2048-D原生token压到共享512-D context；image-placeholder连续段严格映射canonical camera rows，数量不匹配fail closed。backend的family判断移入adapter factory，world/fusion/action core没有新增模型特例。
- **证据边界**：fixture级forward/backward、inference processor、camera mapping和freeze/last-K测试已通过，但真实2B权重GPU forward/backward与serialization尚未执行，因此C1仍是PARTIAL，C2仍PENDING。
- **回归**：AcrossWAM2专项测试扩大到`66 passed, 2 warnings`。

### 2026-09-14 — E1-MATURE validation progression through step 1500

- step500/1000/1500 held-out `val/action_mse`依次为`0.0398408 / 0.0354699 / 0.0336745`，`val/action_l1`为`0.139507 / 0.124193 / 0.117978`；三个validation点连续改善。
- 当前best pointer为complete `best_step_1500`，selection metric=`0.033674467887197225`。训练已越过warm-up终点并继续运行，无terminal status；postflight队列的分钟级live heartbeat也持续更新。
- 该离线改善仍不能替代LIBERO闭环；训练结束后必须由validation-best deployment和预注册postflight给出动作底座是否脱离floor的结论。

### 2026-09-17 — Completed mature E1 and immediate GPU567 queue launch

- **重新验真**：原E1训练和postflight均terminal status0；25k完整checkpoint已落盘，validation-best为step11000/MSE0.0248466。Spatial10任务×10episodes为100/100，128样本跨任务文本门禁PASS（shuffledMSE退化12.42%，zero8.57%，两项task-cluster CI均不跨0）。这只证明screen上的动作成熟与离线语言使用，不等同完整LIBERO或闭环语言反事实。
- **最新资源授权**：用户明确指定5/6/7三卡，覆盖旧0–3限制。启动前free为52,247/56,335/52,247MiB，满足每卡36GiB门禁，无需等完全空闲，未终止任何外部进程。
- **正式配置**：新增E2R/E2D/E2W/E1 mature_gpu567_s0四臂，batch32/card×3=96、fullVLM fine-tuning、25k updates、warmup1500、val500/save2500、同seed0/manifest。配置公平性断言PASS；D/R仅world.mode与experiment_id不同。旧batch128E1不作直接归因对照。
- **实际启动**：tmux `/tmp/acrosswam2.sock:mature_gpu567` 于17:14启动；torchrun PID977256，三个rank977378/977379/977380。队列先执行三卡full-recipe200-step资源/梯度门，然后自动E2R→E2D→E2W→E1；日志 `logs/gpu567/mature_queue.log`，各臂独立log/status，queue lock避免重复启动，完整checkpoint支持同run续训。
- **回归**：新增三卡exposure/optimizer一致性、D/R单变量和launcher设备隔离测试，`3 passed`；全部四臂配置契约通过，`git diff --check`通过。
- **报告**：`docs/reports/E1_MATURE_POSTFLIGHT_20260917.md` 记录原E1结果和新三卡对照边界。

### 2026-09-17 — GPU567 real optimizer steps verified

- 三个rank已在5/6/7卡完成真实forward/backward和optimizer更新，17:16:34达到step10，随后继续到step13+；不是仅创建会话或等待资源。
- step10 total loss0.367922、action loss0.065542、future loss1.624810、anchor loss1.398995，均finite；多数稳态step约2.0–3.0s，首次初始化及新形状编译有尖峰。
- rank0模型侧peak allocated15.48GiB、reserved17.76GiB；宿主三卡当前free约30.7/34.7/30.7GiB（含原有其他任务），无OOM/NaN/DDP错误。200-step检查完成后launcher无需人工介入进入独立25k正式run。

### 2026-09-20 — GPU567 mature four-arm training and offline postflight completed

- **训练完整性**：E1/E2D/E2R/E2W全部完成25,000 optimizer steps，四个formal status与总队列status均为0，`final_step_25000`、periodic与best checkpoint完整，无残留训练进程。
- **validation-best**：E1 step12000/MSE`0.0236087634`，E2R step12000/`0.0236911750`，E2D step14000/`0.0238528749`，E2W step10500/`0.0240043582`。E2R比E2D/E2W低`0.678%/1.305%`，但比E1高`0.349%`，因此G3仍未通过。
- **部署导出**：四臂均从各自`best_checkpoint.json`导出可独立加载的`.pt`，四个输出SHA-256已写入`results/deploy/*_mature_gpu567_s0_best/export_manifest.json`；未使用last-step `final_model`替代validation选点。
- **world feature**：128个固定验证样本上，E2D相对persistence的0.2/0.4s MSE改善`8.23%/32.60%`，E2R改善`9.11%/32.77%`；E2R两个horizon均略好于E2D。OpenCLIP不可逆，PSNR/SSIM/LPIPS/RGB video依协议标为N/A。
- **因果门禁**：E2D/E2R learned gate为`0.017496/0.017570`。E2R的gate-zero/future-zero/batch-shuffle使action MSE相对default上升`0.178%/0.397%/0.277%`，大于E2D的对应敏感度，但仍属小效应，不能替代闭环证据。
- **闭环启动**：新增validation-best hash校验和两波三卡调度器`run_e2_mature_gpu567_paired_eval.sh`，合同测试`4 passed`。已在物理GPU5/6/7启动`libero_spatial` 10 tasks×10 trials四臂paired rollout，第一波E1/E2D/E2R policy server进程已存活，E2W将在第二波使用GPU5。
- **非饱和队列**：新增`run_e2_mature_gpu567_nonsaturated_queue.sh`，只在spatial四臂完整status=0后自动启动同协议`libero_10` 10×10四臂评测；已在tmux `mature_gpu567_libero10`排队，不与spacial任务争抢GPU。相关静态合同测试扩展为`5 passed`。
- **报告**：`docs/reports/MATURE_GPU567_SEED0_POSTFLIGHT_20260920.md`固结了checkpoint、hash、feature/persistence、因果干预与主张边界。

### 2026-09-22 — Mature seed-0 paired LIBERO results frozen and schedule revised

- **双套件完成**：GPU5/6/7 的 `libero_spatial` 与非饱和 `libero_10` 四臂配对评测状态均为0，且每臂100个回合、episode keys 完全匹配。Spatial E1/E2D/E2R/E2W=`98/99/97/100`；LIBERO-10=`87/88/84/77`。
- **统计边界**：LIBERO-10 上 E2R 对 E1/E2D 分别 `−3pp/−4pp`，exact McNemar `p=0.648/0.523`；E2D 对 E1 `+1pp`，`p=1.0`。seed-0 未证明 residual 或 direct 的闭环提升，G3 维持 provisional NO-GO，不基于 test success 选点或调参。
- **日程变更**：新增 `docs/acrosswam2_schedule_update_20260922.md` 作为 9月22日—10月10日逐日滚动日程，原 Day 1—30 文本保留历史。GPU 仅用用户最新指定的5/6/7；将语言闭环/世界 gate-zero、seed1/2、多 seed G3、第二 VLM C2、VAM2 握手、RoboTwin、效率与论文均排入关键路径。
- **回归**：`tests/acrosswam2` 全量 `74 passed, 5 warnings`；`git diff --check` 通过。两份 paired summary 和 SHA-256 部署 manifest 已固化在各自结果目录。

### 2026-09-22 — Backbone fixed and VAM2 interface adaptation brought forward

- **用户明确**：AcrossWAM2 首版/论文主干固定 `Qwen3.5-0.8B`；VAM2 是独立可选 teacher/provider 接口而非换 backbone。Qwen3-VL-2B 的 C2 保留跨 VLM 扩展身份，不改变主方法。
- **附件审读**：9月21日 VAM2 汇报写明其侧已有 `VAMInput/VAMOutput` schema，运行时预期输出 video latents/RGB/AMST/feature taps/streaming state，但尚无完整可调用 `vam.forward()`，tap 名称/streaming 格式未冻结。PDF 引用的 `/root/AcrossVAM2.0` 在当前工作区不可读，故标为“同事报告、待真实源码验证”，不伪称跨仓兼容已通过。
- **现有 WAM 差距**：本地 `vam2_provider.py` 已有身份、能力、缓存 key 和 mock provider，但没有 native VAM tensor 桥、`WAMInput/WAMOutput`、真实 runner/golden sample。缺口表写入 `docs/reports/VAM2_NATIVE_INTERFACE_GAP_20260922.md`。
- **日程前移**：`docs/acrosswam2_schedule_update_20260922.md` 升至 v2.2，明确 9/22 立即启动 schema 对照、9/23 开始 WAM 侧 bridge 编码、9/24 C6 mock/fixture 连通与无泄漏，9/30—10/3 真实源码/runner 联调，10/5 golden 验证，10/6 G4。真实权重未到位不阻断先做接口，但 E3 效果仍不得宣称。

### 2026-09-22 — Backfilled completed work into the day-by-day schedule

- **用户要求**：不只列未来计划，也把已完成进展补入逐日日程。
- **处理**：`docs/acrosswam2_schedule_update_20260922.md` 升至 v2.3，按原始状态文件、配对 summary 和只追加开发日志，将 9/11—9/21 每日完成项与证据单列；9/22 区分已完成与待验收，9/23—10/10 保留滚动计划。
- **真实性门禁**：9/12、9/16 没有独立验收记录，明确标为“无独立验收记录”，不把相邻日完成项回填为这两天的成绩。9/15 E1 训练/评测产物虽在9/17报告中总结，按9/15原始状态时间记账；9/20 Spatial 与9/21 LIBERO-10按各自原始完成时间分日记录。

### 2026-09-22 — GPU allocation expanded to physical 4/5/6/7

- **用户授权**：本轮可使用物理GPU4、5、6、7四卡，覆盖此前仅5/6/7白名单；0–3仍不在本轮范围。
- **设备验真**：11:06 CST的真实`nvidia-smi`快照显示四卡均为A800-SXM4-80GB，GPU4/5/6/7空闲显存分别为81,219/81,220/81,221 MiB，利用率均为0%。该快照不是未来作业的显存预约，启动时必须重新检查。
- **计划调整**：逐日日程及月度计划升至v2.4。已完成三卡seed-0四臂不变；后续同组seed1/2默认继续5/6/7、effective batch96，GPU4用于独立VAM2接口或评测。若决定四卡DDP，先注册并匹配新的资源cohort，不与三卡历史组直接合并。
- **执行边界**：本次是资源与计划更新，未因此启动新训练；不终止或抢占其他用户进程。

### 2026-09-22 — Finished seed-0 failure index and started VAM2 fixture bridge early

- **逐任务与视频索引**：新增`tools/acrosswam2/freeze_failure_index.py`，从冻结的两套paired summary和每臂`episodes.jsonl`构建逐任务成功差分、逐回合discordance及失败视频路径清单，并保存输入SHA-256。Spatial与LIBERO-10均为每臂100回合、10任务，索引状态PASS，所有记录的失败视频路径均存在；没有观看视频或添加主观失败原因标签。
- **接口交接清单**：`docs/reports/SEED0_FAILURE_DIFF_AND_VAM2_HANDOFF_20260922.md`明确真实VAM2源码、schema fixture、forward/golden样本、tap/AMST/streaming格式及权重hash的待交付项。不能将同事PDF当成本地运行时通过。
- **提前启动9/23编码**：新增独立`vam2_native_bridge.py`，定义WAM-owned `WAMInput/WAMOutput` v0.1、报告字段的provisional fixture映射及AMST类型。出站VAM payload排除机器人state/actions，严格检查context时间≤当前时刻、目标时间>当前时刻、camera/view、48通道latent、AMST mask/confidence和episode/segment/time身份。该模块不接入Qwen3.5默认推理，不导入真实VAM2，也不构成C6或E3通过。
- **测试**：新增9个失败索引/bridge测试，定向`9 passed`；新增bridge后的AcrossWAM2专项全量回归`83 passed, 5 warnings`，`git diff --check`通过。未启动GPU作业。

### 2026-09-22 — Language counterfactual bridge and seed-1 mature queue actually running

- **语言闭环评测实现**：新增`counterfactual_language.py`任务级循环derangement和ModelClient包装器，仅替换发送给策略的`lang`及缓存reset身份；环境任务/初始状态/动作协议不变。评测CLI增加`language_arm`、`language_manifest`，汇总写入映射SHA-256；启动时与真实LIBERO任务文本核对，运行中manifest改变则fail closed。`manifests/libero10_language_counterfactual_v1.json`经真实LIBERO suite任务文本验证。
- **GPU4真实工程smoke**：E1 validation-best correct/shuffled/zero三臂各2回合已完整配对且全部状态0，原任务成功数`1/0/1`。两回合只验收接口/空文本闭环，不可作语言效果结论。E2D同样smoke已启动、待terminal结果。
- **多seed准备与实际启动**：从冻结seed-0配置派生seed1/2 E1/E2D/E2R/E2W八份配置和hash清单；D/R/等容量静态公平审计均PASS（E2W容量相对差`3.89e-05`）。三卡launcher限定5/6/7、batch32/card=96、25k、同run完整checkpoint续训。seed1队列于11:40 CST在真实GPU5/6/7启动，E1 rank0已完成50+真实optimizer steps；GPU4独立做语言评测，未混卡。
- **回归**：专项全量`89 passed, 5 warnings`，launcher `bash -n`与`git diff --check`通过。当前训练/评测仍在运行，不把启动当作最终成绩。

### 2026-09-22 — Both language smokes passed; full GPU4 screen admitted

- E2D validation-best `libero_10`任务0–1×1回合的correct/shuffled/zero闭环三臂均terminal status0、exact paired，原任务成功`2/0/1`；E1同协议为`1/0/1`。这些2回合数字只证明真实服务/空文本/仿真链路运行，不是语言效果证据。
- 两个小smoke过门后，在物理GPU4启动完整10任务×10回合E1→E2D三臂队列；`SAVE_VIDEOS=True`保存每臂所有回合视频，便于后续核验alternative goal。GPU5/6/7上的seed1成熟E1已越过200真实optimizer steps，仍在训练。完整语言结果与seed1结果均待terminal验证。

### 2026-09-22 — VAM2 fixture C6 fallback and session-isolation prework

- 新增独立`vam2_fixture_runtime.py`，仅为**模拟schema fixture**提供会话级episode/segment隔离、单调观察时间校验和`unsupported/timeout/partial/stale/error`显式回退；失败不返回假预测，不把state/actions送入VAM payload，也不跨episode复用streaming state。定向`5 passed`。
- **证据边界**：mock provider只合作式遵守`timeout_s`，真实VAM runner还需进程/RPC级强制deadline、实际schema字段对齐、feature tap/AMST流格式和golden样本。此工作是9/24 C6的部分前置，不宣称真实VAM兼容或E3效果。

### 2026-09-22 — Registered world gate-zero closed-loop audit for GPU4

- 新增`run_world_gate_cf_gpu4.sh`，前置要求GPU4完整语言队列terminal status0，随后E2D/E2R各运行default与`ACROSSWAM2_WORLD_GATE_OVERRIDE=0`，四臂相同LIBERO-10 10×10/seed0/chunk8/validation-best checkpoint，GPU4串行执行并从raw episodes严格配对汇总。
- 评测`summary.json`现在记录`world_gate_override`，launcher对默认/关门臂分别验真；训练权重及环境任务不变。此脚本只是**已准备**，GPU4语言全屏仍在运行，world gate闭环尚未启动或产出结果。
- **最新回归**：AcrossWAM2专项全量`95 passed, 2 warnings`，`git diff --check`及相关launcher `bash -n`通过。seed1 E1在GPU5/6/7越过900真实optimizer steps；step500的validation-best为`val/action_mse=0.0415011`。GPU4语言全屏E1 correct臂已完成前3/10任务，队列仍在运行；此处不提前汇总最终成功率。

### 2026-09-22 — Seed-1/2 validation-best postflight frozen before training ends

- 新增`run_mature_multiseed_postflight_gpu4.sh`与合同测试。脚本只接受完整25k/validation-best pointer，从seed0/1/2各arm的同run最优权重导出hash验证的独立部署包；同`libero_10` 10任务×10回合、sim seed0、chunk8在GPU4串行**重评seed0**并评seed1/2，然后严格聚合exact paired JSONL。将三个训练seed的评测设备统一为GPU4；训练seed和仿真seed在协议中分开记账，禁止使用last-step`final_model`替代validation选点。
- 目前该脚本**仅准备并通过静态测试**；seed1尚在训练、seed2尚未启动，不能声称多seed闭环完成。`bash -n`、定向测试和`git diff --check`通过。

### 2026-09-22 — GPU4 causal follow-up queue armed, not yet executing GPU work

- 为避免跨训练seed的评测设备混杂，multi-seed postflight扩为seed0/1/2同GPU4口径；seed0需要在原GPU567闭环之外同设备重评。
- 新增`run_gpu4_causal_followups.sh`，先等待**已确认live的**语言全屏tmux退出且status0，再串行运行E2D/E2R default-vs-gatezero及seed0四臂同GPU4复测。资源门禁由每个子launcher重查；队列当前仅等待，不应写成world gate或seed0重评已完成。
- 首次tmux封装因日志父目录尚未创建，在脚本运行前退出；复核无GPU子任务后创建日志目录并成功重启，`gpu4_causal_followups`会话和等待日志均验真。未重启或干扰正在运行的语言/训练作业。

### 2026-09-22 — Seed-0 validation-best deployment parameter budget audited

- 新增`safetensors`头信息参数审计工具及冻结JSON：E1/E2D/E2R/E2W唯一存储参数为`880,202,849 / 899,720,801 / 899,720,801 / 899,719,334`，全部低于1.20B；Direct/Residual精确等参数，E2W与E2R差1,467参数。
- 与本地已验证的WAM1 Qwen3.5 slim CPU load-smoke`1,472,646,976`唯一参数对比，WAM2 E1约少40.23%、E2系列约少38.90%。只作为参数量证据；未测同硬件latency/峰值显存，且E2 seed0未证明成功率增益。报告`docs/reports/SEED0_PARAMETER_BUDGET_20260922.md`，定向测试`2 passed`。

### 2026-09-24 — Causal follow-ups complete; seed-1 postflight and seed-2 training live

- **9/22队列全部终态通过**：`mature_seed1_queue.status`、`full_queue.status`、`full_queue_terminal.status`、`followups.status`和`followups_terminal.status`均为0；不再把已完成作业写成运行中。
- **语言闭环因果结果**：同`libero_10` 10×10 keys上，E1 correct/shuffled/zero=`88/73/75`，shuffled与zero相对correct为−15pp (`p=0.00260`)和−13pp (`p=0.01062`)；E2D=`92/75/80`，为−17pp (`p=0.000488`)和−12pp (`p=0.00418`)。这证明原任务成功对语言敏感，不证明shuffled臂正向完成替代任务，因为success detector仍是原任务。
- **world gate-zero闭环**：E2D default/gate-zero=`90/90`，E2R=`83/82`，两者exact `p=1.0`。当前world route未显示seed-0闭环受益；不否定future feature predictor离线优于persistence。
- **seed-0同设备复评**：GPU4上E1/E2D/E2R/E2W=`85/86/83/78`；E2R对E1为−2pp，`p=0.832`，定性复现residual未超过E1/E2D。同checkpoint多次correct-text评测有数个百分点波动，后续只报同次paired对比和多训练seed不确定性。
- **seed-1训练完成**：E1/E2D/E2R/E2W均到25,000 steps且final checkpoint齐全；validation-best MSE=`0.0241579/0.0237132/0.0240053/0.0234993`。E2R优于E1但劣于Direct和等容量E2W，没有residual-specific离线优势。
- **VAM2证据分级**：`VAM2_C6_FIXTURE_REPORT_20260924.md`判定C6-FIXTURE PASS，C6-REAL BLOCKED/NOT TESTED。本地bridge的context-only、时间/相机/mask、48通道latent、AMST和会话/回退合同通过；尚无可读真实VAM源码、runner或golden fixture，不宣称完全兼容。
- **新队列已验真启动**：15:44 CST后，GPU4的seed-1 validation-best四臂postflight已完成导出并进入E1真实LIBERO评测；GPU5/6/7的seed-2四臂25k三卡队列已进入E1真实optimizer steps。15:50 CST快照中GPU5/6/7均为93–100%利用率，GPU4 policy server已启动且仿真子进程存活。两条队列都未terminal，不提前写多seed闭环结论。
- **结果固化**：综合报告写入`docs/reports/RESULTS_UPDATE_20260924.md`；日程升至v2.5，回填9/23和9/24真实进度，保留月底/论文未完成项。
- **回归**：最新`python -m pytest -q tests/acrosswam2`=`98 passed, 2 warnings`；两条warning为SWIG import deprecation，无测试失败。

### 2026-09-26 — Seed-2 training complete; seed-1 closed loop frozen; seed-2 postflight started

- **seed-1闭环终态**：GPU4、`libero_10` 10×10、sim seed0、chunk8、validation-best下，E1/E2D/E2R/E2W=`79/92/89/90`。E2D对E1 +13pp，exact McNemar `p=0.01062`；E2R对E1 +10pp，`p=0.07552`；E2R对E2D为−3pp、对E2W为−1pp。因此该seed支持world-capable臂整体好于E1，但不支持residual-specific优势。
- **seed-2训练终态**：E1/E2D/E2R/E2W四个25k作业及parent queue均status=0，best step=`12500/12000/12500/12000`，`val/action_mse=0.0237480/0.0241635/0.0241818/0.0235175`。至此seed0/1/2共12个匹配长训均完成。
- **三seed离线汇总**：E1/E2D/E2R/E2W的MSE均值为`0.0238382/0.0239098/0.0239594/0.0236737`；E2W最优，E2R最差。离线全证据仍不支持residual-specific优势。
- **两seed闭环中期表**：seed0/1的E1=`85/79`、E2D=`86/92`、E2R=`83/89`、E2W=`78/90`，均值为`82/89/86/84`。E2R相对E1符号从−2pp变为+10pp，不能在seed-2前宣称稳定提升。
- **seed-2 postflight已启动**：16:40 CST在GPU4启动validation-best导出、SHA-256验证及E1→E2D→E2R→E2W串行闭环。启动时GPU4有不相关外部作业占用约15GiB，但可用显存约66GiB，远高于12GiB门禁；未终止或修改外部进程。该评测可用于任务成功率，不用于干净latency。
- **文档**：新增`docs/reports/MULTISEED_UPDATE_20260926.md`，日程升至v2.6并按终态回填9/25–9/26。


### 2026-10-04 — 三训练seed闭环汇总完成，G3正式NO-GO

- **补齐seed-2实绩**：检查 `logs/gpu4_multiseed/seed2_postflight.status` 与 `seed2_postflight_terminal.status` 均为0；Libero-10 100回合的E1/E2D/E2R/E2W成功数为87/85/85/83。
- **聚合验真**：新增 `tools/acrosswam2/summarize_multiseed_closed_loop.py` 的已验证产物 `docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`。脚本检查精确配对episode keys、共同评测协议/设备/设置，并核对12个validation-best部署包SHA-256。四臂seed0/1/2训练和闭环数据聚合PASS。
- **G3签结**：等权成功率均值±样本SD：E1 83.7±4.2%、E2D 87.7±3.8%、E2R 85.7±3.1%、E2W 83.7±6.0%。E2R没有稳定超过E1、E2D、等容量E2W；判决`NO-GO`，不声称residual带来成功率提升。E2D仅是描述性领先候选，paired hierarchical区间包含0。详情 `docs/reports/G3_FINAL_DECISION_20261004.md`；9/26中期报告已追加最终结果。
- **VAM2/C2边界核查**：本地 `/9950backfile/zhangyafei/AcrossVAM` 有VAM1-DiT代码；未发现VAM2源码/runner/golden样例。VAM2 C6-FIXTURE PASS但C6-REAL未测。Qwen3-VL-2B C1 PASS，当前无C2训练/恢复产物。修正C2 launcher残留的GPU 0–3错误提示；launcher限定物理GPU4–7，尚未执行。
- **GPU限制与Flow**：一次GPU访问授权审核失败，普通沙箱也无法连接NVIDIA driver。本日没有启动Flow/C2新GPU作业，也没有绕过审核；Flow未训练。action-head定向CPU单测`5 passed, 2 warnings`，相关Python文件`py_compile`、C2 launcher `bash -n`与`git diff --check`通过，端到端smoke仍未运行。
- **Flow实验前置修复**：固定no-world Flow vs Direct Flow seed-0 单变量协议，配置与SHA256写入`manifests/action_flow_ablation_gpu567_s0_v1.json`；训练validation为每次评估重建seed=20261004的本地Generator，避免采样噪声让`val/action_mse` checkpoint排序抖动且不推进训练RNG。新增两份Flow config、物理GPU5/6/7显存门禁launcher和8项CPU合同测试；协议和代码仍明确标为NOT RUN。
- **论文结果表数据管线**：新增`tools/acrosswam2/export_multiseed_latex.py`，只接受status=PASS且training seeds恰为[0,1,2]的verified JSON，生成LIBERO-10主表和对E1的hierarchical bootstrap差值表；best/second-best按每列计算。结果落在`docs/reports/frozen_indices/libero10_multiseed_main_tables.tex`，2项生成器正/负合同测试通过。该片段尚未并入稿件，当前ICLR tex仍是AcrossWAM1.0旧稿。
- **日程与风险**：逐日日程升级v2.7并校正10/1—10/4未验收事项；参数量轻量结论保留，端到端效率、同协议WAM1、RoboTwin、真实VAM2及论文终稿仍未完成。
- **范围约束**：工作树本来包含大量未提交用户文件；仅追加/修改研发进展相关材料和C2提示，不清理、不重置、不提交其他文件。
- **月度验收审计**：新增 `docs/reports/MONTHLY_ACCEPTANCE_AUDIT_20261004.md`，逐项区分已验证、部分通过、未完成/阻塞，确认RoboTwin、matched WAM1 runtime、C2、真实VAM2、效率表和AcrossWAM2论文v1仍未验收。
- **当前回归复核**：先运行原98项，再加入RoboTwin审计测试后的中间结果为`100 passed`；随后加入Flow协议/确定性采样和LaTeX表生成测试，最终全套`tests/acrosswam2`为`105 passed, 5 warnings in 91.88s`。警告为SWIG弃用与NVML不可初始化（当前沙箱GPU driver不可用）；测试范围只证明专项软件回归，不替代GPU smoke、真实服务兼容或控制成功率验收。
- **RoboTwin数据门提前完成**：新增只读审计器`tools/acrosswam2/audit_robotwin_lerobot_v3.py`和2个合同测试；全量LeRobot-v3索引审计PASS：27,500 episodes、6,077,247 data rows一一对应， per-episode长度/连续frame index准确，三个相机所有引用文件完整且各抽解码1帧。新报告`docs/reports/ROBOTWIN_DATASET_AUDIT_20261004.md`与机器结果`docs/reports/frozen_indices/robotwin_dataset_audit_20261004.json`。发现数据只有train split，无独立val/test；23,597种规范化episode指令中21,804组仅出现1次，现有1% task-stratified split实际留出1,793集(6.52%)且排除singleton。已记录此数据划分陷阱；RoboTwin策略训练/随机化闭环仍未做。
- **论文主表导出和Flow复核（后续补记）**：增加`tools/acrosswam2/export_multiseed_latex.py`及两个合同测试，从verified aggregation生成`docs/reports/frozen_indices/libero10_multiseed_main_tables.tex`；仅供新WAM2稿件引用，尚未并稿。新增Flow确定性validation generator forwarding与ablation合同测试，连同现有Flow定向测试构成5项新增回归，最后全量验证为`105 passed, 5 warnings in 91.88s`。两个launcher `bash -n`、JSON、`git diff --check`通过；GPU Flow仍NOT RUN。
- **AcrossWAM2中英文论文v1草稿（10/4后续）**：为避免污染旧WAM1结果，新增独立`iclr2027/acrosswam2_v1.tex`与`docs/manuscripts/acrosswam2_v1_zh.md`，写入当前实现、三seed配对LIBERO-10结果、功能边界与未完成项；沿用冻结JSON自动生成的booktabs主表，未将残差收益或WAM1同协议成功率写成已证实结论。新增实现级架构图和三seed结果图脚本`tools/acrosswam2/render_paper_figures.py`，静态重绘成功。
- **论文静态验收**：新增`tools/acrosswam2/audit_manuscript_sources.py`和2个单测，核对LaTeX花括号/环境、citation keys、refs/labels、`\input`与图文件。英文稿结果：12 citation keys、14 labels，依赖文件齐备，静态`PASS`，保存到`docs/reports/frozen_indices/acrosswam2_paper_v1_static_audit_20261004.json`。当前PATH没有`pdflatex`/`latexmk`/`bibtex`/`tectonic`，PDF未编译；稿件仍是草稿。全量`tests/acrosswam2`从105项扩至`107 passed, 5 warnings in 133.12s`，5条警告仍为2条SWIG deprecation与3条NVML unavailable；未运行任何GPU工作。


### 2026-10-04 — 逐任务结果落稿与月度文档复核

- **逐任务结果导出**：新增`tools/acrosswam2/export_libero10_per_task.py`及合同测试；仅从PASS的verified多seed aggregation导出10个LIBERO任务的跨seed描述性结果，生成JSON/CSV/LaTeX附录，并输入独立AcrossWAM2论文v1。逐任务每个方法包含30回合（3训练seed×每任务10回合）；不把episode当作独立训练seed。
- **稿件静态复核**：英文稿静态审计PASS，12个citation keys、16个labels；所有`\input`、figure和引用均通过工具核对。逐任务附录已纳入英文稿，中文稿及复现清单补充CSV/JSON位置。
- **全量测试**：在新增两组合同测试后重新运行`tests/acrosswam2`，结果`109 passed, 2 warnings in 136.02s`；两条均为SWIG弃用警告。`git diff --check`及论文源审计PASS。
- **状态边界**：未编译PDF（当前环境无TeX工具链）；没有启动GPU训练/评测，因当前会话GPU授权未通过；月度计划仍未完成，待办包括WAM1同协议、runtime、RoboTwin策略闭环、Qwen3-VL C2、真实VAM2、Flow和论文人工审校/编译。


### 2026-10-04 — 论文主张数字自动交叉审计

- **增加数据到文字的核对门**：新增`tools/acrosswam2/audit_paper_claims.py`与3个合同测试，从verified三seedJSON读取均值/样本SD、逐seed成绩、E2D/E2R配对层次区间，并检查英文/中文正文、自动主表及逐任务导出所绑定的聚合SHA-256。明确该工具只核数，不代替科学语义审稿、引用核验或TeX编译。
- **复核发现并修正文稿缺项**：英文Results段此前没有列出E2R相对E1和Direct的bootstrap区间，尽管JSON/自动主表已有。补入`[--6.7,+13.7]`和`[--9.3,+5.3]`，同时再次说明均含0、不支持残差收益。数字审计报告PASS，源hash=`07e27414eb434fb0ef4343bc2e68320009fbbcdfa8e1f5fee64424464321014a`。
- **验证**：论文主张审计、稿件静态审计和逐任务导出定向合同测试`7 passed`；全量`tests/acrosswam2`=`112 passed, 2 warnings in 182.49s`（2条SWIG弃用警告）。`git diff --check`待最终文档更新后复跑。
- **月度计划状态**：未完成。未编译PDF/无人工作者审稿；WAM1同协议、runtime、RoboTwin policy、Qwen3-VL C2、真实VAM2与Flow仍待实际资源/依赖，GPU权限未放行。


### 2026-10-04 — 找到并CPU预检同协议WAM1候选checkpoint

- **候选资产**：发现`/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt`（4,184,989,936字节；SHA-256 `02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578`）。原AcrossWAM production loader CPU smoke为PASS，LaWAMFramework加载1,472,646,976参数，和导出manifest一致。该项仅说明checkpoint可物化，未跑simulator。
- **归一化核对**：WAM1与WAM2 E1的`franka.action/state`统计张量完全相同（单独canonical hash一致），有利于执行/评估管线对照。整份dataset统计不同：WAM1 `train_split_all=true`、1,693 trajectories/273,465 transitions；WAM2 `train_split_all=false`、1,653/266,574。因此后续只可称现存checkpoint产品对照，不能作为同训练暴露的严格消融。
- **发现跨仓库loader陷阱**：WAM1部署`config.yaml`设`lam_inference_only=true`，但`config.json`缺该字段；WAM1 loader读取YAML，而WAM2 loader优先JSON。WAM2侧CPU诊断因此实例化1,883,794,848参数，与WAM1 manifest多411,147,872；其普通component smoke虽显示PASS，但不能证明是同一部署状态。将此结果改标为NOT_ACCEPTED diagnostic；WAM1正式评测必须用AcrossWAM原server/loader，或先修复并审计配置优先级。
- **下一动作**：在受支持GPU授权恢复后，用WAM1 original server和LIBERO-10 `seed=0, 10×10, chunk=8` 对WAM2 E1 seed-0的episode keys逐行配对；密钥不一致则失败关闭。该评测尚未启动。机器审计`docs/reports/frozen_indices/wam1_baseline_readiness_20261004.json`。


### 2026-10-04 — WAM1 matched-eval协议与初始状态清单准备完毕，GPU评测仍未启动

- **发现并纠正配对证据边界**：WAM2历史`episodes.jsonl`只记`task_id/task_name/episode_idx`及结果，不含`init_state_idx`。因此不能写成已逐条核验历史WAM1/WAM2的初始状态索引或资产字节完全相同；未来对照可以精确对齐task/name/episode key，并显式披露历史资产哈希未记录。
- **新增CPU schedule manifest工具**：`tools/acrosswam2/create_libero_init_state_manifest.py`读取当前LIBERO-10 suite，验证WAM2 E1 seed-0 reference的100条task/name/episode及指令文本，再冻结确定性`episode_idx % init_state_count`分配、各task `.pruned_init`/BDDL哈希、config与task-order源码哈希。使用现存LIBERO环境实际生成100项清单PASS；它不创建模拟器、不检查GPU、不启动rollout。
- **准备matched-eval launcher**：`experiments/run_scripts/run_wam1_matched_libero10_gpu4.sh`坚持用AcrossWAM原loader/YAML语义，在物理GPU4正式开跑前做自由显存门；协议将保存状态资产manifest哈希。`bash -n`及`DRY_RUN=1`均PASS；dry-run明确不查GPU、不启动评测。
- **合同与全量回归**：新增3项初始状态schedule合同测试均PASS；重跑`tests/acrosswam2`全量为`115 passed, 2 warnings in 223.41s`，2条均为SWIG弃用。随后更新WAM1 readiness/月度审计/滚动计划至v3.3，状态仍为`CHECKPOINT_READY_EVALUATION_NOT_RUN`，无WAM1成功率。
- **边界**：当前会话不具备受支持GPU权限；本条未检查NVIDIA driver、未发起模拟器评测或训练，也未声称WAM1/WAM2性能结论。月计划继续未完成。


### 2026-10-04 — 论文负号排版、Qwen3.5引文与负向回归加固

- **发现并修复一个易被自动核数漏掉的排版歧义**：英文摘要/Results曾用文本`--7.0`表达负值；TeX将`--`排成en dash，语义不是数学负号。改成数学模式`$[-7.0, +16.7]$`等，并将seed差值负数也放入math mode。中文稿使用正确Unicode minus。
- **加强抗回归校验**：`audit_paper_claims.py`现要求核心E2D区间同时出现在摘要和Results正文，并要求math-mode准确负号；新增变异测试把合法`$[-7.0, +16.7]$`替换成`[--7.0, +16.7]`，校验器会失败。论文数值审计PASS；定向测试`4 passed`。
- **补齐所选主干引用**：英文稿此前使用Qwen3.5-0.8B但未引用该系列官方说明；新增Qwen Team官方Qwen3.5引文，中文稿也补上链接与参考条目。静态审计现为13 citation keys/16 labels，输入与图片PASS。来源核查：官方模型页给出推荐引用格式及官方发布地址（`https://huggingface.co/Qwen/Qwen3.5-0.8B` / `https://qwen.ai/blog?id=qwen3.5`）。
- **全量验证**：`tests/acrosswam2`最新`116 passed, 2 warnings in 127.50s`（仅2条SWIG弃用警告）；论文源审计及论文主张核数PASS。PDF仍未编译，独立人工全文审稿未完成；无GPU实验启动。


### 2026-10-04 — RoboTwin episode split冻结并接入loader fail-closed路径

- **冻结实际数据划分**：新增`tools/acrosswam2/freeze_robotwin_split.py`，对只读RoboTwin LeRobot-v3元数据应用现有loader `task_stratified` SHA-256选择器；生成`manifests/robotwin_merged_task_stratified_seed2026.json`，hash=`f8456f2206082e2a5269fd5dc8b78fb91d0e963cfff71aea41cdfb12be7f3dd9`。真实数据结果train/validation=`25,707/1,793` episodes，实际validation占6.52%；`5,626,631/450,616` frames。split partition无重叠/遗漏，1,793个重复指令组各留1条validation，单例指令不进入validation。
- **loader消费路径**：新`split_manifest.py`验证自哈希、dataset name、info/modality/tasks/episode parquet SHA-256、ratio/strategy/seed、episode/task全集和当前selector结果；新增可选`datasets.vla_data.episode_split_manifest`从`lerobot_datasets.py`贯穿至LeRobot dataset。数据内容或selector/配置不符时fail closed；未改变现有未配置manifest的数据集行为。
- **RoboTwin短smoke config**：新增`starVLA/config/training/acrosswam2_robotwin_e1_smoke.yaml`，E1/Qwen3.5-0.8B、source action/state各16维、30FPS×0.4s=12步，200-step上限并启用validation-best评估。它是未运行的工程smoke配置，非正式训练/成功率结果。
- **复核**：真实数据freeze、`--verify`均PASS；针对manifest一致性/配置或metadata drift拒绝/篡改拒绝、smoke配置维度、既有selector和RoboTwin索引审计的定向测试`9 passed, 2 warnings`。本轮未重新跑`tests/acrosswam2`全量；上一轮完整测试仍是`116 passed, 2 warnings`。`py_compile`通过。未启动GPU，因当前会话GPU授权仍未放行。
- **证据边界**：task-stratified split按重复的exact normalized instruction留出，而不是task-disjoint validation；名义ratio 1%因“每个重复任务至少留1条”实际为6.52%。没有RoboTwin策略loss、closed-loop rollout、randomized评测或WAM1配对结果。详见`docs/reports/ROBOTWIN_SPLIT_FREEZE_20261004.md`；滚动日程升至v3.5，月度计划仍未完成。


### 2026-10-04 — manifest loader接线后的完整回归

- **直接测试生产loader路径**：新增合同断言，不只验证resolver，而是用轻量对象直接调用`LeRobotSingleDataset._build_mode_split_from_trajectories()`，核验train、val两模式精确消费manifest，且配置了manifest时拒绝`all`模式。
- **完整回归终态**：在`qwen35vla311` CPU环境重跑`tests/acrosswam2`，最终`120 passed, 2 warnings in 138.86s`；2条均为SWIG弃用警告。月度验收审计、滚动日程和RoboTwin split报告已更新到该终态。
- **仍未执行**：没有GPU smoke、策略训练、仿真或RoboTwin闭环；月度计划尚未完成。


### 2026-10-04 — 冻结RoboTwin randomized full-suite协议

- **协议清单**：新增`tools/acrosswam2/freeze_robotwin_eval_protocol.py`和`manifests/robotwin_randomized_full50_seed0_protocol_v1.json`；当前权威source/config快照hash=`050231cc8ec6b4e66ddad19cf66087453ac28e2dc0aad63cd204b89c0966d423`。任务集由WAM1/WAM2公共50-task列表生成并要求一致；50任务×50 valid episodes=2,500 episodes/method；选择`demo_randomized`，显式要求`ROBOTWIN_TEST_NUM=50`以规避原wrapper 14/50默认不一致。
- **paired合同与评测公平性**：base seed0的candidate accepted env seed从100,000递增；paired key冻结为`(task_name, accepted_environment_seed)`并且任何一个任务的accepted seed集合不同都block aggregate（并发slot的local episode_id顺序允许不同）。固定30Hz控制与12步replan，关闭action ensemble；WAM1 50-step输出需截断到同样执行的12步。统计以task cluster做层次bootstrap，paired McNemar仅对严格对齐key使用。
- **输入证据**：WAM1和WAM2的task list、common evaluator、batch runner、bridge、model interface与deploy YAML哈希匹配；50个RoboTwin task module、`demo_randomized`、相机/embodiment/eval-step config等均被冻结。RoboTwin root缺Git元数据，以逐文件哈希固定。
- **模型状态审计**：已识别WAM1 Qwen3.5-0.8B RoboTwin checkpoint `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/robotwin/20260828_230420+robotwin_qwen35_0p8b_sft/final_model/pytorch_model.pt`，大小5,830,028,553 bytes；完整权重SHA待运行前preflight。WAM1原loader默认全episode训练而WAM2 split留出1,793条，故只作为产品checkpoint对照，不是训练匹配消融。AcrossWAM2尚无RoboTwin E1/E2D checkpoint；E1 200-step smoke YAML不能代表正式模型。
- **验证**：protocol freeze与独立`--verify`均PASS；合同测试`3 passed`，检查50-task scope、seed pairing、12-step control、WAM1/WAM2 evaluator hash及WAM2模型缺失状态。尚未重新跑全量AcrossWAM2测试。协议报告`docs/reports/ROBOTWIN_RANDOMIZED_EVAL_PROTOCOL_20261004.md`、日程升级v3.6。
- **边界**：未启动GPU或RoboTwin simulator。协议已定，但模型训练与同seed闭环仍未完成；当前Codex会话GPU授权未放行，月度计划未完成。


### 2026-10-04 — RoboTwin配对聚合器与状态复核

- **新增聚合工具**：实现`tools/acrosswam2/aggregate_robotwin_paired_eval.py`。聚合前fail-closed检查协议摘要、WAM1/WAM2 checkpoint配置、50-task完整度、逐task 50 episodes、control settings、summary与`_result.txt`一致性及逐任务accepted-seed集合；不静默丢弃未匹配episode。通过后输出宏平均、逐任务结果、层次task/episode bootstrap区间、精确McNemar和paired-key hash。
- **定向测试**：新增`tests/acrosswam2/test_robotwin_paired_aggregator.py`，用小型合成run验证聚合统计、配对key输出、accepted-seed不一致时拒绝、缺失BF16 server log证据时拒绝；加上协议manifest测试共`6 passed`。合成fixture不是RoboTwin运行结果。
- **权威hash校正**：protocol从最初“ordered seed list必须一致”校正为“accepted seed set一致、episode_id顺序无关”后已重新freeze/verify，权威hash为`050231cc8ec6b4e66ddad19cf66087453ac28e2dc0aad63cd204b89c0966d423`；月度审计同步更新。
- **状态边界**：仍无AcrossWAM2 RoboTwin训练checkpoint、E2D formal config、授权GPU rollout或真实paired result。不能将协议/合成单测报告为模型效果。


### 2026-10-04 — randomized protocol合同纳入全量CPU回归

- **全量回归终态**：新增协议manifest测试后完整运行`tests/acrosswam2`，结果`123 passed, 2 warnings in 266.05s`；两条均为SWIG弃用警告。此前的120项回归与本轮3项全50-task randomized合同一并覆盖。
- **文档校正**：滚动计划、月度验收审计、RoboTwin split报告均更新为123项终态。`freeze_robotwin_eval_protocol.py --verify`仍PASS。
- **剩余**：只有数据/代码快照/配置合同进展。没有GPU训练、RoboTwin仿真、accepted-seed闭环或WAM2 RoboTwin checkpoint。


### 2026-10-04 — 配对聚合器后全量回归更新

- **完整回归**：在`qwen35vla311` CPU环境重跑`tests/acrosswam2`，最新终态`126 passed, 2 warnings in 258.24s`；两条仍是SWIG弃用警告。新增聚合器的成功汇总、seed集合错配fail-closed、缺BF16日志fail-closed测试均纳入本次运行。
- **复核**：`freeze_robotwin_eval_protocol.py --verify` PASS，权威协议hash=`050231cc8ec6b4e66ddad19cf66087453ac28e2dc0aad63cd204b89c0966d423`；`py_compile`与`git diff --check`通过。
- **边界**：没有真实Robotwin聚合输入，因此测试验证的是代码合同，不是模型、仿真或成功率结果；当前GPU授权仍未放行，月度验收仍未完成。


### 2026-10-04 — 外部复现与现场演示讨论材料

- **指标溯源**：AcrossVAM README中的“最高21%”实际是自建VRS视频上的粒子位置MSE相对persistence改善，且机器人/运动幅度间表现有差异；AcrossWAM1的42.4%是推理可达唯一参数从2,555.2M降到1,472.6M的checkpoint结构/导出结果，不依赖评测数据。二者不可混成AcrossWAM2外部模型效果。
- **新增材料**：`docs/reports/CLAIM_REPRODUCTION_AND_LIVE_DEMO_PLAN_20261004.md`给出公开/客户数据的外部验证设计、指标定义/限制、数据隔离/统计门禁、现场流程与时间预估。LIBERO/RoboTwin用于策略闭环，不能直接替代VAM粒子轨迹MSE；DROID等真实数据需要统一坐标/轨迹定义。
- **现场工期估算**：数据和仿真预备好的同embodiment单任务适配，暂按9–14小时、预留1–2个工作日；这是计划估计，不是已验证新任务吞吐或已预约现场演示。既有训练参考E1约6.5h、E2D约14h，不按4卡线性加速外推。
- **下一步**：获取原VRS cache/checkpoint/逐样本指标以严格复跑21%；与客户确认任务数据、机器人和场地后再预约演示。外部数据/真实演示尚未发生。

### 2026-10-12 — 修复未来帧时间、初始化种子并建立源码基线

- **未来帧物理时间**：WAM2 视频采样包含最后一个动作间隔结束后的观测。20 Hz、0.4 s、3 帧由 `[0,4,7]` 改为 `[0,4,8]`，30 Hz 对应 `[0,6,12]`；动作仍分别监督 8/12 步，LaWAM 的原有视频采样保持兼容。缓存与非缓存读取共用索引/越界逻辑，并将 HF `timestamp` 相对当前观测的实际差值及 `video_valid_mask` 传入 collator；多帧样本缺真实时间或有效性掩码时拒绝，不再按窗口长度构造时间。
- **轨迹末尾**：越界帧仍用边界图像填充，但标为无效，不能参与未来目标匹配。修复 `mse_cosine` 在全部未来目标无效时仍产生常数 1 的问题，现在未来损失、anchor 损失及相应梯度均为 0。缓存长度与 episode 元数据不一致时要求重建缓存。
- **初始化种子**：在 `main()` 构建框架之前设置配置 seed（缺省 3047），所有 rank 使用相同 seed 初始化模型；`prepare_training()` 保留 `seed + rank` 的训练噪声设置，resume 仍在此后恢复保存的 RNG 状态。测试验证不同先前 RNG 状态下相同 seed 权重完全一致、不同 seed 权重不同，以及各 rank 初始化相同而运行时随机序列不同。
- **源码可还原性**：先将已有源码、配置、脚本、测试、冻结清单和研究文档保存为本地基线提交 `c1158e1`（262 个文件），再单独提交本次修复。新增忽略本机 Qwen3.5/OpenCLIP 资产目录和迁移包；权重、数据、缓存和运行结果继续独立存放。
- **迁移后的测试**：冻结 Flow 配置的路径改为当前 checkout 下的同名受版本控制配置，仍逐文件核对原 SHA-256，不修改冻结清单。参数审计分为冻结报告检查、真实小型 safetensors fixture 的读取计数测试、历史 checkpoint 的可选实物复核；后者仅因 checkpoint 指针未迁移而跳过，恢复指针后仍严格检查完整权重和导出身份。
- **验证结果**：CPU 定向测试 `45 passed`；完整 `tests/acrosswam2` 回归 `158 passed, 1 skipped`，唯一跳过项为上述历史 checkpoint 实物复核；`tools/acrosswam2/run_contract_smoke.py` PASS。实际读取本机 LIBERO 的 episode 1692（109 帧），经真实 PyAV 解码及数据变换验证起点时间 `[0,0.2,0.4]`、未来目标均有效；最后一步时间 `[0,0,0]`，帧掩码 `[True,False,False]`，两个未来目标均无效。该读帧检查使用 32 像素分辨率，只验证数据链路。
- **实验边界**：本次为 CPU 工程验证。修复不会追溯改变已有 checkpoint、冻结实验配置或历史成功率；未来监督和初始化协议已变化，需要所有对照臂在修复版本上从头训练才能形成新的匹配比较。旧实验的精确继续训练应使用基线提交及原运行状态；不能把新代码继续训练所得结果计作原协议复现。

### 2026-10-12 — 冻结修复版本的 RoboTwin E2D-Flow / E1-Flow 训练队列

- **用户指令与下一步**：用户要求启动下一步训练。推进 RoboTwin 的 OpenCLIP direct-world + Flow 动作头；VAM2 教师先前验收未通过，保持关闭。配置、模型初始化和时间协议均为新 cohort，不将历史 E1-Flow checkpoint 当作匹配基线。
- **固定合同**：Qwen3.5-0.8B 全量微调，16D action/state、36步动作预测、4步 Flow 积分、seed0、同一冻结 RoboTwin split、25,000 optimizer steps。视频窗口1.2秒采7帧，对应30Hz索引 `[0,6,12,18,24,30,36]`，确保0.2/0.4秒未来特征均有真实监督。E1-Flow/E2D-Flow 除身份、world mode、future/anchor loss 权重外配置完全一致；两者都从原始预训练 Qwen 权重重新初始化。
- **资源与保存**：GPU1/2/3/5，各卡 microbatch6、accumulation4，总 batch96；每500步用80个全局24样本的 validation batches（1,920样本）选点，每5,000步保存周期状态，并保留 validation-best / final。实时准入要求各卡空闲至少28GiB、磁盘至少50GiB；保留正在运行的旧 E1-Flow full-50 评测和外部 GPU4 作业。新资源合同只在本组内比较，不与旧8卡训练混作同资源测量。
- **冻结与队列**：`manifests/robotwin_flow_timefix_20261012_s0.json` 固定82个源码/配置/数据清单文件及10个模型资产文件的 SHA-256，清单hash=`e062fd5d1a54652bfc1b29657852556b3e30b088a2c15e0975371f07ff5238ce`。启动脚本 `experiments/run_scripts/run_robotwin_flow_timefix_20261012.sh` 按 E2D-Flow 200步 smoke → E2D-Flow 25k → 匹配 E1-Flow 25k 顺序执行；smoke 必须有完整 final checkpoint、有限 validation action MSE 和正的有效未来特征 MSE，才能进入正式训练。正式训练不继承 smoke 权重。
- **检查与状态定位**：新协议/时间/种子定向 CPU 回归 `23 passed`，脚本 `bash -n` 通过。运行时记录实际 Git commit、依赖版本、显存快照和阶段状态；队列日志位于 `logs/local_a100/robotwin_flow_timefix_20261012_s0/`，模型输出位于 `results/acrosswam2_robotwin/timefix_20261012/`。本条记录冻结训练计划与启动前检查，实际进度以队列状态和训练日志为准，不预先声明训练完成或模型效果。

### 2026-10-12 — 逐日日程更新至10月31日

- **用户请求与入口**：更新逐日日程。滚动日程 `docs/acrosswam2_schedule_update_20260922.md` 升至v3.12，新增§8晚间实绩、§9逐日安排和§10启动依赖；README直接指向滚动日程，原30天计划明确作为历史基线。原10月10日验收目标未完成，不能按日历自动关闭。
- **可追溯快照**：23:28（Asia/Shanghai）原配对正式E2D为5802/25000步，最近5500步validation action MSE=0.0054784、future MSE=0.29823；旧E1-Flow评测44/50任务、2399/2500回合。主训练、五臂队列、VAM2修复队列和恢复审计进程均存活；五臂仍为`WAIT_CURRENT_MATCHED_PAIR`，VAM2仍为`WAIT_EVAL_GPU6_RELEASE`。原始值保存在 `docs/reports/frozen_indices/daily_schedule_state_20261012_night.json`。
- **新发现阻塞**：GPU6专用恢复worker对`move_stapler_pad`在attempt=2后仍反复尝试；代码核对发现达到每次认领内的重试上限后，仍可从failed列表再次认领同一任务，阻塞后续任务和GPU6释放。限制跨认领累计尝试、推进剩余任务和审计退出列为10/13 P0；本次只更新日程，没有修改runner或重启作业。
- **排期依据**：原E2D暂估10/14结束，完整配对暂估10/15—16结束；五臂共37.5万更新，2–3s/更新仅是未实测四卡吞吐的规划情景。首臂取得正式验证和保存的墙钟后重算日期，逐臂按真实完成标记串行，不为日期改变预算。新增配对闭环和效率工作明确列为待执行，没有声称已自动排队。
- **历史措辞校正**：E1-Flow同时改变动作头和预测时域，约12倍预备成功率差异不能单独归因于Flow；公开WAM1成功率不能代替本机同协议结果。VAM2修复尚无质量结论，E3保持关闭，原生渲染停滞尚未根治。
- **验证范围**：本次为文档与状态快照更新。核验快照与正文一致、逐日日期/星期和相对文档链接；`git diff --check`通过。最近工程测试184 passed、1 skipped和200步GPU冒烟来自既有修复验证，本次没有重跑训练或测试。

### 2026-10-13 — 继续训练、修复累计重试并启动省显存VAM2修复

- **主配对**：用户要求继续推进训练。GPU1/2/3/5的E2D-Flow持续运行，17500步validation action MSE=0.00222918；原82个冻结源码哈希一致，没有更换环境或配置。匹配E1和五臂75k队列继续按既定依赖接续。
- **累计重试P0已处理**：从基础设施事件日志恢复累计失败数，跨任务认领和worker重启保留默认三次失败预算，耗尽后推进其他任务；坏日志拒绝重置预算，事件追加加锁并fsync。回归覆盖重复旧attempt编号、重启、坏日志、真实dummy子进程中失败任务耗尽后转下一任务。提交`70dc952`。
- **实际应用**：审计并停止GPU6无限重试worker，仅清理核实的自身进程树；新预算核验worker明确退出。45个summary及全部50个partial文件SHA未变。旧评测仍为45/50任务、2406/2500回合，五个原生停滞任务维持基础设施失败，未伪造策略失败或完整分数。证据在`logs/local_a100/robotwin_retry_budget_20261013/`。
- **显存解阻塞**：外部teacher service已占用GPU0/4/6/7，保留其进程。新增独立训练wrapper，以non-reentrant、保留RNG的块级激活重算压缩VAM2训练显存；不改外部trainer或Wan源码，不改已修复的条件训练目标、数据、初始化、有效batch、优化器和400步预算。设置15GiB allocator上限，开始前要求GPU6至少16GiB空闲。
- **真实验证与启动**：5B两步训练loss=0.196058/0.193522，grad norm=0.035889/0.121094，peak allocated/reserved=10.826/10.922GiB，完整检查点齐备。14:47:09在新目录重新初始化400步修复，未继承冒烟权重；200步完整检查点的metadata、optimizer/训练状态和RNG已实际核验。旧等待队列在训练前标记`SUPERSEDED_BEFORE_TRAINING`并替换，原清单保留。
- **质量门与范围**：新队列日志`logs/local_a100/vam2_conditioned_lowmem_20261013/`，冻结清单`manifests/vam2_conditioned_lowmem_20261013.json`固定65个源码、530个资产及冒烟报告哈希。400步后等待GPU6已有占用低于2000MiB，再执行原16窗口teacher gate；通过后做原256回合特征门。脚本异常与真实质量FAIL分别记录，E3不自动启动。
- **验证与文档**：完整CPU回归190 passed、1 skipped；实际VAM2 Torch2.4环境的3项激活/梯度/RNG检查通过。`bash -n`、源码编译和`git diff --check`通过。滚动日程v3.13回填10/13实绩，详细执行记录为`docs/reports/TRAINING_CONTINUATION_20261013.md`。
- **400步终态**：14:56:29训练完成，最终记录loss=0.1406205、grad norm=0.0209961，peak allocated/reserved仍为10.826/10.922GiB；200/400步adapter、optimizer/训练状态与RNG均核验通过。14:57主E2D为17657/25000步，新VAM2队列进入`WAIT_GPU6_QUALITY_GATE_RESOURCES`，尚无质量结论。状态与文件SHA保存在`docs/reports/frozen_indices/training_continue_state_20261013.json`。
