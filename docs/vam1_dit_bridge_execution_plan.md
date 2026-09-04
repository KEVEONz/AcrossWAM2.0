# AcrossVAM1-DiT → WAM2 过渡版执行方案

> 版本：v0.1｜日期：2026-09-03｜定位：VAM2.0 就绪前的可替换兼容层

## 1. 决策摘要

先实现 `AcrossVAM1-DiT-Bridge`：保留 AcrossVAM1.0 的 VRS 数据、4→5 预测协议、文本标注、运动结构监督和评价体系，将“粒子动力学 → 粒子渲染 → dense/residual refiner”的主生成路径替换为 latent Video DiT。

```text
4 context RGB + instruction
  → Frozen Video VAE
  → clean context latents + noisy future latents
  → Text-conditioned Video DiT
  → 5 future latents / RGB

V1 particles / keypoints / flow / tracks
  → 仅训练期 AMST auxiliary head/loss
  → 不作为推理输入，不负责重建画面
```

WAM2 只适配统一的 `across-world/2.0` video-first contract。以后接入正式 VAM2.0 时，替换 provider 和 checkpoint，不改变 WAM action/world fusion 主干。

## 2. 为什么采用这一过渡路线

### 2.1 可直接继承

- VRS train/val/test split、文本标签和 4 context + 5 future protocol；
- persistence、oracle、motion-region、文本 shuffle/counterfactual、per-robot 和 multi-seed 评价；
- 已有 SAM3-DLP 粒子、slot alignment 和运动轨迹，可低成本变成 AMST label；
- 仓库已有 latent codec abstraction、diffusion/flow utilities、PyTorch Lightning 训练环和 NanoWM 时空 DiT。

### 2.2 不继续继承为主路径

- 粒子 codec/renderer 不再决定最终画面容量；
- dense prior、particle residual prior、residual fusion 不再串联到新生成主路径；
- WAM2 不消费 V1 专属的匿名拼接粒子 latent；
- 不将 action/state 注入 VAM1-DiT，保持与 VAM2-General 产品边界一致。

### 2.3 当前代码的两个必修问题

1. `/9950backfile/zhangyafei/AcrossVAM/src/models/nanowm.py` 已是空间/时间交替的 DiT，但 `extras == 78` 文本条件进入 temporal block 时会抛出 `ValueError`，不能直接用于文本条件 VRS 训练。
2. 同一模型包含 action embedder/injection 逻辑。过渡版必须配置 `use_action=false`，并由测试保证 batch 中的机器人 action/state 不会进入模型。

## 3. 首版模型定义

### 3.1 推荐命名

- 模型：`AcrossVAM1-DiT-Bridge`
- provider：`acrossvam1_dit`
- schema：`across-world/2.0`
- 首个实验：`E01-V1DiT-4to5`
- AMST 实验：`E02-V1DiT-AMST`
- WAM 联调：`E03-WAM2-V1DiT-Cache`

### 3.2 DiT 主干

首版复用 NanoWM DiT 的成熟部分：

- latent patch embedding；
- alternating spatial/temporal transformer blocks；
- timestep AdaLN-Zero；
- temporal RoPE；
- diffusion/flow prediction targets；
- frozen latent codec 与现有训练/采样框架。

需要新增：

- `TextConditionAdapter`：文本 tokens → 固定宽度 tokens；
- 每个空间/时间 block 的 gated text cross-attention，或先用 pooled text AdaLN；
- context/future noise mask：context latent 始终 clean，loss 只计算 future valid 区域；
- reference-aware temporal mask；
- 输出 hidden tokens 的标准 exporter，供 WAM cache 使用。

首版建议先做 pooled-text AdaLN 跑通，再以 text cross-attention 作为单变量升级。不要在同一个实验同时更换文本编码器、VAE、DiT 和 loss。

### 3.3 VAE 策略

设置两个明确阶段：

| 阶段 | VAE | 目的 |
|---|---|---|
| Bridge-S smoke | 当前已接入的可解码 latent codec | 最快验证 VRS→DiT→采样和 WAM contract |
| Bridge-Wan | 已验证的 Wan2.2 VAE | 缩小未来替换 VAM2.0 的 latent/domain gap |

WAM2 不直接依赖任一 VAE 的 `C/H/W`。provider 优先输出固定 `[B,S,N,D]` 的 `canonical_video_tokens`；raw VAE latent 仅作为可选载荷和蒸馏诊断。

### 3.4 AMST 辅助监督

AMST 从 DiT 中间 hidden 读取表示，通过独立 head 预测一种或多种运动信号：

```text
L = L_video_flow
  + λ_temporal L_temporal
  + λ_amst L_motion_structure
  + λ_text L_condition_consistency
```

第一优先建议使用已有 V1 轨迹/粒子中心转成的 2D track supervision；其次是光流。原因是轨迹已有稳定 slot/标注资产、存储较小、与视频纹理解耦。粒子 appearance 和 renderer 不进入新主路径。

必须做 `video-only` 与 `video+AMST` 对照。推理时关闭/删除 AMST head 后，生成结果应在容差内一致。

## 4. WAM2 稳定适配面

### 4.1 WAM → VAM 输入

```text
task_profile = robot_video_prediction
frames / frame_mask / frame_roles
instruction
context_timestamps / target_timestamps / fps
num_samples / seed / guidance
```

禁止输入：robot state、actions、success label、GT future 或未来 AMST labels。

### 4.2 VAM → WAM 输出

```text
canonical_video_tokens [B,S,N,D]       # 必选、推荐主接口
video_latents          [B,S,T,C,H,W]   # 可选
rendered_frames        [B,S,T,3,H,W]   # 可选诊断
motion_structure       dict[...]       # 可选 AMST/诊断
uncertainty / timestamps / masks
provider + VAE + DiT + text encoder provenance
```

### 4.3 Provider 可替换约束

以下两条调用必须具有相同 WAM 侧签名：

```python
vam1 = build_world_provider(name="acrossvam1_dit", checkpoint=...)
vam2 = build_world_provider(name="acrossvam2", checkpoint=...)
prediction = provider.predict(condition, request)
```

允许变化：VAE latent shape、DiT 规模、文本编码器、采样器和 checkpoint。

不允许变化：task profile 语义、frame roles、timestamp/mask、canonical token shape、provenance 和错误码。

## 5. 文件级实施建议

### AcrossVAM 仓库

| 文件 | 操作 |
|---|---|
| `src/models/nanowm.py` | 保持旧实验兼容，不直接塞入大量 VAM bridge 分支 |
| `src/models/vam1_dit.py` | 新建纯视频文本 DiT wrapper，禁用 action path |
| `src/models/text_condition.py` | pooled/cross-attention 文本条件模块 |
| `src/latent_codecs/wan22_vae.py` | 后续新增 Wan2.2 VAE adapter |
| `src/wm_datasets/vrs_video_source.py` | 将 VRS 文本 clips 接入通用 dataset contract |
| `src/integration/schema.py` | 无重依赖的共享 schema |
| `src/integration/export_teacher_cache.py` | 导出 canonical tokens/latent/metadata |
| `src/integration/provider.py` | VAM1-DiT provider；以后并列加入 VAM2 provider |
| `src/configs/experiment/vrs_vam1_dit.yaml` | E01 配置 |
| `src/configs/experiment/vrs_vam1_dit_amst.yaml` | E02 单变量 AMST 配置 |
| `tests/test_vam1_dit_no_action.py` | action/state 不进入模型 |
| `tests/test_context_future_mask.py` | context clean、future noised、loss mask 正确 |
| `tests/test_wam_contract.py` | cache round-trip、shape/time/provenance |

### AcrossWAM 仓库

| 文件 | 操作 |
|---|---|
| `starVLA/model/worlds/contracts.py` | 固化 video-first contract |
| `starVLA/model/worlds/vam2_types.py` | task profile/frame role/capability 类型；名称可改为通用 `video_world_types.py` |
| `starVLA/model/worlds/vam2_provider.py` | 建议改为通用 `video_world_provider.py`，通过 provider name 区分 V1-DiT/V2 |
| `starVLA/dataloader/vam2_cache.py` | 建议改为 `video_world_cache.py`，避免以后为 V2 再复制一套 |
| `starVLA/model/worlds/future_set.py` | canonical tokens 多样本聚合 |
| `tests/compat/test_vam1_dit_contract.py` | 首个 producer/consumer conformance |
| `tests/compat/test_provider_swap.py` | 用 mock VAM2 验证无需改 WAM core 即可替换 |

## 6. 四阶段执行计划

### P0：数据与契约（2–3 天）

- 固化 VRS 4→5 train/val/test manifest；
- 选 8–16 个 clips 做 golden set；
- 固化 frame roles、timestamps、normalization 和 schema；
- 生成 fake/真实 VAE latent cache，先打通 WAM reader。

退出：AcrossVAM exporter → WAM reader round-trip 完全通过。

### P1：Video DiT baseline（5–7 天）

- 新建 `VAM1DiT` wrapper；
- 修通 text condition 的空间/时间 blocks；
- 实现 context-clean/future-noise 与 future-only loss；
- 16 clips overfit；再跑正式小规模训练；
- 对比 persistence 和无文本模型。

退出：能稳定训练/采样；overfit clip 明显优于 persistence；shuffled text 至少产生可测差异。

### P2：AMST（3–5 天）

- 将已有粒子中心/轨迹转为 AMST targets；
- 添加 auxiliary head 和 mask-aware loss；
- 跑 video-only、+track、+flow/particle 可选对照；
- 验证删除 AMST head 不影响推理调用。

退出：运动区域/轨迹至少一项改善；若视频主指标和文本遵循明显下降则不进入默认模型。

### P3：WAM2 接入（3–5 天）

- 首先只接 offline canonical-token cache；
- 实现 `acrossvam1_dit` provider manifest；
- 在 WAM action head 前做 token resample/fusion；
- 跑 no-provider、VAM1 particle teacher、VAM1-DiT video teacher 三臂；
- 最后再做 sidecar smoke，不把 sidecar 设成首版阻塞项。

退出：WAM2 训练/推理能切换 provider；provider swap test 通过；无 future/state/action leakage。

## 7. 验收指标

### VAM1-DiT

- 全图：PSNR/SSIM/LPIPS；
- 运动：motion-region PSNR/LPIPS、track/flow error、temporal difference error；
- 条件：correct vs shuffled/empty/counterfactual text gap；
- 基线：persistence、V1 最终生成、video-only DiT；
- 工程：显存、吞吐、采样延迟、checkpoint/hash、三 seed。

### WAM2

- cache join 完整率与 temporal alignment；
- provider on/off 的 action loss、world-token loss；
- LIBERO/RoboTwin 配对闭环 success；
- teacher cache、在线 provider、内部 student 三档的参数/延迟/显存；
- VAM1-DiT → mock/正式 VAM2 provider 替换不改 WAM core。

## 8. 明确不做

- 首版不追求娱乐视频和数字人 SOTA；这是正式 VAM2-General 的任务；
- 不把 V1 粒子重新变成 Video DiT 的必选 inference condition；
- 不为首版引入机器人 action/state condition；
- 不先做 1–2B 大规模蒸馏；先证明接口和 teacher 对 WAM 有价值；
- 不等待 11–12B VAM2 全部训练完成才开始 WAM 适配；
- 不同时改 VAE、DiT、文本编码、AMST 和 WAM action head。

## 9. 首次讨论需要拍板

1. E01 smoke 使用现有 latent codec，还是直接使用已验证的 Wan2.2 VAE？
2. VRS 第一版严格使用 4→5，还是同步加入当前 17-frame/10FPS clips？
3. canonical token 由 VAM DiT hidden projector 产生，还是由预测 RGB 经冻结 DINO 产生？
4. 首个 AMST target 使用 track、flow 还是 particle geometry？
5. WAM2 首版只做 offline cache，是否同意 sidecar 延后？

建议默认答案：**现有 codec 做 16-clip smoke，随后立即切 Wan2.2 VAE；先锁 4→5；canonical token 先用冻结 DINO 以跨版本稳定；AMST 先 track；WAM 先 offline cache。**

## 10. 当前实现状态（2026-09-03）

已完成首轮工程基础：NanoWM temporal text path、VAM1-DiT wrapper、clean-context/future-flow loss、canonical cache exporter、cached-latent trainer、WAM2 offline provider、固定 world-token adapter 和 provider-swap tests。CPU smoke、两步训练、VAM 侧 4 项测试、WAM 侧 3 项测试以及真实跨仓 cache 读取均通过。

原始 VRS→VAE/OpenCLIP cache builder 已实现并完成真实数据联调：指定的本地 OpenCLIP 权重可以加载，Bridge-S 使用的 `sd-vae-ft-mse` 已下载、校验并可由 Diffusers 离线加载；已生成 16 个 VRS test clips 的 `[16,9,4,32,32]` latent cache，并通过两步 CPU 反向与 checkpoint 保存。该 cache 仅用于接口 smoke，不能作为训练或效果结论。当前原始媒体只解压了 test split，train/validation 帧尚缺失。仍未完成：恢复 train/val 媒体、AMST track head、真实 Wan2.2 VAE adapter、GPU 全量训练和闭环实验。因此当前状态是“**真实数据主链已跑通，正式训练等待 train/val 数据与 GPU 实验**”，不是已完成效果验收。
