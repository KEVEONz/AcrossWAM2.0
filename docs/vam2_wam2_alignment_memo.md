# AcrossVAM2.0 × AcrossWAM2.0 联合研发对齐备忘录

> 版本：v0.1｜日期：2026-09-02｜用途：跨项目评审会讨论稿

## 1. 一句话共识

**AcrossVAM2.0 是约 11–12B 的通用 Video DiT 视频生成底座；AcrossWAM2.0 是具身智能策略与控制底座。VAM2 不实现机器人 state/action/任务评价，WAM2 通过版本化视频世界接口消费 VAM2，并推动形成 1–2B 的 VAM2-Embodied 蒸馏版本。**

## 2. 相比旧方案需要修改的四件事

1. **从机器人专用改为通用视频底座**：VAM2 同时服务娱乐视频、数字人和机器人视频，对标 Wan2.2/MiniWorld。
2. **从粒子主干改为标准 Video DiT 主干**：AcrossVAM1 的运动建模经验保留，但粒子/关键点/光流/轨迹归入 AMST 训练期辅助监督，推理不依赖它们重建视频。
3. **从约 0.5B 假设改为三档模型**：11–12B General teacher、1–2B Embodied student、无独立 VAM runtime 的 WAM Fused-Lite。
4. **从 particle-first 接口改为 video-first 接口**：未来 video latent/canonical video tokens 是主交换载荷，RGB 和 AMST motion structure 均为可选。

## 2.1 当前确定的过渡版本（2026-09-03）

在正式 VAM2-General 训练完成前，先交付 `AcrossVAM1-DiT-Bridge`：

- 保留 VAM1 的 VRS 数据、4→5 protocol、文本与运动评价；
- 用仓库已有 NanoWM 时空 DiT 替换粒子渲染+dense/residual 的主生成路径；
- V1 粒子/轨迹降级为训练期 AMST auxiliary，不作为推理输入；
- WAM2 首先消费 offline `canonical_video_tokens` cache；
- 正式 VAM2.0 到位后仅替换 provider/checkpoint，WAM core 和 schema 不变。

详细执行见 [`vam1_dit_bridge_execution_plan.md`](vam1_dit_bridge_execution_plan.md)。

## 3. 双方职责边界

| 能力 | VAM2.0 | WAM2.0 |
|---|---:|---:|
| 文生视频 / 图生视频 | 主责 | 消费方，不实现 |
| 参考帧续写 | 主责 | 构造机器人 reference/history |
| 机器人未来视频预测 | 负责视觉未来 | 负责用于动作决策 |
| 机器人 proprioceptive state | 不接入 | 主责 |
| 候选动作 / 动作生成 | 不接入 | 主责 |
| 任务成功评价 / 仿真闭环 | 不负责 | 主责 |
| AMST 运动结构监督 | 训练期可选 | 可选蒸馏监督 |
| 1–2B 具身蒸馏 | 提供模型与 world metrics | 提供在线预算与闭环 gate |

## 4. 建议冻结的最小接口

### 输入

- `task_profile`：`text_to_video | image_to_video | reference_continuation | robot_video_prediction`
- `frames + frame_mask + frame_roles`
- 原始文本 instruction/prompt
- context/target timestamps、FPS、camera metadata
- sample 数、seed、guidance、返回载荷选项

WAM adapter 必须过滤机器人 state/action/success，禁止透传给 VAM2-General。

### 输出

- `video_latents [B,S,T,C,H,W]` 或固定宽度 `canonical_video_tokens [B,S,N,D]`
- 可选 rendered RGB
- 可选 AMST motion structure：keypoint/flow/track/particle
- uncertainty/sample metadata
- DiT、VAE、文本编码器、AMST、seed、task profile 和 frame-role provenance

### 不应冻结

- Wan2.2 VAE latent channel/压缩率；
- Video DiT 层数、宽度、attention/KV 实现；
- 文本编码器 hidden size；
- AMST estimator/head 与 loss 权重。

## 5. 三档协作形态

| 形态 | 规模 | 接入方式 | 目标 |
|---|---:|---|---|
| VAM2-General | 约 11–12B | 离线 cache/低频诊断 | 通用视频 teacher、质量上界 |
| VAM2-Embodied | 1–2B | sidecar/可选在线 world refresh | 具身世界预测与闭环联合栈 |
| WAM2 Fused-Lite | WAM 自身预算 | 不携带独立 VAM runtime | 默认实时部署 |

三档参数、显存、延迟和效果必须分别统计，不能把量化文件大小当参数压缩，也不能把 General teacher 算进 Lite 部署结果。

## 6. 当前状态与最近联调顺序

### VAM2 已完成

- 17 个视频全部可解码，形成 304 个 17-frame/10FPS clips；
- 8×A100 40GB 环境确认可用；
- Wan2.2 VAE 三 clips：PSNR 34.39 dB、MAE 0.007894、时序差分误差 0.006661、峰值约 4.06 GiB；
- block-causal reference-frame mask 单测通过；
- Wan2.2 代码、TI2V-5B 配置及初始化映射已准备；
- 权重完整性工具已完成。

### 当前阻塞

- 首个 DiT shard 尚未完成下载收尾和最终 hash/index 校验；
- Wan2.2 隔离依赖环境与最小完整推理尚待完成。

### 建议联调顺序

1. WAM 不等待完整 5B 推理，先用已验证 VAE latent 建 schema/mock/cache reader；
2. VAM 完成权重校验和 E01 最小 TI2V 推理后，提供 5–10 个 golden samples；
3. 打通 video-only 离线蒸馏；
4. 再加入 AMST，做 `video-only vs video+AMST` 单变量对照；
5. General teacher 验证有效后，启动 1–2B Embodied distillation；
6. 最后比较 General Offline、Embodied Online、WAM Fused-Lite 三档闭环 Pareto。

## 7. 评审会需要拍板

1. 17 帧机器人 clip 中 context/reference/target 如何切分？
2. 首批交换 raw VAE latent、canonical video tokens，还是二者同时提供？
3. AMST 第一优先信号是光流、轨迹、关键点还是粒子？是否只在训练期输出？
4. VAM2-Embodied 的目标规模是 1B、1.5B 还是 2B？使用同 VAE 还是连 VAE 一起蒸馏？
5. 在线 world refresh 的最大延迟、显存和频率预算是多少？
6. 首批联调数据选当前 304 clips、LIBERO 录像还是 RoboTwin 录像？
7. 谁负责 schema、golden cache、provider、WAM consumer 和双仓 conformance CI？

## 8. 会议退出条件

形成 joint decision record，至少写清：接口 owner、schema version、robot profile 输入输出、frame roles、VAE/token manifest、首批 AMST signal、golden sample 日期、1–2B 蒸馏负责人、在线资源预算以及接口变更审批流程。
