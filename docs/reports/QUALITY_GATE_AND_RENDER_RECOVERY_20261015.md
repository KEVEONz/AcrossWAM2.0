# VAM2 质量门与 RoboTwin 原生渲染恢复（2026-10-15）

## 已定位的问题

- VAM2 旧的 400-step 修复训练把全部 512 个 RoboTwin clip 映射到同一个 `robotwin` 文本条件；教师门却用每个验证窗口的逐任务指令。上下文重建约 49.7 dB，说明图像条件路径可用，但未来帧预测门失败，不能放行 E3。
- RoboTwin 的停滞发生在原生 slot worker 的 `get_obs()`。旧 run 中 5 个任务的 accepted seed 卡在 `waiting_obs`；`move_stapler_pad` 因旧 dedicated worker 重复领取，累计留下 207 次基础设施事件。

## 已实施的修复

- VAM2 条件训练 wrapper 新增 `--context-key-field clip_id`，逐 clip 加载与 latent index 同源的精确任务指令；新增 prompt-map/context-cache 校验，校验 key、shape 和 safetensors prompt metadata。质量门规则与阈值保持不变。
- RoboTwin 的 renderer device isolation 默认开启；scheduler 以 `infrastructure_retry_epoch` 计数，跨 worker 和重启保留预算，同时允许经过审计的 renderer 修复开启新 epoch，不修改旧事件。
- 新恢复工具只将 5 个 terminal failed task 放回 pending，保留 45 个已完成 summary、partial episodes 与 interrupted accepted seed；不跳 seed、不把超时写成策略失败。

## 当前队列

- `run_vam2_conditioned_prompt_aligned_20261015.sh`：GPU6 空闲至少 16 GiB 后生成逐 clip UMT5 cache，训练到 2000 step，再运行原 16-window teacher gate；失败仍记录 `QUALITY_HOLD`，不启动 E3。
- `run_robotwin_failed_task_recovery_20261015.sh`：GPU4 驱动、空闲显存和 mount-namespace 能力满足条件后开启 renderer-isolated recovery epoch，默认 180 s 无进展即终止并按新 epoch 的最多 3 次尝试推进。

当前 `nvidia-smi` 无法连接驱动，两条队列都在等待资源；这属于基础设施等待，不作质量结论。
