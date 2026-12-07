# AcrossWAM2.0 客户 API 与人工接管闭环方案（2026-11-01）

## 决策与证据边界

- 首个付费试点采用 **Qwen 策略、客户现场边缘推理、限定机器人与任务**。保持现有 policy 进程常驻，在外部增加 API 网关和机器人侧安全代理；VAM2 暂作为实验模型，不作为默认商业策略。
- 现有 WebSocket 服务位于 `deployment/model_server/server_policy.py` 和 `deployment/model_server/tools/websocket_policy_server.py`；Franka HTTP 桥位于 `deployment/model_server/server_policy_http_franka.py`，已经有 `/act`、`/prepare`、`/upload_recording`。保留这些内部适配器，外部协议单独版本化。
- 2026-10-30 冻结的 RoboTwin raster-v6 审计为 PASS：Qwen baseline12 496/2500（19.84%）、ensemble12 994/2500（39.76%）、replan24 1000/2500（40.00%）。这是仿真 50 任务结果，不等于客户真实设备的可靠性。优先把 ensemble12 作为 *待验证的* RoboTwin 同类默认候选；replan24 虽可能减少查询次数，但额外 0.24 个百分点的仿真成功率不足以代替真实任务效果与端到端延迟测量。
- 2026-10-22 A100 40GB 同固定观测、20 次热查询：Qwen Flow36 direct p95 96.49 ms、PyTorch 峰值分配 1.76 GiB；VAM2 p95 278.65 ms、12.96 GiB。结果不含冷启动、相机、网络、排队、控制器和真实闭环；显存数不是机器选型的完整峰值。

## 最小可销售架构

```text
客户机器人/相机 ── Robot Agent（标定、同步、动作限幅、超时保持/急停、录制）
                         │ 加密连接；序号、时间戳、短有效期
                         ▼
                  API Gateway（身份认证、租户隔离、配额、审计）
                         │ 本地内网 WebSocket/msgpack
                         ▼
               常驻 Qwen Policy Worker（现有服务）
                         │
                  动作块 + 模型版本 + 时效

Robot Agent ── 事件与录制队列 ── 人工接管界面 ── 数据质检/版本库
                                               └─ 离线训练 ─ 影子评估 ─ 灰度 ─ 回滚
```

推理和安全边界：策略只**建议**动作块；机器人侧代理拥有执行权，逐步检查关节/末端/夹爪范围、速度、工作空间和碰撞约束。动作序号重复、观测过期、应答超时或连接断开时，机器人侧执行预先验证的保持/安全停止，不等待云端返回。急停和人工接管始终优先于模型。客户若不允许上传视频，录制和训练数据留在现场，只同步聚合指标或经授权的数据包。

## 客户协议 v1（建议）

| 接口 | 用途 | 必需字段/约束 |
| --- | --- | --- |
| `POST /v1/sessions` | 绑定租户、机器人、标定和模型 | `robot_id`, `embodiment_id`, `calibration_hash`, `task_id`, `model_version`；返回 `session_id` 和期望观测/动作 schema |
| `WS /v1/sessions/{id}/actions` | 低延迟观测→动作块 | 请求：`seq`, `capture_ts`, 相机帧、state、指令；响应：同一 `seq`、`model_version`, `actions`, `action_frame`, `action_hz`, `valid_until`, `latency_ms`；传二进制帧，避免 JSON/base64 视频开销 |
| `POST /v1/sessions/{id}/events` | 接管、故障、成功标注 | `event_type`, `reason`, `seq`, `operator_id`, `start_ts`, `end_ts`, `outcome`；幂等键防重复 |
| `POST /v1/episodes/init` + 分块上传 + `complete` | 弱网续传录制 | `session_id`, `sha256`, `bytes`, `schema_version`, `consent_scope`；后台校验，不阻塞控制回路 |
| `GET /v1/models/{version}` | 能力与发布状态 | 适用机器人、相机、任务、动作单位、成功率证据、模型哈希、回滚版本 |

网关限制请求体、并发和帧分辨率，给每个动作请求设端到端截止时间，指标按租户/任务/机器人/模型维度记录。现有 WebSocket 直接监听 `0.0.0.0`，客户端有 `api_key` 参数但服务端未验证；Franka 上传当前按 `run_id` 写入文件，缺少鉴权、大小/哈希校验及不可覆盖的版本对象。因此这些内部端点不能直接暴露给客户。

## 卡住时的人工 DAgger 闭环

1. **检测**：机器人侧联合任务进展（物体到目标距离、抓取接触/闭合、阶段完成）、固定时间无位移、动作重复、越界、观测失效与推理超时。单一模型置信度不作为放行依据。阈值按机器人/任务校准并采用滞回，避免频繁切换。
2. **接管**：状态机 `AUTO → REQUEST_TAKEOVER → HOLD → TELEOP → VERIFY → AUTO/END`。由现场人员确认控制权；若人工持续不可用或安全约束触发，则保持/停止。接管前后的时间戳和控制来源必须连续记录。
3. **标注**：保存策略自己到达的失败前状态、当时建议动作、人工在该状态下的修正动作、后续恢复轨迹与最终结果。只保存接管后的成功轨迹会漏掉导致失败的状态；而仅有人工纠错录像、没有状态-动作对齐，也不能按 DAgger 训练。
4. **收集与质检**：记录各路视频、机器人状态、执行动作、模型建议、标定/单位、指令、时间戳、模型版本、故障原因、人工身份和成功判定。校验对时、相机缺帧、动作维度、夹爪方向、标定 hash、重复片段及隐私授权；保留原始不可变 episode 和派生训练版本。可转换为 LeRobot episode/Parquet/MP4 结构，但先固定本项目可读的内部 schema。
5. **离线提升**：先按失败类型挑选高价值接管片段，混合原始示教、失败前人工动作标签和恢复段训练；按客户/任务/日期隔离验证集，防止近重复泄漏。新模型先做冻结离线评估、同协议仿真回归、真实机器人影子推理，再在有人工值守的少量任务灰度。只有真实闭环成功率提升且越界/接管率不恶化才晋级；保留一键回滚。生产权重不在线即时更新。

## 成本与验收

- 优先一台现场 GPU 服务一个或少量相近工位；模型常驻，指令缓存命中，动作块重规划而不是每个控制 tick 调模型。只有测得不同 session 并发仍满足截止时间后才共享 GPU；若会话状态不可并发，则会话粘滞路由和串行策略查询。Triton/动态 batching 暂不作为第一阶段依赖。
- 每千次推理成本按 `GPU 小时单价 × 实际占用 GPU 秒/3600 × 1000 / 成功推理数 + 网关/存储/上传/人工成本` 计算；同时按**每个成功任务**计成本，避免低成功率模型显得便宜。每客户收集 p50/p95/p99 端到端时延、超时率、动作频率、任务成功率、人工接管率和每次接管用时。
- 一期验收：协议/标定一致性，断网与超时安全停止，上传校验和租户隔离，至少一个客户任务的冻结闭环测试和人工接管回放。二期才加入自动收集、训练和灰度发布；三期按真实吞吐选择量化、批处理或多实例。真正的硬件和价格承诺要在客户机器人、相机数、动作频率和现场网络上做端到端压测后给出。

## 外部依据

- DAgger 原论文：<https://arxiv.org/abs/1011.0686>。
- LeRobotDataset v3 文档：<https://huggingface.co/docs/lerobot/lerobot-dataset-v3>。
- Triton 状态模型与批处理说明：<https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/architecture.html>。
- Qwen3.5-0.8B 权重许可证：<https://huggingface.co/Qwen/Qwen3.5-0.8B/blob/main/LICENSE>。若产品包实际包含其他权重（例如 DINOv3 或 VAM2），必须逐一核对对应权重许可证、NOTICE、数据使用授权和客户数据回流合同；仓库根目录 MIT 不能代替这些检查。
