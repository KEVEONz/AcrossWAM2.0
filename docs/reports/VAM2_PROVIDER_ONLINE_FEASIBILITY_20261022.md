# VAM2 真实 provider 机器人闭环接入可行性（2026-10-22）

原[验收合同](../user_requirements.md)要求真实 VAM2 checkpoint golden sample 和至少一项使用 provider 的机器人闭环测试；这与独立的 VAM2 主干替换实验是两条路线。现有[真实权重 golden 报告](../../results/vam2_golden_20261007_native480x832/golden_report.json)证明两份固定请求的 schema、权重前向、身份与时间映射检查通过，**尚不证明机器人控制消费了 provider 输出**。

当前[原生桥接](/data/models/AcrossWAM2.0/starVLA/model/framework/acrosswam2/vam2_real_bridge.py)只接受单相机、取最近一帧，映射到 VAM2 原生 `bidirectional_clip`；交付能力声明 `max_cameras=1`、`streaming_state=not_delivered`。[子进程 runner](/data/models/AcrossWAM2.0/starVLA/model/framework/acrosswam2/vam2_real_bridge.py)每次调用新启一个进程并有硬超时。golden 两次整批调用耗时 116.80/111.30 秒，两份样本在已加载模型后的单例耗时 7.51/6.91 秒、峰值分配 31.08 GiB。RoboTwin 当前 replan12、30 Hz 对应 0.4 秒间隔；即使把 7.21 秒暖态样本均值视为在线延迟，它仍约为 0.4 秒的 18 倍。**据此推断：现有原生 runner 不能同步阻塞每次动作重规划。** 这不是持续服务的实测性能。

[当前策略后端](/data/models/AcrossWAM2.0/starVLA/model/framework/acrosswam2/backend.py)的部署动作只经过内部 adapter、world/fusion 与 action head，没有消费真实 `WAMOutput` 的路径；[fixture runtime](/data/models/AcrossWAM2.0/starVLA/model/framework/acrosswam2/vam2_fixture_runtime.py)是 mock/fixture 回退验证，不能代替真实闭环。另有 E3 200 步 VAM2 特征教师的验证动作 MSE 0.111151，对照 0.044868，[效果门未过](LOCAL_A100_SCHEDULE_CATCHUP_20261007.md)；该失败不等于独立主干替换路线的结果。只在机器人回合旁路调用 VAM2、但动作不使用其输出，也不能写成 provider 有效闭环。

下一项可验收实现应先明确一个受训的真实 provider 特征消费路径及其无 provider 对照，限定单相机和目标时间映射；再以常驻异步 worker 测量真实吞吐、请求身份、超时、迟到、partial 和 student-only 回退。随后按同一 accepted seed 做至少一项机器人闭环，逐次记录 provider 输出是否实际用于动作、回退原因、端到端延迟与结果。E3 教师质量门通过前不启动原长训；当前优先保证已冻结 Qwen/VAM2 Flow36 训练和正式评测，真实 provider 闭环仍为月度未完成项。
