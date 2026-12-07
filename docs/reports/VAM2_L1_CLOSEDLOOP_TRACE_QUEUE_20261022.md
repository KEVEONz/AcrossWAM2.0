# VAM2 L1 失败轨迹独立诊断队列（2026-10-22）

[保持当前位姿基线](ROBOTWIN_VAM2_L1_HOLD_POSE_BASELINE_20261022.md)在24个留出专家窗口中明显弱于VAM2 L1，故低离线MSE不能用“策略只是保持位姿”解释。旧VAM2 L1 50任务×2回合覆盖仅3/100，但没有逐步动作轨迹或失败视频。为把后续排查落到机器人实际闭环，建立了[独立等待控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_l1_closedloop_trace_after_flow36_20261022.py)和[冻结源码副本](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_closedloop_trace_20261022/source/robotwin_batch_bridge.py)。**本队列不改正在运行的正式训练/评测源码、种子清单或渲染协议。**

诊断用VAM2 L1已导出的best权重，选择`grab_roller`和`beat_block_hammer`各2回合；只有Qwen seed-0正式direct接受的50粒种子清单与VAM2 Flow36正式2500回合结果都通过门禁后，才取这两任务的前2粒相同种子。GPU7双次空闲、独立盘至少100 GiB、源码及权重SHA复验通过后才运行单槽、replan12、30Hz、RT 32spp、BF16独立回合。复制的桥在重规划观测点记录三相机哈希、16维末端状态和指令哈希，在每个控制步记录下发动作、仿真实际接收动作、步数、夹爪分量与执行状态，并保存每回合视频。后验审计会逐步校对主进程和仿真进程动作及结局；这四个诊断回合不加入正式2500回合分母。

[预检冻结件](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_closedloop_trace_20261022/queue/preflight.json)为`PASS_WAITING`，复制源码/依赖及156 MiB的VAM2 L1 checkpoint哈希均固定；控制器PID`3503110`已核实存活，15:24为`WAIT_VAM2_FLOW36_FORMAL`、无GPU使用。[定向CPU测试](/data/vam2_backbone_swap_20261018/tests/acrosswam2/test_vam2_l1_closedloop_trace_queue_20261022.py)2项通过，覆盖种子清单篡改拒绝及主进程/仿真动作不一致拒绝。**当前只有可执行的等待队列，没有新失败类别、视频或成功率。** 正式VAM2 Flow36同seed成绩仍是优先质量门；若也低，诊断轨迹用于区分感知、目标动作、夹爪时机与闭环纠偏问题。
