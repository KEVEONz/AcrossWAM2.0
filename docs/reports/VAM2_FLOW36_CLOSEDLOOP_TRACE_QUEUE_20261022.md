# VAM2 Flow36 独立闭环轨迹接续（2026-10-22）

VAM2 L1 旧50任务×2回合只有3/100成功，现行Flow36 75k仍在训练，固定80专家状态窗口上的低或高MSE都不能定位真实闭环失败。因此已部署[Flow36独立轨迹接续控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_closedloop_trace_after_l1_20261022.py)，复用[已冻结的L1诊断评估源码](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_closedloop_trace_20261022/source/robotwin_batch_bridge.py)和逐步动作后验校验，但在独立结果目录加载**75k终态所选Flow36 best部署权重**。它不修改活动中的训练、正式评估或L1轨迹队列，也不把诊断回合混入正式50×50分母。

执行门禁按序为：VAM2 Flow36正式50任务×50回合`COMPLETE`且`formal_audit.json`为`PASS`；L1轨迹队列结束并释放GPU7；Flow36正式权重SHA与75k best导出清单、训练终态和正式审计一致；Qwen direct接受seed清单与VAM2正式seed哈希一致；冻结诊断源码与10月22日L1预检哈希一致；GPU7两次空闲且独立盘≥100 GiB。然后在`grab_roller`和`beat_block_hammer`各重放相同的前2粒接受seed，以单槽、replan12、BF16和RT32spp运行。逐回合保存视频，并记录三相机/状态哈希、下发与仿真实际接收的16维动作、夹爪和结局；后验拒绝动作错位、seed不一致、额外worker或错权重。

18:40 `--verify-only`返回`PREFLIGHT_PASS_WAITING`（9份源文件），针对权重身份、运行合同及隔离GPU/路径的3项新CPU测试连同L1原2项为**5 passed**，`py_compile`通过。主机PID`3695362`与[队列状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_closedloop_trace_20261022/queue/state.json)核对为`WAIT_FORMAL_AND_L1_TRACE`；宿主进程未继承冲突的`GPU_IDS`，实际准备的评估环境固定GPU7、单worker、独立输出/trace目录与端口7430。尚未调用GPU、尚无Flow36轨迹或新成功率。正式Flow36质量门优先，诊断仅在其终态后帮助区分感知、动作目标、夹爪与闭环纠偏问题。

[旧L1开环误差集中度](VAM2_L1_ERROR_CONCENTRATION_20261022.md)提示后24步和少数窗口对平均MSE影响较大，夹爪维度在全36步占平方误差39.4%；这是选择逐步夹爪时机作为检查项的依据，**不是**Flow36误差或闭环失败原因的预判。
