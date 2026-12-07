# Qwen direct基础设施修复后的下游队列接续门（2026-10-22 16:55）

正式Qwen seed-0 direct当前15/50任务完成，GPU6的`move_stapler_pad`因Xid109关联的观测停滞被记为1项基础设施失败，其他任务仍在推进。[原故障与GPU0同seed修复门](ROBOTWIN_QWEN_DIRECT_OBSERVATION_STALL_20261022.md)会等49项其余任务完整后修复，再重启原冻结Qwen控制器。只读追踪控制器依赖时发现，原Qwen启动器的`launcher.pid`由外部启动写入，冻结控制器脚本本身不更新它；若恢复器只新起控制器而不改PID标记，VAM2训练及正式评测队列仍会把旧PID视为失联。原控制器在基础设施失败时写`STOPPED`，seed-1/seed-2评测、VAM2训练/评测和统计等待器还会按原有故障门退出，形成级联等待。

[GPU0修复观察器](/data/qwen_direct_formal_repair_20261022/run_after_terminal.py)已增加精确PID交接：只在旧PID `2813522`已退出、新控制器命令身份匹配时，原子更新`launcher.pid`；后续依赖门仍由冻结Qwen控制器自行执行。观察器源码SHA-256=`4f4c67d06a8b419b06a7eaa09f60be2e3a398d1e855131a9fd6a608e061dc48d`，新PID`3594835`已真实存活且状态为`WAIT_ORIGINAL`。该变更不修改冻结正式评测源码、协议、模型或当前调度器。

另设[下游单次恢复监督器](/data/qwen_direct_formal_repair_20261022/resume_downstream_after_seed0_repair.py)，源码SHA-256=`eb8b8dac9b9f3decdcf2c2c7c7b0ed6aae7dc6f4f16d36615e07a3b2ec6442b1`，PID`3596736`。它先要求GPU0修复器留下`CONTROLLER_RESTARTED`回执、新旧Qwen PID标记一致、替换控制器真实存活且正式状态已离开`STOPPED`。之后只对**进程已退出且终态错误精确匹配此次上游停止**的队列各尝试一次重启；原队列脚本继续执行自己的锁、资源、权重和正式协议门。白名单覆盖VAM2 Flow36训练/正式评测、Qwen seed-1/seed-2正式评测、seed-2训练、两级正式统计与VAM2 L1轨迹诊断共8个等待器；未知错误、重复退出或PID不一致均停止并保留审计，不会放宽成功率门槛。

[恢复器测试](/data/qwen_direct_formal_repair_20261022/test_run_after_terminal.py)与[下游门禁测试](/data/qwen_direct_formal_repair_20261022/test_resume_downstream.py)合计**13 passed**；源码编译通过。对当前真实主机的只读核验逐项确认8个下游进程与其队列状态均存活；监督器[状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_downstream_recovery_20261022/state.json)为`WAIT_SEED0_REPAIR`。**GPU0修复、GPU6排空重置、Qwen控制器重启和下游重启均尚未执行**；当前正式direct和两条75k训练没有被中断。完成后需核查[下游审计目录](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_downstream_recovery_20261022)中的逐队列新PID/旧错误/日志，以及各原控制器的后续状态，才能视为接续成功。
