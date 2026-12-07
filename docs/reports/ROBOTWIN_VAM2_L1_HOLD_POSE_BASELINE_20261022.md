# VAM2 L1 低MSE的保持位姿基线复核（2026-10-22）

[只读CPU审计工具](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_robotwin_hold_pose_baseline_20261022.py)复用[VAM2 L1训练/部署逐维诊断](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_deploy_parity_20261022/result.json)已冻结的24个不同RoboTwin验证episode窗口。它只用当前16维末端状态作为36步恒定预测，与同窗口示范动作比较；没有读取未来动作来构造预测、没有运行模型或占用GPU。[机器结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_vam2_l1_hold_pose_baseline_20261022.json)记录split、选择清单、训练动作统计、元数据和所读parquet的SHA-256。

| 同24窗口模型动作空间 | 保持当前位姿 | VAM2 L1 | 基线/模型 |
|---|---:|---:|---:|
| 全36步MSE | 0.048224 | 0.005976 | 8.07× |
| 实际先执行12步MSE | 0.008005 | 0.001407 | 5.69× |
| 先执行12步位置逐坐标RMSE | 2.52 cm | 1.61 cm | — |

VAM2 L1在20/24个窗口的全36步MSE低于保持位姿。24个窗口中，只有3个的首个动作与当前状态逐值完全相同。[RoboTwin数据加载器](/data/models/AcrossWAM2.0/starVLA/dataloader/gr00t_lerobot/datasets.py)对绝对动作在episode末尾重复末帧；24个窗口有2个发生这种填充。排除它们后，22窗口的保持位姿/VAM2全36步MSE仍为`0.052601/0.006442`，比值8.17×。直接重建目标与[训练collator](/data/models/AcrossWAM2.0/starVLA/dataloader/acrosswam2_train_collator.py)输出已在普通窗口及只剩4帧的末尾窗口各核验一次，最大绝对差小于`2×10⁻⁷`；两种窗口的动作mask都覆盖36步。

这些数据否定“VAM2低开环MSE主要靠原地不动或末帧填充”的简单解释。它说明模型在**专家状态分布**上确实比恒定末端位姿更接近示范，但**不能**解释旧入口50任务×2回合仅3/100的闭环覆盖，也不证明策略能在自己的误差造成的新状态上纠偏。24窗口规模很小、不是正式闭环分母；Qwen与VAM2 L1或Flow36的绝对MSE也不作跨路线主干排序。下一项根因证据应从独立失败回合记录逐步观察、实际动作、夹爪与机器人状态，并与正式同seed Flow36结果配对；正在运行的正式评测协议不为这项诊断而修改。
