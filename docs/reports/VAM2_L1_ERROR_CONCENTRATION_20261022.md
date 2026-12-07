# VAM2 L1 开环误差集中度（2026-10-22）

[独立CPU审计脚本](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_vam2_l1_error_concentration_20261022.py)复核[24个留出专家窗口的L1部署一致性结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_deploy_parity_20261022/result.json)、逐窗口`576=36×16`个有效动作值和冻结窗口身份；[机器回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_error_concentration_20261022.json)为`PASS_DESCRIPTIVE_OPEN_LOOP`。这里的份额是**归一化动作平方误差**之和的比例，并非物理误差或失败原因概率。

| 固定L1窗口 | 全36步 | 实际先执行12步 |
|---|---:|---:|
| 平均动作MSE | `0.00597564` | `0.00140690` |
| 夹爪维度7/15的平方误差份额 | **39.4%** | **26.5%** |
| 单独维度7份额 | **35.5%** | **15.8%** |
| 位姿位置维度份额 | 13.7% | 29.7% |
| 四个误差最高窗口的总误差份额 | **55.9%** | **51.0%** |

全36步MSE明显受后24步和少数窗口影响；按任务平均、按窗口分位数、先执行12步及夹爪转换轨迹都应与总体MSE同时看。24窗口中一个高误差样本的指令涉及木制滚筒，与已排队的`grab_roller`诊断任务语义相近，但这个文本关联不是闭环因果证据。旧L1训练/部署预测在这些输入上逐值一致，低开环误差却对应旧50×2覆盖`3/100`；因此不能仅凭这份集中度把低成功率归咎于夹爪、模型前向、指令或某个任务。已部署的[Flow36同seed轨迹队列](VAM2_FLOW36_CLOSEDLOOP_TRACE_QUEUE_20261022.md)将记录实际动作与夹爪时机；正式2500回合结果仍是先行质量门。
