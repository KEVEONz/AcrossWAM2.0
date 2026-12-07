# AcrossWAM2.0 实验状态（2026-11-05 00:27，北京时间）

本报告是当前状态快照。历史日程中的“等待训练/评测”不再代表现状。成功率只对完成全部任务、固定接受种子和独立审计的协议报告；探索性子集与正式 50×50 分开列出。

## LIBERO-10：论文主对照

[三训练种子、四臂配对聚合](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json)已完成：E1/E2D/E2R/E2W 平均成功率分别为 **83.7%/87.7%/85.7%/83.7%**。12 份原始回合文件已按历史 SHA-256 验证，并由[独立复算审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/libero10_raw_episodes_verified_20261028/audit.json)重算 1200 个回合及配对统计。E2D 的描述性领先不能证明 world 分支带来了闭环收益；更多训练种子及同协议 WAM1 成功率比较仍未完成。

## RoboTwin：Qwen

已完成的 raster-v6 正式 50 任务×50 回合基线仍是主要可报告结果：[正式审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_detflow_raster_v6_20261028/formal_audit.json) `PASS`，12 步原执行、12 步动作集成、24 步重规划分别为 **496/2500（19.84%）**、**994/2500（39.76%）**、**1000/2500（40.00%）**。这是同一 checkpoint、同一任务与固定接受种子的完整结果；不能把下表的 8 任务子集外推成 50 任务成功率。

11 月 3 日追加的执行策略配对探索评测已完成，均为预先选定的 8 个任务×10 个相同接受种子：[选择与逐任务审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_execution_pilot_20261103/pilot_selection.json)。

| 执行方式 | 成功/80 | 相对同子集旧 24 步基线 28/80 | 关键边界 |
| --- | ---: | ---: | --- |
| 24 步＋动作集成 | 30/80（37.50%） | +2 | `press_stapler`、`handover_block` 仍为 0/10。 |
| 18 步＋动作集成 | 33/80（41.25%） | +5 | `beat_block_hammer` 从旧基线 7/10 降至 1/10。 |
| 自适应 8–24 步＋动作集成 | 26/80（32.50%） | −2 | 未改善；外层控制器曾提前退出，但[独立回合审计与状态修复](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_execution_adaptive_pilot_20261103/adaptive8to24/reconciliation_receipt_20261105.json)确认全部 80 个固定种子摘要齐全。 |

18 步组的总体增益同时伴随敲击任务 6/10 的退化，超过[事先冻结的晋级门](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_execution_pilot_20261103/decision_spec.json)允许的单任务退化 4/10。因此[自动选择状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_execution_pilot_20261103/pilot_watch_state.json)为 `TRAINING_REPAIR_REQUIRED`，**没有新的执行方式 50×50 正式成绩**。结论是单纯改变重规划间隔能转移收益，却未稳定改善全部任务；下一步优先修动作阶段与训练/验证覆盖，不据 33/80 声称整体性能提升。

[训练数据覆盖审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_execution_pilot_20261103/hard_task_data_coverage.json)按指令推断任务组：柜子与垃圾桶各有 500 条训练示例、0 条验证示例。现有 checkpoint 的验证 MSE 对这两组没有直接覆盖；这不是零成功的充分因果解释。若修改划分，需要独立新训练 cohort，不能拿已见过的新验证回合评估现有 checkpoint。

## RoboTwin：VAM2 直接替换主干路线

空间适配、family-balanced future-only 数据训练已结束，导出最优 step 68,500，记录的 `val/action_mse=0.0062174`；离线 MSE 不等于闭环成功率。[同键 24 任务×2 种子探索评测](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_spatial_adapter_family_balanced_seed0_20261028/pilot48_after_training/pilot_audit.json)为 **3/48**，旧 VAM2 探索为 0/48，同键 Qwen direct 为 16/48。改善存在，但仍显著落后。

VAM2 完整 50×50 评测已完成 **49/50 个任务、2450 个完整任务回合，其中 117 次成功**；最后的 `open_microwave` 另保存了 **44/50 个已完成回合，其中 12 次成功**。因此目前记录的是 2494 个回合、129 次成功，**不能作为 2500 回合正式成功率**。该任务在固定种子 `100060` 的专家建场预检被连续拒绝，原控制器因此报错，属于评测基础设施故障，不计为策略失败。[原同种子恢复收据](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/microwave_recovery_20261105/preflight.json)保留原 49 个任务和该任务前 44 回合。首次恢复 worker 随外层会话信号退出，调度器将该任务放回待执行；[独立后台重启回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/microwave_recovery_detached_20261105/launch.json)显示 GPU 0 已按原种子接续，不改成功判据。

原 VAM2 正式审计器还错误地要求 `episode_seed_query_index_v1`，而已落盘的 50 个任务元数据均记录实际采样为 `legacy_stream`。[独立实际模式审计状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_spatial_adapter_family_balanced_seed0_20261028/formal50_after_pilot/microwave_recovery_detached_20261105/finalizer_state.json)已排队：恢复完成后会核对全部 2500 个固定种子、权重、渲染、控制参数和配对 Qwen 结果，并如实报告实际 Flow 模式。在审计 `PASS` 前不把 129/2494 写进论文正式结果表。

## 接下来的执行门

1. **11 月 5 日**：盯同种子恢复及实际模式独立审计；若专家建场再次拒绝，保留故障回执，不改冻结种子。完成后再给 VAM2 全量成功率及配对区间。
2. **11 月 5–6 日**：复核 Qwen `press_stapler`、`handover_block` 的零成功轨迹，以及敲击任务在 18 步下的退化；分开统计接近、抓取、移动、释放阶段的失败和动作块分歧。
3. **11 月 6 日起**：建立覆盖每个任务组且无泄漏的新验证划分，做针对失败阶段的训练修复；新模型先过固定种子小样本门，再决定是否启动完整 50×50。现有 33/80 候选不自动晋级。

本报告是实验文档更新，不改动论文主结果。CVPR 稿若吸收新 VAM2 数值，须在完整审计后同步修改正文、图表和来源检查。
