# RoboTwin Qwen 闭环控制修复试验（2026-10-27）

## 当前执行状态（10月27日 22:40 CST）

在不换权重、任务或原生渲染协议的条件下，已实现并验证每回合按 accepted seed 固定 Flow 推理噪声；探索性逐种子试验显示 12 步动作集成与单独 24 步重规划各有任务级收益，也有 `move_stapler_pad` 等反例。4 步重规划被同批对照否决。定向测试 25 项通过。旧的 511/2500（20.44%）仍是目前唯一完成且审计通过的 Qwen 正式全量成绩。

三任务×十种子的[控制组合审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_control_factorial_audit_20261027.json)已 PASS：12步原控制 11/30、12步集成 17/30、24步原控制 18/30、24步集成 16/30。其中 `move_stapler_pad` 在24步集成下为0/10，故不把两个改动叠加推广；全量评测仅比较前三组。

三个新协议臂均已启动完整 50 任务×50 回合评测：固定采样 12 步原控制（GPU0–2）、12 步动作集成（GPU3、7）、24 步单独重规划（GPU4、5）。各臂使用同一 best66k 权重、任务清单和渲染设置；回合是各自独立接受的种子，跨臂总体差值不宣称逐种子配对。以[实时进度](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_deterministic_formal_v5_20261027/formal_progress.json)和[正式审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_deterministic_formal_v5_20261027/formal_audit.json)为准。监控器会在任务失败、源码漂移或审计报错时标记失败，只有三个臂各完成 2500 回合且两份审计 PASS 才给出正式成功率。

## 问题与证据

当前冻结的 `demo_randomized`、50任务×50回合 Qwen direct 正式审计为 [511/2500、20.44%](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/raster_v4_20261024/queue/direct_audit.json)。逐任务 5 项为 0/50，29 项低于 10/50，最高 33/50，说明低成功率分布广，并非少数任务导致。正式控制合同每 12 步从新观测重规划一次，动作头预测 36 步；失败回合常运行到任务原生步数上限。缩短重规划周期是可检验的控制层候选修复，不能事先认定它会改善整体成功率。

Flow 动作头在每次推理时调用 `torch.randn` 初始化动作，而原正式评测没有为每次查询固定噪声。`handover_block` 的正式种子 `100001` 曾失败，这次同权重、同12步设置的独立视频复测在299步成功，说明同种子结果可以翻转。因此不能用原正式值和一次新试验的差值判定控制改动有效。

已添加可选的 `ROBOTWIN_DETERMINISTIC_FLOW_SAMPLING=1`：每回合的第 n 次推理使用 `episode_seed × 1,000,000 + n` 初始化独立 PyTorch 生成器；环境默认关闭以保持旧协议。桥接器把 accepted seed 传到客户端；服务端按请求创建生成器；恢复合同和结果元数据记录采样协议。定向测试5项通过。正在对 `handover_block` 种子 `100001` 做两次相同设置闭环复测，验证实际回放；同时在 `grab_roller` 前10个 accepted seed 上比较固定采样的12步原控制与12步动作集成，分别占用 GPU0、GPU2。以上是新诊断协议，不能拼接到旧50×50正式结果。

更新：固定采样的 `handover_block` 同一种子两次均成功，分别用301和315步；策略采样已按回合固定，仿真执行仍非逐步完全相同。`grab_roller` 首轮动作集成10/10、同设置基线9/10。`beat_block_hammer` 集成8/10，基线仍在收尾；`place_object_stand` 两组在跑。另设未参与前三项选点的 `press_stapler` 集成与基线对照，并测试最终75k权重和更长24步重规划。任何中途比例不作为修复通过结论。

更新：三任务 [动作集成审计 PASS](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_deterministic_ensemble_20261027/paired_audit.json)：`grab_roller` 10/10 对9/10，`beat_block_hammer` 8/10 对4/10，`place_object_stand` 9/10 对8/10，合计27/30 对21/30；这是选点样本，仍需留出任务和同卡重复。75k 最终权重与66k best 权重在固定采样的 `beat_block_hammer` 均4/10、`place_object_stand` 均8/10，且20个逐种子成败完全一致；571个对应权重张量不同，所以这是“未观察到闭环收益”，不是误载同一文件。`press_stapler` 的24步候选已7/10，12步固定采样对照仍在跑；另在 `beat_block_hammer` 启动24步测试以核查跨任务性。

更新：两个独立留出任务 [动作集成审计 PASS](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_deterministic_ensemble_holdout_audit_20261027.json)：`press_stapler` 5/10 对3/10，`move_stapler_pad` 4/10 对4/10，合计9/20 对7/20。动作集成不保证每任务增益。24步的 `press_stapler` [逐种子审计 PASS](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_deterministic_replan24_holdout_20261027/paired_audit.json) 为7/10 对12步3/10；`beat_block_hammer` 24步8/10 对12步4/10。正在用 `move_stapler_pad` 留出任务、同卡重复和24步×集成组合进一步筛选。

已在 GPU0–2 启动完整50任务×50回合、固定Flow采样、12步且不集成的新协议正式基线，三名worker已进入调度；其 [冻结协议清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_deterministic_formal_v5_manifest_20261027.json) 与原正式结果使用同50任务、`demo_randomized`、RT32×8渲染和相同best66k权重。候选臂尚未选定/启动。完整成绩必须等两个臂各2500回合及[审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_deterministic_formal_v5_20261027/formal_audit.json)通过；当前20.44%旧结果仍是唯一已审计完成的Qwen正式50×50成绩。

更新：12步动作集成候选也已在 GPU3、7 启动完整50×50，与固定采样12步基线并行；两组均从同50任务抽取各50个可行回合，结果将作独立样本比较，不伪称逐种子配对。另准备了24步单独候选的冻结清单与评测/审计脚本，待 GPU4、5 上正在运行的试验自然完成后接续。`beat_block_hammer` 的单独集成同卡重复为6/10 对5/10，首轮8/10对4/10的幅度没有复现；第二留出任务 `move_stapler_pad` 集成4/10对4/10，保留这些反例。

## 正在执行的隔离试验

- 固定 Qwen direct best 权重 SHA256 `6b6b5f2c6b7ec2643d5b5f44fcac13fca323107469fb5635612291998458dea3`、`demo_randomized`、RT32×8 渲染、单仿真槽、三相机、30 Hz、动作配置；仅将 `replan_steps` 从 12 改为 4。按原 direct 正式审计的每项前10个 accepted seed，评估 `grab_roller`、`beat_block_hammer`、`place_object_stand`，各10回合。运行脚本：[4步试验](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/run_qwen_replan4_pilot_20261027.sh)，种子清单：[paired_first10.json](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_replan4_pilot_20261027/paired_first10.json)。
- 已安排三项相同种子、相同权重的12步重跑，在 LIBERO 补评释放 GPU0–2 后自动启动，以估计仿真重跑波动。运行脚本：[12步重跑](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/run_qwen_replan12_repeat_20261027.sh)及[资源等待器](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/run_replan12_repeat_after_libero_20261027.sh)。逐种子审计器将在两组结果齐全后生成 [审计报告](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_replan4_pilot_20261027/paired_first10_audit.json)。
- 这只是三任务控制诊断，不是新的50×50正式成绩。只有逐种子结果相对12步重跑显示稳定优势，才扩大到未参与选点的任务；任何正式成功率都需完整50×50及独立审计。
- `place_object_stand` 的4步试验已先完成10回合，观察到6/10；原正式12步在相同前10个种子上为4/10。此时12步独立重跑尚未完成，不能把+2/10当作已验证收益。已在释放的 GPU7 上补充未参与前三项试评的 `press_stapler` 前10种子试验；其原正式前10种子为0/10。脚本：[holdout试验](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/run_qwen_replan4_holdout_20261027.sh)。
- `beat_block_hammer` 的4步试验也已完成10回合，观察到3/10；原正式12步在相同前10种子上为0/10。`grab_roller` 尚在收尾。以上均为探索性观察，等待原设置独立重跑以评估仿真波动。

更新：4步三任务已分别为 `grab_roller` 3/10、`beat_block_hammer` 3/10、`place_object_stand` 6/10；独立12步重跑中 `grab_roller` 已为8/10、`place_object_stand` 已为8/10，`beat_block_hammer` 尚未完成。缩短到4步在已完成的两任务上没有改进，暂不扩大为正式评测。独立 holdout `press_stapler` 的4步和12步试验仍在进行。

最终三任务逐种子审计为 [PASS](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_replan4_pilot_20261027/paired_first10_audit.json)：原正式12步 `7/30`、独立12步重跑 `22/30`、4步 `12/30`。原正式和12步重跑的元数据中 checkpoint、控制模式、replan、集成、观察跳帧一致；本次比较不能把 `4步-原正式=+5` 当成改善，因为同设定重跑自身上升 `+15`。按同批次对照，4步比12步少10次成功，拒绝这项候选修复。

预先留出的 `press_stapler` 任务 [同种子审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_replan4_holdout_20261027/holdout_paired_audit.json)亦为4步 `1/10`、12步 `4/10`。四任务合计4步 `13/40`，同期12步重跑 `26/40`；这些是探索性小样本，足以否决把4步直接推广，但不是新正式成功率。

## no-world 停滞

no-world 正式队列有46项完整50回合摘要，另四项因 direct 已接受种子在专家/场景预检中8次无法重放而停机。保留失败回合及原种子，不把专家预检错误计入策略失败，也不替换种子。已排队在 GPU3 上对 `scan_object` 的失败种子 `100178` 做独立最多32次同种子预检诊断；该诊断不改正式队列。脚本：[failed-seed probe](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/run_qwen_none_failed_seed_probe_20261027.sh)。若仍不能重放，现有协议无法产生可审计的同种子配对结论，需设计并重跑能保存/重建相同初始状态的新协议。

更新：`scan_object` 种子 `100178` 的32次扩展预检仍未接受，任务以失败状态退出；未产生策略回合。正式46项保持原样，不填补为0成功。此种子无法通过当前预检方式构造配对比较。
