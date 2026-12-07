# Qwen Flow36正式direct前15任务：两回合筛查的偏差与运行耗时（2026-10-22 17:01）

[逐任务机器快照](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_15task_prefix_vs_coverage_20261022.json)逐项校验当前正式direct已完成15个任务的50条原始summary及旧50×2覆盖summary的SHA。两次运行指向同一个Qwen direct best checkpoint路径、同一50任务清单。在**这15个任务**上，正式评测为**424/750（56.5%）**，旧两回合覆盖为**22/30（73.3%）**。这不是“模型质量下降16.8个百分点”的估计：两次运行的回合数量、实际接受seed和冻结指令生成不同，15任务还是按调度顺序完成的前缀，不是50任务随机抽样；GPU6基础设施失败的`move_stapler_pad`未纳入任何策略回合。

每任务仅2回合对真实难度的排序很不稳定：`hanging_mug`旧筛查2/2、正式18/50，`beat_block_hammer`旧2/2、正式22/50；反向例子`handover_mic`旧0/2、正式28/50。正式前缀较低的还有`click_alarmclock`7/50、`blocks_ranking_size`15/50、`click_bell`14/50；较高的`grab_roller`与`lift_pot`均46/50。下一步的模型改进应按完整50×50逐任务失败轨迹和严格同seed对照选题，不能用旧2-shot排序提前认定某一任务已解决，也不能把此424/750当成正式总体成功率。

[15任务恢复日志的阶段计时审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_15task_phase_bottleneck_20261022.json)汇总三个并行worker的**任务累计耗时**约29.0小时：`running`占73.8%，`waiting_obs`占15.6%，`seeking`占7.6%，`starting`占0.3%。模型推理等待计数合计2,763秒，约占累计耗时2.6%，每次模型查询均值约0.116秒；取观测等待每次约0.683秒。阶段计时与性能计数重叠，不可相加；`running`仍包含物理仿真、原生渲染、动作执行与其他代码，不能把73.8%全归因于某一个模块。当前瓶颈主要在原生rollout而非策略server查询；仅加速模型推理对这批任务的总时间收益有限。

资源决定保持当前GPU0/4/6三worker原生正式评测、GPU1/2/3/5的seed-1和GPU7的VAM2 Flow36训练。RT32、单槽/卡、12步replan和接受seed审计均属于冻结合同，不为缩短前缀时间临时降渲染质量或改变动作执行口径。direct余项完成且唯一失败任务按审计修复后再进入no-world同seed50×50；未来VAM2 Flow36正式评测也等完整75k和Qwen配对终态。月度模型质量结论仍开放。
