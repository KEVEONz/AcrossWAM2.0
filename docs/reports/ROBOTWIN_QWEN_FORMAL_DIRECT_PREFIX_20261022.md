# Qwen Flow36 正式 direct 已完成任务前缀（2026-10-22）

[只读前缀审计](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_qwen_formal_direct_prefix_20261022.py)在不中断评测的情况下调用原正式控制器的冻结合同核验，再对当前调度器标为完成的逐任务`summary.json`、`meta.json`、50个不同accepted seed、末端控制与RT渲染身份逐项检查，并记录源SHA。[机器快照](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_flow36_direct_formal_completed_prefix_20261022.json)为`DESCRIPTIVE_COMPLETED_TASK_PREFIX_NOT_FINAL`：已完成**14/50任务、388/700有效回合成功（55.4%）**；另外3任务在跑、33任务待领、0任务调度失败。前14任务中`grab_roller`、`lift_pot`各46/50，`click_alarmclock`为7/50，说明任务间差异明显。

这700回合是真实完成的正式入口回合，但14个任务按调度顺序和任务耗时选出，**388/700不是50任务总成功率**，也不是与no-world配对的结果。完整direct 2500回合、50任务accepted seed清单冻结、no-world按同seed复跑及两臂postflight仍是正式结论的必要条件。评测队列当前按冻结执行合同固定GPU`0/4/6`各1个worker、每worker1个仿真槽；中途改worker数或任务分配会破坏这一运行的可复核合同。现阶段继续原队列，避免为短期吞吐重启或改写当前正式运行。

**20:27 合同复核。** [20项逐任务机器回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_completed_prefix_contract_through20_20261022.json)逐项复核调度器已完成的20项、1000个回合、每任务50粒不同seed、原生失败步数上限及`summary/meta` SHA，20/20均PASS；585次成功只描述该任务顺序前缀，未完成任务和`move_stapler_pad`的基础设施失败不计入。调度器仍为20完成、1项基础设施失败、3在跑、26待领；不能把585/1000当作50任务正式总体率或与no-world的配对结果。

**20:30 第21项交接。** [逐回合与调度器回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task21_handoff_20261022.json)核验`place_bread_basket`50/50有效回合、50粒不同accepted seed、38次成功，12次失败均达到原生700步上限；调度器完成21项、`move_stapler_pad`1项基础设施失败、3项在跑、25项待领，GPU6已开始`place_burger_fries`。这是单任务完整结果，不能替代50任务总体率。

**20:40 第22项交接。** [原始回合审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task22_handoff_20261022.json)核验`place_bread_skillet`50个不同accepted seed、42/50成功、8次失败均达到原生步数上限；调度器22完成、1项GPU6基础设施失败、3在跑、24待领。GPU0继续`place_can_basket`，已有direct主进程和GPU7 VAM2/四卡seed-1训练未因20:38源码冻结门修复而重启；该任务成绩仍不是全50任务正式率。
