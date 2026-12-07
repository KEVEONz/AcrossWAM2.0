# RoboTwin正式direct臂已完成任务的计时诊断（2026-10-22 13:57）

[只读审计脚本](../../tools/acrosswam2/audit_robotwin_formal_timing_prefix.py)按[冻结v2清单](/data/vam2_backbone_swap_20261018/experiments/manifests/qwen_flow36_full50n50_20261022_v2.json)核验调度器及每项原始`summary.json`；[机器报告](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1356.json)保存该时刻调度器和11份summary的SHA-256。快照为**11/50任务、550/2500回合已完成，3项运行中、36项待排、0项失败**。每个纳入的任务都有50有效回合、单仿真槽、无历史回合恢复计时混入；任务顺序前缀不能用于报告正式总体成功率。

| 已完成任务累计口径 | 数值 | 占已完成任务墙钟 |
|---|---:|---:|
| 动作步数 / 策略查询 | 215,381 / 18,176 | — |
| 每worker任务墙钟 | 77,124.9秒 | 100% |
| 仿真运行阶段 `running` | 57,867.4秒 | 75.03% |
| 取观测响应 `waiting_obs` | 12,190.7秒 | 15.81% |
| 场景和种子寻址 `seeking` | 4,696.0秒 | 6.09% |
| 策略查询等待 `infer_wait_sec` | 2,077.0秒 | 2.69% |
| 回合开始 `starting` | 270.3秒 | 0.35% |

已完成任务的动作步数除以各任务墙钟之和为**2.79步/worker·秒**；只计`running + waiting_obs + infer_wait`三阶段为**2.99步/秒**。后一口径中，运行阶段占80.22%、观测等待16.90%、策略查询等待2.88%。这是RoboTwin仿真器和评测桥的**动作步吞吐**；`running`含仿真与桥接，不能进一步归为纯物理求解或纯渲染时间。各worker并发执行，所以累计任务墙钟不是全作业日历用时。`phase_seconds`和查询计时由不同位置记录，少量未分类开销使分项占比不严格相加为100%。

当前优先排查仿真执行与取观测/原生渲染路径；只缩短策略单次查询，对当前完成任务前缀的总墙钟改善上限约为策略等待的2.69%。同设备固定请求的策略p95已另行测量，见[效率报告](ROBOTWIN_DEPLOY_EFFICIENCY_20261022.md)。本快照**不是**端到端实际控制频率或真实机器人30Hz证明；实际控制频率仍需在指定硬件上记录连续动作发送与观测接收的时间戳、warm-up后p50/p95及丢帧/超时，并明确仿真和实体控制各自口径。现有正式50×50评测继续遵守已冻结的单槽、RT 32spp和种子协议，不在运行中改渲染或回合定义。

**15:51逐动作时间戳来源核对。** 当前正式评测的[原桥源码](/data/models/AcrossWAM2.0/examples/Robotwin/eval_files/robotwin_batch_bridge.py)没有`ROBOTWIN_CONTROL_TRACE_DIR`或`action_received_ns`/`action_completed_ns`记录，正式运行目录也没有动作trace文件；任务summary只有阶段耗时与总动作步数。因此无法从本次正式日志逆算出逐动作p50/p95或配置30Hz的超期比例，2.79步/秒仍只能报告为阶段吞吐。[独立探针](/data/models/AcrossWAM2.0/experiments/run_scripts/run_robotwin_control_frequency_probe_20261022.py)在副本桥记录两类单调时钟时间戳，原正式源码和种子协议保持冻结；其审计器2项CPU夹具于15:51重跑通过。探针控制PID`3444162`已由进程表核实存活、状态`WAIT_SEED1_FORMAL_EVAL`，GPU1仍在seed-1正式训练；待seed-1正式评测结束并释放GPU1后，才有可审计的仿真动作频率结果。

**17:23失败回合的动作步成本。** [前16项完整任务与RoboTwin步数上限逐回合审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_failure_step_budget_20261022.json)核对800条正式direct摘要、16项原始summary SHA及[原生任务步数上限](/data/models/robotwin/RoboTwin_protocol/task_config/_eval_step_limit.yml)：460条成功回合累计84,195动作步；340条失败回合**全部恰好达到各自任务上限**，累计214,400动作步。失败仅占已完成回合42.5%，却占动作步**71.8%**。失败上限分布为400步179条、600步49条、700步14条、800步11条、900步32条、1200步55条。这个结构解释了为什么任务成功率低时原生rollout墙钟会被长失败回合拖住；不同任务每步物理/渲染成本不同，不能把71.8%等同墙钟占比。达到上限只说明原任务在预算内未成功，不能定位感知、夹爪、目标或驱动故障。当前50×50协议不缩短失败回合或改上限；后续以完整逐任务闭环和轨迹诊断改善策略，评测资源仍优先保留现有三worker。

**17:26待办排序是否可提速。** [共享队列只读调度模拟](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_pending_order_cap_proxy_20261022.json)对当前30个未认领任务取官方步数上限作任务时长代理，对3项在跑任务按未完成回合比例折算。当前冻结待办顺序的三worker代理收尾量为`6856`单位，三卡平均工作量下界为`6716`单位，差约2.08%；改为“长上限任务优先”反而得到`6956`单位，约慢1.46%。这是粗代理而非小时预测：不同任务成功率、每步开销、场景载入和GPU6事件均未建模。现有顺序没有可证实的显著重排收益，因此不改正在运行的正式调度器，避免为不确定的速度收益引入任务分配与accepted seed审计漂移。

**17:31前16任务的失败成本集中。** [逐任务失败动作步审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_16task_failure_cost_ranking_20261022.json)按原始50回合summary、SHA和官方步数上限排序：`blocks_ranking_size`35次失败/42,000步、`hanging_mug`32次/28,800步、`blocks_ranking_rgb`20次/24,000步、`click_alarmclock`43次/17,200步；四项合计112,000步，占前16项全部失败动作步214,400的52.2%。因此后续应优先抽查这四项的闭环失败轨迹，再按共同错误类型决定是否重训或改部署。当前结果只有每回合成败与步数，没有视频或逐动作轨迹；动作步数不是墙钟耗时，也不能由此推断失败原因或全50任务的最终排序。

**18:52 第19项任务交接与客观终态。** [可重跑任务审计](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_qwen_direct_formal_task_handoff_20261022.py)核对`place_a2b_left`原始summary/meta、50个不同accepted seed、0–49回合编号、官方400步上限和共享调度器；[回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task19_handoff_20261022.json)为`PASS_PARTIAL_FORMAL`：26/50成功、24/50失败均达400步，GPU6已交给`place_bread_basket`，调度器19完成、1项基础设施失败、3在跑、27待领。24个失败的最终结构化放置快照均`placed_in_band=false`，其中8回合夹爪仍未打开；成功26回合均在目标带内且夹爪打开。这只是成功条件所需的终态观察，不能由此判定失败发生在抓取、移动、释放还是视觉/指令阶段。单任务52%和部分任务前缀都不是完整50×50正式成功率；原GPU6基础设施失败仍须在终态后同seed修复。

**19:06 第19项完成后的吞吐复核。** [只读计时审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1915.json)现允许在调度器明确列出基础设施失败任务时，仅审计其余完整完成任务，并单列失败任务名；19:15复核还把四个分区的任务名与`run_meta.json`中50个请求任务精确比对，拒绝重复或遗漏任务。19项共950有效回合、327,924仿真动作步、34.03小时累加worker任务墙钟，吞吐为**2.68步/worker·秒**；阶段墙钟中`running`72.56%、`waiting_obs`15.97%、`seeking`8.40%，策略查询等待2.62%。与早先11项的2.79步/worker·秒相比慢约4%，任务混合及场景重采样不同，不能据此认定系统退化或推算实体控制Hz。当前分区19完成、3在跑、27待领、1项`move_stapler_pad`基础设施失败，后者不纳入计时均值，仍由原终态修复队列处理。按已完成任务平均1.79小时/worker外推剩余任务约需18小时量级的三worker墙钟，但任务时长跨度大、正在运行任务已部分完成且原失败需重放；此数只用于资源排期，不是交付日期。

**19:32 第20项交接。** [原始摘要/种子/步数审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task20_handoff_20261022.json)确认`place_a2b_right`50个不同accepted seed、50个完整回合及原生400步上限：18次成功、32次失败均耗尽400步；GPU0已领取`place_bread_skillet`。失败最终快照31次不在目标带，另1次在带内但落到左侧，12次夹爪仍闭合；这些终态条件可能重叠，不足以判定策略在哪一动作阶段失误。[20项计时审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1932.json)核验1000有效回合，吞吐2.69步/worker·秒。调度器20完成、1项基础设施失败、3在跑、26待领；部分20项的单任务成功率仍不是正式全50任务总体率。
