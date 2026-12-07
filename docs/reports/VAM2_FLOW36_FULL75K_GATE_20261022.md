# VAM2 双视角主干 + Flow36 同优化步数75k对照准入（2026-10-22）

目标是隔离已完成的VAM2双视角主干75k/L1-36与Qwen Flow36路线之间的动作头混杂因素。新增[Flow36正式配置](/data/vam2_backbone_swap_20261018/starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_full75k_s0.yaml)从原[VAM2 L1-36正式配置](/data/vam2_backbone_swap_20261018/starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_full75k_s0.yaml)复制，只修改`action.kind=l1→flow`及独立run身份/写盘路径。VAM2 step10000冻结主干、完整RoboTwin训练/验证清单、seed0、单卡effective batch4、75k步、1500步warmup、每500步验证、每5000步周期检查点、`val/action_mse`选点和其余优化合同保持一致。Flow36动作头字典与Qwen Flow36 no-world配置逐字段相同。此训练**从头启动动作头与策略层**，不从2k工程试训续接不同学习率调度。

[2k工程试训](VAM2_FLOW36_PILOT_20261022.md)已完整结束：2000步MSE`0.05498285`，较1500步继续下降；best/periodic/final检查点及部署包核验PASS；同A100固定真实观测暖态策略查询p95`289.88ms`，低于400ms查询间隔。这只通过工程和查询门，不证明Flow36闭环效果，也不提供提前停止75k对照的依据。75k路线的效果仍须在同版本、同任务种子RoboTwin闭环评测后判定。

[资源门控队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_full75k_after_formal_20261022.py)的CPU预检与配置/主干/试训合同检查PASS，`py_compile`通过；冻结输入与SHA位于[队列preflight](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_full75k_20261022/queue/preflight.json)。02:29队列PID`2780263`在主机上确认为存活，状态[`WAIT_HIGHER_PRIORITY`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_full75k_20261022/queue/state.json)，尚未调用训练器、未占GPU7。当前Qwen正式50×50为`WAIT_COVERAGE`，Flow12初筛`WAIT_TRAINING`，VAM2覆盖及GPU7补充worker仍运行。

13:14起资源门允许利用Qwen正式**direct臂**只用GPU0/4/6的窗口，提前在GPU7启动同一份75k训练：Flow12初筛和VAM2 50×2覆盖须已`COMPLETE`、GPU7补充worker退出、Qwen direct控制进程仍存活，独立盘空闲≥150GiB，GPU7连续两次≥36,000MiB空闲且利用率≤10%。控制器每10秒检查Qwen阶段；一旦direct窗口结束或正式控制进程消失，就终止VAM2训练进程组，让Qwen no-world的GPU7种子烟测/正式回合优先。它仅从含`checkpoint_complete.json`、`trainer_state.json`及`optimizer.bin`的最近完整状态恢复，保留原optimizer、scheduler、RNG和75k调度；若在首个完整状态前被抢占，则归档不完整运行并于Qwen两臂完成后从头启动。跨阶段仍复验源码/配置/试训证据SHA；上游失败或身份漂移时停止，不用部分步数冒充75k完成。

训练完整退出后，队列等Qwen正式两臂终态，再核对75k final标记、有限best验证MSE并按best检查点导出带SHA部署包。之后已部署的VAM2 Flow36同seed50×50队列才准入；75k离线MSE仍不等于任务成功率。若本次direct窗口内完成75k，也必须等待Qwen评测完成才能进行后续闭环资源交接。

**02:54 控制队列恢复。** Qwen正式队列为装载[同seed指令修复v2](ROBOTWIN_INSTRUCTION_SEED_FIX_20261022.md)曾短暂处于`STOPPED`，本队列原控制PID`2780263`按保护规则退出为`FAILED`；VAM2 75k trainer从未启动，无需恢复训练步或checkpoint。重新运行CPU预检后，12项源码/配置/试训SHA与原`preflight.json`逐字段一致。新控制PID`2816616`已进入`WAIT_HIGHER_PRIORITY`，上游正式队列为`WAIT_COVERAGE`且两个PID均存活。依赖门增加只在`STOPPED`且正式launcher已重新存活时继续等待的分支；launcher确实缺失仍失败关闭，两个定向测试通过。该恢复没有占用GPU7或改变75k训练合同。

**03:10 完训后闭环已排队。** [VAM2 Flow36精确配对50×50队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_paired_full50n50_after_training_20261022.py)PID`2838150`已在主机核实存活，[状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_paired_full50n50_20261022/queue/state.json)为`WAIT_DEPENDENCIES`，尚未启动任何评估器或占GPU。它要求本75k队列`COMPLETE`、final及best部署包身份吻合、Qwen正式两臂完整配对、[overlay覆盖后同seed/配对重放修复](ROBOTWIN_INSTRUCTION_SEED_FIX_20261022.md)审计PASS；先在GPU7用Qwen direct接受的2粒种子做重放烟测，再在GPU0/4/6/7双次空闲及独立盘≥100GiB时运行50任务×50回合，并按每任务50粒**相同accepted seed**与Qwen direct/no-world逐项审计。当前`--verify-only`为`PREFLIGHT_PASS_WAITING`；已用CPU夹具验证乱序JSON任务键、坏清单哈希拒绝、训练产物及错误动作头拒绝，并以临时overlay包验证候选入口指令固定和种子重放。完整成功率只能在2500个VAM2回合后验PASS后报告。

这项评估使环境accepted seed和评估入口一致，可直接比较同一任务/种子的成败；它仍不抹平训练端差异：VAM2本对照为单卡effective batch4，Qwen Flow36路线为四卡effective batch96。VAM2 L1与VAM2 Flow36的同配置75k动作头比较更接近因果消融；跨VAM2/Qwen的成功率差距只报告为系统级结果，不单独归因于主干。

**13:16 GPU7空窗实际启动。** 旧PID`2816616`经主机核查只处于`WAIT_HIGHER_PRIORITY`、没有训练器或运行目录，重载为控制PID`3352080`；新队列状态`RUNNING_EARLY/direct_window`，训练PID`3352455`使用原冻结配置和相同输出身份，在GPU7约25.96GiB显存下已有实际训练步（13:15:59日志为**1/75,000**）。同时Qwen direct仍在GPU0/4/6、Flow36 seed-1 no-world在GPU1/2/3/5；两者未被停止。早训代码的`py_compile`、`--verify-only`、完整断点选择夹具及进程组终止夹具通过；主机资源门读到`direct_window`。当前尚无该75k路线验证MSE或闭环成绩，首个完整可恢复断点尚待500步验证。

**13:30首个正式验证与断点。** [step500冻结审计](frozen_indices/vam2_flow36_full75k_step500_20261022.json)逐项核对实际运行的75k配置、队列preflight源码SHA、`summary.jsonl`、best指针与完整检查点：`val/action_mse=0.1014532234`、`val/action_l1=0.2253528713`，best/模型/optimizer/调度器/RNG状态齐全，`STEP500_VERIFIED`。完整状态已在独立盘[归档清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step500_20261022/manifest.json)中用同文件系统硬链接保留并逐文件SHA核验，避免后续best选点清理掉首个恢复证据。工程试训500步MSE为`0.1015268838`，数值接近，但两次warmup不同（正式1500、试训100），不能作可比效果差或提前通过质量门；此项仅证实同预算长训的第一个验证/恢复节点有效，闭环仍待后续2500回合。

**13:45第二个正式验证与断点。** [step1000冻结审计](frozen_indices/vam2_flow36_full75k_step1000_20261022.json)复核验证MSE`0.0928651442`、L1及新的best指针，模型、optimizer、custom checkpoint与RNG文件均完整并记录SHA。相对step500的MSE下降**8.47%**，只说明这段同配置训练的开环拟合改善；没有VAM2 Flow36闭环回合，不能通过质量门或提前结束75k。



**14:10第三个正式best验证与断点。** [step2000冻结审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step2000_20261022.json)复核当前best指针、75k配置/source身份、`summary.jsonl`及模型、optimizer、custom、RNG完整文件SHA；`val/action_mse=0.0908363094`、`val/action_l1=0.2078708198`，较step1000 MSE下降**2.18%**。第1500步没有产生新的best记录，不能凭三个best点外推75k终值或闭环成功率。训练器仍在GPU7的direct窗口运行；最终质量门仍是完整75k后同seed正式回合。

**14:50样本预算边界。** [冻结配置、运行配置及训练日志交叉审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_flow36_sample_budget_20261022.json)确认VAM2 Flow36和Qwen Flow36均计划75,000个优化器步、使用同一训练episode划分与Flow36动作头，但VAM2单卡`batch1×累积4=4`，Qwen四卡`batch6×累积4×4卡=96`。按计划步数计算，样本抽取次数分别约30万和720万，差**24倍**；这是抽取次数，不是不同episode数量。VAM2为视觉/文本冻结、adapter训练，Qwen为VLM全量微调；每次验证最多80对1920个样本。因此本报告的“同优化步数”只指步数合同，不构成同样本预算或单变量主干比较。继续原冻结训练和同seed闭环；待75k与正式评估完成后再决定是否补做同样本预算实验，不能按绝对MSE排列主干优劣。

**15:47首个周期恢复点和新best。** 5,000步周期断点的`checkpoint_complete.json`标记为`periodic`、`step=5000`，同目录具备模型、optimizer、custom checkpoint、RNG及trainer state；trainer state的已完成步数为5,000。[5,500步best只读审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step5500_20261022.json)复核冻结源码/配置SHA、唯一验证记录、best指针和六份完整恢复文件SHA，`val/action_mse=0.05124373`，比[3,500步](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step3500_20261022.json)的`0.06299709`低18.66%。直接调用原队列的`latest_resume_checkpoint()`选择5,500步best，因此当前若按既定优先级让出GPU7，已有可恢复的完整训练状态。15:47训练仍在约5,813/75k；MSE变化仅为同面板开环趋势，仍须75k终态及同seed正式闭环质量门。

**20:33 抢占恢复点完整性。** [只读回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_preemption_resume_integrity_through15000_20261022.json)调用原队列`latest_resume_checkpoint()`选中step15,000周期恢复点，核验`checkpoint_complete.json`与`trainer_state.json`步数一致、模型、optimizer、自定义状态与RNG六份文件存在且记录SHA；其best指针指向另一个完整的step14,500检查点。冻结配置SHA与运行队列清单一致，独立盘空闲约1012GiB。GPU7若按原门让给Qwen no-world，现有15,000步是已验证的完整恢复下界；尚未发生抢占，也未据此宣布训练或VAM2质量门完成。

**20:42 第17,500步质量波动。** [冻结80窗口同面板审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_validation_watch_20261022/through17500.json)核验Flow36全36步验证MSE`0.04718295`，仍比保持位姿`0.04644964`高约1.58%；第17,000步为`0.05147333`，最佳仍是第14,500步`0.03950112`。同一步历史L1为`0.01732558`，但两种动作头目标/采样不同，不能用MSE差直接归因成功率。继续75k既定预算，在25k及终态复核验证趋势和闭环质量；不因两点回升改变任务种子或提前宣称失败。
