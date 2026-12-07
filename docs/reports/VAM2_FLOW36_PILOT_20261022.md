# VAM2 双视角主干 + Flow36 动作头短程试训（2026-10-22）

## 问题与实验边界

已完成的 VAM2 直接替换主干全量 75k 训练使用 L1-36 动作头；当前 Qwen 较强的 RoboTwin 路线使用 Flow36。因此，VAM2 与 Qwen 闭环差异同时包含主干和动作头差异。新增 2,000 步工程试训只检查 VAM2 双视角主干与同一 Flow36 动作头在完整 RoboTwin 数据上能否稳定训练、保存和验证；不把短程 MSE 当成功率，也不自动扩为 75k 正式训练。

配置为 [`acrosswam2_robotwin_vam2_multiview_flow36_pilot2k_s0.yaml`](/data/vam2_backbone_swap_20261018/starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_pilot2k_s0.yaml)。相对原 VAM2 全量配置，数据清单、三视角、VAM2 step10000 主干、冻结方式、动作维数16、时域36、world=none、seed0 均不变；只将 `action.kind=l1` 改为 `flow`，训练长度75k改为2k，warmup和存点间隔按短程试训调整。动作头细项与 Qwen Flow36 no-world 配置一致。

## 准入与证据

[`门控入口`](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_pilot_after_efficiency_20261022.py)的 CPU 预检通过：配置差异白名单、完整 RoboTwin 数据合同、VAM2 checkpoint `global_step=10000`、Flow36 动作头合同及框架配置校验均通过。新增真实配置驱动的CPU组合测试，验证VAM2双视角adapter与Flow36的前向、反向和动作生成；连同相关定向测试 **10 passed**。启动前会重新校验配置/关键源码 SHA-256，确认独立盘至少100 GiB空闲、GPU7连续两次至少36 GiB空闲且利用率≤10%。

队列 PID `2685980` 于 01:20 启动，依次通过VAM2 10任务×2回合初筛postflight、GPU7五臂策略查询效率终态、Flow12优先级、独立盘和GPU7独占门。01:26自动启动trainer PID `2696340`，01:28 [资源快照](frozen_indices/daily_schedule_state_20261022_0128.json)显示 **25/2,000步**、GPU7利用率88%、显存25,958MiB，训练日志新鲜。首个验证及检查点设在500步，尚未出现试训质量结果。若门控时Flow12已接近完训，队列会写`SKIPPED_FLOW12_PRIORITY`并让其闭环初筛先用卡；本次启动时Flow12仍低于62k。训练产物和队列状态位于独立盘 [`vam2_flow36_pilot_20261022`](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_pilot_20261022)。

VAM2 既有 [10×2 初筛原始汇总](/data/vam2_backbone_swap_20261018/logs/vam2_full75k_closedloop_screen_20261021/summary.json)已完整 postflight：**3/20 = 15%**，10任务全部完成、20个有效回合、调度器失败任务0。`grab_roller`为2/2，`shake_bottle_horizontally`为1/2，其余8任务0/2。与历史 Qwen Flow36 10×2 初筛逐任务 accepted seed **20/20精确相同**；Qwen no-world为6/20、direct-world为14/20。当前只能描述这10任务小样本上的差距，不能外推到50任务正式成功率；历史Qwen与当前VAM2评测源码版本也不同，不作为严格同版本因果比较。此结果进一步支持先检查动作头混杂因素，而不直接把VAM2短程试训升级为全量正式训练。

同为L1-36/no-world的Qwen 75k初筛也为**6/20**。[任务种子对齐审计](frozen_indices/robotwin_qwen_vam2_l1_screen_alignment_20261022.json)核对了两份原始summary的SHA：10个任务一致，20个接受的任务种子中**19个相同**，共同键上Qwen/VAM2成功数为6/3；`place_bread_basket`各有1个未配对种子且均失败。这比拿Qwen Flow36对比VAM2 L1更接近主干对照，但仍因评测源码版本不同、样本量小和1个seed不配对，不能宣称严格的主干效果或完整50任务差距。

## 自动后验接续

已启动[试训后验队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_pilot_postflight_20261022.py) PID `2701085`，CPU预检PASS；[01:31快照](frozen_indices/daily_schedule_state_20261022_0131.json)显示试训 **159/2,000步**、后验队列`WAIT_PILOT`。它在训练完整终态后核对2,000步final标记、500步间隔的validation-best指针及有限`val/action_mse`，导出带SHA的部署包；Flow12初筛优先级和GPU7独占门通过后，复用五臂效率实验的同一真实观测做3次warmup+20次策略查询。若p95超过400ms，则明确记`QUERY_CADENCE_FAIL`。这是训练与部署接口的工程验收，不把2k模型的动作MSE或单次查询速度解释为闭环质量。

覆盖评测的原共享调度器只剩待办任务时可加worker。已预检并启动[GPU7资源门控补充worker](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_coverage_gpu7_after_pilot_20261022.py)；[01:34快照](frozen_indices/daily_schedule_state_20261022_0134.json)记录首个控制进程PID `2705622`仍`WAIT_PILOT_POSTFLIGHT`。01:35在未占卡、未认领任务时，修正Flow12优先跳过和瞬时GPU查询失败处理后，将该控制进程停止并以PID `2707051`重启；当前仍`WAIT_PILOT_POSTFLIGHT`，训练与原评测不中断。后验测量终态、GPU7两次空闲检查和Flow12优先级均通过后，它最多从既有VAM2 50×2共享队列认领8个尾部任务，保留主worker收尾；若待办少于18项或Flow12接近完训则跳过。原50任务主进程继续负责最终postflight，补充worker不创建另一组成功率分母。

## 试训结束后的判定

检查实际训练退出码、2,000步 final 标记、500/1000/1500/2000步验证记录、非有限值和GPU峰值。`val/action_mse`是推理动作与示范动作在有效掩码内逐元素的平方误差总和除以有效元素数，比较的是归一化动作，不是位置误差或成功率；平方项对少数大偏差更敏感。Flow验证固定采样随机数，以减少检查点间的噪声。500步的MSE `0.1015269`对应均方根误差约`0.3186`归一化动作单位，同次L1为`0.2304`；它们可检查当前验证口径下的拟合和后续趋势，不能由数值推断 RoboTwin 闭环成功率。试训稳定后，结合VAM2 50任务覆盖及同seed闭环差距决定是否冻结同资源合同的长程训练；任何动作头收益最终仍须由同版本、同seed闭环验证。

原VAM2 L1-36全量训练的[原始验证记录](/data/models/AcrossWAM2.0/results/acrosswam2_robotwin/vam2_fullrobotwin_20261019/formal_full75k_20261019+robotwin_vam2_multiview_full75k_s0/summary.jsonl)在500/2000步为`val/action_mse=0.0500085/0.0476267`，直到71k最佳点才到`0.00601967`。新Flow试训的warmup是100步、总时长2k；原L1的warmup是1500步、总时长75k，因此两者在500或2000步的学习率轨迹不同。Flow训练的`train_loss_action`还是速度场拟合损失，不等于L1动作回归损失。试训早期MSE只用于观察有限性和趋势，不作动作头优劣结论；若要比较，应另开匹配75k调度和同版本闭环合同。

**01:41 首个验证终态**：[500步冻结审计](frozen_indices/vam2_flow36_pilot_step500_20261022.json)核验`val/action_mse=0.1015268838`、`val/action_l1=0.23042627`、best指针和完整`best_step_500`检查点；模型权重SHA-256为`7b60bb4a2e150703197d882422ad844e649005f2fed27fef9a1024959e23caeb`。训练已越过500步继续运行。该MSE高于原L1-36的500步`0.050008514`，但两者warmup和总调度不同；此时只能确认Flow36管线可训练、可验证并保存，不能认定其长程闭环质量。继续观察1000/1500/2000步和最终部署查询门。

**01:55 第二次验证终态**：[1000步冻结审计](frozen_indices/vam2_flow36_pilot_step1000_20261022.json)核验完整`steps_1000`与`best_step_1000`标记、模型权重SHA-256=`1d068488a70482f2076eeae12c20ca739605979eea231ffe4c76aa075d475d33`。`val/action_mse`由500步`0.10152688`降至`0.07061998`（约下降30.4%），`val/action_l1`由`0.23042627`降至`0.16660477`，best指针更新到1000步。这是同一试训固定验证口径下的开环改善，尚不是闭环成功率，也不证明Flow36优于另一训练日程的L1头。训练继续到1500/2000步；自动后验队列仍在等待完整2k终态。

**02:08 第三次验证终态**：[1500步冻结审计](frozen_indices/vam2_flow36_pilot_step1500_20261022.json)核验完整periodic/best标记和权重SHA-256=`4dbcf74c83e31571a224afba6b7cec5a0cfc74c77e0da1d6da20a3e6f3b1e7f8`。`val/action_mse=0.06022849`、`val/action_l1=0.14785249`，相对1000步MSE再降约14.7%；best指针更新到1500步。三个验证点呈同一试训内的开环改善，尚无该2k策略的RoboTwin闭环成功率。训练继续到2000步，自动后验队列将等待完整final标记后再导出与测量。

**02:22 完整试训终态**：[2000步冻结审计](frozen_indices/vam2_flow36_pilot_step2000_20261022.json)为`STEP2000_VERIFIED`，队列`COMPLETE`；best、periodic和final检查点均有完整标记。`val/action_mse=0.05498285`、`val/action_l1=0.13384814`、RMSE约`0.2345`归一化动作单位；MSE较1500步下降约8.7%，较500步下降约45.8%。best指针选择2000步，best/periodic权重SHA-256均为`37b9d7829b3dc366dfbbd1350c1d0a2154238f50f34a40c29d69b92b694ac5f8`。best部署包[导出清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_pilot_20261022/pilot2k_20261022+robotwin_vam2_multiview_flow36_pilot2k_s0/deploy_best/export_manifest.json)已`PASS`，输出SHA-256=`5f8688ca4cce71a98178ef474a604406a9d8c98a929031cc46eca3292302d3d1`。四个验证点证明2k工程试训可收敛和交付检查点，不构成RoboTwin闭环成功率或75k动作头比较。项目CPU整组回归200 passed、1 skipped（旧工件缺失），VAM2覆盖层测试6 passed。

**02:23 后验测量终态**：[固定真实观测策略查询](</data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_pilot_20261022/postflight/runtime.json>)完成，后验状态`COMPLETE`。GPU7同A100、BF16、3次warmup后20次查询，p50=`288.12 ms`、p95=`289.88 ms`，PyTorch推理峰值分配`12.96 GiB`；固定请求的p95低于replan12/30Hz的`400 ms`间隔。该测量只覆盖缓存命中时的一次`predict_action`，不包含WebSocket、取图、仿真、渲染或实际控制频率；更不能代表任务成功率。[02:23资源快照](frozen_indices/daily_schedule_state_20261022_0223.json)显示GPU7覆盖补充worker已在原VAM2共享调度器上运行，原VAM2覆盖为15任务完成、2任务进行中、失败0；补充worker最多认领既定的8项尾部任务，不另立成功率分母。
