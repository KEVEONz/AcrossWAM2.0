# RoboTwin 50×2 覆盖前缀与 VAM2 重复种子审计（2026-10-22）

[02:45:36 冻结审计](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0245.json)从三个运行中共享调度器的**已完成**任务读取逐任务 `summary.json`、`meta.json` 和两条有效回合，并逐项验证成功计数、不同 accepted seed、同一checkpoint路径、`demo_randomized`、replan12、关闭动作集成及原生渲染设备隔离。脚本为[`audit_robotwin_prefix_outcomes.py`](../../tools/acrosswam2/audit_robotwin_prefix_outcomes.py)。三组当时均无失败任务。

| 覆盖臂 | 已完成任务 | 已完成有效回合成功数 | 边界 |
|---|---:|---:|---|
| Qwen Flow36 direct | 33/50 | 42/66 | 任务顺序前缀，不能当50任务成功率 |
| Qwen Flow36 no-world | 27/50 | 23/54 | 与direct尚未正式配对 |
| VAM2主干 L1-36 no-world | 20/50 | 0/40 | 已完成任务均有两次有效policy回合，无调度器失败 |

三组共同已完成的17个任务、每臂34回合中，成功数分别为direct **24/34**、no-world **14/34**、VAM2 **0/34**。这只是相同任务集合上的描述性观察；Qwen两个覆盖臂在27个共同任务中，24项的两条accepted seed集合相同，另外3项不同。正式Qwen 50×50队列会以direct实际接受的50个种子逐任务冻结，并在no-world精确重放；当前覆盖前缀不代替该队列的配对结果。

VAM2此前选定10×2初筛为**3/20**。在该初筛与当前覆盖都已完成的4个任务上，两次任务和accepted seed集合完全相同，但初筛为2/8、覆盖为0/8。差异全部来自`grab_roller`：种子`100000`与`100001`在初筛分别于125、91步成功，在覆盖均运行到400步失败。两次任务meta记录同一个VAM2部署权重、`demo_randomized`、replan12与相同控制参数；当前权重SHA-256 `dcc183d5dcba954c21fefec2aab9ee40127b6d12beca397e3c5f4265e8dbc5fc`与导出清单相符，文件修改时间早于两次评测。初筛使用GPU7，覆盖使用GPU6。两次启动时未分别冻结全部评测源码哈希，也没有逐步观测/动作轨迹，因此**不能把翻转归因于GPU、模型或单个源码改动**；小样本成功数的可重复性尚未建立。

当前行动是让已运行的完整50任务覆盖和Qwen正式配对队列继续按原门控推进，使用覆盖终态而非选定10任务结果决定VAM2闭环质量。若要定位`grab_roller`翻转，应在不占用正式评测资源的时段固定评测源码哈希、权重SHA、accepted seed和同一GPU重放，并记录初始观测/动作与成功轨迹。VAM2+Flow36匹配75k仍是动作头因果对照的排队训练，2k离线MSE和这段L1覆盖前缀都不能预言它的正式闭环成功率。

**02:52后续定位。** [指令生成复现与修复](ROBOTWIN_INSTRUCTION_SEED_FIX_20261022.md)证明旧评估入口的默认RoboTwin指令生成使用未按episode seed固定的Python随机状态；同任务、同seed、同episode信息曾得到10条不同指令。Qwen早期初筛与当前覆盖也出现同seed成败翻转，说明这不是VAM2专有的重复性问题。正式Qwen 50×50尚未开始回合，现已将指令固定修复写入v2清单并重启等待队列；正在运行的50×2覆盖仍保留原版本，不追溯改写其结果。未保存的逐回合指令及动作轨迹使既有翻转的具体原因仍不可唯一归因。

**03:01质量复核。** [新冻结前缀](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0301.json)逐项核对已完成任务summary/meta及两条有效回合：Qwen direct为38任务、**49/76**，no-world为31任务、**27/62**；VAM2 L1已完成24任务、**0/48**，无调度器失败。三组共同的20任务各40回合分别为**28/40、18/40、0/40**，但各臂accepted seed未全部精确配对。VAM2此前10任务3/20的初筛与当前覆盖有同seed成败翻转，且覆盖使用旧指令生成规则；目前的0/48是需要优先诊断的严重质量信号，仍非正式50×50总体成功率，也不能单凭它取消已冻结的VAM2 Flow36同预算动作头对照。覆盖结束后的指令修复已安排自动资源门，后续VAM2闭环必须另立源码身份。

**03:17质量复核。** [最新冻结前缀](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0317.json)核验Qwen direct **50/78**（39任务）、no-world **31/68**（34任务）、VAM2 L1 **0/54**（27任务），三组调度失败仍为0。三组共同完成22任务、每臂44回合，分别为**30/44、18/44、0/44**；各臂accepted seed未全部精确配对，不能把这一前缀写成正式总体成功率。VAM2 best `val/action_mse=0.00601967`按[训练代码](/data/vam2_backbone_swap_20261018/starVLA/training/train_starvla.py)在动作有效元素上平均；[RoboTwin EEF 数据配置](/data/vam2_backbone_swap_20261018/starVLA/dataloader/gr00t_lerobot/data_config.py)对位置/夹爪归一化、四元数保留原值，因此这个标量混合了不同动作分量，不能直接换算为米。按[当前部署统计](/data/models/AcrossWAM2.0/results/acrosswam2_robotwin/vam2_fullrobotwin_20261019/formal_full75k_20261019+robotwin_vam2_multiview_full75k_s0/deploy_best/dataset_statistics.json)，双臂位置6维的min–max范围约0.75–1.14米。若某一位置维度单独具有`√0.006≈0.078`的归一化RMSE，对应物理RMSE约2.9–4.4厘米；**逐维误差并未测出，这只是尺度说明，不能据此认定实际位置误差**。[多视角单元测试](/data/vam2_backbone_swap_20261018/tests/acrosswam2/test_vam2_backbone_adapter.py)核对train/infer的输入机制，[部署合同](/data/vam2_backbone_swap_20261018/logs/vam2_full75k_closedloop_screen_20261021/deploy_contract.json)核对状态/动作顺序及归一化往返；它们仍不足以解释0/54。后续优先在不挤占正式评测的资源窗口测部署路径逐维位置/夹爪误差，并对同seed闭环记录指令、首帧和首段动作。

**03:21验证选点范围。** 新[只读审计](frozen_indices/robotwin_val_mse_scope_20261022.json)逐条核对冻结split清单、自哈希及VAM2 L1/Flow36与Qwen Flow36配置：27,500个回合中训练25,707、验证1,793；**验证集1,793条规范化指令字符串全部也出现在训练集**，所以该split是episode留出，不是文本留出。由于按重复指令组至少留出一个回合，实际验证比例为6.52%，高于配置的目标比例1%；这并非清单损坏。VAM2单卡每次`val/action_mse`只评最多80个batch-1样本，远少于验证集的450,616帧。故此指标可在固定抽样口径下选checkpoint，却不能单独检验新措辞、关键动作维度、部署路径或闭环偏离；这一范围缺口**尚不能证明**0/54由语言泛化引起。复核脚本为[`audit_robotwin_val_mse_scope_20261022.py`](../../tools/acrosswam2/audit_robotwin_val_mse_scope_20261022.py)。

**03:25覆盖质量更新。** [新冻结前缀](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0325.json)核验VAM2 L1已完成30任务、**2/60**有效回合；两次成功均在`shake_bottle`（accepted seed `100001/100002`，73/61步），因此不能继续称其全零。Qwen direct/no-world分别为50/78（39任务）、33/74（37任务）。三组共同完成23任务，各46回合为**31/46、19/46、0/46**；VAM2质量警报仍成立，但这是任务顺序前缀且种子不完全配对。已启动的[逐维诊断等待队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_l1_parity_during_qwen_direct_20261022.py)PID`2857562`在主机核实存活，当前只处于`WAIT_DEPENDENCIES`；它须等Qwen正式direct臂运行、Flow12初筛与VAM2覆盖完成、GPU7空闲才运行24个held-out样本，并在Qwen切换到GPU7前抢占让卡。[诊断工作器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/diagnose_vam2_l1_deploy_parity_20261022.py)将分别给出训练/部署同输入预测差、动作各维误差、实际执行的前12步与未执行后24步误差和物理位置/夹爪误差；当前这些数值**尚未测出**。

**动作时域解释。** 冻结策略头预测36步，而当前[部署合同](/data/vam2_backbone_swap_20261018/logs/vam2_full75k_closedloop_screen_20261021/deploy_contract.json)采用`replan_steps=12`、不做动作集成；每次查询只执行前12步，然后重新观测和规划。选点MSE覆盖有效的36步，可能受后24步误差影响，而后24步当前不会按该次查询直接执行。必须分别报告前12步和后24步误差；不能仅凭总体MSE判断真实控制动作质量。

**13:08完整覆盖终态。** [冻结逐回合审计](frozen_indices/robotwin_coverage_complete_outcomes_20261022_1308.json)核验三臂均为50/50任务、100/100有效回合、调度失败0：Qwen Flow36 direct **62/100**，Qwen Flow36 no-world **40/100**，VAM2 L1 **3/100**。VAM2成功分别来自`shake_bottle`的seed `100001/100002`和`shake_bottle_horizontally`的seed `100002`；先前0/54、2/60只是历史前缀。Qwen两臂覆盖有44/50任务的两条accepted seed集合相同、6项不同；三个覆盖臂不能据此作精确同seed的主干/世界模块效果估计。全部仍是每任务仅2回合、采用旧未固定指令生成入口的**描述性覆盖**，不是修复后的正式50×50成功率。覆盖全部终态后，[overlay修补审计](/data/vam2_backbone_swap_20261018/logs/overlay_instruction_seed_fix_after_coverage_20261022.json)为PASS，入口SHA由`42c7e915…`变为`088145ba…`；旧覆盖结果按旧入口保留。

**13:08 MSE与部署路径诊断。** [24个不同验证回合的冻结结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_deploy_parity_20261022/result.json)为`PASS_DIAGNOSTIC`：同输入的训练批次与部署路径动作预测最大绝对差为**0**，全36步模型空间MSE **0.005976**，前12步 **0.001407**，后24步 **0.008260**。双臂位置六个坐标合并计算的反归一化RMSE为全36步 **2.27厘米**、前12步 **1.61厘米**（均为逐坐标RMSE，不是三维末端距离）；夹爪维度MAE为 **0.0253/0.0130**（全36/前12步）。逐维全时域最大MSE出现在左夹爪dim7（0.03396），前12步降为0.00356；后段误差明显主导总体标量。该测量使用专家轨迹的held-out帧、相同输入与进程内部署调用，未覆盖WebSocket、仿真状态漂移和策略自行造成的后续观测。因此它排除了这24帧上的训练/部署前向不一致，却不能证明模型在闭环中足够准确，更不能把低MSE换算成成功率；需以已运行的正式配对评测和后续VAM2 Flow36对照裁决。

**13:20 同任务、同accepted-seed的覆盖复核。** [逐回合配对冻结审计](frozen_indices/robotwin_coverage_complete_paired_seeds_20261022_1320.json)从完整100回合覆盖中，只取两臂同时接受的任务/seed键：Qwen Flow36 direct 与VAM2 L1共有**93个键**，成功分别**58/93、3/93**；其中55键仅Qwen成功、0键仅VAM成功。Qwen Flow36 no-world 与VAM2 L1也有93个共同键，成功**38/93、3/93**。这证明原始62/100对3/100的巨大差距**不能仅由任务集合或accepted seed不一致解释**；但覆盖入口曾对同seed生成不同随机指令，评测源码版本未在启动时分别冻结，且Qwen Flow36与VAM2 L1同时改变主干、动作头和训练batch，direct臂还改变world路由。故共同键仍不是严格同指令/同训练合同的因果消融，不计算正式配对优势或替代VAM2 Flow36 75k后的2500回合验收。
