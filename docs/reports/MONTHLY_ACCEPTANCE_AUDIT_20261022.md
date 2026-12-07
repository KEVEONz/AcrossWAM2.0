# AcrossWAM2.0 月度目标验收审计（2026-10-22，滚动）

本表以[原30天计划](../acrosswam2_month_plan_20260911_20261010.md)与[用户需求](../user_requirements.md)为验收范围，以已完成的产物和实际运行状态为证据。原10月10日截止日已过；训练队列运行、检查点存在和离线MSE下降都不能替代闭环或产品验收。实时步数和任务进度以[逐日日程](../acrosswam2_schedule_update_20260922.md)为准，本审计只记录证据等级与尚缺项目。

**10月28日00:34训练门更新**：seed-2已不再停于`WAIT_FORMAL_V5`。[共址接续器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_flow36_seed2_colocated_20261028.py)在GPU1/2/3/5、原冻结源码/配置/effective batch96下启动no-world 200步冒烟；[训练状态](/data/vam2_backbone_swap_20261018/logs/flow36_seed2_pair_20261022/state.json)为`RUN_SMOKE`，训练日志已到step110，step100的[验证汇总](/data/models/vam2-data-1/AcrossWAM2.0_migrated/flow36_seed2_pair_20261022/smoke_study_flow_h36_none_20261022_s2+robotwin_study_flow_h36_none_budget75k_s2/summary.jsonl)记录`val/action_mse=0.0672653331`。Qwen固定Flow三臂同期开跑并增长至`180/141/141`有效回合，审计仍PENDING；seed-2冒烟未完、75k尚未开始，不能据step100验证或部分回合宣称质量/成功率验收。旧下述等待状态为历史快照。

**10月28日00:41阶段验收**：seed-2 no-world 200步冒烟已[验证门PASS](/data/vam2_backbone_swap_20261018/logs/flow36_seed2_pair_20261022/smoke_study_flow_h36_none_20261022_s2_gate.json)，step200 best验证MSE`0.0600768433`、完整最终/最佳检查点和部署导出均存在；direct-world 200步冒烟已自动启动并真实到step5。[逐日日程](../acrosswam2_schedule_update_20260922.md)记录四卡资源门及正式评测并行进度。两臂75k仍未完成，seed-2同协议闭环尚未启动；月度多seed目标仍未验收。

**10月28日00:58长训实绩**：seed-2 direct-world 200步[验证门PASS](/data/vam2_backbone_swap_20261018/logs/flow36_seed2_pair_20261022/smoke_study_flow_h36_direct_20261022_s2_gate.json)，两次验证、完整检查点和部署导出PASS。两组冒烟完成后no-world 75k正式训练已在GPU1/2/3/5实际到step9，状态`RUN_FORMAL`；Qwen三臂50×50同期`193/151/152`有效回合，失败任务0、审计PENDING。故seed-2训练“已启动”成立，75k完训、direct-world 75k及双臂闭环均未验收。

**10月28日01:03正式统计预备门**：三臂[层级汇总源码](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/summarize_qwen_detflow_formal_v5_20261028.py)完成冻结manifest/原始summary SHA/控制协议核验及完整50×50合成数据测试，单独CPU等待器`WAIT_FORMAL_V5`。它仅在三臂各2500回合及两份postflight PASS后生成任务层级bootstrap区间和两比较Bonferroni区间；三臂种子独立，不用逐回合McNemar推断。此准备工作不改变目前`197/153/154`个部分回合的未验收状态，seed-2 no-world正式长训已到step113。

**10月27日23:51滚动审计**：Qwen direct旧正式率`511/2500=20.44%`已审计；新固定Flow采样三臂[实时队列](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_deterministic_formal_v5_20261027/formal_progress.json)均运行中，当前尚无新完整成功率。seed-2原训练队列因旧上游停机曾`STOPPED`；隔离冻结源码的新[训练接续器](/data/vam2_backbone_swap_20261018/logs/flow36_seed2_pair_20261022/state.json)为`WAIT_FORMAL_V5`，尚未占GPU或开训。旧seed-2严格同seed评测器仍停机；新[v5严格同种子评测接续器](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_seed2_detflow_formal_20261027/queue/state.json)已改为从审计通过的v5基线原始回合冻结50任务×50粒接受种子，seed-2两臂逐粒重放并核对配对结局；静态与已有两完整任务的种子提取核验PASS，PID`1202751`为`WAIT_TRAINING_AND_REFERENCE`，**尚未评测，更未通过配对验收**。VAM2四回合同种子失败轨迹诊断已预检PASS、等待空闲GPU，尚无轨迹结果。Qwen seed-0 no-world仍无完整审计，VAM2 0/48仅是探索性试评；WAM1同协议闭环与端到端控制频率仍未验收。月度目标保持**未完成**，10月31日论文按[证据边界](/data/models/AcrossWAM2.0/docs/reports/PAPER_DEADLINE_RECOVERY_20261026.md)交付，不填预测结果。

**10月28日00:02并行门**：[跨日冻结快照](frozen_indices/daily_schedule_state_20261028_0001.json)记录新Qwen三臂151/124/122回合、审计待完成。seed-1两臂75k及best导出SHA已核验；新[v5严格同种子评测等待器](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_seed1_detflow_formal_20261027/queue/state.json)PID`1213649`存活，`WAIT_TRAINING_AND_REFERENCE`且不占GPU，待当前参考全量审计PASS后计划GPU0/4与6/7双臂评测，可与GPU1/2/3/5的seed-2冻结训练分卡并行。GPU6仍有AcrossDEX时继续等待。准备好入口不等于已有seed-1成功率，三训练seed目标仍未验收。

**10月28日00:08主消融修订**：[冻结快照](frozen_indices/daily_schedule_state_20261028_0007.json)记录新Qwen三臂155/127/124回合，仍无完整率。seed-0 no-world best step63500与旧栅格清单权重SHA、75k训练终态及部署导出已复核；新的[v5同接受种子50×50队列](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_seed0_none_detflow_paired_20261028/queue/state.json)PID`1219924`存活，`WAIT_REFERENCE`且不占GPU。当前v5审计PASS后，它在GPU0/4/7与GPU1/2/3/5的seed-2训练分卡并行，补齐世界模块主消融；seed-1评测需等待该消融完整审计后才争取GPU0/4/6/7。此安排没有生成新的no-world或三seed成功率；旧栅格no-world部分任务不得混入新v5正式分母。

**10月28日00:13 VAM2动作链证据**：[部分轨迹报告](VAM2_FLOW36_PARTIAL_ACTION_TRACE_20261028.md)与[逐步机器审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_seed1_early_trace_20261027/partial_action_transport_audit_20261028.json)核对中止回合前156个动作，父进程与仿真器逐项完全相同，左臂实际移动并闭爪，末端跟踪误差均值2.17 mm；任务成功条件前156步未触发。同seed默认栅格Qwen direct于第144步成功。此证据将VAM2下一诊断聚焦到物体接触、目标定位和提放过程，但VAM2回合未终态、视频无效，不能作为成功率或最终失败类型判决。

| 原计划目标 | 目前判定 | 可核验的证据与边界 | 剩余验收 |
|---|---|---|---|
| E0工程合同、续训与回归 | **当前CPU回归通过；历史工件测试待补** | 多卡训练/恢复及best导出在正式组有完整产物；新Flow36/VAM2组合的前向、反向、生成定向10项通过，Qwen正式配对种子队列定向28项通过，见[试训报告](VAM2_FLOW36_PILOT_20261022.md)与[配对门报告](ROBOTWIN_QWEN_PAIRED_SEED_GATE_20261022.md)。10/22 02:14执行README指定的`tests/acrosswam2`整组回归，结果**200 passed、1 skipped**；同日VAM2覆盖层独立测试**6 passed**。跳过项明确因4个旧成熟检查点未恢复。 | 找回旧检查点后补跑该参数审计；最终封版仍须核验实际GPU/仿真链路与运行产物，CPU单测不能替代。 |
| 语言条件底座与反事实 | **部分完成** | [同episode闭环反事实](RESULTS_UPDATE_20260924.md)在10任务×10回合上显示E1 correct/shuffled/zero=`88/73/75`、E2D=`92/75/80`，只支持报告级的原任务成功率对文本敏感；当前主机缺该实验原始配对汇总，暂不能独立复核逐回合证据，也不证明模型执行了被打乱的替代指令。 | 恢复原始配对汇总与视频，再按原G1合同核对跨任务分层、语义去重和替代目标行为；不可把seed0小样本扩大为强grounding结论。 |
| E1/E2D/E2R/E2W公平对照与世界指标 | **已完成有界验收** | [三seed核验聚合](frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json)检查12个best部署包哈希、相同LIBERO episode keys与训练合同；[G3判决](G3_FINAL_DECISION_20261004.md)为Residual成功率主张NO-GO。held-out OpenCLIP未来特征指标优于persistence；主路线没有确定性RGB解码器，像素指标为N/A。 | 若主张世界路由提高控制效果，需要在随机化任务重做配对闭环；不能据feature MSE或单seed结论宣布通过。 |
| LIBERO闭环至少三训练seed | **主体结果完成，产品门未过** | 四臂各三seed、每seed100个配对回合完整；E1/E2D/E2R/E2W等权成功率`83.7/87.7/85.7/83.7%`。E2D−E1层次区间`[-7.0,+16.7]pp`含0。 | 原目标“打平并超过WAM1”缺同协议WAM1 checkpoint/评测；原计划要求的失败类别也应单独核验。旧WAM1不同套件总分不能代入。 |
| 同协议WAM1产品基线 | **正确slim权重已恢复；闭环未验收** | 10/23用户指定的`/data/models/AcrossWAM2.0/pytorch_model.pt`已核验为历史WAM1 slim：4,184,989,936 bytes，SHA-256 `02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578`；10/27再次逐字节核对一致。[身份回执](frozen_indices/wam1_exact_slim_identity_current_host_20261023.json)与当前仓库loader的隔离CPU smoke通过。10/22对同一路径5.83GB完整权重的旧候选判断已被替代；原`/9950backfile`挂载、原始WAM1 loader、历史LIBERO逐回合参考和匹配仿真环境仍缺，没有可报告的同协议成功率。[G3判决](G3_FINAL_DECISION_20261004.md)不能由权重身份自动更新。 | 恢复原加载器和可核对的LIBERO episode/仿真合同，按相同episode keys与设备执行闭环和运行时评测；未完成前不声称超过历史WAM1。 |
| 轻量部署 | **部分完成** | LIBERO Qwen主模型唯一参数约0.88–0.90B，低于1.20B。[五臂同A100固定真实观测查询](ROBOTWIN_DEPLOY_EFFICIENCY_20261022.md)测得暖态p95与PyTorch峰值分配显存，5/5通过400ms策略查询间隔；VAM2 p95`278.65ms`/`12.96GiB`，Qwen Flow36 no-world `91.30ms`/`1.72GiB`。 | 未测端到端实际控制频率、冷启动/缓存未命中成本或同协议WAM1运行时，不能声称相对WAM1的速度优势。 |
| RoboTwin随机化与正式配对成功率 | **进行中** | 旧Qwen Flow36 25k单检查点50任务×50回合为`648/2500`，仅描述性。[50×2完整覆盖](frozen_indices/robotwin_coverage_complete_outcomes_20261022_1308.json)为Qwen direct/no-world `62/100`、`40/100`，每任务仅2回合且旧入口指令未固定；两臂有6任务accepted seed不同。[正式50×50队列](ROBOTWIN_QWEN_PAIRED_SEED_GATE_20261022.md)已进入direct臂，20:40为22/50任务完成、1项GPU6基础设施失败待原队列终态同seed修复；[第22项50回合审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task22_handoff_20261022.json)通过。direct完成后才冻结实际接受的50种子并让no-world精确重放。[同种子指令生成修复](ROBOTWIN_INSTRUCTION_SEED_FIX_20261022.md)已在正式回合开始前冻结为v2清单。 | 两臂各2500回合终态、逐任务与有效seed精确配对、基础设施事件及统计审计；单seed仍不足以称多seed提升。 |
| 第二VLM家族 | **工程门通过，效果门开放** | Qwen3-VL-2B真实C1前向、C2两步/四卡200步/续至201步及[检查点往返报告](../../results/acrosswam2/qwen3vl_c2_ddp200_s0+acrosswam2_libero_qwen3vl_c2_s0/c2_roundtrip_report.json)通过。 | 尚无同预算多seed闭环与Qwen3.5公平成功率比较。 |
| VAM2 teacher/provider完整适配 | **部分完成；E3效果门失败** | fixture合同与两样本真实权重golden通过；VAM2特征教师200步MSE`0.111`对OpenCLIP对照`0.045`，所以E3长训关闭。真实provider工程联调不等于机器人闭环使用该provider。 | 原[用户需求](../user_requirements.md)要求至少一项provider接入的机器人闭环测试；当前尚无这项证据，也无教师收益。 |
| 独立VAM2主干替换探索 | **L1训练和覆盖完成，质量门未过；Flow36同预算长训已启动** | 冻结双视角VAM2主干在完整RoboTwin训练split完成75k，best验证动作MSE`0.00601967`。[完整50×2覆盖](frozen_indices/robotwin_coverage_complete_outcomes_20261022_1308.json)为**3/100**，旧入口且每任务仅2回合；`grab_roller`同seed出现初筛2/2→覆盖0/2翻转。[24帧诊断](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_deploy_parity_20261022/result.json)中训练/部署预测完全一致，全36步与实际前12步MSE分别`0.005976/0.001407`，前12步位置逐坐标RMSE`1.61cm`，仍不等于闭环可靠。[Flow36同主干2k试训](VAM2_FLOW36_PILOT_20261022.md)best导出和固定请求查询门PASS；[匹配75k训练](VAM2_FLOW36_FULL75K_GATE_20261022.md)已在Qwen direct的GPU7空窗实际启动，13:30已通过首个step500验证（MSE`0.1014532234`）及完整模型/optimizer/调度器/RNG恢复断点，切臂时自动让卡、随后从完整断点恢复。 | 完成Flow36 75k、best导出及同seed2500回合验收；L1的3/100是严重质量信号，早期训练步和低MSE不能替代成功率。 |
| 论文v1和复现包 | **研究草稿及阶段复现包完成，最终验收开放** | [中文稿](../manuscripts/acrosswam2_v1_zh.md)与[英文10页PDF](../manuscripts/builds/20261022/acrosswam2_v1.pdf)已落盘；[构建与版面记录](PAPER_PDF_BUILD_20261022.md)显示独立重编一致，静态源/冻结LIBERO数字检查PASS。[README runbook](../manuscripts/README.md)列出可重跑检查、原始证据和队列边界；[阶段配置/结果索引](../manuscripts/reproducibility_index_20261022.json)冻结42项文件SHA，明确标记`PARTIAL_OPEN_ACCEPTANCE`。 | 研究者/合作者人工审阅、WAM1与正式RoboTwin结果、端到端效率，以及这些新结果完成后的最终配置/结果索引复核。 |

**WAM1恢复预检。** [同协议入口](../../experiments/run_scripts/run_wam1_matched_libero10_gpu4.sh)已允许当前目录及恢复资产路径覆盖，保持原权重字节数/SHA、WAM1原加载器和配对回合门禁，错误权重大小会在CPU阶段拒绝。当前除原checkpoint/loader外，[就绪报告](WAM1_BASELINE_READINESS_20261004.md)还确认旧WAM2 E1原始回合记录缺失，原LIBERO安装路径也不可用；因此即使恢复权重，仍须找回或逐项核对这两组评测资产。没有把该预检当成基线成功率或运行时结果。

**评测吞吐诊断。** [已完成任务前缀审计](ROBOTWIN_COVERAGE_THROUGHPUT_20261022.md)显示Qwen两臂策略查询等待约占任务墙钟的2.7%，VAM2约7.3%；仿真运行、场景寻址与取观测占主要部分。该审计用于资源排期，不能把动作步数/任务墙钟秒当成实际控制Hz，也不能把50×2前缀当成正式成功率。

**覆盖质量信号。** [最终冻结审计](frozen_indices/robotwin_coverage_complete_outcomes_20261022_1308.json)记录三个覆盖臂各50任务×2回合的完整描述性结果：Qwen direct/no-world为62/100、40/100，VAM2 L1为3/100。VAM2早期0/34等前缀已经过时；同checkpoint、同accepted seed但不同运行的成功翻转仍存在。在缺少运行时源码哈希和逐步轨迹时不归因于某一GPU或模型改动；修复后的正式评估须另记版本。

**共同seed质量核查。** [13:20冻结配对审计](frozen_indices/robotwin_coverage_complete_paired_seeds_20261022_1320.json)在Qwen direct与VAM2 L1的93个共同任务/accepted-seed键上观察到58/93对3/93；55键仅Qwen成功、0键仅VAM2成功。Qwen no-world与VAM2 L1的93键为38/93对3/93。任务/seed不匹配不足以解释主要差距，但旧入口指令不按seed固定、评测源码版本未分别冻结，且动作头/训练batch不同；因此仍不把此覆盖写成严格主干因果比较或正式成功率。

**正式评估文本合同。** CPU复现证明原入口固定同任务/episode seed但改变Python全局随机状态可生成10条不同RoboTwin指令；修复后10次一致并恢复原随机状态，定向与队列验证通过。正式v1清单保留供审计，v2绑定修复后源码；它确保指令可重现，不保证仿真或Flow采样逐位相同。v2重载期间VAM2 Flow36等待控制器曾保护退出，原预检身份复核后已恢复为PID2816616的`WAIT_HIGHER_PRIORITY`，训练器仍未启动。

**VAM2覆盖与后续闭环版本边界。** 三组50×2覆盖已使用原overlay入口完成；[覆盖后修补审计](/data/vam2_backbone_swap_20261018/logs/overlay_instruction_seed_fix_after_coverage_20261022.json)于05:47在三组各100有效回合且无存活overlay评估进程后PASS，已补齐同seed指令生成与accepted seed精确重放。历史覆盖和后续VAM2 Flow36闭环按各自源码版本报告，不能混作同版本复跑。

**自动交接已完成。** [覆盖后控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_overlay_instruction_seed_fix_after_coverage_20261022.py)终态`COMPLETE`；[补丁审计](/data/vam2_backbone_swap_20261018/logs/overlay_instruction_seed_fix_after_coverage_20261022.json)记录入口SHA由`42c7e915…`更新为`088145ba…`，重复同seed指令冒烟一致。旧覆盖结果保持原源码身份，VAM2 Flow36正式闭环仍需等待匹配75k训练和Qwen配对终态。

**03:11后续闭环接续。** 旧overlay入口没有accepted seed精确重放，因此覆盖后补丁已扩为与正式Qwen入口同SHA的指令固定和配对重放实现；原覆盖仍用旧入口。[VAM2 Flow36同seed50×50队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_paired_full50n50_after_training_20261022.py)PID`2838150`已核实存活、[状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_paired_full50n50_20261022/queue/state.json)为`WAIT_DEPENDENCIES`；它必须先核验匹配75k部署包、Qwen正式两臂各2500回合精确配对和入口修补审计，随后做2回合同种子烟测及VAM2 2500回合正式评测。CPU预检PASS，实际VAM2 Flow36训练器和正式评估器均尚未启动；排队不能算成功率。

**03:17质量门更新。** [逐回合冻结审计](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0317.json)将VAM2 L1覆盖观察扩至27任务、**0/54有效回合**，Qwen direct/no-world同期为50/78、31/68。共同22任务分别30/44、18/44、0/44；这是带任务顺序和种子不完全配对局限的覆盖前缀，已构成严重质量警报，但不能当正式50×50成功率，也不能单靠验证MSE定位失败原因。训练/评测四个等待控制器经主机进程复核仍存活；正式训练与闭环按既定优先级门控，不以低MSE替代结果。

**03:25新证据与诊断接续。** [最新覆盖前缀](frozen_indices/robotwin_coverage_prefix_outcomes_20261022_0325.json)把VAM2 L1更新为30任务、**2/60**，两次成功均为`shake_bottle`；共同23任务VAM2仍0/46。此前0/54是历史截点，不能沿用为当前全零结论。[验证MSE范围审计](frozen_indices/robotwin_val_mse_scope_20261022.json)核验验证回合1,793、全部规范化指令字符串均在训练集出现、VAM2每次选点最多80个batch-1样本；低MSE不能充当新措辞、逐维动作或闭环门。GPU7[逐维/部署路径诊断队列](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_l1_parity_during_qwen_direct_20261022.py)PID`2857562`已核实存活并等待Qwen direct正式臂的安全空窗，尚未运行模型诊断；任何诊断结果均不能代替两组Qwen和VAM2的正式50×50配对验收。

**当前关键路径。** 五臂seed0的75k训练均已完成；Flow12初筛1/20，Flow36 seed-1 no-world已在四卡正式训练。三组50×2覆盖完整并冻结；Qwen正式50×50按冻结accepted-seed协议运行direct臂，随后才启动同seed no-world臂。VAM2+Flow36匹配75k已在direct臂的GPU7空窗提前启动，切臂时自动让出GPU7、按完整训练状态恢复；首个step500验证和完整恢复断点已核验，仍不能写成75k训练完成。其2500回合同seed正式评测还依赖训练best导出与Qwen双臂终态。WAM1同协议比较仍依赖可读取的原权重；在此期间继续完成不依赖该权重的评测与证据审计。

**13:38 seed-1闭环自动交接。** [独立等待控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_qwen_flow36_seed1_paired_full50n50_after_training_20261022.py)PID`3379587`经主机进程表核实存活、`WAIT_DEPENDENCIES`，没有占用GPU。它仅在Flow36 seed-1 no-world/direct均完成75k并导出best、Qwen seed-0正式双臂完成各2500回合后，冻结两臂权重和同一组accepted seed；随后对seed-1两臂各做2回合重放烟测与50×50正式评估，逐任务审计与seed-0严格同seed。静态预检、语法和错误seed拒绝夹具通过；训练/评测仍在进行，不能将这个排队入口当作第二训练seed的闭环结果。若通过，它才支持对Qwen Flow36的跨训练seed稳定性进行有界比较。

**13:45 VAM2 Flow36早期趋势。** [第1000步冻结审计](frozen_indices/vam2_flow36_full75k_step1000_20261022.json)核实同一75k正式训练的best验证MSE从step500的`0.1014532234`降至`0.0928651442`，相对下降8.47%，并有完整恢复状态。它只增加开环拟合和可续训证据；VAM2质量门仍须75k终态与同seed2500回合闭环裁决。

**13:53正式统计自动交接。** [Flow36聚合器](../../tools/acrosswam2/aggregate_robotwin_flow36_formal.py)在完整postflight后复核50任务×50回合、逐任务同accepted seed、原始summary/meta、权重和评测合同；输出任务/episode两层bootstrap区间、精确配对McNemar及报告内多比较Holm修正。[等待控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_flow36_formal_stats_after_evals_20261022.py)PID`3400267`已核实存活且不占GPU。合成配对与错误seed/原始结果篡改夹具2 passed，未完Qwen正式队列会被聚合器明确拒绝。只有相应队列完成并通过原始证据复验，阶段结果才会写入独立盘；目前没有正式成功率区间或显著性结果，两个训练seed也不足以证明总体稳定性。

**13:57正式direct计时诊断。** [只读前缀报告](ROBOTWIN_FORMAL_DIRECT_THROUGHPUT_20261022.md)按原始summary SHA核对11项完整任务、550个有效回合；累计215,381动作步，平均每worker任务墙钟2.79仿真动作步/秒。`running`占已完成任务墙钟75.03%、取观测等待15.81%、策略查询等待2.69%；当前评测吞吐的主要瓶颈是仿真/桥接运行及观测路径。该任务顺序前缀不提供正式总体成功率，动作步吞吐也不能写成真实端到端控制Hz。正式评测保持冻结渲染/单槽协议，实际控制频率测量仍待资源释放。

**14:08 seed-1并行门修正。** [门禁审计](ROBOTWIN_QWEN_SEED1_EARLY_EVAL_GATE_20261022.md)确认seed-1双臂75k完成后，只需seed-0 direct完整postflight和每任务50粒accepted seed已冻结，即可用独立GPU1/2/3/5开始seed-1两臂重放；可与seed-0 no-world在GPU0/4/6/7并行。门禁逐项复核原始summary的episode顺序和SHA，避免把排序后的JSON键误当种子顺序。两个无GPU控制器修正后seed-1评测PID`3417839`与正式统计PID`3417962`均已恢复`WAIT_DEPENDENCIES`；训练与当前正式评测未停。最终跨seed统计仍等seed-0双臂严格同seed`PASS`，目前该提前门尚未满足，也没有seed-1闭环成绩。

**14:10 VAM2 Flow36后续验证。** [step2000完整断点审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step2000_20261022.json)显示验证动作MSE`0.0908363094`，较step1000的`0.0928651442`再降2.18%，best模型及optimizer/RNG可恢复状态齐全。这只支持同配置的早期开环趋势；没有75k终态或VAM2 Flow36正式闭环成绩，原质量门不变。

**14:31端到端仿真动作频率探针。** [独立源快照、差异与冻结配置](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/control_frequency_probe_20261022/manifest.json)已准备，原正式评测源码未改动；[审计器](../../tools/acrosswam2/audit_robotwin_control_frequency.py)和2项错误步数/时间戳夹具通过。后台等待PID`3444162`跨心跳核实为`WAIT_SEED1_FORMAL_EVAL`，在seed-1正式评测终态与GPU1双次空闲前不运行5回合探针。拟测的是此A100主机RoboTwin仿真环境内从动作到达到下一动作到达的真实墙钟间隔，含策略、取观测、桥接、物理和渲染；不会用它冒充实体机器人30Hz。当前没有测量结果，P0实际控制频率仍未验收。

**14:35第三训练seed已排队。** [冻结清单](/data/vam2_backbone_swap_20261018/experiments/manifests/flow36_seed2_pair_20261022.json)及[控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_flow36_seed2_pair_after_seed1_20261022.py)核实同一RoboTwin split、75k、有效batch96、Flow36两臂，仅seed和运行身份改变。CPU静态核验与五种依赖门夹具PASS；PID`3450543`当前`WAIT_HIGHER_PRIORITY`且无GPU占用。它在seed-1两臂各2500回合正式评测与仿真控制频率探针均完成后才进四卡资源门。当前**没有seed-2训练步数、检查点或闭环成绩**；RoboTwin三训练seed目标仍开放，seed-2两臂75k后还须同协议正式评测。

**14:38第三seed闭环入口已排队。** [独立控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_qwen_flow36_seed2_paired_full50n50_after_training_20261022.py)PID`3456705`核实存活，`WAIT_DEPENDENCIES`且不占GPU；[定向测试](/data/vam2_backbone_swap_20261018/tests/acrosswam2/test_qwen_flow36_seed2_eval_queue.py)2项通过。它在seed-2训练完成后仍复核seed-1正式回合及P0仿真探针，并复制seed-0 direct经审计的50任务×50 accepted seed清单；两臂分别做2回合烟测与2500回合正式评测，逐任务校验精确seed重放。当前只是自动交接准备，**没有新增第三seed闭环结果**。

**14:41三seed统计入口已排队。** [汇总器](/data/vam2_backbone_swap_20261018/tools/acrosswam2/aggregate_robotwin_flow36_three_seeds_20261022.py)与[控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_flow36_three_seed_stats_after_evals_20261022.py)已独立于正在运行的seed-0/1/VAM2统计队列构建。它在seed-0/1/2各两臂正式50×50终态后核查原始任务回合、相同accepted seed、权重和运行合同，报告六个检查点的条件区间及三训练seed描述性均值/样本标准差；[联测](/data/vam2_backbone_swap_20261018/tests/acrosswam2/test_aggregate_robotwin_flow36_three_seeds_20261022.py)3项与seed-2评测门2项均PASS。PID`3459023`当前`WAIT_DEPENDENCIES`且不占GPU，正式输入未完成，**不存在三seed结果报告**。

**14:45容量门更新。** overlay旧`results`目录约28 GiB经两次逐文件checksum校验迁至独立`vam2-data-1`，原路径保留符号链接；[迁移回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/overlay_results_migration_20261022.json)记载615普通文件、36链接及旧副本清理。`/data`空闲从3.3 GiB升至31 GiB，减轻后续日志/控制器写盘中断风险；所有当前授权控制器在迁移后经主机PID核实仍存活。迁移不增加任何训练步数、闭环回合或WAM1基线证据。

**14:47运行证据。** Qwen seed-1 no-world到7,236/75k，VAM2 Flow36到3,445/75k（best step3,000验证MSE`0.06736493`）；Qwen seed-0正式direct完成11/50任务、0失败，其余3个在跑任务恢复状态在14:46仍更新。早期MSE和任务顺序前缀均不构成最终质量判决；seed-0/1/2及VAM2各正式闭环的完整2500回合和统计仍待终态。

**14:50训练预算口径纠正。** [冻结样本预算审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_flow36_sample_budget_20261022.json)确认VAM2 Flow36与Qwen Flow36的75k只匹配优化器步数和训练episode划分；两者有效batch分别为4、96，计划样本抽取次数30万、720万，差24倍。两路线还分别采用adapter与VLM全量微调，验证样本上限不同。“同预算”历史措辞不可解释成同样本预算，也不能凭绝对验证MSE作主干因果结论。VAM2同seed正式2500回合与必要时补做同样本预算对照仍待后续。

**14:57覆盖失败终止审计。** [可复核脚本](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_robotwin_coverage_termination_20261022.py)以冻结50×2覆盖为输入，逐一核对150份任务summary/meta的SHA和300个原始回合，再与RoboTwin每任务上限表对应；[结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_coverage_termination_20261022.json)表明三臂所有已记录失败均耗尽任务步数上限（VAM2 L1为97/97）。这只是客观终止类型，不是机械/感知/语言失败类别；覆盖未保存逐步动作轨迹，旧LIBERO失败视频在当前主机也不可读，原计划的细粒度失败分类仍缺。VAM2 Flow36[step3500 best与完整恢复状态](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_step3500_20261022.json)核验PASS，MSE`0.06299709`仅为开环指标。

**15:02动作合同排查。** [只读复核工具](/data/vam2_backbone_swap_20261018/tools/acrosswam2/audit_robotwin_action_contract_20261022.py)及[冻结结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_action_contract_20261022.json)核实VAM2 L1/Flow36和Qwen direct/no-world四份训练动作统计SHA相同，三份已部署统计与训练逐字节一致；共同split、16维动作、36步时域与三视角输入均相符。旧覆盖150份任务meta和运行日志的EE、`agilex`、30Hz、图像大小、replan12与夹爪/四元数处理一致；VAM2 L1在24帧专家输入上训练/部署预测逐值相同。未发现可通过统一归一化文件或EE控制参数直接修复的静态错配，**不意味着**VAM2表征质量或闭环鲁棒性通过。下一判据仍为正在排队的VAM2 Flow36同seed2500回合，若低成功率再用独立轨迹/视频诊断细分类别。

**15:04可训练规模边界。** 动作客户端36个共同方法里34个源码语法树相同，另外两个只涉及相机视角配置/日志；两条路线的策略服务器、动作头及后端文件SHA一致。[VAM2 Flow36实际训练日志](/data/models/vam2-data-1/AcrossWAM2.0_migrated/vam2_flow36_full75k_20261022/queue/train.log)打印可训练参数`40.044M`，对应[Qwen seed-1 no-world日志](/data/vam2_backbone_swap_20261018/logs/flow36_seed1_pair_20261022/formal_study_flow_h36_none_20261022_s1.log)为`879.398M`，约22倍。这里是训练器口径下的**可训练**参数，不是VAM2含外部Wan权重的部署参数。24倍样本抽取和约22倍可训练参数同时变化，因此当前替换路线不是纯主干单变量消融；先完成已冻结训练/同seed正式闭环，再据结果决定补充对照。

**15:08 MSE口径和真实provider可行性。** 训练器的`val/action_mse`是验证批中有效的16维×36步**模型动作空间**平方误差总和除以有效值数，用于同配置的开环趋势与best选点；RoboTwin位置和夹爪经统计归一化，四元数分量保留原值，因此这个平均数也不是统一的物理单位。[验证范围审计](frozen_indices/robotwin_val_mse_scope_20261022.json)确认RoboTwin按episode留出1,793个验证回合，但全部1,793条验证指令字符串在训练集中已出现，VAM2每次验证事件最多80个batch-1样本；它不测试未见指令或自主纠偏。VAM2 L1 best MSE`0.00601967`与旧入口50×2闭环`3/100`并存；[24帧逐维检查](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_deploy_parity_20261022/result.json)显示前12步和后24步误差不同，平均值不能代替被执行动作的物理误差、逐任务失败和正式成功率。[真实provider可行性审计](VAM2_PROVIDER_ONLINE_FEASIBILITY_20261022.md)进一步确认原生golden已过，但单相机、无流状态、暖态单例约7秒且策略部署尚无真实输出消费路径；不能把黄金样本或旁路调用写成闭环接入。

**15:17低MSE基线检验。** [保持当前位姿对照](ROBOTWIN_VAM2_L1_HOLD_POSE_BASELINE_20261022.md)在VAM2 L1逐维诊断的同24个留出专家窗口上用当前状态恒定预测未来36步，原始数据/动作归一化/末帧填充与训练collator目标经普通和边界样本逐值核验。保持位姿对VAM2 L1的全36步MSE为`0.048224/0.005976`，先执行12步为`0.008005/0.001407`；22个无填充窗口的全36步比值仍8.17倍。这排除“低MSE只因不动”的简单解释，但不证明策略闭环纠偏，旧50×2覆盖3/100和正式质量门仍未改变。后续独立失败轨迹诊断与已排队的同seed2500回合是根因/效果下一判据。

**15:24失败轨迹接续。** [独立VAM2 L1轨迹/视频诊断](VAM2_L1_CLOSEDLOOP_TRACE_QUEUE_20261022.md)已复制正式评测桥并仅在副本加三相机/16维状态哈希、主进程动作和仿真实际接收动作逐步日志；源码、旧L1 best checkpoint、两任务及Qwen接受种子前缀由CPU门校验。PID`3503110`已核实存活，当前等待VAM2 Flow36正式评测完成与GPU7空闲；种子篡改和动作不一致2项定向测试通过。它是未来4个独立诊断回合的自动接续，**不是**新VAM2正式成功率或已经完成的失败分类。

**15:28验证MSE面板边界。** [固定面板CPU审计](ROBOTWIN_VAM2_MSE_INTERPRETATION_20261022.md)按冻结split、元数据和加载器重建VAM2 L1/Flow36每次前80个验证索引：78个不同episode、78条不同指令、6个目标窗口含末尾动作填充；24个独立GPU逐维样本身份完全复现。全部指令均在训练中出现；相对完整1793验证episode，该固定面板适合同配置best选点，不能代表未见指令泛化、长期闭环纠偏或正式成功率。L1旧50×2仅3/100的质量警报不因MSE低而解除。

**15:33验证任务族缺口。** [50任务族CPU映射](ROBOTWIN_VAM2_MSE_INTERPRETATION_20261022.md)核验固定80窗口仅覆盖19族、四族占42/80；完整1793留出episode仅覆盖39/50族，11族没有留出样本。这使当前VAM2 `val/action_mse`的best选择只能视作窄面板专家状态拟合，不能以绝对值或持续下降作为50任务月度质量门。继续原冻结75k训练和同seed正式闭环；后续若重训，须在新合同中预先构造覆盖50族的episode级验证集，不能追溯修改当前结果。

**15:36正式direct前缀。** [逐任务只读核验](ROBOTWIN_QWEN_FORMAL_DIRECT_PREFIX_20261022.md)确认Qwen Flow36 direct正式入口已有14任务×50有效回合、388/700成功，另外3任务在跑、33待领、0调度失败。该55.4%是完成任务前缀而非50任务总成功率，不能与旧50×2覆盖、尚未运行的no-world或VAM2直接比较。评测按原冻结GPU/单槽/RT合同继续。

**15:40未来重训候选。** [50族验证划分增量](ROBOTWIN_FAMILY_BALANCED_FUTURE_SPLIT_CANDIDATE_20261022.md)已用固定SHA选出56条原训练episode，可使未来留出集从1,793增至1,849条，并形成50族各2个窗口的100样本均衡面板。现行加载器不支持此策略；当前模型已见过这些episode，所以该候选仅为未来从头训练预备，不改变当前VAM2/Qwen质量判据，也不能计入月度结果。

**15:44 VAM2条件输入核对。** [代码路径及6项CPU模拟测试](ROBOTWIN_VAM2_MSE_INTERPRETATION_20261022.md)证实当前双视角VAM2适配器会传入实时图像及UMT5指令；动作头`language_fusion:none`仍通过交叉注意力消费有效语言token，不能据配置名推断文字被丢弃。该结果是工程接线证据，尚非真实权重反事实或闭环成功证据。VAM2 Flow36约5,670/75k、Qwen seed-1 no-world约9,664/75k与正式direct 14/50任务仍在运行，质量门未改变。

**15:47 VAM2 5k恢复门。** [周期5,000步与best5,500步审计](VAM2_FLOW36_FULL75K_GATE_20261022.md)确认已产生完整模型、优化器与随机状态，原队列选择最新best5,500步恢复；新best验证MSE`0.05124373`仅证明固定面板上的开环进展。8张GPU都在训练或正式评测，direct已完成15/50任务；没有新增正式VAM2成功率，月度效果验收仍开放。

**15:51控制频率证据缺口复核。** [正式评测计时报告](ROBOTWIN_FORMAL_DIRECT_THROUGHPUT_20261022.md)已核对原桥源码与运行目录：没有逐动作到达/完成时间戳，故现有2.79步/worker·秒不能当作端到端p50/p95或30Hz达标率。独立副本探针及其2项审计夹具可测本机仿真动作频率，等待PID`3444162`存活、状态`WAIT_SEED1_FORMAL_EVAL`；GPU1仍被优先训练占用。此项P0要求仍未验收，实体机器人频率也不会由仿真探针证明。

**16:05未来重训验证合同修复。** [独立影子实现](ROBOTWIN_FAMILY_BALANCED_FUTURE_SPLIT_IMPLEMENTATION_20261022.md)修正原50族候选中的上游暴露：旧版56条新增留出有2条出现在冻结VAM2适配512条clip中，100窗口面板有1条；新版重新选择后，整个1,849条验证episode与上游适配交集为0，固定100窗口仍覆盖推定50族各2条且无末尾填充。新显式split、加载器与配置保存在隔离目录；4项定向测试、真实数据解码及单验证worker的完整CPU DataLoader batch通过。现有训练/评测合同不变，当前检查点不可用这个未来划分重新报独立验证指标；只有VAM2 Flow36完整75k与同seed闭环支持重训时才应启用新合同。

**16:10未来面板末帧边界复核。** 初版v2有1条窗口的`+36`视频帧位于episode长度边界；影子生成器、清单验证和加载器已统一强制`step+36<episode_length`，重建100窗口并重新计算哈希。机器审计与4项测试PASS，修正后的真实CPU DataLoader首批通过；当前模型、split和正式评测均未变。MSE解释与既定闭环质量门不因这项未来预备修正而改变。

**16:13未来验证数据入口全量核验。** [回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/future_family_balanced_full_panel_decode_20261022.json)证明修正面板100/100个窗口均被真实CPU DataLoader解码，动作值有限、形状符合Flow36合同，面板SHA与回执一致，100条episode互异且覆盖推定50族。当前八张GPU分别被Qwen正式评测、seed-1训练和VAM2 Flow36训练占用，相关控制器存活；新验证合同仍只是未来必要重训的预备，不算本月模型效果通过。

**16:16正式评测基础设施恢复。** Qwen seed-0 direct的GPU6 `move_stapler_pad`在`waiting_obs`阶段停滞超过300秒，冻结调度器自动记录一次非策略故障并按原30条有效回合恢复同seed第31回合。[机器审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_gpu6_infrastructure_recovery_20261022.json)核对完整30条恢复日志与部分结果一致、恢复序号继续增加，任务失败数仍为0。该事件不增加或减少正式成功回合，仍需等待该任务及全部50任务终态并核对原始seed集合。

**16:29同任务故障终态与兜底。** [重复观测停滞报告](ROBOTWIN_QWEN_DIRECT_OBSERVATION_STALL_20261022.md)记录GPU6 `move_stapler_pad`同一seed三次约300秒无进度，原调度器已将其标为1项基础设施失败并让GPU6继续后续任务；前30条有效回合无丢失，卡顿未产生策略结果。当前direct仅15/50任务完成，正式整体及Qwen paired no-world仍不成立。独立GPU0恢复等待器已启动，只有剩余49任务全部完成、故障/回合/权重门全通过且资源空闲时才在审计轮次重放这一任务，并在50任务完整后重启冻结配对控制器；3项门禁测试通过，但**尚未执行GPU0修复**，也未证明渲染根因解决。

**16:35驱动事件定位。** [内核证据](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_gpu6_xid109_20261022.json)核对GPU6三次停滞尝试的仿真PID均各有NVIDIA Xid109/`CTX SWITCH TIMEOUT`，当天共3条Xid，时间均先于300秒watchdog。GPU6通道超时是已观察到的基础设施故障；具体触发负载/驱动/硬件原因仍待异卡同协议重放或更深入诊断。正式成功率不能从含1项故障的15任务前缀推断。

**16:37历史驱动风险边界。** 当前内核环形缓冲还保留GPU6在10/12、10/13、10/16的`71/133/4`条同类Xid109，连同今日3条为211条；其他GPU合计30条。这说明GPU6相关渲染故障并非本次唯一记录，但保留日志不是曝光时间归一化故障率，不能据此确定坏卡。正式direct其余任务和VAM2/Qwen训练继续，GPU0同seed恢复等待器保持资源/证据门。

**16:42验证MSE与排空重置边界。** 当前`val/action_mse`是有效动作元素的离线均方误差，用于训练收敛和best checkpoint选择，不能代替本月50任务×50回合闭环成功率。VAM2固定80窗口仅覆盖19/50推定任务族且有6个末端填充窗口；其step6,000 best MSE`0.04526543`不能证明任务泛化。Qwen seed-1 no-world step12,000 best MSE`0.00542490`的验证批量/模型合同不同，未做同面板严格配对前不报告两者效果倍数。GPU6 Xid109的[门控恢复方案](ROBOTWIN_QWEN_DIRECT_OBSERVATION_STALL_20261022.md)已加入原direct排空和GPU0修复后，按NVIDIA建议执行有身份、拓扑、双次空闲检查的单卡reset，失败即不启动no-world；新观察器PID`3583081`存活、5项测试通过，但修复与reset均**未执行**。

**16:45月度运行门复核。** [机器快照](frozen_indices/robotwin_runtime_snapshot_20261022_1645.json)确认Qwen seed-1训练12,197/75k、VAM2 Flow36训练8,055/75k，Qwen seed-0 direct仍15/50任务完整且3个活跃任务回合持续增长；唯一失败项为已隔离的GPU6 Xid109基础设施事件。GPU6今天仍仅有已知3次Xid，八卡均被原合同占用，未抢占现有训练加开新作业。恢复器新增双次空闲防误重置与重置后回执模拟验证，现**7项测试通过**；等待原direct自然排空，GPU0同seed修复及GPU6 reset尚未执行，月度正式闭环和同协议WAM1基线仍未验收。

**16:55接续级联风险已设门控恢复。** [下游报告](ROBOTWIN_QWEN_DIRECT_DOWNSTREAM_RESTART_GATE_20261022.md)确认原Qwen控制器因唯一基础设施失败停止后，旧`launcher.pid`与`STOPPED`状态会让VAM2 Flow36训练/评测、Qwen seed-1/seed-2评测及正式统计等等待队列陆续退出。GPU0恢复器已在新控制器身份核验后原子更新PID标记；独立监督器只对白名单内、因本次上游停止而退出的8个队列各恢复一次，其原GPU资源门和协议审计保持生效。两只只等待进程PID`3594835`/`3596736`均已核验存活，13项测试通过，当前8/8下游队列原进程仍活跃；**恢复动作尚未触发**。这消除了已发现的自动接续单点，但月度成功率、WAM1对照与VAM2正式闭环仍待实际结果证明。

**16:57临时副本演练。** 使用当前真实基础设施事件/回合恢复日志和合成的其余49项摘要，[终态门](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_repair_gate_rehearsal_20261022.json)可达`READY`；[原调度器重开与认领代码](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_scheduler_reopen_rehearsal_20261022.json)在临时副本中保留30条旧回合，epoch1只重开`move_stapler_pad`并交给worker0。该演练没有GPU动作和真实49项未来摘要，不能冒充正式评测成功，只降低接续时的调度不确定性。正式Qwen配对、VAM2闭环和WAM1同协议门仍开放。

**17:02旧覆盖与正式前缀的质量边界。** [15任务逐项报告](ROBOTWIN_QWEN_FORMAL_PREFIX_CALIBRATION_20261022.md)核验Qwen direct正式前缀424/750、旧同15任务两回合覆盖22/30；`hanging_mug`旧2/2但正式18/50，`handover_mic`旧0/2但正式28/50。不同接受seed/指令和任务顺序意味着这不是同协议配对差值，更不是50任务正式总成功率；旧62/100仅是初筛。完成任务的累计阶段耗时以`running`73.8%和`waiting_obs`15.6%为主，模型推理等待计数约2.6%，因此本月优先保住原生rollout持续运行和严格配对，不靠缩短策略查询或降RT32伪造吞吐。最终质量门仍需Qwen/VAM2各2500回合及同seed审计。

**17:19基础设施修复鲁棒性。** 正式Qwen direct从15项增至16/50项完成，`open_laptop`50回合摘要核验为36/50；这仍是任务顺序前缀。[多失败GPU6门控回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_repair_20261022/multi_watcher_handoff.json)证明等待器已切换为PID3620971且未中断活跃作业，双失败调度重开临时演练和20项相关测试通过。它只处理每项三次无策略结果、同seed的GPU6观测故障；当前真实失败仍只有`move_stapler_pad`一项，GPU0重放、GPU6安全reset及两臂2500回合正式后验都未执行。VAM2 Flow36仍在75k途中，WAM1同协议资产也未补齐。

**17:22历史LIBERO原始产物复核。** [当前主机资产回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/libero_september_raw_artifact_availability_20261022.json)核查9月反事实E1/E2D、world gate和同设备seed0四组报告所引用的4个原始`paired_summary.json`均不在该仓库结果目录，`/9950backfile`未挂载，独立盘也未找到相应结果名。现存[9月结果报告](RESULTS_UPDATE_20260924.md)可追溯当时的汇总数字，但在本机不能复算逐回合配对p值、替代目标行为或视频审查；G1和相关论文原始证据的最终复现包应等原结果盘/备份恢复。此缺口不影响当前正在运行的Qwen/VAM2训练和RoboTwin正式回合。

**17:23正式评测长尾原因。** [16任务回合步数审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_failure_step_budget_20261022.json)确认正式Qwen direct已完成800回合的340次失败均达到RoboTwin对应任务步数上限，消耗累计动作步71.8%。这为正式评测长尾提供结构性解释，但既不能从动作步换算实际控制Hz，也不能通过缩短失败回合改变冻结成功率分母；完整50×50、同seed no-world与VAM2仍待终态。

**17:36正式进度与VAM2新best。** Qwen direct第17项`pick_diverse_bottles`的[原始摘要](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/robotwin_qwen_flow36_full50n50_20261022/qwen_flow36_direct_75k_best__demo_randomized/formal_full50n50_20261022/tasks/pick_diverse_bottles/summary.json)核验50/50回合完整、37次成功，GPU6已交接`place_a2b_left`；调度器17完成、1项基础设施失败、29待领、3在跑。新增[前16任务失败动作步排序](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_16task_failure_cost_ranking_20261022.json)说明四项任务占前缀失败步52.2%，仅为后续轨迹诊断优先级。[VAM2前20次验证审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_full75k_live_val_trend_step10000_20261022.json)核对新best step9,500 MSE`0.04412825`，这不是VAM2闭环质量门通过。

**17:46 VAM2开环简单基线。** [同固定80验证窗口的保持位姿结果](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_vam2_flow36_fixed80_hold_pose_20261022.json)为全36步MSE`0.04644964`，当前Flow36 step9,500 best`0.04412825`仅低约5.0%；[训练collator两窗口逐值校验](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_vam2_flow36_fixed80_hold_pose_collator_check_20261022.json)通过。这是VAM2早期质量风险而非正式失败：缺少Flow实际执行前12步和逐窗口配对误差，80窗口仅覆盖19/50任务族。继续完成75k并运行同seed 50×50闭环；本月VAM2质量门在真实结果到来前仍为未验收。

**17:56 VAM2新best和诊断边界。** [step10,500当前best与固定80窗口简单基线](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_best_vs_fixed80_hold_step10500_20261022.json)分别为MSE`0.04226029/0.04644964`，相对改善约9.0%，仍未给出实际执行前12步或闭环结果。早期best的独立导出通过权重SHA复核，但[隔离CPU推理](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_early_cpu_probe_20261022/feasibility.json)受Wan CPU混合精度路径限制，未获得模型分段误差；此事不构成GPU训练故障证据。VAM2 75k与正式50×50质量门继续保持未验收。

**17:59 VAM2同面板学习曲线边界。** [L1/Flow36各21次验证配对审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through10500_20261022.json)确认实际配置的split、36步、80批验证及动作统计一致；step10,500开环MSE分别为`0.02675697/0.04226029`，Flow/L1比1.58，较step500的2.03收窄。这个差距需要后续25k/75k复核和前12步/逐任务闭环诊断；旧L1低MSE而50×2仅3/100，不能把配对开环曲线当作VAM2正式成功率。月度VAM2质量门仍开放。

**18:06 第18项正式任务与新训练best。** [GPU0交接审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task18_handoff_20261022.json)确认Qwen direct的`pick_dual_bottles`50回合完整、44次成功、接受seed唯一，GPU0已认领`place_a2b_right`；目前18/50任务完成、1项基础设施失败、28待领、3在跑。Qwen seed-1 no-world step15,000新best验证MSE`0.00468504`与日志一致。上述均为任务前缀和训练开环证据，正式两臂各2500回合及VAM2配对闭环尚未完成。

**18:09 月末排期边界。** [三seed关键路径敏感性](ROBOTWIN_FLOW36_THREE_SEED_CRITICAL_PATH_20261022.md)使用历史75k训练耗时和正式direct已完成18项的任务服务时长，估计严格串行完成seed-1/2剩余训练及各自双臂50×50在当前前缀平均吞吐下约需237.4小时，超过本月日历窗口约15.5小时，且未计seed-0及VAM2剩余正式评测。模型与任务混合会使该估算变化；它只说明10/26和10/28是条件节点。维持运行中资源合同，依据完整结果和真实空闲卡安排可验证的并行，不把月底时间节点当作质量门通过。

**18:25 VAM2开环质量风险更新。** [同固定80窗口的L1/Flow36至step12,000配对审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through12000_20261022.json)显示当步Flow MSE`0.05849772`，高于旧L1`0.02433063`及保持位姿`0.04644964`；Flow迄今best仍为step10,500的`0.04226029`且指针正确。保留75k原训练与自动best选择，在25k复核趋势，不能用此早期反弹代替正式闭环失败判定。[当前原split的39族/77窗口简单基线](ROBOTWIN_CURRENT_VAL_FAMILY_PANEL77_20261022.md)已独立CPU审计，但尚无模型在该面板上的误差，不能与当前80窗口模型MSE交叉相减。月度VAM2正式质量门依然未验收。

**18:31 P0原始资产与资源复核。** [WAM1资产准备记录](WAM1_BASELINE_READINESS_20261004.md)进一步核对10月5日开发快照和证据归档，均无原始WAM1加载器/权重、旧LIBERO `episodes.jsonl`或反事实`paired_summary.json`；归档内训练`summary.jsonl`不能替代这些逐回合闭环记录。主机只读`nvidia-smi`显示8张A100仍被当前训练/评测占用，原控制器、trainer与评测master均存活；18:30 Qwen direct为18/50任务完成、1项基础设施失败、3项在跑，Qwen seed-1约16,607/75k，VAM2约12,298/75k。现阶段保持已授权队列推进，P0 WAM1同协议基线和旧原始证据仍等待外部资产恢复。

**18:36 VAM2下一验证点。** [25次同面板开环审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through12500_20261022.json)确认step12,500 Flow MSE`0.05740736`，较上个点略回落但高于保持位姿`0.04644964`；best仍是step10,500 `0.04226029`。旧L1同一步`0.02106579`，不能因其开环更低就把旧50×2覆盖`3/100`改写为正式结论。VAM2质量门继续等待75k和同seed完整闭环。

**18:40 Flow36失败轨迹接续。** [诊断队列](VAM2_FLOW36_CLOSEDLOOP_TRACE_QUEUE_20261022.md)已完成源码/资源/权重身份门禁和5项L1/Flow CPU定向测试，PID`3695362`在主机核验存活，等待VAM2正式50×50与L1轨迹队列终态；目前未使用GPU，也没有Flow36轨迹结果。后续两任务×两回合的同seed视频与动作记录只用于解释质量门，不替代或补充2500回合正式分母。

**18:52 两条活跃线的下一检查点。** [Qwen第19项原始摘要审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task19_handoff_20261022.json)PASS，调度器19/50任务完成、1项基础设施失败、3项在跑；该任务26/50成功、24次失败均耗尽400步且最终未进入目标带，不能作为总体率或失败根因。[VAM2第13,000步同面板审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through13000_20261022.json)显示Flow MSE`0.05427540`回落但仍高于保持位姿基线，best仍为10,500步。正式两臂各2500回合、VAM2终态与WAM1同协议基线仍未验收。

**19:05 P0原始证据缺口与活体资源门。** [当前主机准备记录](WAM1_BASELINE_READINESS_20261004.md)新增已挂载`/data`的完整精确文件名遍历，未找到`libero_10/episodes.jsonl`或`paired_summary.json`，故旧LIBERO逐回合复核及WAM1同协议比较仍须外部恢复。Qwen seed-0 direct三任务的recovery sequence与有效回合继续增长，VAM2与seed-1训练器及相关控制器宿主进程存活；八卡均有既定工作负载。P0控制频率探针保持隔离等待，避免与训练/正式评测共卡污染墙钟频率。[VAM2第13,500步同面板审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through13500_20261022.json)仍只支持开环趋势，不改变月度闭环质量门未验收的判定。

**19:14 VAM2回落但质量门不变。** [第14,000步同固定80窗口审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through14000_20261022.json)确认Flow36 MSE`0.04363986`，重新低于保持位姿基线6.0%，但没有刷新step10,500 best`0.04226029`，旧L1同一步仍为`0.02180404`。这排除了把step12,000单点反弹直接视为持续发散的简单解释，不证明VAM2替换已达到Qwen闭环质量；匹配75k、部署和50×50正式配对仍是未完成P0。

**19:27 VAM2早训best更新。** [第14,500步同面板审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through14500_20261022.json)确认Flow36新best MSE`0.03950112`，[断点完整性回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_live_best_step14500_20261022.json)PASS并冻结模型、optimizer及RNG文件身份。较旧best改善6.5%，但固定80窗口只覆盖部分验证任务，真实部署闭环质量仍未知；75k和同accepted seed正式2500回合的月度验收条件不变。

**19:32 Qwen正式direct第20项。** [任务交接审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/qwen_direct_formal_task20_handoff_20261022.json)PASS：`place_a2b_right`50回合中18次成功，32次失败均达到原生400步；accepted seed唯一且GPU0已交下一任务。调度器20/50完成、3在跑、1项基础设施失败、26待领。[累计计时审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_qwen_formal_direct_timing_prefix_20261022_1932.json)只核算已完成1000回合，不将单臂任务前缀代替Qwen两臂正式同seed成功率或VAM2质量结果。

**19:39 VAM2质量边界复核。** 第15,000步[固定面板审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_l1_flow36_matched_val_through15000_20261022.json)显示Flow36 MSE反弹到`0.05383868`，best仍为14,500步`0.03950112`。同一80窗口短间隔波动显著，学习率与显存记录未显示突发故障；月度VAM2主干替换效果仍必须由完整75k和同seed闭环判断。

**19:55 原始基线资产与自动验证。** [WAM1候选文件身份审计](frozen_indices/wam1_user_checkpoint_candidate_audit_20261022_1954.json)确认用户提供的根目录`pytorch_model.pt`可读，但大小/哈希均不是历史WAM1 slim checkpoint；缺原加载器、旧LIBERO逐回合参考及经核对的仿真资产，同协议WAM1产品基线仍未运行。[VAM2第15,500步自动配对审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_validation_watch_20261022/through15500.json)连续事件核验通过，该步MSE`0.06328771`、best保留14,500步`0.03950112`；训练继续，正式50×50和VAM2质量门仍未验收。

**20:00 WAM1候选结构核验。** [导出和逐张量回执](frozen_indices/wam1_user_checkpoint_slim_derivation_20261022_2000.json)显示所给完整权重可按项目原规则精简到与历史部署包**相同大小和参数数**，且衍生权重对该源文件的1078个推理相关张量逐一相同；衍生SHA却与历史WAM1 slim不同。模型训练来源、配置、原loader和旧LIBERO逐回合证据仍未验证，因此不能替换历史产品基线或将旧97.45% LIBERO汇总转移给它。当前这项工作只推进了候选权重的结构与衍生完整性门，月度同协议WAM1闭环门仍开放。

**20:04 VAM2质量监测连续性。** [第16,000步自动审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_flow36_validation_watch_20261022/through16000.json)记录Flow36 MSE`0.04241324`，较第15,500步`0.06328771`回落且低于同面板保持位姿基线；best仍为第14,500步`0.03950112`。75k训练和正式同seed50×50尚未完成，月度VAM2质量门不因此通过。

**20:06 WAM1候选运行前门。** [本机依赖核验](frozen_indices/wam1_user_checkpoint_load_preflight_20261022_2006.json)确认独立候选只有权重，缺原运行配置/统计及模板LAM、DINOv3预训练资产；原loader和历史逐回合LIBERO参考也缺失。未将结构相似的文件拼装成未验证的生产模型；同协议产品成功率和运行时门保持开放。

**20:15 WAM1候选隔离诊断。** [重建资产、CPU加载、状态覆盖及合成动作回执](frozen_indices/wam1_candidate_reconstructed_cpu_probe_20261022_2015.json)通过，当时曾临时修复原代码BF16输出到NumPy的类型故障；为维持正在运行的正式源码冻结合同，随后将补丁及2项通过的定向测试迁入隔离诊断包，主仓库恢复原哈希。诊断配置与统计不是候选权重的原运行文件，合成单步动作不构成LIBERO闭环，衍生权重仍与历史WAM1哈希不同。月度产品基线质量/速度验收保持开放；正式训练、RoboTwin评测未为此抢占GPU。

**总体判定：月度目标尚未完成。** 已有严格的LIBERO三seed负结果、工程兼容与有界效率证据；产品成功率优于WAM1、正式RoboTwin配对闭环和VAM2 provider闭环尚无充分证据。

**20:22 WAM1候选默认十步前向。** [隔离CPU回执](frozen_indices/wam1_candidate_tenstep_cpu_probe_20261022_2022.json)核验诊断配置下10步Flow返回有限动作，修正了只能单步验证的工程缺口；历史产品权重SHA、原配置/统计和可执行LIBERO同协议环境仍未恢复，月度WAM1成功率/速度门不变。

**20:38 正式源码冻结门恢复。** [机器回执](frozen_indices/formal_source_freeze_recovery_20261022.json)证明主仓库输出映射SHA回到冻结值，seed-0正式评测、seed-1训练/评测和VAM2训练的只读预检全部通过；WAM1诊断版修复另存，且[隔离10步前向](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/wam1_candidate_runtime_bundle_20261022/diagnostic_cpu_action_probe_tenstep_frozen_safe.json)仍通过。此项避免正式no-world接续被源码哈希门拒绝，不产生新的成功率或改变月度验收判定。

**20:45 下游队列预检。** [六个静态预检回执](frozen_indices/downstream_static_preflight_20261022.json)均PASS，覆盖seed-2训练/评测、VAM2配对评测、正式统计、控制频率和Flow36轨迹诊断；未占用新GPU。它只排除了当前源码/配置/资产静态门问题，完整训练、每臂2500回合、GPU6基础设施修复和最终统计仍未验收。

**10/23 WAM1 slim 身份纠正。** 用户指定路径 `/data/models/AcrossWAM2.0/pytorch_model.pt` 已恢复为历史 WAM1 slim 文件：大小 `4,184,989,936` bytes，SHA-256 `02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578`，1078 个推理键、1,472,646,976 个参数；[机器回执](frozen_indices/wam1_exact_slim_identity_current_host_20261023.json)记录逐项结果。此前 10/22 19:54–20:00 对同一路径 5.83GB 完整权重的身份审计已标记为 superseded。当前仓库 loader 在隔离诊断配置下 CPU smoke 通过，原始 WAM1 loader、历史 LIBERO episode 参考和匹配仿真环境仍缺，因此只关闭“正确权重身份”子门，尚未产生 WAM1 闭环成功率。
## 2026-10-23 训练与正式评测进展补记

- 用户提供的 `/data/models/AcrossWAM2.0/pytorch_model.pt` 已完成精确身份复核：文件大小 `4,184,989,936` bytes，SHA-256 `02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578`，1078 个 `policy_backend.*` 键和 `1,472,646,976` 参数，与历史 WAM1 slim 合同一致。当前仓库 loader 的 CPU smoke 通过；原始 WAM1 loader、LIBERO 同协议环境及旧回合参考仍未恢复，故 WAM1 P0 闭环门保持 OPEN。
- Qwen seed-1 Flow36 no-world 已完成 75k 并保存 final，direct-world 已由控制器接续训练。Qwen seed-0 direct formal 的四个基础设施失败任务已写入 epoch-1 重开计划；GPU0 修复 worker 已启动，修复期间调度器显示 46 个任务完成、1 个执行中、3 个待执行。正式 50×50 结果尚未闭合。
- VAM2 Flow36 75k 线保留到 step65000 的完整断点，因 Qwen formal 优先级暂停；修复完成后从该断点续训。主仓库 output mapper 已恢复冻结 SHA `e5e8a780529683883d4e3c52f8c75681307efce9e6f4d95856bdaa425984773e`，BF16 诊断修改不进入主源码。

## 2026-10-24 原生渲染故障与并行续训

- Qwen seed-0 direct 正式评测仍有46/50任务完成。GPU0的epoch-1重试在`move_stapler_pad`原accepted seed上3次、`place_fan`上2次均停于`waiting_obs`，内核同期记录对应原生渲染PID的NVIDIA Xid 109 `CTX SWITCH TIMEOUT`。修复worker已停止，未把基础设施故障记成策略失败，也未改写已完成回合。
- GPU0空闲后两次身份/占用检查通过，但驱动拒绝单卡重置（`In use by another client`）；正在运行的Qwen四卡训练进程仍持有`/dev/nvidia0`，不能在训练期间强制清理。GPU4/7被其他VLLM服务占用，GPU6也有其他进程。
- VAM2 Flow36使用同一冻结配置和完整`steps_65000`模型/优化器/调度器/RNG断点，经[GPU0恢复控制器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_vam2_flow36_gpu0_recovery_20261024.py)在GPU0恢复，训练日志确认`Resumed full training state ... at step 65000`并前进到65001/75000。该控制器在Qwen正式评测重启时抢占让卡。此项只说明训练恢复，VAM2正式质量门和闭环率仍未完成。

