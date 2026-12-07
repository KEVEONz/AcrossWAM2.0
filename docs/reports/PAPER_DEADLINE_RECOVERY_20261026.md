# AcrossWAM2.0：10 月 31 日论文交稿关键路径（更新于 2026-10-28 12:50 CST）

**10月28日12:50原始证据恢复**：用户提供的[LIBERO压缩包](/data/models/AcrossWAM2.0/libero10_3seed_4arm_raw_episodes.zip)含12份历史逐回合JSONL，逐文件SHA-256与冻结聚合一致；[独立复算回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/libero10_raw_episodes_verified_20261028/audit.json)覆盖1200回合、精确配对及1万次层次bootstrap，状态`PASS_RAW_EPISODES_AND_RECOMPUTED_STATISTICS`。英中稿已修复下方历史快照中的“原始回合缺失”表述；[当前11页PDF](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_raw_recovered/acrosswam2_v1.pdf)与[构建清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_raw_recovered/build_manifest.json)三项审计均PASS。原特征JSON、人工/合作者审校和正在运行的RoboTwin/VAM2门仍未完成。原文的09:57及更早记录保留为当时快照；10/30正文冻结、10/31交稿节点保持。Qwen v6固定种子复现故障与后审计`FAIL`见[当前逐日日程](/data/models/AcrossWAM2.0/docs/acrosswam2_schedule_update_20260922.md)，不能把运行前缀纳入论文成功率。

**10月28日09:57摘要证据强度修订**：英中摘要已把“两个预测器降低离线误差”明确限定为**留存的seed-0验证摘要所报告的结果**，因为原128样本特征JSON和身份在本机缺失；LIBERO三seed成功率、差值及区间均未改。[新版11页PDF](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_abstract_provenance/acrosswam2_v1.pdf)和[构建清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_abstract_provenance/build_manifest.json)已生成，来源引用/图表、LIBERO主数值、RoboTwin/VAM2边界审计均PASS，TeX最终日志无未定义引用、溢出或错误。PDF仍为内部草稿；原逐回合LIBERO文件、特征原始记录及人工/合作者审校仍待补。

**10月28日09:03数值纳入窗口修正**：[最新逐日日程](/data/models/AcrossWAM2.0/docs/acrosswam2_schedule_update_20260922.md)按三臂各自吞吐重算关键路径：09:02:27 Qwen v6为203/235/259个有效回合，各2/2/3个完整任务，seed-2 no-world为14,403/75,000步。最慢的baseline12近15/30/45分钟约0.93/1.10/1.13回合/分钟，剩余2,297回合机械估计约34–41小时，故旧“10/29早晨完成”预测撤销。**10/29 18:00改为状态检查点；10/30 12:00为最后一次完整审计结果纳入窗口；10/30 18:00冻结英中正文/PDF；10/31交稿。**所有新增率必须来自完整50任务×50接受种子及独立postflight PASS；超过窗口的实验继续运行并列未完，不用前缀估计成功率。以下早于09:03的时间与预测均为历史回执。

**10月28日09:00预审修订**：[最新11页PDF](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_feature_provenance/acrosswam2_v1.pdf)和[构建清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_feature_provenance/build_manifest.json)已同步英中稿：删去没有登记来源的“预注册”措辞；特征诊断说明使用seed-0 E2D/E2R验证最优step14,000/12,000，四行MSE按描述性精度展示；明确旧报告引用的原始特征JSON和样本身份在当前主机缺失，不能重算配对不确定性。PDF仍为11页，静态引用/输入、LIBERO主结果、RoboTwin/VAM2/原始证据边界三项审计均PASS；LIBERO主成功率未改。以下08:47及更早回执保留为历史快照。

**10月28日08:47交稿入口复核**：当前应从[10月28日交付说明](/data/models/AcrossWAM2.0/docs/manuscripts/README_20261028.md)、[最新11页PDF](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_paired_figure/acrosswam2_v1.pdf)与[构建清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028_paired_figure/build_manifest.json)取稿；下列02:51及更早段落是历史回执，不再代表最新PDF或实验进度。当前PDF已纳入三seed LIBERO配对差值图，构建、数值与扩展声明审计PASS；[复现索引](/data/models/AcrossWAM2.0/docs/manuscripts/reproducibility_index_20261028.json)仍为`PARTIAL_OPEN_ACCEPTANCE`，因为12份原始LIBERO回合文件在本机未找回且新闭环评测未完成。[08:46逐日日程](/data/models/AcrossWAM2.0/docs/acrosswam2_schedule_update_20260922.md)核验Qwen seed-2无世界训练13,935/75,000步、栅格v6三臂合计631/7,500有效回合，全量postflight仍`PENDING`。八卡均在用，VAM2四卡训练和GPU6隔离烟测均按资源门等待；月底稿只收通过完整审计的新增结果，10/29 18:00未通过的内容保留为未完实验，不用前缀推算成功率。

**10月28日02:51写作与构建实绩**：英文稿和中文对照已同步修订，明确区分Qwen已审计的单臂 `511/2500`、正在运行但postflight待完成的确定性Flow三臂、VAM2探索性 `0/48` 对同键Qwen `16/48`，以及仅单场景的专家抓取几何oracle诊断。新[11页PDF](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028/acrosswam2_v1.pdf)已生成；[构建清单](/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028/build_manifest.json)核验源文件/引文、LIBERO数值、RoboTwin/VAM2数值边界均PASS，最终TeX无未定义引用、overfull或错误。Qwen三臂只有 `295/220/236` 回合前缀，seed-2 no-world约 `2382/75000` 步，VAM2四回合探针仍待独占显存。10/28 18:00主结果与10/29 18:00追加结果只收完整postflight PASS的数值；10/30冻结文稿与PDF，10/31交付月底稿及未完成实验清单。

**10月28日02:36 VAM2动作接口反事实**：[机器审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_oracle_grasp_replay_audit_20261028.json)显示，原VAM2同场景动作前156步无抓取；保留前30步、此后注入测试场景专家抓取几何的隔离重放在step51接触瓶身，抬升目标增至1.03 m后于step140触发任务成功。这证明该场景的低层动作接口可完成任务，给出下一模型修复方向；**专家几何注入属于测试场景oracle，不能作为VAM2模型成功回合或任何论文成功率分子**。月底稿仅将此作为诊断与质量限制，正式结果门仍要求模型自己闭环及全量postflight。

**10月28日02:23 VAM2故障证据纳入边界**：[同场景抓取/接触审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/vam2_same_scene_grasp_contact_audit_20261028.json)显示，同接受种子`100000`的专家成功且闭爪时左指尖接触瓶身；VAM2前156步冻结动作重放中瓶身不动、只接触桌面，闭爪末端距专家实际闭爪位姿23.48 cm、方向差81.75°。这是单场景失败机制诊断，不能纳入RoboTwin成功率表或宣称已修复。旧探针接触布尔字段曾漏报；02:25已修正关节指尖链接匹配并重启等待控制器，未来完整结果仍用原始接触列表和URDF复核。论文月底稿可将其写为VAM2质量限制及下一步修复依据；Qwen三臂全量postflight仍PENDING，seed-2 no-world训练约1773/75,000步。

**10月28日01:57日程与纳入门更新**：[逐日日程](../acrosswam2_schedule_update_20260922.md)现按实测列为Qwen固定Flow三臂十名worker（4/3/3），最近进度`229/178/181`有效回合、完成任务`3/2/2`，三臂全量与最终postflight均未完成。seed-2 no-world正式75k已到1239步，最近完整验证点为step1000、`val/action_mse=0.0482823057`；direct-world正式75k仍在其后。VAM2完整物体探针等待GPU6独占空闲，现有24帧离线训练/部署预测一致性仅能排除同输入路径的明显数值分叉，不能算闭环修复。10/28 18:00及10/29 18:00两次论文数值纳入门保持：只接受全量、来源与postflight审计PASS的结果；10/30冻结正文及PDF，10/31交付有证据边界的月底稿。

**10月28日01:49训练与评测接续**：[逐日日程](../acrosswam2_schedule_update_20260922.md)核验Qwen固定Flow三臂经资源扩容后分别有4/3/3名活跃worker，三名追加worker的独立来源/协议证据已保存；原50×50全量门保持不变。seed-2 no-world训练的step1000完整检查点与验证`val/action_mse=0.0482823057`通过，但75k训练仍在进行，不能把离线MSE写作RoboTwin成功率。正式三臂最新只是`227/175/179`回合前缀，10/28 18:00与10/29 18:00仅纳入届时审计PASS的数值。

**10月28日01:44评测资源扩容**：[逐日日程](../acrosswam2_schedule_update_20260922.md)记录Qwen固定Flow的ensemble12与replan24各新增一名受显存保护的辅助worker，三臂各3 worker、原50×50协议及来源门不变。原作业和seed-2训练继续；目前三臂只有前缀回合，postflight仍PENDING。并行度增加尚不能证明10/28或10/29全量审计一定完成，论文数值截止与证据边界不变。

**10月28日01:33最新数值门复核**：[逐日日程](../acrosswam2_schedule_update_20260922.md)核验seed-2 no-world 75k 已到740步，step500验证与完整断点通过；固定Flow三臂正式评测分别216/168/166个有效回合，各仅2/50任务完整，两份postflight仍PENDING。VAM2物体/接触诊断仍待GPU独占门。10/28 18:00、10/29 18:00不因队列正在运行而放宽全量审计或来源门；10/30冻结英中正文并复核PDF，10/31交付附证据索引和未完成清单的月底稿。若新增数字晚于纳入门，通过审计后进入后续修订，不把训练MSE或部分回合写成闭环成功率。

**10月28日01:12排期校准**：[最新逐日日程](../acrosswam2_schedule_update_20260922.md)核验seed-2 no-world 75k正式训练已到222步，Qwen固定Flow三臂累计`201/156/156`有效回合、各仅2/50任务完整、最终审计仍PENDING。GPU6的瞬时0 MiB窗口在30秒后出现767 MiB外部占用，未满足VAM2诊断连续120秒独占空闲门，控制器回到等待，完整物体/接触/视频轨迹尚未生成。当前训练条约2.7秒/步，单臂75k剩余粗估约56小时；第二臂还在其后，因此seed-2两臂完训和三seed RoboTwin统计不应列为10/31稿件的必备结果。三臂评测可能延至10/30–31；10/28 18:00与10/29 18:00纳入门只接收当时完整postflight与来源审计PASS的数值，未完成者列为限制并继续运行。

**10月28日01:03统计纳入门**：新三臂全量评测完成后，[独立CPU统计入口](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/summarize_qwen_detflow_formal_v5_20261028.py)自动核验两份postflight及每任务summary SHA，再输出按任务层级抽样的率/差值区间与两比较Bonferroni区间；50×50合成链路已测通。三臂接受种子独立，不能把该差值写成逐seed配对检验。当前等待状态不产生任何可纳入主稿的新成功率。

**10月28日00:58长训启动更新**：seed-2两组200步冒烟均已通过冻结验证门与导出/检查点验收，no-world正式75k已真实到step9；direct-world正式75k仍排在该臂之后。Qwen新三臂仍只有部分回合（最新`193/151/152`），因此10/31稿件的可报告闭环率范围没有因训练启动而扩大。后续数字必须以全量评测审计和权重/源码SHA为准。

**10月28日00:41新训练终态**：seed-2 no-world 200步冒烟已通过两次验证与完整检查点/导出门，direct-world 200步冒烟已开始；这将原本等待三臂评测结束的训练提前，但仍远未达到两臂75k及其闭环统计。10月31日论文只描述确已完成的训练阶段，不把冒烟MSE或新三臂部分回合写成成功率。[最新日程](../acrosswam2_schedule_update_20260922.md)保留实时门禁。

**10月28日00:29训练并行更新**：[seed-2共址接续器](/data/vam2_backbone_swap_20261018/experiments/run_scripts/run_flow36_seed2_colocated_20261028.py)已在GPU1/2/3/5启动原配置no-world 200步冒烟并真实到step27，四卡加载后仍各余12.6–14.1 GiB；同期Qwen固定Flow三臂正式评测继续到`177/140/138`有效回合、失败任务0。训练提前开始不改变正式结果的纳入门：seed-2两臂75k、对应2500+2500同种子闭环、当前三臂完整审计未完成前，仍不得报告三seed RoboTwin统计。月底稿按[最新日程与快照](../acrosswam2_schedule_update_20260922.md)写已证实的结果。

**10月28日00:16排期复核**：[逐日日程](../acrosswam2_schedule_update_20260922.md)及其[冻结快照](frozen_indices/daily_schedule_state_20261028_0016.json)显示，固定Flow三臂仍只到`164/132/130`个有效回合，各2/50任务完整，正式审计均未PASS。seed-0 no-world同种子主消融已排在参考三臂之后优先接续；seed-1两臂闭环等主消融完成，seed-2训练等三臂完整审计与四卡准入，三者目前都未产生新正式结果。故10/28 18:00主结果门仍以已审计的旧direct `511/2500`为可用RoboTwin全量数，10/29 18:00只接受届时真正完成的新增审计；月底稿不能预填三seed或VAM2成功率。VAM2中止前缀已证实动作送达和末端跟踪，但缺物体接触/完整回合，故只进入诊断记录，不进入论文成功率表。

**10月27日23:32滚动修订**：旧Qwen direct `511/2500=20.44%`仍是唯一完成审计的全量Qwen率。固定Flow采样的12步原控制、12步动作融合、24步单独重规划三臂已并行运行完整50×50；截至[冻结快照](/data/models/AcrossWAM2.0/docs/reports/frozen_indices/daily_schedule_state_20261027_2325.json)分别116、104、99/2500回合，前缀不纳入论文总体成功率。按历史吞吐粗估，三臂可能在10/29凌晨至晚间依次完成，重试可能顺延到10/30。因此下文10/28 18:00的主结果门按旧已审计结果锁定结构；10/29 18:00只纳入当时已完成的正式审计，晚到的新三臂结果进入10/30有来源核验的修订，不为赶截稿填预测数。旧seed-2训练控制器已于10/23停机；新隔离源码接续器于23:32核验为`WAIT_FORMAL_V5`、不占GPU，待三臂审计PASS及四训练卡资源门后才开训，不能写作正在训练。月底稿不以seed-2/VAM2/WAM1的未完成结果为前置条件。实时状态以[正式进度](/data/models/vam2-data-1/AcrossWAM2.0_migrated/eval_runs/qwen_deterministic_formal_v5_20261027/formal_progress.json)和[逐日日程](/data/models/AcrossWAM2.0/docs/acrosswam2_schedule_update_20260922.md)为准。

## 当前判断

**可交付目标**：10 月 31 日前完成一版英文论文全文、中文对照稿、可编译 PDF、结果来源索引与逐项证据边界，供作者/合作者审阅。现有英文稿已是 10 页完整稿，LIBERO-10 三训练 seed 主结果及方法、讨论、图表均已写入；2026-10-26 更新了 RoboTwin 已审计的 Qwen direct 单臂结果与 VAM2 探索性失败信号。此目标不等于投稿验收通过，也不预设任何未完成实验的结果。

**本月原实验目标不能整体承诺完成**：Qwen seed-0 direct 的默认栅格 50×50 审计已 PASS（511/2500）；旧 no-world 同种子尝试因两个任务的专家可行性重放失败未能完成，新确定性Flow参考三臂与后续同键 no-world 队列仍在运行/等待，配对审计尚无结果。VAM2 Flow36 seed-1 的两组不重叠试评为 0/48，同键 Qwen direct 16/48；正式 50×50 尚在等待可用的完整baseline配对和独占显存。Qwen seed-1 双臂与 VAM2 seed-1 的 75k 训练及最佳权重导出已完成，但 seed-1 闭环、多 seed RoboTwin 结论、同协议 WAM1、端到端控制频率与 VAM2 质量改善仍无充分证据。论文必须按这些边界写。

## 交稿节奏与硬截止

| 日期（北京时间） | 论文交付 | 实验并行与纳入门 |
| --- | --- | --- |
| 10/26 | 英文/中文稿的已完成结果同步更新；新 PDF 与源文件、LIBERO 数值检查通过。冻结术语与主结论：适配器式接口及受控预测特征路由，Residual 成功率增益未获支持。 | no-world 保留运行与原回合；只定位两个专家预检重放失败，不把它们记为策略失败。 |
| 10/27 | 修订 Results 与 Discussion 的 claim–evidence 表；给出 RoboTwin direct 的完整协议、样本量与限制；准备图表/附录占位。 | 尝试按原接受种子恢复 no-world 失败项，全部 50×50 且 postflight PASS 后才能将配对差值纳入稿件。不能为赶稿换种子或混用旧 RT 协议。 |
| 10/28 18:00 | **主要结果纳入截止**。若 no-world 配对未 PASS，正文只保留已审计的 direct 单臂 511/2500，并将未完成配对明确写为限制。 | 若 baseline 配对 PASS 且八卡满足 VAM2 显存门，启动 VAM2 正式 50×50；否则保持等待。探索性 0/48 不写成正式率。 |
| 10/29 18:00 | **状态检查点**：记录逐臂回合、完整任务、失败、训练步数与资源占用；已通过全量审计的结果可提前并稿。 | 不用机械ETA或部分任务计算正式成功率；VAM2和seed-2闭环未完不作为交稿前置条件。 |
| 10/30 12:00 | **最后一次新增数值纳入窗口**：仅纳入当时已完成50任务×50接受种子、独立postflight PASS且来源可核验的结果。 | 尚未通过者列为未完实验，保持原协议继续运行。 |
| 10/30 18:00 | 冻结英文正文和中文对照；重跑 PDF、源文件审计、数值核对与全文人工逐项检查清单，供作者/合作者审阅。 | 冻结后新增实验进入修订清单，不无审计地临时改动主稿。 |
| 10/31 | 处理作者指出的事实、术语、图表与引用问题；输出月底版本 PDF、源文件、证据索引、开放问题清单。 | 不以月末日期自动宣称产品目标或全部科研验收完成。 |

## 当前稿件的证据边界

| 结论/结果 | 10/31 稿件处理 |
| --- | --- |
| LIBERO-10 三训练 seed E1/E2D/E2R/E2W | 主文核心；保留配对区间与 Residual 未获支持的结论。 |
| Qwen 75k direct RoboTwin 511/2500 | 可报告完整单臂成功率；不能单独推断 world-route 增益。 |
| Qwen no-world 同种子配对 | 只有 2500 回合与 postflight PASS 后才报告正式率、差值和配对统计。 |
| VAM2 Flow36 探索性 0/48 vs Qwen 16/48 | 明示 24 任务×2 种子的小样本质量警讯；不是全基准率，也不推断原因已被诊断解决。 |
| VAM2 50×50、Qwen seed-1 闭环、WAM1 同协议、端到端频率 | 未完成则列为限制/后续验证；不填预测数字。 |

## 已完成的本次写作检查

- 新英文稿：`iclr2027/acrosswam2_v1.tex`；中文对照：`docs/manuscripts/acrosswam2_v1_zh.md`。
- 本次 PDF：`/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028/acrosswam2_v1.pdf`，11 页；最终 TeX 日志无未定义引用、未定义标签、overfull box 或错误。
- 源文件/引文结构与构建清单：`/data/models/vam2-data-1/AcrossWAM2.0_migrated/paper_build_20261028/source_audit.json`、同目录 `build_manifest.json`，PASS。
- LIBERO 数值对稿：同目录 `libero_claim_audit.json`，PASS；RoboTwin/VAM2 单臂率、小样本与oracle边界的来源抽查见 `robotwin_claim_audit.json`，PASS。后者不替代正式评测postflight或同行审阅。

**仍需作者判断**：最终核心贡献定位、目标会议/期刊要求、所有引用的学术取舍、是否接受带有限制的月底完整稿。当前稿件可供审阅，但任何投稿决定须在作者核对全部结果后作出。
