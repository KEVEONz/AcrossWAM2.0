# AcrossWAM2.0 逐日日程与进展（2026-09-11—2026-10-10）

> 版本：v3.11；更新日：2026-10-12（§7 补 10/11 夜—10/12 凌晨 VAM2 教师验收与 RoboTwin 适应，并更新 E1-Flow 50×50 进度；v3.10 为 10/11 E1-Flow 预备结果与冻结协议评测启动；v3.9 新增 §7 10/8–10/10 实绩；§6 的 10/7 行同步正式 E1 终态）；保留 10月10日论文 v1 和月度验收截止日。  
> **9月11—21日是按实际日志/状态文件回填的已完成或“无独立验收记录”日程；9月22日及以后是滚动执行计划。** 本文件覆盖原 [`docs/acrosswam2_month_plan_20260911_20261010.md`](acrosswam2_month_plan_20260911_20261010.md) 的未来逐日安排；原文作为计划基线，不删除历史。  
> **10/7 17:50 起新主机（8×A100-PCIE-40GB）授权全部 8 卡**，本段以下为旧主机时期的资源约定，仅作历史记录。当时授权资源：物理 GPU **4/5/6/7 四卡**，0—3不在本轮白名单。按实时剩余显存准入，无需等待完全空闲，不占用/终止他人进程。**已完成的三卡 seed-0 对照固定不变**；后续同组多 seed 正式训练默认继续用5/6/7以保持effective batch96和resource-mode，GPU4可并行执行隔离的VAM2接口/评测。改为四卡DDP须先另立一致的新cohort，不得与旧三卡结果伪装为同资源合同。
> **模型定位已确认**：首版/论文主模型 backbone 为 **Qwen3.5-0.8B**。VAM2.0 接口是独立可选的世界模型/离线教师桥，不替换 Qwen 主干，也不要求 11–12B VAM2 在线部署。Qwen3-VL-2B C2 是次要跨 VLM 工程验证，不改变主干选型。

## 1. 截至 10月4日的已验证进度

1. **四臂成熟 seed-0 已完成**：E1/E2D/E2R/E2W 在同一数据清单、三卡 batch 96、25,000 steps 和 validation 选点下全部 status=0，best checkpoint 已按 SHA-256 导出。`val/action_mse` 分别为 E1 `0.0236088`、E2D `0.0238529`、E2R `0.0236912`、E2W `0.0240044`。E2R 优于 Direct/等容量动作头，但未优于 E1。
2. **未来特征评测已完成**：128个 held-out 样本上，E2R 在 0.2/0.4秒的 OpenCLIP feature MSE 为 `0.0651263/0.0694136`，均优于 persistence `0.0716530/0.1032471`；E2D 也优于 persistence。OpenCLIP 无像素级确定性 decoder，PSNR/SSIM/LPIPS 与 RGB 采样视频为 N/A，不能把 feature heatmap 称为生成视频。
3. **world 因果离线门已完成**：E2D/E2R learned gate 仅约 `0.0175`；E2R gate-zero、future-zero、batch-shuffle 对 action MSE 的影响为 `+0.178%/+0.397%/+0.277%`，证明有小幅依赖，但不足以构成闭环有效性主张。
4. **两套 seed-0 配对闭环已完成**：每臂同样的10任务×10回合、seed 0、chunk 8、validation-best 包。`libero_spatial` E1/E2D/E2R/E2W 为 **98/99/97/100**；非饱和 `libero_10` 为 **87/88/84/77**。在 `libero_10` 中，E2R 对 E1 为 −3pp、对 E2D 为 −4pp，exact McNemar 分别 `p=0.648/0.523`；既未显示收益，也不是统计显著负效应。E2D 对 E1 +1pp，`p=1.0`。**G3 Residual 核心贡献暂不通过，不能宣称残差预测提高成功率。**
5. **轻量化参数门已过，运行时门仍待测**：seed-0 validation-best E1/E2D/E2R/E2W 部署状态分别为 **880.203M/899.721M/899.721M/899.719M** 唯一参数，全部低于1.20B；对本地WAM1 Qwen3.5 slim的1,472.647M唯一参数，少40.23%/38.90%。这**不是**同硬件延迟、峰值显存或成功率优势证明。见[`参数审计`](reports/SEED0_PARAMETER_BUDGET_20260922.md)。
6. **工程基础与 VAM2 证据分级**：Qwen3.5-0.8B 已作为成熟四臂训练的主干；Qwen3-VL-2B 的真实 C1 通过、C2 尚未完成。用户提供的 9月21日 VAM2 技术汇报报告其侧已有 `VAMInput/VAMOutput` schema；本仓库的 WAM-owned `WAMInput/WAMOutput` v0.1、fixture bridge、会话隔离和 fail-closed 回退已通过 C6-FIXTURE，但尚未实际导入 VAM2 源码，也无可调用 VAM `forward()`/真实 golden sample，因而 C6-REAL 仍为 BLOCKED/NOT TESTED。详见 [`VAM2 C6 fixture report`](reports/VAM2_C6_FIXTURE_REPORT_20260924.md)。9月24日最新 AcrossWAM2 专项全量回归为 **98 passed, 2 warnings**。
7. **9月24日结果更新**：语言反事实中 E1 correct/shuffled/zero=`88/73/75`，E2D=`92/75/80`，两个模型的 shuffled/zero 均显著降低原任务成功率；world gate-zero 中 E2D `90/90`、E2R `83/82`，均 `p=1.0`。seed-0 同 GPU4 四臂复评为 `85/86/83/78`，继续不支持 residual 提升成功率。seed-1 四臂25k全部完成；validation MSE 为 E1 `0.0241579`、E2D `0.0237132`、E2R `0.0240053`、E2W `0.0234993`，E2R 没有 residual-specific 离线优势。见 [`9/24 results update`](reports/RESULTS_UPDATE_20260924.md)。
8. **9月26日多seed更新**：seed-1 GPU4闭环 E1/E2D/E2R/E2W=`79/92/89/90`；E2D对E1 +13pp、exact `p=0.01062`，E2R对E1 +10pp但`p=0.07552`，且仍未超过Direct/等容量对照。seed-2四臂25k已全部status=0，三seed离线 MSE均值 E1/E2D/E2R/E2W=`0.0238382/0.0239098/0.0239594/0.0236737`，residual仍无特异优势。seed-2 validation-best GPU4闭环已启动，最终G3待其完成。见 [`9/26 multi-seed update`](reports/MULTISEED_UPDATE_20260926.md)。

证据：[`docs/reports/MATURE_GPU567_SEED0_POSTFLIGHT_20260920.md`](reports/MATURE_GPU567_SEED0_POSTFLIGHT_20260920.md)、`results/eval_runs/libero/acrosswam2_mature_gpu567_paired/20260920_mature_gpu567_spatial_t10e10_chunk8/paired_summary.json`、`results/eval_runs/libero/acrosswam2_mature_gpu567_paired/20260920_mature_gpu567_libero10_t10e10_chunk8/paired_summary.json`、`results/deploy/*_mature_gpu567_s0_best/export_manifest.json`。



### 1.1 10月4日状态核对与 G3 结论

- seed-2 LIBERO-10 GPU4 postflight 在9月26日已终态 status=0；E1/E2D/E2R/E2W=`87/85/85/83`。
- seed0/1/2四臂共12个25k训练和12组100回合评测全部完成；通过精确 episode pairing、协议字段与12个validation-best部署包SHA-256核验的聚合为 [`mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`](reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json)。
- 三训练seed均值±样本SD：E1 `83.7±4.2%`、E2D `87.7±3.8%`、E2R `85.7±3.1%`、E2W `83.7±6.0%`。E2R未稳定超过E1/E2D/E2W，故 G3 residual-success **NO-GO**。E2D为描述性领先候选，但差值层次bootstrap区间包含0，不能宣称已确立因果 world-route 收益。完整判决见 [`G3_FINAL_DECISION_20261004.md`](reports/G3_FINAL_DECISION_20261004.md)。
- 10月1—3日计划项中，当前工作区未找到Qwen3-VL C2真实训练/续训、VAM2真实runner/golden或跨VLM迁移的终态证据；仅有Qwen3-VL C1 PASS 和 WAM侧VAM fixture PASS。`/9950backfile/zhangyafei/AcrossVAM` 是 VAM1.0仓库，不能当成VAM2源码。
- 10月4日Flow正式训练/评测没有结果；Flow四步对照协议与RoboTwin full-50 randomized闭环协议均已冻结，另完成RoboTwin数据split、loader fail-closed路径和论文数据审计。AcrossWAM2中英文稿v1/图/claim审计已建立，TeX/BibTeX工具不在PATH，尚未PDF编译。新增paired aggregator合成合同测试并完成全量CPU回归`126 passed, 2 warnings in 258.24s`。Flow定向CPU测试8项；协议freeze/verify PASS。当前GPU授权未放行，未启动新GPU作业。
- 参数量结论（约0.88–0.90B，较WAM1本地参考少约38.9–40.2%）已有证据；已定位并通过原WAM1 loader CPU materialization 的 LIBERO Qwen3.5 slim候选，但同协议闭环及端到端延迟/峰值显存仍未验收；RoboTwin策略结果未验收。AcrossWAM2中英文论文v1草稿已建立，但PDF编译和人工审校未完成。RoboTwin merged数据只读结构审计已提前于10/7完成（27,500 episodes、6,077,247 frames，三相机所有索引引用完整且样例可解码），报告为[`ROBOTWIN_DATASET_AUDIT_20261004.md`](reports/ROBOTWIN_DATASET_AUDIT_20261004.md)；它不等于RoboTwin policy rollout结果。
- **10/4 RoboTwin数据准备再推进一步**：冻结真实episode级split `manifests/robotwin_merged_task_stratified_seed2026.json`，并将可选fail-closed manifest消费路径接入LeRobot loader；冻结hash `f8456f2206082e2a5269fd5dc8b78fb91d0e963cfff71aea41cdfb12be7f3dd9`。1%配置在task-stratified最低每重复指令留1条的规则下实际validation为1,793/27,500（6.52%），单例任务不进validation。新增Qwen3.5 E1 200-step smoke配置，明确RoboTwin action/state=16D，30FPS×0.4s=12步；配置/loader均未在GPU训练中验证。详见[`ROBOTWIN_SPLIT_FREEZE_20261004.md`](reports/ROBOTWIN_SPLIT_FREEZE_20261004.md)。
- **10/4 RoboTwin randomized闭环协议已冻结但未运行**：全50任务、demo_randomized、50集/任务（每方法2,500），base seed=0、要求按实际accepted environment seed做exact pairing；同评测代码快照哈希对照通过。控制口径固定30Hz/12步replan、无action ensemble、4/5/6/7卡串行。已发现当前WAM2无RoboTwin策略checkpoint，E1 smoke配置非正式训练；WAM1 Qwen3.5模型候选已定位但全量checkpoint hash仍须run preflight。详见[`ROBOTWIN_RANDOMIZED_EVAL_PROTOCOL_20261004.md`](reports/ROBOTWIN_RANDOMIZED_EVAL_PROTOCOL_20261004.md)。

## 2. 当前关键路径与决策规则

- **P0 必须保留**：配对闭环、跨任务语言反事实、无 GT 泄漏、至少最终方法与基线的三训练 seed、同协议 WAM1 比较、部署效率/参数审计、真实/模拟 VAM2 证据分级、无虚构结果的论文 v1。
- **Residual 停止规则**：不基于 seed-0 test success 调 checkpoint 或超参；E2R 若在 seed 1 仍无闭环优势，冻结其作为负/诊断消融。E2W seed-0 结果保留，若全四臂三 seed 训练会挤占 P0，可按原计划的延误裁剪规则只对最终候选与 E1 补足三 seed，但论文必须显式标注 E2R/E2W seed 数不足，不能作稳定性结论。若资源允许，仍优先完成四臂三 seed。
- **G3 截止 9月29日**：E2R 只有同时优于 E1、E2W，且在至少一个非饱和 setting 稳定优于 E2D，才重开 residual 成功率主张；否则论文主线转为轻量跨 VLM 框架和完整负结果。当前 seed-0 证据倾向后者。
- **VAM2 边界**：真实权重/服务未交付前，只完成 schema、capability、cache identity、timeout/stale/partial/fallback；不运行 mock E3 效果实验，不称“完全兼容”。
- **VAM2 立即适配**：**9/22 今天启动接口对照，9/23 开始 WAM 侧 native bridge/schema 编码，9/24 完成 mock/fixture C6 连通与防泄漏 smoke**；不等到 10/3 或真实权重交付才开始。9/30—10/3 的阶段是**真实源码/runner 联调**，10/5 是真实 golden sample（若交付），10/6 才作 G4。详见 [`VAM2 Native Interface Gap`](reports/VAM2_NATIVE_INTERFACE_GAP_20260922.md)。
- **每日论文同步**：每天至少固化一段 Method/Protocol/Results/Limitations 和机器可追溯 JSON，不把写稿堆到最后一天。成功率只能由 frozen raw JSONL 产生，禁止手工抄表后再改数字。

## 3. 逐日日程：已完成进展与后续安排

### 3.1 9月11—21日：实际进展回填

> 回填原则：完成日期以原始训练/评测状态文件、产物时间及只追加开发日志为准；不把原计划写过的任务自动标成“完成”。9月10日的 E0 核心契约、Qwen3.5 适配器、VAM2 mock/provider 与初始 smoke 属于计划前基线，详见 `docs/dev_log.md`。

| 日期 | 状态 | 当日已完成/已验证的进展 | 证据与尚缺项 |
|---|---|---|---|
| **9/11 周五** | ✅ | 完成显式语言槽/FiLM 与 E1-Lang 2,000-step 受控训练、32样本文本门；实现 task-stratified episode split 与 128样本/40任务/17族 schema-v2 文本门，建立30天基线计划。 | `docs/dev_log.md` 的9/11记录；32样本正向信号仅是弱证据，跨任务 G1 尚未通过。 |
| **9/12 周六** | — | **无可独立验收的当日新增结果记录**；不把计划中安排的跨任务门禁实现或运行自动记作9/12完成。 | 相关实现和结果在9/11、9/13的开发日志中登记；本日不回填虚构产物。 |
| **9/13 周日** | ✅ / ⚠️ | 128样本 G1 跨任务门禁证明 E1-Lang 不稳定；唯一 hard-negative 修正经200-step与2,000-step仍失败，按停止规则回退 E1。完成真实 OpenCLIP target/hash、E2D/E2R/E2W 参数公平性、200-step DDP+resume 门；三臂2,000-step formal、部署单回合链和首次10回合配对 screen 均完成。 | `docs/reports/G2_FORMAL_E2_READINESS_20260913.md`、`docs/reports/E2_SEED0_OFFLINE_20260913.md`；2,000-step E2R 比等容量 E2W 的 MSE 仅低0.11%，不能作 Residual 贡献。 |
| **9/14 周一** | ✅ / ⚠️ | 扩大到 Spatial 四臂各100回合，E1/E2D/E2R/E2W=`1/2/1/1`，确认控制底座近地板；离线 world gate≈0.018，作用很弱。冻结并启动 full-Qwen3.5 25k E1-MATURE；完成 Qwen3-VL-2B C0 与 adapter fixture，预排 validation-best postflight。 | `docs/reports/G3_PROVISIONAL_NO_GO_20260914.md`、`logs/g3/e1_mature_bs128_s0.log`；小模型2k screen 只作诊断，不代表成熟策略。 |
| **9/15 周二** | ✅ | 四卡/effective batch128 的 E1-MATURE 25k 训练与 postflight 原始状态均为0；validation-best step11000/MSE `0.0248466`，Spatial 100/100；128样本文本门 shuffled/zero 相对 correct 退化12.42%/8.57%。 | `logs/g3/e1_mature_bs128_s0.status`、`logs/g3/e1_mature_postflight.status` 与 Spatial summary 均在9/15落盘；9/17整理成报告。**闭环语言反事实仍未做**。 |
| **9/16 周三** | — | **无可独立验收的当日新增结果记录**；不把9/15完成、9/17复核的 E1 结果重算作9/16工作量。 | 按状态文件日期记账，不推测当日活动。 |
| **9/17 周四** | ✅ | 复核成熟 E1/postflight 并形成报告；按用户最新指令切换到物理 GPU5/6/7，锁定三卡 batch96 的 E2R→E2D→E2W→E1 公平队列，200-step preflight 和真实 optimizer steps 通过。 | `docs/reports/E1_MATURE_POSTFLIGHT_20260917.md`、`manifests/e2_mature_gpu567_s0_queue.json`；旧 batch128 E1 不与新 batch96 组直接归因比较。 |
| **9/18 周五** | ✅ | 三卡成熟 E2R、E2D 各25k训练完成，正式状态均为0；E2W 于当晚接续。 | `logs/gpu567/e2r_mature_formal.status`、`e2d_mature_formal.status`、`mature_queue.log`；此时尚无四臂闭环结论。 |
| **9/19 周六** | ✅ | 三卡成熟 E2W、匹配 E1 各25k训练完成，总队列 status=0；四臂均有 final/periodic/best 完整 checkpoint。 | `logs/gpu567/e2w_mature_formal.status`、`e1_mature_formal.status`、`mature_queue.status`；待 validation-best 导出和闭环。 |
| **9/20 周日** | ✅ / ⚠️ | 从四臂 validation-best 导出独立 deploy 包并校验 SHA-256；E2D/E2R 完成128样本 feature-versus-persistence 与 world 因果审计；四臂 Spatial 10×10 配对闭环完成，成功数=`98/99/97/100`。 | `docs/reports/MATURE_GPU567_SEED0_POSTFLIGHT_20260920.md`、`results/acrosswam2/mature_gpu567_eval/`、Spatial `paired_summary.json`；该套件接近饱和。 |
| **9/21 周一** | ✅ / ⚠️ | 自动队列完成非饱和 `libero_10` 四臂配对闭环，各100回合，成功数 E1/E2D/E2R/E2W=`87/88/84/77`，所有评测状态=0。 | `logs/gpu567/mature_libero10_eval.status` 与 LIBERO-10 `paired_summary.json`；E2R未优于E1或E2D，G3仅 seed-0 provisional NO-GO。 |

### 3.2 9月22—10月10日：滚动执行计划

| 日期 | 研发与实验（当日必须完成或明确 fail-closed） | 论文/可交付物 | 门禁与资源 |
|---|---|---|---|
| **9/22 周二** | **✅ 已完成**：两套四臂配对核验、G3 seed-0 provisional NO-GO、Qwen3.5主干/VAM2缺口审计、GPU4/5/6/7授权；每套100回合的逐任务失败差分和视频索引冻结（缺失0），交接清单复核。**提前完成部分9/23–24事项**：WAM fixture bridge及会话/失败回退、语言反事实入口与manifest；E1/E2D三臂×2回合真实GPU4 smoke均PASS（原任务成功1/0/1和2/0/1，仅工程门），完整10×10语言队列已启动；seed1/2各四臂配置已审计，seed1三卡25k队列启动，E1越过500真实optimizer steps并生成validation-best step500。 | [`Seed-0失败差分与VAM2交接`](reports/SEED0_FAILURE_DIFF_AND_VAM2_HANDOFF_20260922.md)、[`语言反事实协议`](reports/LANGUAGE_COUNTERFACTUAL_PROTOCOL_20260922.md)、[`VAM2接口缺口表`](reports/VAM2_NATIVE_INTERFACE_GAP_20260922.md)；专项回归95 passed。 | GPU4仅评测，GPU5/6/7仅seed1三卡DDP；启动前实时显存门禁通过，不抢占外部进程。 |
| **9/23 周三** | **✅ 已完成**：seed-1 E2D/E2R 先后完成25k，两项status=0；GPU4语言反事实、world gate-zero、seed-0同设备四臂复评队列全部terminal status=0。WAM-owned bridge、fixture runtime及语言评测工程链完成。 | 冻结语言/world/seed-0 paired JSON；VAM/WAM字段映射与版本策略。 | GPU4串行评测，GPU5/6/7三卡同组训练；未混卡、未抢卡。 |
| **9/24 周四** | **✅/🔄**：seed-1 E2W完成，四臂25k及validation-best齐备；C6-FIXTURE PASS、C6-REAL BLOCKED/NOT TESTED；完成语言反事实、world gate-zero、seed-0 GPU4复评与结果报告。15:44 CST后，GPU4已进入seed-1 validation-best E1闭环评测，GPU5/6/7已启动seed-2 E1→E2D→E2R→E2W三卡25k队列；两者均仍在运行，不提前报结果。 | [`9/24结果报告`](reports/RESULTS_UPDATE_20260924.md)、[`C6 fixture报告`](reports/VAM2_C6_FIXTURE_REPORT_20260924.md)；seed-1/2闭环与训练终态待固化。 | GPU4仅评测，GPU5/6/7仅同组DDP；mock/fixture C6不是真实VAM2效果证据。 |
| **9/25 周五** | **✅ 已完成**：seed-2 E1于9/24 22:23完成，E2D于9/25 12:04完成，队列继续进入E2R；每臂均保持GPU5/6/7、effective batch96、25k和validation-best合同。seed-1四臂GPU4闭环已在9/24 17:00全部status=0并产出paired summary。 | seed-1闭环 E1/E2D/E2R/E2W=`79/92/89/90`；原始episodes、视频和exact paired统计已冻结。 | 训练与评测分轨；不以seed-1单seed结果定最终G3。 |
| **9/26 周六** | **✅/🔄**：seed-2 E2R 00:45、E2W及总队列07:31完成，四臂及parent status全为0；三个训练seed、共12个25k run已齐备。16:40启动seed-2 validation-best导出和GPU4四臂LIBERO-10闭环，当前运行中。VAM cache/session/fallback fixture契约已在9/24通过，真实runner仍未交付。 | [`多seed阶段报告`](reports/MULTISEED_UPDATE_20260926.md)；三seed离线表已冻结，最终闭环/G3待seed-2终态。 | GPU4有外部作业占约15GiB但剩余显存远高于12GiB准入门；不终止外部进程。该共享运行可用于成功率，不用于干净latency比较。 |
| **9/27 周日** | 完成或继续 seed1/2 队列；准备 validation-best 导出、多 seed 评测。冻结 VAM2 native bridge v0.1 fixture 和真实源码 import 检查器。 | 桥接 API 文档、失败分类和案例选择规则。 | 若实际吞吐不及预计，日终明确裁剪；不混 batch/steps。 |
| **9/28 周一** | 收尾 seed1/2；对完成模型跑 `libero_10` 配对闭环。复核 VAM bridge 只在训练期/可选实验路由接入，默认 deploy 不加载 VAM2。 | 三 seed action/future 表、VAM v0.1 conformance 摘要。 | 至少最终候选和 E1 的三训练 seed 为 P0。 |
| **9/29 周二** | 完成剩余多 seed 闭环、层次 bootstrap/配对检验与失败复查；签署 G3。若 E2R 仍不成立，主方法候选转为 E1 或 E2D，E2R/E2W 保留公平负结果。 | Results、Ablations、Failure Analysis v1。 | G3 正式 Go/No-Go；无显著/稳定优势不得宣称 residual 提高成功率。 |
| **9/30 周三** | 以同 LIBERO 协议复测 WAM1 并冻结九月主表。**启动真实 VAM2 源码/fixture 联调**：若可访问 `VAMInput/VAMOutput` 实现则做 import 与序列化 conformance；否则保留已测试的 WAM-side fixture，列明真实代码依赖。 | 九月里程碑报告、VAM 实际联调状态、README runbook。 | 不引用旧 WAM1 历史数字直接比较；不把 PDF 报告当作源码测试通过。 |
| **10/1 周四** | 第二 VLM Qwen3-VL-2B 真实 C2：2-step/200-step/断点恢复和 checkpoint round-trip；world/action core 不加 family 特例。并审查 VAM bridge 对主干无侵入。 | Cross-VLM 证据等级表，明确第二 VLM 不是主模型换装。 | 在GPU4/5/6/7中按实际显存与作业隔离选择；Qwen3.5仍为论文主干。 |
| **10/2 周五** | 第二 VLM 的真实 batch/文本门禁与轻量迁移对照：新 core、复用 core、仅训练 adapter 至少各完成固定 smoke；检查 representation alignment。 | Cross-VLM Compatibility/Transfer 小节及失败边界。 | 不用短 smoke 声称性能 SOTA。 |
| **10/3 周六** | 对 9/23 已开始的 VAM2 bridge 做真实 runner/feature taps/streaming state 联调；若真实 `vam.forward()` 尚未交付，以固定 fixture 复跑全套 schema/capability/cache/leakage/fallback 回归并生成待交付清单。 | VAM2/WAM2 职责边界、接口成熟度与缺口附录。 | 真实 checkpoint/runner 未到位则 E3 效果保持 blocked。 |
| **10/4 周日** | **✅/⚠️**：完成三训练seed四臂 LIBERO-10 paired aggregation 与 G3 NO-GO；RoboTwin LeRobot v3审计、确定性episode split、loader fail-closed路径和全50-task randomized评测协议均已冻结；补齐strict fail-closed RoboTwin配对聚合器（含BF16 server-log、完整episode、control与accepted-seed-set门禁），仅以合成CPU fixture测试；同时冻结Flow消融协议、新建独立中英文论文v1草稿与证据审计。另审计AcrossVAM“最高21%轨迹误差改善”和AcrossWAM1“42.4%参数减少”的可复现边界，形成公开/客户数据外部验证与现场演示run-of-show。 | 主结果表、逐任务附录、论文图落盘；静态LaTeX源审计PASS，未PDF编译。RoboTwin protocol hash=`050231…66d423`，50任务×50 episodes/method、按`(task, accepted_environment_seed)`精确匹配seed set（不要求并发runner的local episode_id顺序相同）、30Hz/12步replan；但无WAM2 RoboTwin策略checkpoint，WAM1全量checkpoint hash仍待preflight。外部验证/现场演示方案是计划稿，非已完成复现或已预约演示。 | 最新完整CPU回归`126 passed, 2 warnings in 258.24s`（含新增聚合器合同测试）；split、loader与randomized协议合同通过。RoboTwin val配置1%因task最低样本规则实际为6.52%，这是数据/协议门而非训练效果。没有新GPU smoke/仿真；GPU授权不得绕过；月度计划未完成。 |
| **10/5 周一** | 与 VAM2 同事**签收并验证**实际实现的 schema version、representation/timestamp/valid-mask/hash；若有可调用 runner/真实权重，运行 golden request/response 和投影对齐。并评审公开/客户数据复现实验协议及现场演示先决条件。此日是验证/签收，不是适配起点。 | 签字版 handshake 表；指标复现协议/数据需求表；若安排演示，再由用户/客户确认日期、场地、数据授权和仿真或真机方式。 | 不让 VAM2-General 消费机器人 action/state/GT future；不把“21%”直接承诺为外部效果。 |
| **10/6 周二** | 有真实 VAM2 provider 且 G4 通过才做 E3 200-step；否则做 mock/offline corruption、cache collision、服务不可用回退压力测试。 | G4 报告和真实/模拟证据边界。 | 禁止 mock 效果数字进入主结果。 |
| **10/7 周三** | 数据审计、split和50-task randomized protocol已于10/4提前完成；待正式授权后先跑E1 batch/200-step，随后做单任务 WAM2 deployment rollout；只有E1 smoke过门后才启动正式RoboTwin E1，E2D另需先冻结目标特征/正式配置。 | RoboTwin数据/协议报告与WAM2首个RoboTwin训练checkpoint。 | 当前尚无WAM2 RoboTwin训练checkpoint；4/5/6/7 GPU访问授权未放行。防止复用LIBERO的32D/50步与RoboTwin 16D/12步不同合同。 |
| **10/8 周四** | 仅在E1/E2D正式训练checkpoint、GPU授权与seed pairing preflight全部通过后，执行WAM1原loader、E1、E2D的`demo_randomized`全50任务×50回合同口径闭环；否则不启动test-facing评测，保持协议冻结、报告未完成并将外部成功率目标降级为后续工作。 | 若满足门禁，导出每task success、层次bootstrap及exact-paired统计；否则只交代阻塞和复现协议，不冒报结果。 | WAM1使用AcrossWAM原loader；所有评测样本必须精确匹配`(task_name, accepted_environment_seed)`；WAM1全SHA仍需preflight。 |
| **10/9 周五** | 导出最终 deploy，审计唯一参数、checkpoint bytes、load/runtime 峰值、warm-up 后 p50/p95 latency、控制频率；全量 tests、短复现、`git diff --check`、大文件/秘钥扫描。 | Efficiency/Reproducibility/Limitations 与附录；冻结表格生成脚本。 | 默认部署不得带 teacher/VAE/VAM2；与 WAM1 必须同硬件同 dtype。 |
| **10/10 周六** | 从冻结 JSON 自动生成主表/图；对每项 claim 做证据审计、内部红队审稿与最终复现；冻结 source/PDF/hash、configs、manifests、交接包。 | 中文/英文论文 v1、月度验收报告、下一阶段 Go/No-Go。 | 仅短复现；不新增长训或 test-facing 调参。 |

**9/22 提前进度（不等同9/23–24全部验收）**：WAM-owned `WAMInput/WAMOutput` v0.1、reported-field fixture bridge及session/fallback已落地；context-only、防未来泄漏、camera/time、48通道潜变量、AMST mask和故障回退定向单测通过。E1/E2D的三臂各2回合语言闭环GPU smoke均完成，完整10×10结果仍在运行。真实 VAM2 源码/runner未接入，native字段核对、强制timeout与golden样本仍待验收。

## 4. 时间/资源可行性与预警

- seed-0 实测 25k 墙钟：E1 约 **6.5h**、E2W **6.7h**、E2R **12.8h**、E2D **14.0h**；四臂约 **40h/seed**。完整 seed1+2 约 **80h**，不含 checkpoint I/O、排队、失败重试和闭环。因此 9/24 启动、9/28 前后训练结束只是条件性目标，不能保证。
- **四卡授权、分轨使用**：seed1/2若要与三卡seed-0组成同一主要比较组，GPU5/6/7同一时间只运行一个三卡DDP作业，GPU4承担独立VAM2 adapter、语言/世界评测或数据检查。四卡同时用作一个DDP作业需另注册四卡cohort、全部对照臂同batch/steps/采样合同；不能直接把三卡seed-0混进“四卡三seed”结果。低显存占用不意味着可与训练混跑测延迟，任何新作业都先查GPU4/5/6/7实时剩余显存，不能依赖0—3卡。
- **现场核验**：2026-09-22 11:06 CST，物理GPU4/5/6/7均为A800 80GB，可用显存约 `81219/81220/81220/81221 MiB`，利用率0%；这只是瞬时观察，不是预留或后续作业准入证明。
- **9/26 日终预警**：若多 seed ETA 跨过 9/29 G3，优先完成 E1+最终world 的三 seed，以及 E2R 的 seed1 复核；E2W/E2R 缺失的 seed2 在主表显式记为未完成。此为时间裁剪而非把 seed0 结果伪装成稳定结论。
- **10/3 日终预警**：若跨 VLM C2 失败或真实 VAM2 未到位，不占用 RoboTwin/论文 P0 资源硬追 E3；维持协议合规与结果透明。
- 当前尚缺语言闭环、三 seed、WAM1 同协议、RoboTwin、效率表和论文稿。上述项目未通过验收前，月度目标仍未完成。


## 5. 10月4日滚动计划实绩校正（优先于原表中已过期的“计划”措辞）

| 日期 | 原定事项 | 截至10/4的可核验实绩 | 状态/后续 |
|---|---|---|---|
| 9/27–9/30 | 收尾G3、真实VAM2联调、WAM1同协议评测 | 当前归档里未找到这些计划项的独立终态验收产物；不能仅据计划表推定完成。多seed postflight和最终聚合后来已被补验并由10/4报告签结。 | 多seed/G3已关闭；WAM1与真实VAM2仍列待办。 |
| 10/1 | Qwen3-VL-2B C2小步训练/恢复 | C1报告为PASS；未找到C2 single2、DDP200或resume201的训练输出/状态文件。C2脚本已限制到授权的物理GPU4–7，但尚未运行。 | GPU执行权限与4–7实时资源门未通过前，不启动。 |
| 10/2 | Qwen3-VL迁移/representation对照 | 无可核验迁移训练或固定smoke结果。 | 暂不声称跨VLM训练兼容，仅保留C1接口证据。 |
| 10/3 | VAM2真实runner/feature taps/streaming联调 | 无真实VAM2源码、runner或golden artifact；本地 AcrossVAM 仓库为VAM1.0。fixture C6仍是唯一已通过项。 | C6-REAL BLOCKED；向同事索取版本化源码/schema/golden样本后再做。 |
| 10/4 | Action Flow 200-step与固定预算对照；汇总G3 | 多seed exact-paired aggregation PASS，G3最终NO-GO；RoboTwin数据、episode split和full-50 randomized protocol均冻结；协议hash=`050231…66d423`，50任务×50集/method，base seed0，按task比较accepted seed set；控制30Hz/12步replan。Flow协议冻结但未运行；AcrossWAM2中英文论文v1草稿和claim审计已建立。paired aggregation tool 的合成测试覆盖成功统计、seed-set错配与BF16证据缺失的拒绝路径。 | RoboTwin protocol freeze/verify PASS；最新完整AcrossWAM2 CPU回归`126 passed, 2 warnings in 258.24s`。仍无WAM2 RoboTwin训练模型、E1正式/E2D配置、GPU授权、WAM1全量模型hash和真实闭环；论文还需人工审校和PDF编译。 |
| 10/5 | VAM2接口签收 / golden验证 | 未开始；依赖同事提供真实实现和样例。 | 仅在交付实际文件后验收；否则记录阻塞并推进论文及轻量化测量。 |
| 10/6–10/10 | G4、RoboTwin、效率、写作/最终审计 | 仍为计划；10/7所列RoboTwin数据目录/相机/FPS结构审计已于10/4提前完成并PASS，但无WAM2训练/仿真closed-loop/randomized结果。 | 按资源优先完成WAM1同协议、效率、论文Results/Limitations和复现包；VAM2/C2/Flow未解阻塞就明确标注范围。 |

**GPU操作边界**：当前 Codex 会话一次 GPU 访问申请被授权审核拒绝，沙箱内无法读取 NVIDIA driver。不得改用其他接口或用户态路径绕过；待平台支持的授权方式恢复后，再仅对物理 GPU4/5/6/7执行实时显存门禁。

## 6. 10月7日新主机补跑实绩（优先于 §5 中 9/30–10/7 的“未运行/BLOCKED”记录）

新主机为 8×A100-PCIE-40GB，项目迁至 `/data/models/AcrossWAM2.0`；只使用物理 GPU4–7，启动前按实时空闲显存准入，未终止或抢占外部进程。完整证据、数值和边界见 [`LOCAL_A100_SCHEDULE_CATCHUP_20261007.md`](reports/LOCAL_A100_SCHEDULE_CATCHUP_20261007.md)。所有 200-step 结果都是单 seed 工程门，不是效果结论。

| 日期 | 事项 | 10/7 实绩 | 状态/后续 |
|---|---|---|---|
| 9/30 | WAM1 同协议复测 | 本机没有 WAM1 checkpoint，也没有 LIBERO 仿真器。 | ⛔ BLOCKED：需从旧主机拷贝 WAM1 全量权重并完成 hash preflight。 |
| 10/1 | Qwen3-VL C2 | 2-step、四卡 DDP200（val MSE 0.154→0.105）、resume→201 均完成；round-trip 四门（权重一致、保存重载逐位、前向逐位、resume 仅更新可训练张量）PASS。 | ✅ |
| 10/2 | 迁移冒烟与表示对齐 | 新 core / 复用 Qwen3.5 core / 仅训练 adapter 各 200 step：val MSE 0.090/0.097/0.099；与 Qwen3.5 E1 context 的 CKA 为 0.40/0.33/0.35；冻结审计 PASS。 | ✅ 工程门；三臂差异不足以支持迁移优劣结论。 |
| 10/3 | 真实 VAM2 runner/taps | 真实 Wan2.2-TI2V-5B + E03 step-1000 权重以原生 `VAMInput/VAMOutput` 运行；block15 feature tap、AMST 输出可用；streaming state 与 block-causal 未交付，bridge fail-closed。 | ✅（streaming 未交付） |
| 10/5 | Golden 与投影对齐 | 首轮 256×256 输入为分布外，修正为 VAM2 原生 480×832 resize-cover+center-crop 后五门 PASS，跨进程 max diff=0；E3 编码器 vs VAM2 原生 hook 相对 L2≈0.17%。 | ✅ |
| 10/6 | G4 + E3 200-step | 接口门 PASS。E3（VAM2 DiT target）vs E2R（OpenCLIP target），同数据同预算：val action MSE 0.111 vs 0.045。 | ⚠️ 效果门 NOT MET：不推进 E3 长训，不宣称 VAM2 增益。 |
| 10/4 | Action Flow | no-world / direct 各 200 step：val MSE 0.119/0.115。 | ✅ 冒烟；25k 正式与 `libero_10` 闭环未跑。 |
| 10/7 | RoboTwin | E1 200-step 冒烟 val MSE 0.164→0.023；正式 E1（GPU5/6/7，25k）16:45 启动，约 3.5 s/it，首个 checkpoint 在 step 2500。RoboTwin 仿真器已装好；按协议锁定的源码版本（commit `6e75b8b`，57 个文件 hash 全部一致）跑单任务部署 rollout（`beat_block_hammer`、`demo_randomized`、12 步 replan、冒烟 checkpoint）：链路打通，0 成功（预期）。17:53 起改为 8 卡（8×12，effective batch 仍为 96，关闭 gradient checkpointing）从 step 0 重跑，3 卡的部分运行已归档。 | ✅ 冒烟 + 部署链路；正式 E1 于 10/8 04:13 完成，见 §7。 |

**回归**：本机 `pytest tests/acrosswam2` 结果为 126 passed、2 failed。两项失败都依赖旧主机产物（冻结 manifest 中的 `/9950backfile` 绝对路径、缺 seed-0 mature 结果目录）。
**SAPIEN/Vulkan 隔离**：NVIDIA Vulkan 驱动会无视 `CUDA_VISIBLE_DEVICES` 在 GPU0 上建上下文。RoboTwin 进程因此在 mount namespace 中以 `/dev/null` 遮蔽 `/dev/nvidia0-3` 运行，并按 UUID 指定 CUDA 设备（`/data/models/robotwin/tools/run_robotwin_bridge_isolated.sh`）。10/7 17:50 起 8 卡全部授权，此隔离只在单任务 rollout 脚本中保留，批量评测不再需要。

## 7. 10月8—12日实绩（新主机，8 卡）

完整数值、排查过程和边界见 [`LOCAL_A100_SCHEDULE_CATCHUP_20261007.md`](reports/LOCAL_A100_SCHEDULE_CATCHUP_20261007.md) §7。本节的 50 任务 × 10 回合成功率都是**预备结果**，不是冻结协议（50 任务 × 50 回合）的结果。

| 日期 | 原定事项 | 实绩 | 状态/后续 |
|---|---|---|---|
| 10/8 | 正式 RoboTwin E1 完成；首个 checkpoint rollout | 8 卡 25k 步 10.2 h，04:13 完成。val action MSE：step 2500 为 0.0069，best step 22500 为 0.00113，step 25000 为 0.00114（2 万步后基本不降）。单任务 rollout（`beat_block_hammer`、`demo_randomized`、3 回合）在 step 2500 和 22500 上都是 0/3。 | ✅ 训练；⚠️ 闭环几乎为零。 |
| 10/8 | 部署合同排查 | 仿真 reset 位姿与数据集首帧逐位一致，夹爪 1=张开、四元数 w 在前；专家末端轨迹经 `take_action(ee)` 回放 175 步成功，跟踪误差 1.4 mm；验证集开环（36 个窗口）12 步位置误差 1.4 cm、末步 2.2 cm，真值位移 >5 cm 的窗口里 14/15 优于“保持不动”。 | ✅ 合同无 bug：0 成功是策略本身的问题。 |
| 10/8 | WAM1、E1、E2D 的 `demo_randomized` 全 50 任务 × 50 回合同口径闭环 | 未执行完整协议：本机没有 WAM1 checkpoint，E2D 也没有正式 RoboTwin 配置。E1 的完整协议启动后因吞吐反复中止（`ABORTED_*` 归档）。实测 8 卡、每卡 1 槽约 2.9 回合/分钟，每卡 4 槽也一样，因为 GPU 被光线追踪渲染和每步一次的 CuRobo 规划占满；完整协议约需 15–20 h。 | ⛔ 协议结果未产生；WAM1 权重仍需从旧主机拷贝。 |
| 10/9 | 最终 deploy 的参数、延迟、显存、控制频率审计；全量测试与复现 | 未执行；资源全部用于 RoboTwin 训练与评测排查。 | ⛔ 未完成，顺延。 |
| 10/10 | E1 预备评测（50 任务 × 10 回合，协议前 10 个 seed） | 16:26–20:53。49 个任务跑满 10 回合，合计 **11/490（约 2.2%）**；有成功的任务：`open_laptop` 3、`shake_bottle_horizontally` 2，`adjust_bottle`、`click_alarmclock`、`place_container_plate`、`place_object_stand`、`shake_bottle`、`turn_switch` 各 1；`put_object_cabinet` 跑到 0/6 后中止，剩 4 回合待补。WAM1/LaWAM 公开的同数据同评测代码 randomized 成功率为 87–91%。 | ⚠️ 远低于基线；仅预备结果。 |
| 10/10 | 差距归因 | 与 WAM1 RoboTwin SFT 配方对比：训练样本量约 1/10（25k×96 对 100k×256）；动作头为 L1 回归（512 维、4 层）对 flow matching DiT（1024 维、16 层）；每次预测 0.4 s 对 1.2 s；E1 使用状态输入而 WAM1 不用；E1 无未来预测。推断 L1 回归会把多模态示教（左/右臂两种做法）平均掉，与 `beat_block_hammer` 回放中手臂停在中间一致，**尚未专门验证**。 | 结论：同配方多训不会明显提升，需改配方。 |
| 10/10 | E1-Flow h36（只改动作头） | 动作头改为 flow（仓库 Flow 消融臂，512 维、4 层、4 步积分），预测 1.2 s（36 步）；其余与 E1 相同（8×12、25k、同 split、同状态输入）。12 步冒烟与部署链路检查通过。正式训练 20:54 启动，1.38 s/步，预计 10/11 约 06:30 完成；随后自动导出 best 并跑同样的 50 任务 × 10 回合评测（`experiments/run_scripts/robotwin_e1flow_chain.sh`），预计 10/11 上午 10 点出结果。 | ✅ 10/11 完成，见下行。 |
| 10/10 | 从冻结 JSON 生成主表/图、claim 审计、论文 v1 与月度验收 | 未执行：RoboTwin 主结果、WAM1 同协议对照和效率表都未就绪。 | ⛔ 月度验收未完成。 |
| 10/11 | E1-Flow h36 训练与预备评测 | 训练 07:23 完成（10.5 h），validation-best 为 step 24500（val action MSE 0.00244；flow 与 L1 的 MSE 不直接可比）。50 任务 × 10 回合预备评测 07:23–11:08 跑完：**136/500（27.2%）**，E1 为 11/490（2.2%）；42 个任务有成功（E1 为 8 个）。最高：`shake_bottle` 9/10、`shake_bottle_horizontally` 8/10、`adjust_bottle` 7/10。仍为 0 的 8 个任务以长程/多物体为主：`blocks_ranking_size`、`stack_blocks_three`、`put_bottles_dustbin`、`put_object_cabinet`、`place_fan`、`place_object_scale`、`place_a2b_right`、`move_stapler_pad`。回合前的专家 seed 筛选不完全确定，23 个任务有一两个 seed 与 E1 不同；只算两边共同的 452 个 seed，flow 28.3%、E1 2.4%，结论不变。 | ✅ 只换动作头，成功率约 12 倍，支持“L1 平均多模态”的推断；距 WAM1 的 87–91% 仍远。 |
| 10/11 | E1-Flow 冻结协议（50 任务 × 50 回合） | 13:20 启动，同一 best checkpoint，`experiments/run_scripts/robotwin_full50_eval.sh`，结果目录 `results/eval_runs/robotwin_full50_randomized/deploy_e1flow_h36_a10040_s0_best__demo_randomized/e1flow_h36_a10040_s0_best_full50`。调度偏差：7 卡（GPU 0–3、5–7；GPU4 被他人任务占约 28 GB，主动避开）、每卡 1 个仿真槽，均不影响回合结果。按 n10 的吞吐估算约 21–22 h，预计 10/12 上午 11 点前后完成。 | 🔄 10/12 00:39 仍在跑：23/50 个任务已结束，日志剩余约 15 h，预计 10/12 下午到傍晚完成。 |
| 10/11 | VAM2 教师验收（E03 step 1000） | 在 GPU4 上用原生前向测 RoboTwin 验证集 16 个窗口的 +0.4 s 画面。当前帧重建 49.7 dB，说明编码链路是通的。画面在动的 14 个窗口：预测 15.4 dB，保持当前帧 15.6 dB，只赢 4 个；两个几乎静止的窗口从 33–40 dB 掉到约 17 dB。结构适配器门 0.025。结果 `results/vam2_teacher_gate_20261011/teacher_gate.json`。 | ⛔ 不能当教师。E03 这一权重是轨迹头，不是视频模型本体。 |
| 10/11 | 改用 S1 flowfix step 10000，并做特征探针 | 视频模型是 flowfix（E03 的 LoRA 由它初始化），去掉结构适配器后重测同一批窗口：动窗口 15.4 dB、赢 6/14，仍然不如保持当前帧。特征探针不采样生成画面，用真实当前帧与 +0.4 s 帧的特征差预测双手末端位移（96 个验证窗口，72 拟合 / 24 留出，平均位移 102 mm）：VAM2 留出 R² 0.10（45.2 mm），同一裁剪的 OpenCLIP 为 0.29（40.0 mm），完整画面 OpenCLIP 为 0.34（38.7 mm）。 | ⛔ 生成画面和冻结特征都不优于现有目标，不接入 E1-Flow。 |
| 10/12 | VAM2 在 RoboTwin 上适应 | 只用训练集：512 条片段、17 帧、10 fps，编码成训练器要求的 `[48,5,30,52]` latent。从 flowfix step 10000 接着训 400 步（学习率 5e-5，1 卡，显存 25.5 GB）。损失第 1 步 0.19、第 400 步 0.19，没有下降。同一验收：动窗口 15.4 dB、赢 4/14，静止窗口仍掉到约 16 dB。权重在 `vam2_robotwin_adapt_flowfix10k_20261012` 的 step 200 与 step 400。 | ⛔ 短程适应没有改善预测。验收通过之前不把这套权重接进策略。 |

**仍缺的验收项**：WAM1 同协议对照（LIBERO 与 RoboTwin，缺权重；本机也未装 LIBERO 仿真器）；RoboTwin 冻结协议 50×50 结果（E1-Flow 运行中，23/50）；E2D 的 RoboTwin 正式配置；Action Flow 25k 正式训练与 `libero_10` 闭环；效率与延迟审计；论文 v1 冻结。VAM2 的像素教师验收和特征探针都未通过，RoboTwin 上 400 步适应也未通过，不推进 E3 长训，也不把现有 VAM2 权重接进 E1-Flow。
