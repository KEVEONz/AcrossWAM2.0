# AcrossWAM2.0 月度计划验收审计（2026-10-04）

> 本审计以当前仓库文件、机器可读实验产物和终态状态文件为证据。计划写过或脚本存在不代表实验已通过。范围依据 `docs/user_requirements.md`、`docs/acrosswam2_month_plan_20260911_20261010.md` 与滚动日程 v3.7。

## 1. 月度目标逐项状态

| 目标 / 验收项 | 状态 | 当前证据 | 仍缺什么 / 严格边界 |
|---|---|---|---|
| Qwen3.5-0.8B 为首版主干；固定宽度跨 VLM 核心 | ✅ 已本地验证 | 12个成熟E1/E2D/E2R/E2W正式run均以Qwen3.5-0.8B为主干；`AcrossWAM2` policy context 核心接口固定512维；配置与checkpoint记录已存在 | 一个VLM家族的成熟训练不等于跨VLM成功率泛化 |
| E0 shape/mask/time/leakage/contracts 单测 | ✅ 已本地验证 | `/9950backfile/zhangyafei/AcrossWAM2.0/tests/acrosswam2` 当前全量 `126 passed, 2 warnings in 258.24s`（2026-10-04，qwen35vla311 CPU环境；2条SWIG弃用警告）。新增RoboTwin配对聚合器合成合同测试 | 该套件不是GPU模型质量、部署延迟或真实VAM2 runtime的替代 |
| 单卡/多卡 smoke、checkpoint/resume | ✅ 有历史工程门证据 | `results/acrosswam2/e0_single2_*`、`e0_ddp200_*`、`e0_heldout_ddp200_*`、`e0_resume201_*`均有完整checkpoint标记和配置；后续正式实验也经过三卡DDP | 本日没有重跑GPU验收；当前会话GPU权限审核未放行，不应把历史smoke误报成当前可启动 |
| 实时 validation 和 validation-best 选点 | ✅ 已用于正式组 | 12个正式run均有validation-best pointer；三seed汇总脚本审验best checkpoint export hash | Flow新增路径尚无正式端到端run |
| Direct / Residual / 等参数对照和三训练seed闭环 | ✅ 已完成并验真 | `mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`，四臂三seed各100回合；paired keys、协议及12个模型导出hash均校验 | LIBERO-10不可直接与WAM1原四套件98.00%历史总分作相同比较 |
| G3 残差成功率提升 | ❌ NO-GO | `G3_FINAL_DECISION_20261004.md`：E2R在三个训练seed未稳定超过E1/E2D/E2W；E2R−E2D为−3/−3/0pp | 论文禁止声称residual提高成功率 |
| 轻量参数 ≤1.20B | ✅ 参数量通过 | `SEED0_PARAMETER_BUDGET_20260922.md`：880.203M–899.721M，比本地WAM1 slim参考少38.9–40.2% | 没有同硬件p50/p95延迟、峰值显存及控制Hz对照，不能宣称实际推理加速 |
| Future / persistence 指标 | ⚠️ 部分通过 | 已有128 held-out feature样本上的OpenCLIP future-vs-persistence结果及因果gate检查（见`docs/acrosswam2_schedule_update_20260922.md`第1节） | 无与OpenCLIP特征相对应的确定性RGB解码器；PSNR/SSIM/LPIPS和预测RGB采样视频为N/A，不应造出像素指标 |
| Correct/shuffled/zero 文本闭环门禁 | ✅ 已完成 | `RESULTS_UPDATE_20260924.md`和`LANGUAGE_COUNTERFACTUAL_PROTOCOL_20260922.md`含冻结评测protocol与配对结果 | 原任务success detector只衡量原任务成功，不能把shuffled臂成功解释成完成了替代语言任务 |
| 第二VLM真实接入 | ⚠️ C1通过、C2未通过 | `results/acrosswam2/conformance/qwen3vl_2b_c1/c1_report.json`为PASS；C2 launcher限定物理GPU4–7 | 没有C2真实训练、DDP、resume或checkpoint round-trip产物；不得写成完整跨VLM训练兼容 |
| AcrossVAM2.0兼容 | ⚠️ fixture通过，真实接口未验证 | `VAM2_C6_FIXTURE_REPORT_20260924.md`：C6-FIXTURE PASS，C6-REAL BLOCKED/NOT TESTED；本地AcrossVAM仓库为VAM1.0 | 缺VAM2真实源代码/包、可调用runner、golden样本及闭环provider验收 |
| WAM1同协议成功率基线 | ⚠️ checkpoint已就绪，闭环未验收 | 新定位WAM1 Qwen3.5 slim候选，原AcrossWAM loader CPU materialization PASS；参数1,472,646,976且checkpoint SHA已冻结。原loader matched-eval launcher、dry-run与CPU init-state schedule generator 已准备；详细证据见`WAM1_BASELINE_READINESS_20261004.md` | 缺GPU实际rollout/成功率；旧WAM2 episode记录不含`init_state_idx`，新manifest只能冻结当前初始状态资产和未来运行的确定性映射，不能回溯证明旧评测资产字节。WAM1训练使用all split（1,693条），与WAM2 task-stratified 1,653条暴露不匹配；GPU权限未放行，故只能作为现存产品checkpoint比较，不是同训练数据消融 |
| RoboTwin randomized外部验证 | ⚠️ 数据与评测协议已冻结；AcrossWAM2策略验证未验收 | 数据审计PASS（27,500 episodes/6,077,247 frames）；train/val=`25,707/1,793`，split SHA=`f8456f2206082e2a5269fd5dc8b78fb91d0e963cfff71aea41cdfb12be7f3dd9`。全50任务 `demo_randomized` × 50 episodes/task 协议已冻结：`manifests/robotwin_randomized_full50_seed0_protocol_v1.json` hash=`050231cc8ec6b4e66ddad19cf66087453ac28e2dc0aad63cd204b89c0966d423`；WAM1/WAM2评测脚本哈希一致，控制口径30Hz/12步replan；strict配对聚合器以合成fixture验证seed-set与BF16门禁，但尚未实跑任何真实结果 | 尚无WAM2 RoboTwin正式训练checkpoint、E2D formal config或GPU rollout；当前E1 YAML仅是200-step smoke。须先授权GPU、训练并精确记录/配对所有accepted seeds；WAM1 5.83GB checkpoint完整SHA也待preflight。validation实际6.52%且非task-disjoint；不把协议freeze记成模型效果 |
| 效率、checkpoint bytes与实际控制频率 | ⚠️ 参数/bytes有seed0结果，runtime缺失 | 参数审计表含checkpoint bytes；本地无WAM2 matched latency/peak-memory summary | 缺同设备同dtype的加载、warm-up、p50/p95、peak VRAM与控制Hz；需GPU权限 |
| VAM2真实E3、Action Flow消融、Qwen3-VL C2 | ❌ 未运行/阻塞 | Flow no-world/Direct固定对照配置、immutable manifest与GPU5/6/7 gate launcher已冻结，Flow validation seed plumbing和协议定向测试通过（8 passed）；但无GPU训练结果。Qwen3-VL只有C1报告；真实VAM2依赖未交付 | GPU授权审核当前拒绝；VAM2真实代码/weights/runner缺失；不得把CPU单测、fixture或launcher当实验结果 |
| 中文/英文 AcrossWAM2论文v1、主表/效率/限制和复现包 | ⚠️ 独立v1草稿已建，尚未完成验收 | 新英文稿`/9950backfile/zhangyafei/AcrossWAM2.0/iclr2027/acrosswam2_v1.tex`与中文稿`docs/manuscripts/acrosswam2_v1_zh.md`；主表由verified JSON自动输入；静态源审计 `docs/reports/frozen_indices/acrosswam2_paper_v1_static_audit_20261004.json` PASS（13 citations、16 labels、所有inputs/figures存在，且含自动生成的逐任务结果附录和CSV/JSON）；新增官方Qwen3.5模型系列引用与论文排版负号回归，数据核对仍PASS | 当前无pdflatex/BibTeX，未编译PDF；独立人工全文审校未完成；效率表缺实测，且 matched WAM1、RoboTwin、C2、真实VAM2和Flow未验收。旧AcrossWAM1稿保持不变 |

## 2. 当前可安全完成的工作 vs 外部阻塞

**无需GPU且可继续：**论文证据表、Results/Limitations草稿、配置/日志/哈希复现包审计、VAM2交接清单、CPU测试、脚本静态和schema回归。

**当前不能执行：**任何新GPU训练或真实GPU评测。一次GPU权限审核失败，隔离环境中的`torch.cuda.is_available()`为False且NVIDIA driver不可访问；不使用替代通道绕过审核。另有真实VAM2 runtime依赖未交付的问题，和GPU权限不是同一个阻塞。

## 3. 完成月度计划的剩余关键路径

1. 冻结多seedJSON已经自动生成AcrossWAM2 Results主表及失败/不确定性解释；继续人工复核文本与机器数据，不将WAM1历史98.00%移植为匹配对照。
2. AcrossWAM2中英文独立v1草稿已新建并保留AcrossWAM1旧稿；下一步完成TeX PDF编译、人工审稿和复现/证据边界检查。
3. 有受支持GPU权限后优先补跑同protocol WAM1 LIBERO-10、matched runtime profile，再评估Flow和C2是否仍有时间价值；每项在启动前重查4–7实时资源和artifact协议。
4. 向VAM2同事索要版本化source/package、schema、golden request/response、模型/预处理hash与可调用runner；未交付则保持C6-REAL blocked，并在论文明确。
5. RoboTwin数据结构审计、episode split freeze、loader manifest路径及full-50 randomized协议已完成并复核；若无法在10/10前获得GPU并训练出WAM2 RoboTwin模型、完成same-key随机化闭环，就以附加工作/未来工作披露，不以计划或旧模型结果填空。

**总体判定：截至2026-10-04，月度计划尚未完成。** 已完成的核心是三seed四臂LIBERO-10正式比较及G3科学判决；AcrossWAM2论文v1草稿已成形但未完成编译与人工审阅。RoboTwin数据、split与50-task随机化协议已准备，但策略训练与闭环未验收；效率、匹配WAM1、跨VLM C2、真实VAM2和Flow仍未验收。
