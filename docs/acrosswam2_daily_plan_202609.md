# AcrossWAM2.0 九月冲刺：逐日研发、实验与论文交付计划

> **历史计划提示（2026-09-11）**：本计划基于已暂停的 AcrossVAM1-DiT 过渡路线，不再作为当前执行依据。最新权威计划见 `docs/acrosswam2_month_plan_20260911_20261010.md`。

> 版本：v1.0  
> 计划周期：2026-09-04—2026-09-30  
> 训练资源：4×NVIDIA A800 80GB  
> 目标：9 月 30 日前形成**可复现代码、冻结实验结果和投稿级完整论文包**  
> 关联方案：`docs/acrosswam2_rd_plan.md`、`docs/vam1_dit_bridge_execution_plan.md`

## 1. 本月必须收敛的论文定位

原 16 周研发方案不能原样压缩到 27 天。九月版本必须缩小变量，论文只证明以下三个核心结论：

1. **跨 VLM 策略接口**：不同 VLM 通过 adapter 输出统一 `PolicyContext`，world/action core 不随 backbone 改动。
2. **可替换 Video-DiT 世界接口**：WAM2 可消费 AcrossVAM1-DiT 的离线未来视频 token/cache；接口提前兼容 VAM2.0，但本月不等待 VAM2.0 11–12B teacher 完成。
3. **轻量化且控制有效**：视频世界模型作为训练期 teacher 或可选 provider，默认部署模型不携带完整 VAE/Video DiT；在仿真闭环中相对同 backbone、同数据、同训练预算基线取得改善或至少非劣，同时降低部署参数和延迟。

本月不把以下内容写成已完成贡献：VAM2.0 通用视频生成效果、1–2B VAM2 蒸馏完成、任意 VLM 零成本兼容、真实机器人验证、娱乐/数字人生成 SOTA。

### 1.1 论文最小可交付证据

| 结论 | 月底最低证据 | 理想证据 |
|---|---|---|
| 跨 VLM | 2 个真实 backbone 完成 C0–C2；相同 core/config schema；第 3 类 adapter 完成 C1 | 2 个 backbone 在同一仿真集完成 C3 |
| Video-DiT/WAM 接口 | AcrossVAM1-DiT cache→WAM2 round-trip、训练、推理、provider swap 和 leakage tests | LIBERO 与 RoboTwin 均有 world-provider 正增益 |
| 轻量化 | 唯一参数、checkpoint、显存、p50/p95 延迟完整审计；部署图移除 VAE/DiT | ≤1.2B policy core 且成功率优于强基线 |
| 仿真效果 | LIBERO 完整协议为主结果；RoboTwin 至少完成固定任务集配对评测 | 两数据集、3 seeds、置信区间均完整 |

“论文全部完成”定义为：正文、附录、参考文献、图表、统计检验、限制、复现实验表、最终 PDF 和 release checklist 全部完成；不能用待补数字、虚构结果或 test split 训练结果占位。

## 2. 强制实验冻结规则

### 2.1 本月固定变量

- **主 VLM**：Qwen3-VL-2B-Instruct，用已有 AcrossWAM1.0 checkpoint 作强基线。
- **轻量 VLM**：Qwen3.5-0.8B，沿用现有配置和迁移脚本。
- **第三 adapter**：只要求 C1 conformance；若 9 月 18 日前稳定，再升级为训练实验。
- **Video DiT**：AcrossVAM1-DiT-Bridge，4 context→5 future，Bridge-S 使用现有 `sd-vae-ft-mse`；VAM2.0 只做 contract/mock/provider swap。
- **world token**：优先采用预测帧经冻结视觉编码器得到的固定宽度 token；raw VAE latent 仅为诊断载荷。
- **AMST**：只做 2D track 一个信号；若 9 月 18 日前无稳定收益，移入附录负结果，不继续扩展 flow/particle 多分支。
- **主数据集**：LIBERO；**外部验证**：RoboTwin 固定 clean/randomized 协议。
- **主统计**：相同初始状态 paired rollout；报告原始成功数、95% CI、McNemar/Fisher（按协议适用）和 3 seeds 方差。

### 2.2 必跑实验矩阵

| ID | Backbone | World 条件 | 目的 | 优先级 |
|---|---|---|---|---|
| B0 | Qwen3-VL-2B | AcrossWAM1.0/LaWAM | 强基线复现 | P0 |
| B1 | Qwen3.5-0.8B | 无外部 Video-DiT | 轻量同配方基线 | P0 |
| M0 | Qwen3.5-0.8B | VAM1-DiT cache + world fusion/distill | 主方法 | P0 |
| A0 | Qwen3.5-0.8B | world token shuffled/zero | 证明时序世界信息有效 | P0 |
| A1 | Qwen3.5-0.8B | GT-future 禁用审计 | 排除泄漏，不是性能臂 | P0 |
| M1 | Qwen3-VL-2B | 同一 VAM1-DiT cache | backbone 可迁移性 | P1 |
| A2 | 主方法 | video-only vs +AMST track | AMST 单变量 | P1 |
| X0 | 第三 VLM | adapter conformance/smoke | 通用性边界 | P1 |
| X1 | 主方法 | 正式 VAM2 mock/真实 provider | 接口前向兼容 | P1/机会项 |

若资源不足，删除顺序为：X1 性能评测→X0 训练→A2 多 seed→M1 RoboTwin；不得删除 B0/B1/M0/A0、泄漏审计或主结果统计。

## 3. 四卡 A800 使用方案

### 3.1 固定资源池

| 资源池 | GPU | 默认任务 | 备注 |
|---|---:|---|---|
| Pool-A | 0–1 | 主方法/2B backbone DDP 训练 | 长作业，不被临时 smoke 打断 |
| Pool-B | 2 | 0.8B ablation、蒸馏、cache 生成 | 支持快速串行实验 |
| Pool-C | 3 | checkpoint 评测、profile、失败复现 | 仿真评测时独占，避免训练抖动 |

正式训练统一 BF16、gradient checkpointing、固定 seed 和数据 manifest。先用单卡 100-step smoke 测峰值，再决定 1/2 卡；不要因为显存充足盲目扩大 batch，所有对照保持相同 effective batch、更新步数和数据顺序。

### 3.2 预算

27 天理论上限为 2,592 GPU·h。按 75% 可用率规划 1,944 GPU·h：

| 用途 | 预算 GPU·h |
|---|---:|
| 环境、cache、smoke、profiling | 160 |
| 两个 backbone 基线/迁移 | 400 |
| world fusion、distillation、ablation | 500 |
| 主方法/基线多 seed 确认 | 520 |
| LIBERO/RoboTwin 闭环评测 | 260 |
| 故障与关键补跑预留 | 104 |

每个训练作业必须在前 30 分钟和 3 小时写入 loss、grad norm、吞吐、峰值显存和 ETA。预计超过预算 20% 的作业自动停止评审，禁止无记录长跑。

## 4. 逐日日程

### 9 月 4 日（周五）：范围冻结与冲刺建账

- 冻结上述论文三条贡献、P0/P1 实验矩阵和命名。
- 建立统一 experiment registry：配置 hash、git commit、dataset manifest、seed、GPU、checkpoint、指标文件。
- 盘点已有 1.0 checkpoint、Qwen3.5 配置、VAM1-DiT cache、LIBERO/RoboTwin evaluator。
- 将“VRS 只有 test raw extraction”登记为阻塞项，禁止将现有 test cache 用于训练。
- **日终产物**：本计划评审版、实验登记表、阻塞清单、GPU 队列约定。

### 9 月 5 日（周六）：数据恢复与不可泄漏基线

- 恢复/重新解压 VRS train、val；生成内容哈希和 4→5 deterministic manifests。
- 固化 16-clip train overfit set、16-clip val golden set、test-only integration set。
- 审计 episode、timestamp、instruction、future-frame 边界；为 WAM cache join 加 fail-fast。
- Pool-C 跑 AcrossWAM1.0 LIBERO evaluator smoke。
- **Gate G0**：train/val 媒体存在、互斥、可解码；否则当日升级数据阻塞，不能启动 VAM1-DiT 正式训练。

### 9 月 6 日（周日）：四卡环境和分布式可复现

- 验证 4×A800：CUDA/NCCL/BF16、磁盘吞吐、单卡与双卡启动、断点恢复。
- 在 100-step smoke 中记录 0.8B/2B 峰值显存与 step time，据此锁定 batch/accumulation。
- 跑 VAM cache builder、WAM provider、adapter、无 action/state 泄漏测试。
- 完成 baseline checkpoint 的参数、字节、可达模块审计。
- **日终产物**：环境快照、显存表、可复制启动命令、100-step logs。

### 9 月 7 日（周一）：Universal VLM Adapter 代码冻结 I

- 将 core 对 Qwen 专属 processor/input 字段的访问收敛到 adapter。
- 固化 `PolicyContext`、capability manifest、query injection 三策略接口。
- 为 Qwen3-VL-2B 和 Qwen3.5-0.8B 建 C0/C1 conformance tests。
- core 中增加检查：禁止按 `model_type` 分支，native hidden width 必须在 adapter 内投影。
- **日终产物**：两个真实 adapter 前向/反向、保存/加载测试通过。

### 9 月 8 日（周二）：Universal VLM Adapter 代码冻结 II

- 用同一 golden batch 对齐两个 backbone 的 mask、query 数、输出 dtype/shape。
- 实现第三类 generic/resampler adapter 的最小 C1 smoke。
- 验证冻结策略、gradient reachability、tokenizer resize/无 resize 两条路径。
- 运行全量 unit/compat tests，修复 flaky behavior。
- **Gate G1**：两个真实 backbone 达到 C1，world/action core 不需要模型特例。

### 9 月 9 日（周三）：World fusion 与 VAM2 前向接口冻结

- 固化 `across-world/2.0` 的 timestamps、frame roles、mask、provenance、uncertainty。
- 实现/复核 VAM1-DiT offline provider→canonical token→WAM fusion 梯度链。
- 增加 zero、shuffled、missing、corrupted、timestamp-shift cache tests。
- 用 mock VAM2 provider 验证 provider swap 不修改 WAM core。
- **日终产物**：W0/W1 contract report、泄漏测试报告、mock VAM2 round-trip。

### 9 月 10 日（周四）：正式 cache 生产

- Pool-B/C 并行生成 VRS train/val 的 VAE latent、OpenCLIP text 和 canonical visual tokens。
- 每个 shard 保存 producer/VAE/text encoder hash、clip IDs、timestamps 和统计量。
- 抽查 RGB→VAE→RGB、latent 分布、文本覆盖率与 cache join 完整率。
- 论文同步完成 Introduction 问题陈述与 Related Work 提纲。
- **Gate G2**：cache join=100%，train/val/test 无交叉，坏 shard 可 fail-fast。

### 9 月 11 日（周五）：VAM1-DiT overfit 与采样验收

- 16-clip train set 完成 overfit；检查 future-only loss 和 context 精确保留。
- 与 persistence 比较 PSNR/SSIM/LPIPS/temporal difference；正确/空/shuffled text 做可视化。
- 若 overfit 不优于 persistence，优先查 latent scaling、timestep target、mask，不启动全量训练。
- Pool-C 验证 WAM 能读取新 cache 并完成 100-step backward。
- **Gate G3**：Video-DiT 训练/采样主链成立，生成图与数值归档。

### 9 月 12 日（周六）：两类控制基线启动

- Pool-A 启动 B0 的固定预算复现/继续训练；Pool-B 启动 B1。
- Pool-C 建立统一 checkpoint evaluator，输出结构化 JSON 而非手抄数字。
- 锁定 LIBERO paired seed/episode manifest 和 RoboTwin clean/randomized manifest。
- 论文同步完成 Method 3.1（adapter）初稿。
- **日终产物**：B0/B1 稳定曲线、ETA、首个可评测 checkpoint。

### 9 月 13 日（周日）：基线训练与评测校准

- 继续 B0/B1；检查 loss、梯度、吞吐和断点恢复。
- 用已有 1.0 checkpoint 校准 LIBERO/RoboTwin evaluator，复核原始成功计数。
- 固化置信区间、paired McNemar/Fisher 统计脚本。
- 论文同步完成 Method 3.2（world provider/fusion）初稿。

### 9 月 14 日（周一）：基线冻结门

- 对 B0/B1 运行小规模 paired 闭环，排查明显回归、加载或动作归一化错误。
- 选择 checkpoint 的规则必须预先固定，以 validation/action loss 或固定 rollout 决定，禁止看 test 后挑点。
- 建立训练稳定性和效率基线表。
- **Gate G4**：B0/B1 可稳定训练且评测可信；未通过则主方法推迟，先修基线。

### 9 月 15 日（周二）：主方法 M0 启动

- Pool-A/B 启动 Qwen3.5-0.8B + VAM1-DiT world fusion/distillation（seed 0）。
- Pool-C 同步跑 B0/B1 完整 LIBERO 第一轮。
- 检查 world token 真正进入 action expert：梯度、attention/门控值、zero-token 差异。
- 论文同步完成训练目标、teacher/student 分离和无泄漏定义。

### 9 月 16 日（周三）：P0 消融启动

- 启动 A0-zero 与 A0-shuffled；保持初始化、数据顺序和训练预算一致。
- 比较 world loss、action loss、rollout 前兆指标，排除 fusion 被模型忽略。
- 导出 deployment graph，确认 VAE/Video DiT 不在默认 policy checkpoint 可达路径。
- **日终产物**：M0/A0 可比较曲线、deployment key-accounting 草表。

### 9 月 17 日（周四）：轻量化与蒸馏闭环

- 完成 teacher-only module 剔除、checkpoint export/verify 和 student inference。
- 测唯一参数、文件字节、CPU load、GPU load、单步与 action-chunk 延迟。
- M0 运行第一轮小规模 LIBERO paired rollout；若不优于 B1，检查 token 时间对齐和融合强度。
- 论文同步完成轻量化方法段和系统边界图初版。

### 9 月 18 日（周五）：AMST/第三 VLM 决策日

- 只用 seed 0 比较 video-only 与 +AMST-track；第三 adapter 完成最终 C1 report。
- 判据：AMST 若运动指标无改善或控制指标恶化，立即停止并作为负结果/附录。
- 第三 VLM 只有在 C1 无 hack、训练成本可控时才进入 C2；否则不挤占 P0 资源。
- **Gate G5**：冻结最终方法结构，此后不得再新增主模块。

### 9 月 19 日（周六）：RoboTwin 转移与第一次结果会

- 将冻结的 M0 配方迁移到 RoboTwin，先做 smoke 和小任务集 paired rollout。
- 汇总 B0/B1/M0/A0 的训练、LIBERO 初步结果、显存和延迟。
- 形成贡献—证据矩阵；标红尚无证据支撑的论文表述。
- **Go/No-Go**：若 M0 闭环无增益，论文主张切换为“通用兼容与轻量非劣”，不得声称性能提升；并用预留预算诊断一次。

### 9 月 20 日（周日）：多 seed 确认 I

- 使用冻结配置启动 B1/M0 seeds 1、2；不再改超参。
- Pool-C 持续 B0/B1/M0 LIBERO paired rollout。
- 完成 Dataset/Protocol/Implementation Details 初稿。
- 检查所有运行是否可由 registry 追溯到配置和 checkpoint。

### 9 月 21 日（周一）：多 seed 确认 II

- 继续 seeds 1、2，处理 OOM/NaN 只能按预先规则重启并留下记录。
- 完成 M1（2B + 同一 world cache）seed 0；如果预算不足只做 LIBERO。
- RoboTwin 主方法进入固定 clean/randomized 评测。
- 论文完成 Experiments 设置与 baselines 段。

### 9 月 22 日（周二）：条件有效性与安全审计

- 跑 correct/shuffled/empty instruction 与 zero/shuffled/time-shift world token。
- 审计 GT future、success label、action/state 是否进入 VAM2-General/provider 输入。
- 加入跨 episode cache 错配负测，验证 fail-fast 而非静默训练。
- **日终产物**：条件遵循表、leakage checklist、负测日志。

### 9 月 23 日（周三）：效率与可部署性冻结

- 在同一 A800、同 batch/dtype/warm-up 下测 p50/p95 latency、peak memory、吞吐。
- 分开报告 policy core、可选 provider、训练期 teacher 的唯一参数和 checkpoint 字节。
- 对 deploy checkpoint 做 tensor key accounting、数值容差、加载和 rollout smoke。
- **Gate G6**：轻量化数字可审计；任何“删除参数”均有张量级证据。

### 9 月 24 日（周四）：主结果冻结

- 汇总三 seed LIBERO 与 RoboTwin 已完成结果，输出原始计数、均值、方差、CI 和配对检验。
- 只允许补跑失败/缺失 job，不允许依据 test 结果继续调参。
- 冻结主表、消融表、效率表的数据源 JSON 和生成脚本。
- **Gate G7**：结果冻结；若 RoboTwin 未完成，明确降为次要/部分结果并在限制中说明。

### 9 月 25 日（周五）：图表与案例冻结

- 自动生成框架图、provider swap 图、训练/成功率/效率图和 qualitative future predictions。
- 选择案例使用固定规则，同时展示成功、失败和 counterfactual，不 cherry-pick。
- 完成 Results、Ablation、Efficiency 和 Limitations 初稿。
- **日终产物**：所有图表可由脚本重建，caption 写清协议与样本量。

### 9 月 26 日（周六）：完整论文 v1

- 合并 Abstract、Introduction、Related Work、Method、Experiments、Results、Limitations、Conclusion。
- 完成附录：接口 schema、训练配置、数据划分、额外结果、统计方法、失败案例。
- 检查所有核心 claim 在表/图/测试中存在直接证据。
- **Gate G8**：生成无占位符的完整 PDF v1；缺失数字必须删除相应 claim，而非留 TBD。

### 9 月 27 日（周日）：内部审稿与复现审计

- 分别按“方法正确性、实验公平性、写作、复现、泄漏风险”做一轮红队审稿。
- 从空环境按 README 重跑最小 adapter/provider/deploy smoke。
- 检查引用真实性、图表数字一致性、模型/数据许可和匿名信息。
- 输出按 P0/P1/P2 排序的 revision list；当天只修 P0。

### 9 月 28 日（周一）：关键修订与最后补跑

- 修复审稿 P0 问题；只允许执行事先登记的关键补跑。
- 补全 failure analysis、非显著结果表述和资源/碳成本说明。
- 对正文、附录、README、config 中的名称和数字做机器化一致性检查。
- **日终产物**：PDF v2、artifact manifest、所有补跑状态关闭。

### 9 月 29 日（周二）：最终冻结

- code freeze、checkpoint freeze、result JSON freeze、figure freeze。
- 全文语言精修；检查页数、字体、匿名、公式、交叉引用、参考文献和 PDF 可复制性。
- 逐项签署 paper checklist：每个数字可追溯，每个 baseline 公平，每个限制明确。
- **Gate G9**：submission candidate PDF 与 artifact bundle 通过最终验收。

### 9 月 30 日（周三）：论文与交付包完成

- 最终编译正文与附录，保存 source/PDF/hash。
- 归档 environment lock、run registry、configs、统计脚本、结果 JSON、figure source、checkpoint manifest。
- 输出一页项目总结：完成项、未完成项、VAM2.0 正式接入点和十月后续工作。
- 做最后一次 PDF 逐页检查并冻结；不在当天引入新实验或方法变化。
- **最终产物**：投稿级论文包、内部复现包、WAM2/VAM2 接口文档和后续 handover。

## 5. 并行写作节奏

论文不能等实验结束才开始。每天训练启动后，至少固定 2–3 小时写作：

| 日期 | 写作冻结内容 |
|---|---|
| 9/10 前 | 标题候选、贡献、Introduction/Related Work 提纲 |
| 9/14 前 | Adapter、world interface、fusion/distillation Method 初稿 |
| 9/19 前 | Method 全稿、系统图、实验协议 |
| 9/23 前 | Experiments 设置、效率与安全审计段 |
| 9/26 | 无占位符完整稿 v1 |
| 9/27–9/29 | 审稿、修订和终稿 |

推荐论文主线：**AcrossWAM2.0: A Lightweight VLM-Agnostic World-Conditioned Policy Framework**。标题中的 “agnostic/universal” 只有在 conformance suite 和至少两个真实 backbone 证据成立时保留，否则改为更克制的 “Backbone-Adaptable”。

## 6. 每日运行纪律

### 6.1 每日 10 分钟检查

- 09:30：查看 4 卡利用率、失败作业、ETA、磁盘剩余和 simulator 队列。
- 14:00：检查 loss/grad/吞吐；决定续跑、停止或恢复，不改已冻结 P0 配方。
- 22:00：登记当天配置、commit、checkpoint、metrics JSON、结论和明日队列。
- 长作业夜间运行；白天优先评测、分析、编码和写作。

### 6.2 单次实验必须保存

```text
run_id / hypothesis / parent_baseline
git_commit / config_hash / dataset_manifest_hash
backbone / provider / checkpoint_hash / seed
GPU / dtype / effective_batch / updates / wall_time
train curves / raw rollout counts / metrics JSON
status = valid | failed | diagnostic | excluded
exclusion_reason
```

失败实验不得删除，只能标记原因。test 结果不得用于选择 checkpoint、调 guidance 或修改融合超参。

## 7. 风险与降级方案

| 风险 | 最晚发现日 | 处置 |
|---|---|---|
| VRS train/val 原始数据未恢复 | 9/5 | G0 阻塞；禁止 test 训练。优先恢复数据；仍失败则只报告接口 smoke，不报告 VAM1-DiT 训练效果 |
| VAM1-DiT 16 clips 无法 overfit | 9/11 | 停全量作业，查 scaling/mask/target；9/13 仍失败则采用冻结视觉 future-token teacher 做 WAM 主实验 |
| Qwen3.5 基线无法稳定收敛 | 9/14 | 以已验证 2B 为主，0.8B 降为效率/失败分析，不牺牲实验公平性 |
| world token 对控制无收益 | 9/19 | 只允许一次时间对齐/融合诊断；仍无收益则将结论改为兼容/非劣，不虚报提升 |
| RoboTwin 评测拥塞 | 9/22 | 优先 LIBERO 完整主结果；RoboTwin 固定子集并明确样本量，不用零散成功率冒充完整评测 |
| 第三 VLM 集成消耗过大 | 9/18 | 停在 C1 contract smoke；论文不宣称三模型闭环 |
| VAM2.0 teacher 未就绪 | 9/24 | 使用 mock/schema/provider swap 证明前向接口；正式 VAM2 性能列为后续工作 |
| GPU 故障/利用率不足 | 每日 | 保留 104 GPU·h；先保 B1/M0/A0 和 LIBERO，按预设顺序删除 P1 |

## 8. 九月验收清单

### 工程

- [ ] 两个真实 VLM adapter C0–C2，通过同一 conformance suite。
- [ ] 第三 adapter 至少 C1，或在论文中收缩通用性表述。
- [ ] VAM1-DiT→canonical cache→WAM2 训练/推理闭环通过。
- [ ] mock/正式 VAM2 provider swap 不修改 WAM core。
- [ ] train/val/test 严格隔离，无 future/action/state/success leakage。
- [ ] deploy checkpoint 移除训练期 VAE/DiT，并完成 key accounting。

### 实验

- [ ] B0、B1、M0、A0 完成固定协议评测。
- [ ] LIBERO 主结果含 raw counts、3 seeds、CI 和 paired test。
- [ ] RoboTwin 按实际完成范围准确报告。
- [ ] 参数、checkpoint、显存、吞吐、p50/p95 延迟同硬件测量。
- [ ] 所有表图由冻结 JSON 自动生成。

### 论文

- [ ] 正文和附录无 TBD、无未验证 claim、无引用占位。
- [ ] 方法图清楚区分训练期 teacher、可选 provider 和部署 policy。
- [ ] 明确 VAM2.0/WAM2.0 职责边界与尚未完成部分。
- [ ] Limitations 报告未显著结果、数据规模、仿真到真实差距。
- [ ] 最终 PDF、源码、配置、registry、环境和复现说明完整归档。

## 9. 一句话执行原则

**9 月 18 日冻结方法，9 月 24 日冻结结果，9 月 26 日形成完整稿，9 月 29 日冻结论文；四卡优先保证公平基线、主方法、关键消融和可信统计，不用扩大模型与实验面牺牲可复现性。**
