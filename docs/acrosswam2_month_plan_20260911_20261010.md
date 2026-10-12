# AcrossWAM2.0 30天研发、实验与论文计划（历史基线）

> **2026-10-12更新**：当前逐日日程已滚动到10月31日，最新实绩、排期与启动条件见 [`acrosswam2_schedule_update_20260922.md`](acrosswam2_schedule_update_20260922.md) §8–10。原10月10日截止目标尚未全部验收；本文件保留原计划，不作为当前资源或完成状态的说明。

> 版本：v2.4（2026-09-22 GPU4/5/6/7 资源覆盖）  
> 周期：2026-09-11—2026-10-10（30天）  
> 原计划资源（2026-09-22）：当时授权的物理 GPU **4、5、6、7 四卡**，覆盖先前只允许5/6/7的限制；旧 0—3 资源段仅为历史计划。已完成的 seed-0 三卡/effective batch96 对照保持冻结；当时后续同组训练默认5/6/7三卡，GPU4承担并行接口/评测，若切换四卡DDP须另立公平对照 cohort。
> 当前主线：StarVLA-based self-developed AcrossWAM2.0  
> 首版/论文主模型 backbone：**Qwen3.5-0.8B 固定**；VAM2.0 通过独立 teacher/provider 接口适配，不替换主干。第二 VLM 仅作为跨 VLM 扩展证据。  
> 权威性：本文件替代 `docs/acrosswam2_daily_plan_202609.md`；**已完成日程回填和9月22日以后的安排均以 [`docs/acrosswam2_schedule_update_20260922.md`](acrosswam2_schedule_update_20260922.md) 为准**。下方原 Day 1—30 文本保留为基线计划和偏差审计，不再覆盖滚动更新。  
> 总目标：完成语言条件底座冻结、Direct/Residual/Equal-capacity 公平实验、LIBERO 与 RoboTwin 闭环验证、第二 VLM 接入、VAM2.0 接口握手、轻量化审计及论文 v1。

## 1. 计划起点：已验证事实与未完成项

### 1.1 已验证事实（截至 2026-09-11）

1. AcrossWAM2 核心已独立实现，具备固定 `PolicyContext[D=512,N=64]`、no-world/direct/residual、L1/4-step flow、VAM2 provider 协议、validation best selection 和完整断点续训。
2. 严格 episode 留出：LIBERO 为 1,677 train episodes / 16 validation episodes，禁止 `train_split_all=true` 进入论文结果。
3. E1 no-world 2,000-step 基线：best validation action MSE `0.0740186`，但固定 32 样本文本门禁失败，模型近乎忽略文本。
4. E1-Lang 显式语言版本：56 content slots + 8 language slots + family-neutral action-query FiLM；总参数 `880.729M`，仅增加约 `0.526M`。
5. E1-Lang 2,000-step：best validation action MSE `0.0740320`，与 E1 差 `+0.018%`；固定 32 样本门禁通过，zero text 退化 1.40%，但 shuffled 仅退化 0.0704%。
6. 当前门禁样本集中在同一 black-bowl-to-plate 任务族，不能据此宣称强跨任务语言 grounding。
7. AcrossWAM2 专项测试 `37 passed`；单卡与4卡真实数据训练、checkpoint、resume 链路均已通过。

### 1.2 仍未完成

- 跨任务、语义去重、统计稳健的语言门禁与语言闭环因果验证。
- 真实冻结视觉 target encoder；formal E2 禁止继续使用 `synthetic_patch`。
- E2D/E2R/E2W 公平训练、future/persistence 指标和闭环对照。
- 与 WAM1.0 的同协议成功率、延迟和部署体量复测。
- 第二个真实 VLM family 的 conformance/training 证据。
- VAM2.0 真实 checkpoint/provider golden sample；同事未交付前只能完成协议与离线握手。
- RoboTwin randomized 外部验证、三训练 seed、统计检验和论文完整稿。

## 2. 30天结束时必须交付

| 优先级 | 交付物 | 10月10日验收标准 |
|---|---|---|
| P0 | E1语言底座 | 跨任务 stratified correct/shuffled/zero；样本、置换、语义去重和 checkpoint hash 可复现；至少一组闭环语言反事实结果 |
| P0 | E2公平实验 | E1/E2D/E2R/E2W 同数据、同 horizon、同 action head、同预算；Direct/Residual 参数差异可审计，E2W 与 E2R 部署参数误差≤1% |
| P0 | 世界指标 | future feature MSE/cosine、persistence；可解码分支报告 PSNR/SSIM/LPIPS 和固定采样视频，不能解码时明确标为 feature visualization |
| P0 | 闭环控制 | LIBERO 主结果；至少3个训练 seed；每任务成功数、macro/micro success、95% CI、配对检验与失败类别 |
| P0 | 轻量部署 | 唯一参数、checkpoint bytes、峰值显存、warm-up 后 p50/p95 延迟、控制频率；默认部署不携带冻结 teacher/VAE/VAM2 |
| P1 | 非饱和验证 | RoboTwin randomized 固定任务集，至少主基线与最终方法同协议评测；若未完成三 seed，明确降级为附加结果 |
| P1 | 跨 VLM | 第二个真实 VLM family 通过 C0/C1/C2；world/action core 不出现 family 特例；至少完成真实 batch forward/backward 和 checkpoint round-trip |
| P1 | VAM2.0接口 | schema/capability/cache identity/timeout/fallback 全通过；真实权重到位则完成 golden sample + E3 smoke，未到位则明确 blocked，不伪造效果 |
| P0 | 论文与复现包 | 无虚构结果的中文/英文论文 v1、主表/消融表/效率表、附录、README runbook、配置与结果 manifest |

## 3. 决策门与停止规则

### G1：语言底座冻结门（最晚 9月15日）

- stratified gate 至少覆盖 8 个 task family、128 个有效样本、无字符串或语义自匹配。
- correct 的 paired action MSE 应低于 shuffled 与 zero；同时报告绝对差、相对差和 paired bootstrap 95% CI。
- shuffled 效应若仍小于 0.5% 或 CI 跨零，只允许一次受控修正（last-K 或训练期 hard-negative 二选一），禁止继续堆训练步数。
- 闭环 correct 不得因语言结构引入明显 overall success 回归；否则回退到 E1 no-world 并把语言结构作为负结果。

### G2：Formal E2入口门（最晚 9月20日）

- 冻结 target encoder 有 checkpoint/hash/preprocess manifest；`synthetic_patch` 只保留单测用途。
- E2D/E2R 的 target times、token 数、world depth/width、anchor supervision、action head、数据顺序与训练预算一致。
- 推理泄漏测试证明改变 GT future/action 不改变预测；gate=0 与 no-world 数值等价。
- persistence、future metric 和固定样例输出链可运行。

### G3：Residual主张门（最晚 9月29日）

- E2R 必须同时优于 E1 和等参数 E2W，并在至少一个非饱和闭环 setting 中稳定优于 E2D，才能作为核心贡献。
- 只有 future loss 更低而闭环不升，不得宣称 residual 提高成功率。
- 若 E2R 不成立，论文主线切换为“通用跨 VLM 轻量 world-conditioned framework”，Direct/Residual 作为公平负结果保留。

### G4：VAM2.0效果门（最晚 10月6日）

- 真实 provider/checkpoint 未通过 golden sample、版本 hash、representation kind、时间语义和 leakage audit，E3 不启动。
- E3 只有同数据、同预算优于 E2R，才能宣称 VAM2 教师带来增益。

## 4. 逐日执行计划

### Day 1 — 9月11日（周五）：状态冻结与新计划建账

- 固化 E1/E1-Lang 两个 2,000-step run、best pointer、config hash、checkpoint SHA-256、文本门禁 JSON 和显存/墙钟数据。
- 将 E1-Lang 定义为“候选语言底座”，不将弱同任务门禁写成强 grounding 结论。
- 审查当前 dirty worktree，区分源码、文档、图资产和大文件；大结果继续排除 Git。
- 建立 30 天 experiment registry，字段包含 hypothesis、parent、single variable、seed、GPU、config hash、dataset hash、checkpoint hash、status/exclusion reason。
- 论文：冻结研究问题 RQ1–RQ4、贡献—证据矩阵和所有禁止表述。
- **日终产物**：本计划 v2.0、E1 evidence manifest、阻塞清单；当天不再启动新长训练。

### Day 2 — 9月12日（周六）：跨任务文本门禁实现

- 重写 evaluator 的采样层：按 suite/task/episode 分层，不再按连续 row 等距采样。
- 增加 instruction normalization、exact duplicate 去重、task-family label 和 semantic self-match 检查；无法可靠判断的 pair 直接标 invalid。
- 固化至少 128 样本、8 个 task family、3 个 permutation seed；保存原始 episode/sample identity。
- 增加 paired delta、bootstrap CI、每 task family 分解和 effective unique-instruction count。
- 测试 evaluator 在重复文本、单任务数据和不足样本时 fail closed。
- 论文：完成 Evaluation Protocol—Language Counterfactuals 初稿。
- **资源**：CPU 为主，GPU 0 仅做短 inference smoke。
- **日终产物**：`stratified_text_gate` 工具、单测、schema v2 和固定 manifest。

### Day 3 — 9月13日（周日）：E1跨任务语言复评

- 对 E1 与 E1-Lang 的同一 best checkpoint 分别运行相同 stratified correct/shuffled/zero 门禁。
- 使用3个 permutation seed，汇总总体/每任务 paired effect、CI、prediction shift 和异常样本。
- 检查 zero instruction 是否落入训练时 unconditional 语义，禁止使用 tokenizer 空字符串伪造 zero。
- 若 E1-Lang 满足 G1 离线门，冻结结构；若不满足，登记唯一修正路线并停止其他语言调参。
- 论文：生成语言消融表和一张 paired effect figure，未通过也如实保留。
- **资源**：GPU 0 执行评测；GPU 1–3 保持空闲或跑无 GPU 的数据索引任务。
- **Gate**：决定“直接进入闭环语言验证”或“执行 Day 4 修正”。

### Day 4 — 9月14日（周一）：语言条件最后一次受控修正/闭环准备

- 若 G1 离线通过：实现 LIBERO correct/shuffled/zero closed-loop bridge，固定 observation、environment seed、action seed 和 episode manifest。
- 若 G1 未通过：只选择一种修正——优先训练期跨任务 hard-negative/observation-drop consistency；如数据管线不支持，再选择 Qwen last-K 解冻。不得同时改变结构、LR 和数据。
- 修正路线先跑 200-step smoke 和 2,000-step gate；没有显著效应即停止，不扩到 25k。
- 统一记录 failure category：wrong object、wrong destination、no motion、timeout、unstable grasp、language-conflict。
- 论文：完成 Method—Explicit Language Slots and FiLM；把条件分支写清楚。
- **资源**：需要修正时 GPU 0–3 跑一次2k；否则 GPU 0 做闭环 bridge smoke。
- **日终产物**：语言结构最终候选或负结果、闭环评测配置。

### Day 5 — 9月15日（周二）：E1语言闭环与底座冻结

- 在小规模但跨任务的固定 manifest 上对 correct/shuffled/zero 做 paired rollouts。
- 同时评估 E1 与 E1-Lang，确认 correct overall success 非劣，并验证反事实是否导致可解释失败。
- 运行 checkpoint load、normalization、action horizon 与 control Hz 审计，排除评测桥差异。
- 签署 G1：冻结 E1 backbone/context/action interface；后续 E2 不再修改语言结构。
- 若闭环语言门未通过，论文只报告离线依赖，不宣称语言成功率提升。
- 论文：完成 E1 Baseline 与 Language Gate 结果段。
- **资源**：GPU 0/1 分配模拟器评测；GPU 2/3 用于日志解析和失败视频。
- **日终产物**：E1 freeze tag、paired rollout JSON、G1 决策记录。

### Day 6 — 9月16日（周三）：冻结视觉目标与VAE资产审计

- 审计本地 OpenCLIP `CLIP-convnext_large_d_320.laion2B-s29B-b131K-ft-soup`：权重、preprocess、输出层、license、hash 和单帧吞吐。
- 审计可用 VAE：能否稳定 encode/decode、latent scaling、输入值域、时间/空间压缩和 hash；缺失时只执行已批准下载，不改变 PyTorch/CUDA。
- 选择 formal E2 target：OpenCLIP feature 为控制主目标；VAE/RGB 分支仅用于可解码世界评测，不进入默认部署。
- 建立 current/future frame、camera、physical timestamp 的 golden batch。
- 论文：完成 Target Representation 与训练/部署分离说明。
- **资源**：GPU 0 OpenCLIP smoke，GPU 1 VAE smoke；GPU 2/3 空闲。
- **Gate**：资产不完整则暂停 formal E2，只修资产，不回退 synthetic target 产论文数字。

### Day 7 — 9月17日（周四）：Formal Target Encoder实现

- 将 OpenCLIP target encoder 接入 `FrozenFutureTargetEncoder`，输出固定 64×512 slots 或经有版本号 projector 映射。
- 确保 encoder/projector 冻结、eval mode、无随机 augmentation；训练和 validation preprocessing 完全相同。
- 测试不同 FPS、轨迹尾部、padding、多视角和 timestamp tolerance。
- 对 current anchor 与 future target 生成缓存/在线两条路径做数值一致性测试。
- profile teacher-only 显存/吞吐，明确不计入部署参数。
- 论文：完成 Same-Horizon Future Target 小节。
- **资源**：GPU 0–1 单元/批量编码；GPU 2–3 可并行生成小型 target cache。
- **日终产物**：真实 encoder adapter、golden tensor/hash、target manifest。

### Day 8 — 9月18日（周五）：世界模型离线指标与可视化闭环

- 完成 future feature MSE/cosine、anchor MSE、persistence feature baseline。
- 对可解码 VAE/RGB 支路实现 PSNR、SSIM、LPIPS、temporal difference，并固定 `[0,1]` 值域和 mask 规则。
- 若主世界 token 无原生 decoder，只能通过冻结 probe/nearest-neighbor 显示，并明确标为 feature visualization；不得伪称生成视频。
- 固定 sample IDs，输出 current/persistence/prediction/GT 四联视频及元数据水印。
- 为所有指标增加 sum/count DDP 聚合测试，禁止平均 rank mean。
- 论文：完成 World Metrics and Qualitative Protocol。
- **资源**：GPU 0 指标验证，GPU 1 LPIPS/VAE，GPU 2–3 生成固定样例。
- **日终产物**：offline evaluator、persistence JSON、样例视频和指标测试。

### Day 9 — 9月19日（周六）：E2D/E2R/E2W公平性代码冻结

- 复核 Direct/Residual 的 `AnchorProjector`、world depth/width、target times、token 数和 loss 权重完全一致。
- 实现 E2W 宽 action-head 参数匹配工具，使推理可达 unique parameters 与 E2R 误差≤1%。
- 将显式语言底座传播到 E2D/E2R/E2W，验证 `language_mask` 在 world fusion 后保留。
- 增加 GT future/action 改动不影响 inference、跨 episode target 错配 fail、gate=0 精确旁路测试。
- 冻结 comparison registry 和单变量 diff 报告。
- 论文：完成 Direct vs Residual 数学等价边界与公平对照设计。
- **资源**：CPU 测试为主，GPU 0 做真实 batch forward/backward。
- **日终产物**：三份 resolved config、参数匹配报告、fairness/leakage report。

### Day 10 — 9月20日（周日）：E2四卡smoke与G2签署

- E2D/E2R/E2W 各跑 200-step 4卡 smoke；检查 NaN、OOM、unused parameters、future/action gradient reachability。
- 每臂验证 checkpoint selection、periodic/final checkpoint 和 resume+1 step。
- 比较吞吐、峰值显存和首轮 future metric；只排查实现错误，不根据结果调 test-facing 超参。
- 对 resolved config 做自动 single-variable diff，任何非预期差异必须修复后重跑。
- 签署 G2；未通过则 formal E2 顺延，禁止带已知不公平项启动。
- 论文：冻结 Implementation Details 表的 E2 配置。
- **资源**：GPU 0–3 依次执行三臂 DDP smoke。
- **日终产物**：G2报告、smoke logs、resume证据、formal launch commands。

### Day 11 — 9月21日（周一）：E2 seed-0正式训练

- 按预注册顺序启动 E2D、E2R、E2W seed 0；相同 effective batch、updates、warmup、数据顺序和 validation cadence。
- 训练中实时记录 action/future/anchor/gate metrics、gradient norm、吞吐和显存。
- best checkpoint 只由 validation metric 选择，test/closed-loop success 不参与挑点。
- 训练失败只允许从 complete checkpoint 恢复；所有 retry 保留原因。
- 论文：完成 Training Objectives 公式与损失权重表。
- **资源**：三臂轮流独占 GPU 0–3；夜间连续执行。
- **日终产物**：三个 seed-0 best checkpoints、完整曲线和 run manifests。

### Day 12 — 9月22日（周二）：E2离线分析与采样评测

- 对 E1/E2D/E2R/E2W best checkpoint 运行同一 held-out action evaluator。
- 汇总 future/persistence、PSNR/SSIM/LPIPS（仅可解码分支）和固定样例视频。
- 跑 world gate=0、world token zero/shuffled/time-shift 因果臂，确认 action expert 是否实际利用 future condition。
- 分析 residual magnitude、anchor error、future reconstruction error，避免以代数等价 loss 冒充创新。
- 若 E2R/E2D 均不优于 E1，启动一次定位实验，不修改 formal run；重点查 target alignment、gate saturation 和 condition scale。
- 论文：生成 E2离线主表、world消融表草稿。
- **资源**：GPU 0/1 离线评测，GPU 2/3 采样与可视化。
- **日终产物**：seed-0 offline report、因果消融和失败诊断。

### Day 13 — 9月23日（周三）：LIBERO seed-0闭环主评测

- 使用同一 episode/env/action seed manifest，对 E1/E2D/E2R/E2W 进行 paired rollout。
- 输出 suite/task/episode 原始 success、steps、failure category 和 checkpoint hash。
- 同时保留 correct instruction 与 world-zero 关键对照，不做 checkpoint 二次选择。
- 计算 macro/micro success、paired difference、Wilson/Clopper-Pearson CI 与 McNemar/Fisher（按协议适用）。
- 论文：完成 Closed-loop Evaluation Protocol。
- **资源**：GPU 0–3 分配给独立 simulator worker；保持每臂相同并发度。
- **日终产物**：seed-0 LIBERO raw JSONL、汇总表和失败视频索引。

### Day 14 — 9月24日（周四）：非饱和与扰动恢复评测

- 构造/复核 LIBERO randomized、镜像方向、目标位置扰动、遮挡或恢复设置，禁止改变任务成功定义。
- 对 seed-0 E1/E2D/E2R/E2W 进行相同初始状态 paired rollout。
- 分析 world prediction 质量与 success 的相关性，但明确相关性不替代因果对照。
- 召开第一次 Go/No-Go：决定 E2R 是否值得进入多 seed；若无信号，仍保留 E2D/E2R负结果并减少无意义长跑。
- 论文：完成 Robustness Setting 和初步结果文字。
- **资源**：GPU 0–3 闭环评测。
- **Gate**：输出 G3 provisional decision，不提前宣称 residual 成立。

### Day 15 — 9月25日（周五）：多seed正式训练队列

- 对保留的 E1/E2D/E2R/E2W 启动 seeds 1、2；若 E2R已明确无信号，仍至少补一 seed 用于确认负结果。
- 训练配置冻结，不因 seed-0 test success 调参；有效 batch 和 update 数保持一致。
- 根据实测低显存可选择单卡并行，但必须通过 gradient accumulation 保持 effective batch，并登记 resource-mode；论文主比较优先使用相同4卡 DDP模式。
- 自动监控 complete marker、NaN、磁盘、ETA；异常作业只恢复不重启新随机序列。
- 论文：补全 Reproducibility 与 Seed Policy。
- **资源**：优先 GPU 0–3 顺序 DDP；若并行单卡，四臂各占一张且不访问 GPU 4–7。
- **日终产物**：多 seed checkpoint 队列、运行状态和异常记录。

### Day 16 — 9月26日（周六）：多seed收尾与离线统计

- 完成未结束训练与唯一必要重跑，校验所有 best pointer/metric/checkpoint hash。
- 统一计算三 seed action/future/anchor 指标均值、标准差、per-seed raw value。
- 检查是否存在 seed 与结构交互、异常收敛或 best-step 偏移；禁止删除差 seed。
- 对 E2R/E2D 参数、FLOPs、checkpoint bytes 做同口径复核。
- 论文：完成 Offline Results 与 Ablation 初稿。
- **资源**：GPU 0–3 收尾训练/评测。
- **日终产物**：multi-seed offline table、训练稳定性图和异常说明。

### Day 17 — 9月27日（周日）：三seed LIBERO闭环

- 对每个保留方法的三 seed best checkpoint 跑固定 LIBERO paired manifest。
- 合并 per-task/per-seed success，计算层次 bootstrap CI 与配对检验。
- 检查 E2R 是否同时超过 E1、E2W，并在非饱和 setting 超过 E2D。
- 对语言 correct/shuffled/zero 至少在最终候选方法上复跑，确认 world 分支未削弱语言依赖。
- 论文：生成 LIBERO 主结果表和置信区间图。
- **资源**：GPU 0–3 simulator workers，训练冻结。
- **日终产物**：三 seed LIBERO主结果和 G3数据包。

### Day 18 — 9月28日（周一）：失败分析与Residual最终判决

- 按任务、场景、失败类别、动作阶段对 E1/E2D/E2R/E2W 做差分分析。
- 抽查成功转失败、失败转成功的 paired episode，固定规则选案例，禁止 cherry-pick。
- 签署 G3：Residual成立、Direct更优、或world无增益三选一；对应调整论文主线，但不删除负结果。
- 冻结主方法结构，此后不新增大模块；只允许协议内补跑。
- 论文：完成 Results、Failure Analysis、Limitations 第一版。
- **资源**：GPU 0/1 重放案例，CPU 统计；GPU 2/3 可用于视频渲染。
- **日终产物**：G3最终决策、failure taxonomy 和案例包。

### Day 19 — 9月29日（周二）：Action Flow单变量验证

- 在冻结的最终 world variant 上把 L1 替换为固定4-step conditional flow；同时跑 no-world flow 对照。
- 先 200-step smoke，再 seed-0 固定预算；禁止同时改变 context/world/训练数据。
- 比较闭环 success、action smoothness、推理延迟和稳定性；flow 若无增益或延迟不可接受，L1 保留为主模型。
- 对 token-independent noise、time schedule 和 generator seed 做可复现审计。
- 论文：决定 L1/Flow 谁进入主表，另一项进入 action formulation 消融。
- **资源**：GPU 0–3 依次训练与小规模 rollout。
- **日终产物**：E1-F/最终world-F报告与 action-head 决策。

### Day 20 — 9月30日（周三）：九月底里程碑冻结

- 冻结九月代码、E1/E2 主结果、实验 registry、数据 manifest 和所有已完成 checkpoint hash。
- 与 WAM1.0 在相同 LIBERO 协议下复核至少一个代表 checkpoint，禁止直接混用历史不同协议数字。
- 输出九月里程碑报告：成立结论、负结果、缺失项、十月机会项。
- 更新 README 当前状态、训练/评测命令、已知限制和恢复方法。
- 论文：完成 Method + Experiments + 九月 Results 的无占位草稿。
- **资源**：GPU 0–2 WAM1/WAM2同协议复测，GPU 3 profile。
- **日终产物**：September freeze bundle、论文中期稿和可复现 runbook。

### Day 21 — 10月1日（周四）：第二VLM family资产与能力审计

- 优先选择本地已有 Qwen3-VL-2B 作为第二真实 family；若只是同 family 不足以支撑“跨架构”，同步评估 MiniCPM-V/其他已存在资产的可用性，但不临时大规模下载。
- 记录 processor、vision metadata、hidden width、padding、image token、checkpoint/license/hash。
- 生成 `BackboneCapabilities` 报告，列明 C0/C1/C2 所需适配点。
- 核心代码扫描：禁止在 world/action core 新增 model-type 分支。
- 论文：完成 Cross-VLM Compatibility 定义和证据等级。
- **资源**：GPU 0/1 分别加载候选 backbone；GPU 2/3 空闲。
- **日终产物**：第二VLM选择决策、capability manifest 和适配清单。

### Day 22 — 10月2日（周五）：第二VLM adapter实现与C0/C1

- 实现 family-specific processor/backbone runner/token typing；输出相同 56 content + 8 language `PolicyContext`。
- world/fusion/action core 不修改；adapter 之外不暴露 tokenizer/image special IDs。
- 用同一 golden semantic batch 验证 shape、dtype、mask、padding、save/load、freeze policy 和 inference/train preprocessing一致。
- 完成 C0 import/build 与 C1 canonical context conformance。
- 论文：绘制两 family → one core 接口图。
- **资源**：GPU 0 单卡真实模型 smoke；CPU 全量契约测试。
- **日终产物**：第二adapter、C0/C1报告和全量回归。

### Day 23 — 10月3日（周六）：第二VLM C2训练与checkpoint

- 在第二 VLM 上执行真实 LIBERO 2-step、200-step 和 resume+1 smoke。
- 验证 adapter-only/last-K策略、显存、吞吐、梯度可达和 checkpoint round-trip。
- 使用同一 stratified language gate 检查正确/反事实文本是否影响输出。
- 若 C2需要 core 特例或不稳定，停止性能主张，只保留 C1兼容证据。
- 论文：完成 Cross-VLM Engineering Results 表。
- **资源**：GPU 0–3用于200-step DDP或按模型规模调整，但不改变协议。
- **日终产物**：C2 checkpoint、文本门禁和资源报告。

### Day 24 — 10月4日（周日）：跨VLM迁移与性能边界

- 测试三种初始化：第二VLM从头训练 core、复用第一VLM world/action core、仅重训 adapter；明确区分兼容性与迁移性。
- 只跑 seed-0固定预算与小规模闭环，避免用单一结果声称普适SOTA。
- 比较性能、收敛速度、可训练参数和 adapter checkpoint bytes。
- 若复用失败，分析 representation alignment，而不是在 core 中加入 family hack。
- 论文：完成 Cross-VLM Transfer/Limitations 小节。
- **资源**：GPU 0–3训练和小规模评测。
- **日终产物**：迁移对照表、可复用/不可复用边界结论。

### Day 25 — 10月5日（周一）：VAM2.0同步接口握手

- 与 VAM2 同事冻结 schema version、task profile、frame roles、timestamps、instruction/hash、representation kind、valid mask、producer/model/projector hash。
- 使用真实样例或同事提供的最小离线 artifact 做 capability negotiation 和 cache identity。
- 测试 instruction/context/time/config变化必然改变 cache key；未知 schema、partial、stale、timeout 明确回退。
- 确认 VAM2-General 不接收 robot action/state/success/GT future。
- 论文：完成 VAM2 Teacher Boundary 与安全边界。
- **资源**：CPU协议测试；GPU 0只在收到真实 artifact 时解码/投影。
- **日终产物**：签字版接口文档、golden request/response、阻塞项。

### Day 26 — 10月6日（周二）：E3 smoke或Provider压力测试

- 若真实 VAM2 checkpoint/provider 已到位：完成 golden sample、吞吐/显存、offline cache 生产和 E3 200-step smoke。
- 若未到位：运行 mock/offline provider 的 corruption、timeout、partial、version mismatch、fallback 全套压力测试；明确 E3效果 blocked。
- 验证默认部署在 provider 不可用时回退 student-only/no-world，不崩溃、不读取陈旧 cache。
- 真实 E3只有通过 G4才可进入后续长训；不为赶计划用 mock生成性能数字。
- 论文：按事实写“真实E3结果”或“接口已就绪、效果未验证”。
- **资源**：真实 provider到位时 GPU 0–3；否则 CPU + GPU 0 smoke。
- **日终产物**：G4报告、E3 smoke或完整负测报告。

### Day 27 — 10月7日（周三）：RoboTwin协议与数据审计

- 审计 RoboTwin merged 数据、embodiment映射、action/state统计、相机、FPS和任务列表。
- 固定 clean/randomized、episode seeds、instruction arms和成功定义；与 WAM1同协议。
- 将最终 E1与最终world方法迁移，先跑真实 batch、200-step和小任务闭环 smoke。
- 排除 LIBERO-specific normalization、相机顺序或action horizon假设。
- 论文：完成 RoboTwin Dataset and Protocol。
- **资源**：GPU 0–1训练smoke，GPU 2–3 simulator/evaluator。
- **日终产物**：RoboTwin manifest、smoke report和迁移问题清单。

### Day 28 — 10月8日（周四）：RoboTwin randomized主验证

- 对 WAM1、E1-Lang 和最终world方法运行固定 RoboTwin clean/randomized paired set。
- 至少完成 seed-0完整任务覆盖；资源允许则补 seeds 1、2，不能完成则明确为附加证据。
- 输出每任务成功数、macro/micro、CI、配对差、失败类型和代表视频。
- 检查 world收益是否只存在于LIBERO；若不外推，论文中收缩泛化主张。
- 论文：完成 External Validation 与 domain shift 分析。
- **资源**：GPU 0–3 simulator workers。
- **日终产物**：RoboTwin结果表、随机化分析和主张边界。

### Day 29 — 10月9日（周五）：部署、效率与复现冻结

- 导出最终 deploy checkpoint，移除 target encoder、VAE、VAM2 teacher、训练期 evaluator和不可达模块。
- 做 tensor-key accounting、unique parameter、checkpoint bytes、load peak、runtime peak、p50/p95 latency、control Hz。
- 同硬件同 batch/dtype/warm-up 比较 WAM1、E1与最终方法；参数和量化字节不得混报。
- 从 README 命令重跑 full tests、contract smoke、checkpoint load、单episode rollout和resume。
- 执行代码审查、`git diff --check`、大文件/秘钥扫描、Git identity核验；结果未审查前不推送。
- 论文：完成 Efficiency、Reproducibility、Limitations 和附录配置表。
- **资源**：GPU 0 profile，GPU 1–3复现/部署smoke。
- **日终产物**：deploy bundle、效率表、artifact manifest和release candidate。

### Day 30 — 10月10日（周六）：论文v1与月度验收

- 自动生成主结果、消融、语言、world、效率、跨VLM、RoboTwin表格与图，数字只来自冻结JSON。
- 合并 Abstract、Introduction、Related Work、Method、Experiments、Results、Limitations、Conclusion和附录。
- 检查每项核心主张是否有直接证据；无真实VAM2、无显著residual或无跨VLM性能时主动收缩措辞。
- 做一次内部红队审稿：方法正确性、实验公平性、泄漏、统计、轻量化口径、复现和匿名信息。
- 冻结 source/PDF/hash、代码commit、configs、result manifests、figures和handover；列出下一月未完成项。
- **资源**：只允许复现级短smoke，不在最后一天新增模型或长实验。
- **最终产物**：论文v1、复现包、月度验收报告、VAM2对接包和下一阶段Go/No-Go清单。

## 5. 四卡资源与并行规则

1. **正式公平训练**：默认 GPU 0–3 单个4卡DDP作业，三臂按注册顺序串行；不同资源模式不能悄悄混入主比较。
2. **评测阶段**：允许4张卡各跑独立 simulator worker，但每个方法必须使用相同 worker 数和环境设置。
3. **独立单卡并行**：仅在模型显存、effective batch、gradient accumulation和数据顺序均可对齐时使用；必须在 manifest 标注。
4. **GPU边界**：不得访问、占用或终止 GPU 4–7 上的进程；启动前执行空闲与进程检查。
5. **训练/评测互斥**：长训练与闭环评测不共享同一物理卡，避免吞吐和延迟数据失真。
6. **磁盘纪律**：best仅保留一个完整快照；periodic按容灾策略保留；禁止无审批删除有效结果，禁止把checkpoint/cache提交Git。

## 6. 每日固定节奏

| 时间 | 动作 | 必须记录 |
|---|---|---|
| 09:30 | GPU/进程/磁盘/失败作业巡检 | GPU IDs、占用者、磁盘余量、恢复点 |
| 10:00 | 当日实验注册与单变量diff | hypothesis、parent、config/dataset hash、seed |
| 14:00 | 中期检查 | loss、validation、grad、显存、吞吐、ETA、异常 |
| 18:00 | 评测/分析切换 | best checkpoint、指标命令、raw artifact位置 |
| 22:00 | 日终冻结 | valid/failed/diagnostic/excluded状态、结论边界、明日队列 |
| 每日2小时 | 论文同步写作 | 当天新增方法、协议、结果或限制，不等月底补写 |

每次有效运行必须保存：

```text
run_id / experiment_id / hypothesis / parent_baseline / single_variable
git_commit_or_dirty_diff_hash / resolved_config_hash / dataset_manifest_hash
backbone / target_encoder / world_mode / action_head / seed
GPU IDs / dtype / effective_batch / updates / wall_time / peak_memory
best_checkpoint / checkpoint_sha256 / selection_metric
raw_metrics / rollout_manifest / status / exclusion_reason
```

## 7. 计划优先级与延误裁剪

若累计延误超过2天，按以下顺序裁剪：

1. 取消第二VLM的完整闭环，只保留C0/C1/C2；不取消第二VLM接口证据。
2. RoboTwin只保留seed-0完整任务覆盖，不伪称三seed稳定性。
3. Flow action head降为200-step + seed-0附录消融，L1继续作为主结果。
4. 真实VAM2未到位则停止等待，只交付协议/golden schema/fallback测试。
5. 不得裁剪：E1语言稳健门、E2D/E2R/E2W公平性、泄漏审计、LIBERO闭环、参数/延迟审计、负结果披露和论文主张收缩。

## 8. 10月10日最终判定

- **成功路线A**：E2R通过G3，成为“轻量Residual World-Conditioned Policy”主方法；第二VLM与VAM2接口作为通用性证据。
- **成功路线B**：E2R未通过，但Direct/world或跨VLM框架在闭环/效率上成立；论文改为通用轻量框架，Residual作为严格负结果。
- **诚实路线C**：world不提升成功率；交付可靠跨VLM底座、语言条件修复、VAM2兼容协议和完整负结果，不宣称性能提升，并据失败分析规划下一月。

任何路线都必须满足：结果可追溯、训练/validation/test隔离、默认部署≤1.20B、无GT泄漏、无mock效果冒充和完整复现记录。
