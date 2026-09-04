# AcrossWAM 1.0 初稿审阅报告

> 审阅对象：`iclr2027_conference.tex`（08-20_18-36 版本）
> 审阅原则：只把代码、机器可读结果或已公开 LaWAM 协议直接支持的内容写成完成态 claim。

## 五维度评分

1. **贡献：⚠️ 部分需补充。** 潜在世界接口、双查询布局、Flow-DiT 动作专家和紧凑主干结果均写清；但 AcrossVAM 主干尚无代码级映射和闭环结果，因此只能声称“接口兼容”，不能声称“跨主干性能不变”。
2. **写作清晰度：✅。** 故事线为“VLA 无显式未来 → 像素 WAM 代价高 → 潜在子目标接口 → 两阶段训练 → 闭环与效率证据”。术语在首次出现时定义，方法公式和变量解释基本完整。
3. **实验充分性：⚠️。** LIBERO、RoboTwin、真实机器人、延迟和紧凑主干均有证据；缺少机器可读的三随机种子组件消融以及 AcrossVAM 主干主实验。
4. **评估完整性：⚠️。** 紧凑主干采用 2,000 回合逐 episode 配对和精确 McNemar 检验，统计较强；真实机器人结果缺少置信区间，主模型/消融训练缺少 seed 方差。
5. **方法设计合理性：✅/⚠️。** 两阶段设计与代码一致；未来特征、蒸馏和 flow loss 均有明确动机。AcrossVAM 分支及“阶段一无需重训”的跨主干实践仍需实验验证。

## Claim--Evidence 对齐

| Claim | Evidence | Status |
|---|---|---|
| 潜在视觉子目标可避免像素未来生成 | 单次 latent decoder 路径；187 ms；与 1,413/4,482 ms 像素 WAM 对比 | supported |
| LIBERO 平均成功率 98.6% | LaWAM 已公开评测协议与结果；项目图表 | supported |
| RoboTwin clean/randomized 为 92.64%/89.80% | 已公开 50 任务、100 trials/task 表格 | supported |
| 三项真实任务平均成功率 90.0% | 已公开每任务 30 trials 表格 | supported |
| 0.8B 主干保持 97.45% 且未检测到显著退化 | `docs/metrics/libero_qwen35_0p8b_paired.json`，2000 配对回合，McNemar p=0.2664 | supported |
| 部署参数减少 42.4% | `docs/qwen35_0p8b_compression_report.md`；1078 个保留张量逐比特核验 | supported |
| 可支持 Qwen-VL 或 AcrossVAM | Qwen 适配器与两种 Qwen 主干已验证；AcrossVAM 只有图与接口描述 | needs evidence |
| 各组件均必要 | 公开 LaWAM 消融仅提供趋势图；当前项目缺机器可读多 seed 数值 | needs evidence |
| 语言 CFG 提高冲突指令遵循率 | `docs/metrics/language_placement_metrics.json`，27.4%→50.3%，Fisher p=1e-5 | supported as diagnostic |

## 发现的问题（按优先级）

1. **[高优先级] AcrossVAM 主干证据缺失。** 建议先定义代码级 adapter/config/checkpoint，再按同一 LIBERO/RoboTwin episode keys 评测；完成前保留正文中的限制性措辞。
2. **[高优先级] 组件消融缺少可引用数值。** 至少补 flow-only、w/o world decoder、w/o distill、w/o future loss、w/o state grounding、GT/pred subgoal 六组，三 seed，报告均值±标准差。
3. **[中优先级] AcrossWAM 与 LaWAM 的新颖性边界。** 当前稿已主动披露技术谱系。最终投稿需要明确“新接口/新主干/新实验”相对 LaWAM 的代码 diff，避免被审稿人判断为单纯改名。
4. **[中优先级] 真实机器人统计。** 需要 Wilson/Clopper--Pearson 置信区间，最好逐 trial 配对或至少增加试验数。
5. **[中优先级] 页面限制。** 当前环境没有 TeX 引擎，未核实 ICLR 9 页正文限制；生成 PDF 后可能需要压缩 Related Work、语言诊断和附录前的实现细节。
6. **[低优先级] Fast-WAM 表格行。** 数值由 LaWAM 比较表二次引用，最终稿应补 Fast-WAM 的原始论文条目。

## 反向大纲检验

1. 通用操作需连接语言语义、视觉状态与连续控制。
2. VLA 有语义但不显式表示动作后的未来。
3. 像素 WAM 有未来但代价高、控制延迟大。
4. AcrossWAM 用潜在视觉子目标作为中间接口。
5. 阶段一从视觉转移学习 latent action 和世界解码器。
6. 阶段二用 ACT queries 蒸馏 latent action，用 flow queries 驱动连续动作专家。
7. 闭环结果验证性能/效率，紧凑主干验证可压缩性。
8. 现有证据尚不能证明 AcrossVAM 分支与所有组件的跨 seed 稳健性。

首句链条逻辑完整，没有明显跳跃。提交前必须优先补齐上述两个高优先级实验问题。
