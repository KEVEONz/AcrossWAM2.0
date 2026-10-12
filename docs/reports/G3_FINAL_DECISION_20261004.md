# G3 最终决策：残差预测是否提高闭环成功率？

**日期：2026-10-04**  
**结论：NO-GO（不支持将残差预测作为成功率提升贡献）**

## 1. 决策范围与证据

比较 E1、直接世界预测 E2D、残差世界预测 E2R、等容量加宽动作头 E2W。四臂均使用 Qwen3.5-0.8B 主干、相同的 LIBERO 训练清单、物理 GPU5/6/7 三卡、effective batch 96、25,000 steps 和 validation-best 选点；各训练种子在物理 GPU4 上以相同 `libero_10` 10任务×10回合、仿真 seed 0、chunk 8、correct task text 做配对闭环。共12个正式训练 run 和12个100回合评测臂，终态状态均为0；三种训练 seed 的 episode keys 在臂内严格配对、跨 seed 共享。

核验与汇总脚本：`tools/acrosswam2/summarize_multiseed_closed_loop.py`。状态为 PASS 的验证结果：`docs/reports/frozen_indices/mature_gpu567_libero10_multiseed_aggregation_s012_verified.json`。该产物检查训练/评测设备、评测配置、exact episode keys、summary 设置，并对12个 validation-best checkpoint 导出包进行 SHA-256 校验。

## 2. 三训练 seed 闭环结果

每格为成功数/100；括号为各训练 seed 等权均值 ± 样本标准差，单位为百分点。

| 臂 | Seed 0 | Seed 1 | Seed 2 | 三 seed 均值 ± SD |
|---|---:|---:|---:|---:|
| E1 | 85 | 79 | 87 | 83.7 ± 4.2 |
| E2D | 86 | 92 | 85 | **87.7 ± 3.8** |
| E2R | 83 | 89 | 85 | 85.7 ± 3.1 |
| E2W | 78 | 90 | 83 | 83.7 ± 6.0 |

每个训练 seed 的配对差分（百分点）：

| 比较 | Seed 0 | Seed 1 | Seed 2 | 等权平均 | 一致性 |
|---|---:|---:|---:|---:|---|
| E2D − E1 | +1 | +13 | −2 | +4 | 2/3为正 |
| E2R − E1 | −2 | +10 | −2 | +2 | 1/3为正 |
| E2R − E2D | −3 | −3 | 0 | −2 | E2R从未更好 |
| E2R − E2W | +5 | −1 | +2 | +2 | 2/3为正 |
| E2D − E2W | +8 | +2 | +2 | +4 | 3/3为正 |

使用训练 seed→任务→episode 的配对层次 bootstrap（10,000次；共享 paired draws；seed=20261004）作描述性不确定性估计：E2D−E1 的95%区间为[−7.0,+16.7]pp，E2R−E1 为[−6.7,+13.7]pp，E2R−E2D 为[−9.3,+5.3]pp，E2D−E2W 为[−12.7,+5.0]pp，均包含0。**只有三个训练 seed，区间和 bootstrap 正比例不能解释成假设检验 p 值。**

## 3. 按预注册规则作出的判断

E2R 没有跨 seed 稳定优于 E1、E2D 或 E2W：它相对 E1 只在1/3训练 seed 为正，相对 E2D 是两负一平，相对 E2W 是两正一负；残差专属性的离线 validation MSE 同样没有优势。因此 G3 判 **NO-GO**：论文不能声称“残差预测提高了机器人成功率”，不应再为该主张调参或选取有利 seed。

E2D 是当前下一阶段的**描述性领先候选**（均值87.7%，高于另外三臂；对 E2W 三个 seed 都为正），但其配对层次 bootstrap 区间仍包含0，且世界 gate 归零闭环此前未显示稳定变化。因此不能把它提升解释成已确立的因果 world-route 收益，更不能替代新的协议匹配基线。保留 E1 作为简单且较轻基线，E2R/E2W 作为负/控制消融。

## 4. 仍支持与尚未支持的主张

- **参数轻量化：支持参数量结论。** E1 为880.203M、E2系列约899.721M唯一参数，较本地 Qwen3.5 WAM1 slim 参考的1,472.647M少约38.9%–40.2%。这不是端到端延迟、峰值显存或成功率优势证据。
- **语言 grounding：**已有闭环 correct/shuffled/zero 对照支持原任务行为对文本条件敏感；具体数值与测试边界见 `docs/reports/RESULTS_UPDATE_20260924.md`。
- **VAM2.0 兼容：未达真实兼容。** C6-FIXTURE 通过；真实 VAM2 源码、runner、golden request/response 尚未在工作区可用，C6-REAL 仍 BLOCKED/NOT TESTED。
- **跨 VLM：**Qwen3-VL-2B 真实 C1 adapter/conformance 报告为 PASS；C2 真实训练/恢复闭环尚无结果。
- **性能与外部验证：**同硬件的 WAM1 闭环、无共享进程干扰的 latency/peak-memory、RoboTwin 外部验证、论文完整稿均未由本报告验收。

## 5. 运行状态和紧接计划

- 截至本报告生成，seed0/1/2四臂25k训练和三 seed LIBERO-10评测均已完成；多 seed aggregation PASS。
- 10月4日计划的 action-flow 对照没有正式训练结果。Flow action-head 定向 CPU 单测 `5 passed`，相关文件 `py_compile`、C2 launcher `bash -n` 与 `git diff --check` 通过；但尚未做端到端训练/评测 smoke。GPU 访问在当前 Codex 会话中的授权审核失败，普通隔离环境无法访问 NVIDIA driver；因此没有启动新的 GPU 训练或评测，也没有尝试绕过审核。需先恢复受支持的 GPU 执行通道并重新做4–7号卡实时准入。
- VAM2真实适配需等待同事提供可读源码/包、schema精确定义、golden样本及可调用 runner。工作区的 `/9950backfile/zhangyafei/AcrossVAM` 是 VAM1.0 代码，不等于 VAM2.0 实现。
- 下一优先级：冻结 G3 负结果；完成效率测量和协议匹配 WAM1 对照；收集 VAM2真实接口交付；按资源与10月10日截止决定是否做Flow/C2/RoboTwin。若GPU审核阻塞持续，应优先确保论文 Results/Limitations、复现包与参数证据完整，而非把未运行实验写成完成。
