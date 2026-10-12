# AcrossWAM2.0 模型整体架构图

版本：v2，2026-09-09。版式参考用户提供的 `acrossWAM_pipeline.png`，仅继承两阶段虚线分区、彩色 token、VLM 长条主干和堆叠动作专家等视觉语言；架构内容为 AcrossWAM2.0 新方案。

## 文件

- `AcrossWAM2.0_model_architecture_v2.pptx`：单页 16:9 PPT，282 个原生可编辑对象，无整页图片扁平化。
- `AcrossWAM2.0_model_architecture_v2.png`：3200×1800 高清预览。
- `validation.json`：PPT 回读、对象数量和文字边界检查结果。

## 架构口径

### Stage 1：Residual World Representation Learning

- 当前与真实未来观测通过同一个冻结视觉编码器 E，得到 `z[t]` 与 `z[t+h]`。
- 主要监督目标为 `Δz_gt = z[t+h] - z[t]`。
- VLM family adapter 提供统一的 `PolicyContext C[t]`，结合物理时间查询 `q[h]` 预测 `Δz_pred[h]`。
- `z_hat[t+h] = z[t] + Δz_pred[h]` 只表示潜在视觉子目标，不是 RGB 视频生成结果。
- VAM2.0 生成未来是可选蒸馏源，必须经过同一 E 并按目标时间、视角和 token slot 对齐；真实轨迹监督优先。

### Stage 2：Cross-VLM Policy Learning & Inference

- 多视角当前/短历史观测与原始任务指令进入可替换 VLM；family adapter 输出固定宽度的 PolicyContext。
- 学生残差世界模型只使用当前可观测条件，输出预测 world tokens。
- Gated Fusion 融合 world tokens、PolicyContext 与可选 robot state；`gate=0` 提供无世界对照和回退路径。
- 动作专家比较 4-step Flow 与 parallel L1，输出 action chunk。
- 部署时不加载 VAM2.0、不使用真实未来。冻结视觉编码器 E 默认只参与离线标签构造；若未来设计要求在线使用，必须重新计入部署预算。

残差预测收益、≤1.20B 部署目标和 VAM2.0 教师收益均待闭环实验验证。直接未来预测与残差预测必须保持时间跨度、模型容量、数据和训练量相同。

## 重新生成

```bash
python /9950backfile/zhangyafei/AcrossWAM2.0/tools/make_wam2_pipeline_v2.py
```

脚本使用 `/9950backfile/zhangyafei/figure_tools/.deps` 中已有的 python-pptx、Pillow 和 PyMuPDF，不加载模型、不占用 GPU。PPT 字体设置为 Microsoft YaHei，但未嵌入字体；当前环境没有 PowerPoint/LibreOffice，尚未执行 Office 原生渲染检查。
