# AcrossWAM2.0 首版技术路线图

日期：2026-09-09。用途：研发与跨团队接口讨论；不是已实现系统或实验结果声明。

## 交付内容

- `AcrossWAM2.0_技术路线_v0.1.pptx`：4 页 16:9 PPT；文字、模块、箭头均为原生可编辑对象，各页附讲解备注。
- `01_architecture.png`：整体架构，3200×1800。
- `02_residual_learning.png`：残差预测与监督链路，3200×1800。
- `03_vam2_contract.png`：VAM2 职责与接口验收，3200×1800。
- `04_validation_roadmap.png`：消融、轻量预算与验证路线，3200×1800。
- `00_contact_sheet.png`：四页总览。
- `validation.json`：PPT 回读、可编辑对象数量与文字边界检查结果。

## 口径说明

1. 最新路线是基于 StarVLA 重建独立策略，不继续旧 VAM1-DiT 训练推进。
2. 首版动作输入为上下文与**学生预测的未来特征残差**。真实/生成未来仅做监督，不直接输入动作头。
3. 当前与未来通过同一冻结编码器 E 构造残差标签。E 可离线生成标签，不要求首版额外部署视觉教师；如果后续推理需要 E，必须重新计入部署预算。
4. 图中 `z_next` 指目标物理时间 `t+h`，不限定为紧邻下一帧；`E(video)` 指同一目标时间、相机与 token slot 的生成未来特征。`Δz_pred` 为预测残差。
5. ≤1.20B 和延迟降低 20% 是目标；残差与 VAM2 教师收益均待闭环消融。冻结参数仍计入部署参数。
6. A/B/C/D 为本图局部消融编号，不替代调研报告 E0–E6。B/C 固定跨度、容量、数据、训练步数；多时间跨度另行消融。动作输入由完整未来变为残差也属于方法变化；若只研究损失参数化，应进一步保持动作条件语义一致。
7. VAM2 为通用、action-free 视频底座；AMST 输出非强制。接口兼容需真实模型、golden samples 和闭环测试，不以 mock 或投影维度一致代替。

依据：本项目 `docs/acrosswam2_rebuild_research_20260909.md` 及随后残差预测讨论。未新增外部事实或声称已有成功率提升。

## 生成与编辑

```bash
python /9950backfile/zhangyafei/AcrossWAM2.0/tools/make_wam2_roadmap.py
```

依赖：python-pptx、Pillow、PyMuPDF；脚本优先使用 `/9950backfile/zhangyafei/figure_tools/.deps` 已有依赖，不改训练环境、不加载模型、不使用 GPU。

预览图与 PPT 由同一布局源生成，PNG 使用 Pillow 与 PyMuPDF 自带 CJK 字体，**不是 PowerPoint 实际截图**。PPT 设置为微软雅黑（Microsoft YaHei），未嵌入字体；不同电脑替代字体可能带来轻微排版差异。已检查预览图与原生对象回读；当前机器无 PowerPoint/LibreOffice，未做 Office 原生渲染检查。
