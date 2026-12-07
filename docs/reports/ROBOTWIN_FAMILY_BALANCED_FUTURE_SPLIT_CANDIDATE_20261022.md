# RoboTwin 后续训练用任务族均衡验证候选（2026-10-22）

**16:05更新：本页v1候选仅保留为历史设计记录，不可直接用于未来VAM2重训。** [上游暴露复核与v2实现](ROBOTWIN_FAMILY_BALANCED_FUTURE_SPLIT_IMPLEMENTATION_20261022.md)发现原56条新增留出中2条曾进入冻结VAM2主干的512条适配clip，且其中1条进入100窗口面板。独立v2候选重新选出56条并排除这些上游episode；新训练/验证清单和面板已通过真实数据加载与单worker预检。以下v1数字描述的是旧候选，不作为当前或未来模型的无泄漏验证合同。

[当前VAM2验证覆盖审计](ROBOTWIN_VAM2_MSE_INTERPRETATION_20261022.md)确认固定80窗口只见19/50任务族，完整留出划分也只见39/50。根因可由[原split选择器](/data/vam2_backbone_swap_20261018/starVLA/dataloader/gr00t_lerobot/datasets.py)直接解释：`task_stratified`只从至少出现两次的**相同指令字符串**中留出episode；缺失的11族在前25,000条数据中各有500条训练episode，但这些指令均为全数据集singleton，故无法进入现行验证集。

[只读候选生成器](/data/vam2_backbone_swap_20261018/tools/acrosswam2/prepare_robotwin_family_balanced_shadow_split_20261022.py)基于冻结split和已核验的50族映射，以固定SHA种子为11个缺失族各挑5条全局singleton指令的训练episode，另为原本只留出1条的`place_fan`挑1条。它只写入[候选划分增量与面板](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/robotwin_family_balanced_future_split_candidate_20261022.json)，不修改原manifest、数据或训练作业。候选将验证episode从1,793增至**1,849**、训练episode从25,707减至**25,651**；另外指定50族各2个不同episode的100个36步窗口，全部避开episode末尾填充。新增56条均为现行训练集中的唯一指令，可在未来重新训练时检验这部分未见指令泛化。

这是**未来从头训练的设计候选，不是当前模型的新验证结果**：VAM2与Qwen当前检查点已经训练过这56条episode，用它们计算MSE会泄漏训练数据。当前冻结加载器只支持`tail`和`task_stratified`，也不会按族依次读取这100个窗口；真正运行候选须在新实验身份下单独实现并冻结family split与均衡验证采样，再从头训练和评测。现有75k训练、best选择、正式50×50评测继续原合同。只有当前VAM2 Flow36完整闭环质量门表明重训必要时，才应为该候选投入GPU；该准备不会冒充月度验收。
