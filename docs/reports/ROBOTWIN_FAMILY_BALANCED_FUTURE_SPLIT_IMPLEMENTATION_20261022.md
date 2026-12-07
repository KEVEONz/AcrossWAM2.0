# RoboTwin 未来重训用50任务族均衡验证：独立实现（2026-10-22 16:05）

现行VAM2训练的固定80个验证窗口只覆盖19/50任务族；[初版候选](ROBOTWIN_FAMILY_BALANCED_FUTURE_SPLIT_CANDIDATE_20261022.md)虽补足50族，但与[上游VAM2适配索引](/data/models/vam2-data-2/robotwin_adapt_20261012/index.jsonl)交叉后发现，原新增56条留出中**2条**曾用于上游主干训练，100窗口面板中也有**1条**。因此初版不再作为后续VAM2重训合同。

在与当前训练完全隔离的[/data/vam2_family_balanced_shadow_20261022](/data/vam2_family_balanced_shadow_20261022)里，[v2候选生成器](/data/vam2_family_balanced_shadow_20261022/tools/acrosswam2/prepare_robotwin_family_balanced_shadow_split_v2_20261022.py)用已冻结的512条上游clip索引排除暴露episode，保留固定SHA选择规则。新的[显式episode划分](/data/vam2_family_balanced_shadow_20261022/manifests/robotwin_merged_family_balanced_seed20261022.json)为训练**25,651**、验证**1,849**条，其中56条为新增留出且指令在这套数据内均为全局singleton；整个验证集与上游512条适配episode交集为**0**。[固定100窗口面板](/data/vam2_family_balanced_shadow_20261022/manifests/robotwin_merged_family_panel100_seed20261022.json)按推定50任务族各取2条不同episode，36步目标都不触及末尾填充。任务族是先前依据RoboTwin块顺序和指令模板重建的映射，仍不是官方逐episode标签。

[独立future配置](/data/vam2_family_balanced_shadow_20261022/starVLA/config/training/local/acrosswam2_robotwin_vam2_multiview_flow36_family_balanced_future75k_s0.yaml)保留双视角VAM2、Flow36、75k步和动作合同，仅将新划分、100窗口验证与新运行身份接入；`resume_from_checkpoint`和`pretrained_checkpoint`均为空。[影子加载器](/data/vam2_family_balanced_shadow_20261022/starVLA/dataloader/fixed_episode_step_panel.py)以内容哈希、实际数据元信息和拆分身份核对100个episode/step，逐项直接解码；失败即报错，不重采其他验证样本。当前运行的VAM2/Qwen源码、配置、split、检查点和正式评测没有被修改；16:06重新调用现行VAM2队列的`verify()`，其12份源码/配置SHA与运行前`preflight.json`逐项相同。

[机器审计](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/future_family_balanced_implementation_20261022.json)记录原候选2/1条暴露、新版验证/面板均0条暴露以及所有清单和代码SHA。4项定向测试通过；真实RoboTwin元信息成功解析27,500条、验证1,849条；原验证与新增留出各一条的三相机视频和`36×16`动作实际解码通过。完整CPU DataLoader以正式的单验证worker读取第一批，得到`primary_video=[1,7,3,256,256]`、`policy_images=[1,3,3,256,256]`、`actions=[1,36,16]`；无GPU参与。验证缓存放在独立data1盘，约1.1GiB。

**使用边界：** 这56条新留出都属于当前VAM2和Qwen的训练集，不能用此划分给当前检查点重新报MSE或成功率。新版只在当前VAM2 Flow36完成75k和同seed正式闭环、确有重训必要时，作为新实验从随机初始化动作头使用。它检验的是这套RoboTwin数据中未见的精确指令与专家状态面板；不单凭MSE宣称语义泛化或机器人闭环成功。启动前仍需单独冻结新运行合同、验证资源与正式评测身份。

**16:10 边界修正。** 二次审计发现初生成面板有1条窗口满足`step+36=episode_length`：36步动作目标未填充，但`+36`视频帧会碰到视频终点。已将选择器和加载器统一收紧为`step+36<episode_length`，重建候选、split和面板并重新计算内容哈希；50族×2窗口、56条新增留出及与512条上游适配episode零交集不变。机器审计PASS、4项测试PASS；现在“无末尾填充”同时适用于动作目标和视频末帧。修正后真实CPU DataLoader已用0个worker重建27,500条元信息、读取第一批，并复核`[1,7,3,256,256]`视频与`[1,36,16]`动作形状；此前1个验证worker的预检针对修正前面板。

**16:13 完整数据入口核验。** [全100窗口解码回执](/data/models/vam2-data-1/AcrossWAM2.0_migrated/diagnostics/future_family_balanced_full_panel_decode_20261022.json)记录修正后面板SHA `6ae974bf7602fee5f3164160d84316694456335a3e0a361c01d923d6760ef473`，CPU DataLoader按冻结顺序实际读取100/100批，三视角7帧、策略图像和36×16动作形状全部匹配，动作值均有限；100个episode身份唯一、覆盖50个推定任务族。使用0个验证worker完成全量核验；先前单worker核验仅覆盖旧面板首批。此回执排除了未来面板后续窗口的解码故障，仍不提供当前检查点的独立MSE或闭环成绩。
