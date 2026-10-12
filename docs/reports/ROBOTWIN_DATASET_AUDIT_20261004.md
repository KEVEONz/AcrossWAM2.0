# RoboTwin merged LeRobot-v3 数据审计（2026-10-04）

## 结论与边界

对 `/9950backfile/zhangyafei/AcrossWAM/dataset/robotwin_merged` 完成了**只读结构审计**，结果 PASS。该结果只说明训练数据容器、episode/frame索引和三个相机的视频引用可用；**不代表 AcrossWAM2 已在 RoboTwin 上完成训练、clean/randomized闭环评测或优于 WAM1**。

机器可读审计结果：`docs/reports/frozen_indices/robotwin_dataset_audit_20261004.json`。复现命令：

```bash
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/acrosswam2/audit_robotwin_lerobot_v3.py --decode-sample-videos
```

## 数据资产与完整性结果

| 项目 | 核验结果 |
|---|---:|
| LeRobot codebase / robot type | v3.0 / ALOHA |
| nominal FPS | 30 |
| episodes | 27,500（episode metadata 行数完全匹配） |
| frames | 6,077,247（10个data parquet行数之和完全匹配） |
| task dictionary rows / normalized episode instructions | 23,607行（与`tasks.parquet`匹配）/ 23,597种规范化episode instruction |
| episode长度 | min/median/max = 74/165/1,084帧（约2.47/5.50/36.13秒） |
| observation.state / action | 每帧各16维；双臂各7维EEF pose/quaternion + 1维gripper |
| image streams | `cam_high`, `cam_left_wrist`, `cam_right_wrist`，metadata声明640×480、AV1、30FPS |
| 相机视频引用 | 3个相机各自逐episode引用完整；207/118/124个唯一shards，缺失引用0、orphan 0 |
| 帧索引 | 每个episode计数与metadata长度一致，frame index覆盖`[0,length-1]`，(episode,frame)重复/缺口0 |
| 样例视频解码 | 三个视角均可用PyAV/libdav1d解码首帧，RGB shape=`[480,640,3]`，测得FPS约30.000 |

metadata SHA-256、每个data parquet行数、每个camera的shard清单和样例解码信息见JSON。审计未对约74GB全部数据/视频payload做全量SHA-256；数据和视频payload仍保持只读，不复制进项目或Git。

## 对 AcrossWAM2 实验计划的影响

1. 可以进入下一步构建 RoboTwin 数据入口/episode-level train-validation split，但当前 `info.json` 只有 `train: 0:27500`，**没有独立validation/test split**。训练前必须在episode级冻结确定性留出manifest和hash，不允许按frame随机切分。
2. LIBERO成熟对照使用32维规范动作头；该数据每帧实际是16维双臂动作/状态。接入时必须保留准确的16维有效mask和对应的归一化统计，不能把padding维度计入action loss，也不能直接复用LIBERO normalization、控制Hz或成功判定。
3. 精确任务文本的复用高度不均：27,500 episodes中有23,597个规范化文本组，21,804组只出现一次，1,793组至少重复两次（共5,696个episodes）。当前数据加载器若设`task_stratified`、`val_tail_ratio=0.01`，由于“每个重复task至少留1个val且至少留1个train”的规则，实际会留出1,793个episode（6.52%），而不是1%且singleton任务不会进入validation。该行为应在RoboTwin正式config/manifest中显式确认；不能把比例写成1%而不报实际样本数。仍需核对任务族/场景分层和clean/randomized仿真评测task/seed合同；LeRobot数据容器本身没有提供randomized rollout结果。
4. 当前审计可支持10/7的“数据集结构及camera/FPS/embedding审计”条目；仍未满足10/8 randomized rollout、same-protocol WAM1比较或域泛化结论。

## 复现范围

实现工具：`tools/acrosswam2/audit_robotwin_lerobot_v3.py`；合同单测：`tests/acrosswam2/test_robotwin_dataset_audit.py`（完整fixture与缺失camera shard负例）。本地执行结果：`2 passed`；真实数据审计`status=PASS`。
