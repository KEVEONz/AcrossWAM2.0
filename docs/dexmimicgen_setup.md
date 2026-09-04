# DexMimicGen × LaWAM — quick path

See `examples/DexMimicGen/README.md` for the full train → sim-eval loop.

Minimal sequence:

1. `bash examples/DexMimicGen/setup_sim.sh`
2. Convert smoke: `python examples/DexMimicGen/data_tools/convert_hdf5_to_lerobot.py --max-episodes 4 --overwrite`
3. Train: `bash train_lawam.sh starVLA/config/training/train_dexmimicgen_pandadex.yaml`
4. Eval: `SAVE_VIDEO=1 bash examples/DexMimicGen/eval_files/auto_eval_scripts/run_dexmimicgen_eval.sh <ckpt> TwoArmBoxCleanup 10`

---

## 数据集状态：全量转换已完成（2026-08-03）

`dataset/dexmimicgen_pandadex_v0` 已从 2-episode 冒烟输出替换为全量。
转换脚本 `/tmp/run_dex_full_convert.sh`，用 `envs/libero` 环境（唯一同时具备
h5py + pyarrow + pandas + imageio(libx264) + cv2 的环境；转换脚本不 import
starVLA，所以换环境无风险）。耗时 1h48m（15:53 → 17:41）。

| | |
|---|---|
| episodes | **3075** |
| frames | **1,049,481** |
| 体积 | 7.8 GB（videos 7.5G / data 324M） |
| fps | 20 |
| action_dim / state_dim | 24 / 24 |

分任务（源 HDF5 每个都约 1000+ demos，全部转入）：

| 任务 | episodes | 平均帧长 | 指令 |
|---|---|---|---|
| `two_arm_box_cleanup` | 1016 | ~231 | put the lid on the box using both arms |
| `two_arm_drawer_cleanup` | 1026 | ~290 | put the objects into the drawer and close it |
| `two_arm_lift_tray` | 1033 | ~500 | lift the tray with both dexterous hands |

只转这 3 个：`generated/` 下另外 6 个 HDF5 是不同 embodiment，action 维度对不上，
转换脚本也只声明支持这 3 个 dual-PandaDex 任务。

### 校验结果（全部通过）

- `info.json` / episode meta / parquet 行数三方一致，均为 3075 / 1,049,481；
  `dataset_from_index`→`dataset_to_index` **零断点**，末值恰为总帧数。
- 888 个 parquet、3×3075 = 9225 个 mp4，**无零字节文件**。
- 抽样 27 个 episode：记录的 `data/file_index` 确实指向本 episode 的帧，
  且 `index` 起点与 `dataset_from_index` 吻合——0 处不匹配。
- 抽样 8 个 episode × 3 路相机：**mp4 帧数 == episode length**，0 处不匹配。
- **与源 HDF5 逐值回放**：9 个 episode（含三个任务的首尾与交界处）
  action 与 state 的 `max|diff|` 全部为 **0.00e+00**，即比特级一致。
- `task_index` ↔ 语言 ↔ 源任务的映射在三个任务交界处（ep 0 / 1016 / 2042）全部正确。

### 统计（关系到 `use_state` 的判断）

24 维**没有任何退化维度**（std < 1e-6 的维数为 0）。关键数字：

| 段 | state std | action std |
|---|---|---|
| eef_position（左右各 3） | 0.111–0.116 | 0.46–0.48 |
| eef_orientation（左右各 3） | 0.60–0.63 | 0.15–0.17 |
| **hand（左右各 6）** | **0.21–0.23** | **0.43–0.45** |

手部 action 的 std（0.43–0.45）与 eef_position（0.46–0.48）**同量级**——
也就是说接近一半的动作方差来自手指运动。

### 源图像是 84×84，不是 256×256

`agentview_image` 等三路相机在 HDF5 里就是 **84×84**，转换脚本上采样到 256。
这**不是** train/eval 失配：`examples/DexMimicGen/sim/env_wrapper.py` 的
`camera_heights/widths` 默认同样是 84，仿真评测渲染的也是 84×84，两侧一致。
**不要只改一侧的分辨率。**

后果：真实视觉信息量只有 84×84，一根手指在画面里只有几个像素。
结合上面"近一半动作方差来自手指"，当前配置里的 `use_state: false`
（沿用 RoboTwin 默认）很可能是错的——相机看不清手指，又关掉本体感受，
策略就没有任何渠道知道当前手指构型。这是下一步要做的单键消融。

若日后确认视觉是瓶颈：DexMimicGen 的 HDF5 存有仿真状态，理论上可按任意分辨率
重渲染，不需要重采数据；但训练与评测两侧必须同步提高。

### 训练路径已连通

用 `train_dexmimicgen_pandadex.yaml` 走完整 `get_vla_dataset` 路径验证通过：

```
mixture len = 1034430          # 3045 episodes（1% val tail 切掉 30 条）
state             (1, 24)      float32
action            (8, 24)      float32
primary_videos    (1, 2, 3, 256, 256)  uint8   # 1 主视角 × 2 帧 (t, t+7)
wrist_images      (2, 3, 256, 256)     uint8   # 左右腕
action_hz / embodiment_id / lang
sec_chunk=0.4  fps=20  action_horizon=8  video_delta_indices=[0, 7]
```

> 备忘：直接对 `LeRobotSingleDataset` 取 `[0]` 看不到 `state` 键，那是因为
> 绕过了 `LeRobotMixtureDataset` 里的 LatentWorld 适配层（它才产出
> `state` / `primary_videos` / `wrist_images` / `lang`）。不是 bug，
> 但排查时容易误判，故记录。

---

## 视频读取性能修复（2026-08-05，影响所有数据集）

首次启动 dex 训练时数据严重饥饿：`model_times≈0.58s` 而 `data_times` 峰值
30–96s，ETA **200+ 小时**，GPU 利用率 0%。

排查过程（记录下来是因为第一个假设是错的）：

1. 先怀疑视频解码慢。实测**否**：整段 272 帧 mp4 顺序解码只需 0.067s。
2. cProfile 定位到真凶：6 个样本触发了 **2414 次** `VideoFrame.to_ndarray`
   （约 400 次/样本），占 19.8s 中的 **15.2s**。

根因在 `starVLA/dataloader/gr00t_lerobot/video.py` 的
`get_frames_by_timestamps`：它 `container.seek(..., backward=True)` 落到前一个
**关键帧**，然后逐帧走到目标时间戳，而循环里对**每一个走过的帧**都调用
`to_ndarray(format="rgb24")`——但只有最终选中的那一帧会被使用。
这些 mp4 由 imageio/libx264 默认参数写出，272 帧里**只有 2 个关键帧**，
所以一次 seek 平均要走过 100+ 帧，等于做了 100 倍多余的 RGB 转换。

修复：挑选候选帧只需要**时间戳**、不需要像素，因此把 `to_ndarray` 推迟到
选定之后再做一次。逻辑与输出完全不变。

验证：12 个视频 × 5 个时间戳，与"解码全部帧后按同样的就近规则挑选"的
暴力参考实现**逐比特一致**（mismatches=0）。

| | 每样本耗时 |
|---|---|
| 修复前 | 9.962 s |
| 修复后 | **0.429 s** |
| | **×23.2** |

修复后训练变为计算受限：`data_times≈0.001s`，2.4–2.5 s/it，GPU 利用率 90–98%。

> 这个 bug 对 RoboTwin/LIBERO 同样存在，只是那边 episode 更短、相机更少，
> 症状不明显。所有数据集都会受益于这次修复。

---

## `use_state` 消融（2026-08-05 完成）

### 结论：离线指标上**没有任何可测差异**——我的假设未被支持

两臂各 15000 步跑完（OFF 10h18m / ON 10h24m）。逐 eval 步配对比较 30 个验证点：

| | val_mse 终值 | 末 5 次均值 | train_loss_total 末 10% |
|---|---|---|---|
| `use_state: false` | 0.01172 | 0.01273 | 0.07479 |
| `use_state: true` | 0.01187 | 0.01266 | 0.07562 |
| 相对差 | +1.3%（ON 略差） | −0.5%（ON 略好） | +1.1%（ON 略差） |

统计检验（30 个配对验证点，差值定义 OFF−ON，正值表示 ON 更好）：

- ON 更优的次数 **11/30**，符号检验 **p=0.200**（方向反而偏向 OFF）
- 均值差 +0.001395，**t=+1.02**（df=29，|t|>2.05 才达 0.05）
- **收敛后的后半段：均值差 −0.000163，ON 更优 5/15** —— 完全打平

两条曲线自始至终交错，没有任何一段分离。

### 怎么理解这个 null

我发起前的假设是："84×84 看不清手指 + 近一半动作方差来自手指 ⇒ 关掉本体感受必然有害"。
离线指标不支持这个推论。几个可能的原因，按可信度排序：

1. **动作块只有 8 步 = 0.4s。** 在这么短的视野内，当前帧加上动作自身的连续性
   可能已经足够，不需要显式的手指状态。
2. **腕部相机是 eye-in-hand。** 即便 84×84，手内视角对"手指张合程度"的
   信息量可能远高于我从主视角分辨率推断的结果。
3. `enc_state` 是随机初始化的（pretrain 为 use_state=false），15000 步内
   要从零学。但它**打平而非更差**，所以这条更像是"没帮上忙"而不是"拖了后腿"。

> **后续**：闭环判决实验已完成，结论是 `use_state: true` **显著有害**
> （22.7% → 4.0%，配对 McNemar p=4.3e-06）。本节的离线 null 结论依然成立——
> 它只是测不到这种失效模式。详见文档开头的判决实验小节。

### 这个 null 的适用边界（重要）

`val_mse_score` 是**教师强制**下的动作回归误差：每个样本都给真实的当前观测。
而"策略不知道手指状态"最该造成伤害的地方是**闭环**——误差累积、
状态逐渐偏离演示分布、且此时没有本体感受可用来纠正。
**离线 MSE 在原理上看不到这种失效模式。**

所以正确的说法是：**在离线动作预测上 `use_state` 无差异**，
而不是"灵巧手不需要本体感受"。后者需要闭环仿真评测才能回答，
两个 checkpoint 都已就绪：

```
OFF  results/Checkpoints/dexmimicgen/pandadex/20260805_012513+dex_usestate_off/final_model/pytorch_model.pt
ON   results/Checkpoints/dexmimicgen/pandadex/20260805_013603+dex_usestate_on/final_model/pytorch_model.pt
     （另各有 steps_5000/10000/15000 三个中间 checkpoint）
```

### 实践建议

既然离线无差异，而 `use_state: true` 要多 34.7M 参数、多 5% 训练时间，
**在拿到闭环证据之前，默认配置保持 `use_state: false`**。
若闭环评测显示 ON 更稳，再切换——那时收益也才是真实的。

---

## 判决实验结论：`use_state` 在闭环中**显著有害**（2026-08-06）

配对闭环评测，3 个任务 × 50 试次 = 150 对，两臂面对完全相同的初始布局：

| 任务 | `use_state: false` | `use_state: true` | 仅 OFF 成功 | 仅 ON 成功 | McNemar p |
|---|---|---|---|---|---|
| TwoArmBoxCleanup | 13/50 | 5/50 | 12 | 4 | 0.077 |
| TwoArmDrawerCleanup | 13/50 | 1/50 | 13 | 1 | 0.0018 |
| TwoArmLiftTray | 8/50 | 0/50 | 8 | 0 | 0.0078 |
| **合计** | **34/150 (22.7%)** | **6/150 (4.0%)** | **33** | **5** | **4.3e-06** |

三个任务方向完全一致，合并后 p=4.3e-06。**开启本体感受把成功率从 22.7%
压到 4.0%，绝对下降 18.7 个百分点。**

### 这与离线结论并不矛盾，而是正好互补

离线 val_mse 两臂完全打平（p=0.20），闭环却相差近 6 倍。这恰恰是
**因果混淆 / copycat 问题**的典型指纹：本体感受状态与上一步动作高度相关，
教师强制下"抄状态"是预测下一动作的捷径，离线误差因此毫不吃亏；
可一旦闭环、状态开始漂移，这条捷径就失效，且误差自我放大。

所以前一节"离线无差异"的记录不需要推翻——它测的就是看不见这种失效模式的量。
真正错的是我最初的假设（"看不清手指，所以必须给本体感受"）：
在这个设置下，给了反而让策略学会偷懒。

### 结论与建议

`use_state: false` 保持为默认配置，现在有闭环证据支持，而不只是"省 34.7M 参数"。
若将来要重新引入本体感受，需要配套手段打断这条捷径
（状态 dropout、加噪、或只喂与动作弱相关的分量），不能直接开开关。

### 适用边界

- 绝对成功率被评测环境压低了：真值回放上限只有 56%（见下节），
  OFF 的 22.7% 是这个上限下的约四成，不能与论文数字直接比较。
- 该偏差对两臂完全相同（同环境、同布局、同随机种子），配对比较不受影响。
- 结论限于本数据集的 3 个 PandaDex 双臂任务、15000 步训练预算。

复现：`examples/DexMimicGen/eval_files/auto_eval_scripts/run_usestate_ablation_eval.sh 50 2000`
原始结果：`results/eval_runs/dexmimicgen/ablation_20260806_184154/`

---

## 闭环评测脚手架：三个静默 bug（2026-08-06）

为跑判决实验启用 `examples/DexMimicGen/eval_files/` 时发现，这套脚手架**从未真正
运行过**（`results/eval_runs/dexmimicgen/` 此前不存在）。它能跑完、能输出报告，
但三个 bug 都表现为"策略成功率 0%"——没有任何一个会抛错。

### bug 1：相机图像上下颠倒

robosuite 的相机观测原点在左下，而 robomimic 写 HDF5 时会翻转，因此
`convert_hdf5_to_lerobot.py` 摄入的、以及策略训练所见的是正立图像。
`pack_obs` 直接透传 robosuite 原始输出，等于评测时每一帧都是倒的。

实测（8 帧均值，三个相机）：像素 MAE 原样 55–79、翻转后 3–6。
修复在 `sim/env_wrapper.py::_camera_obs`。

### bug 2：`env_configuration` 缺失导致场景几何错误

HDF5 的 `env_args` 记录生成时用了 `env_configuration="parallel"`，
而 `make_env` 没传，robosuite 对双臂环境的默认值会把两个底座放在不同位置。
后果不只是策略失败——**连真值动作回放都是 0/3**。

补上后 `make_env` 与按 `env_args` 重建的环境结果完全一致（2/5 对 2/5）。
控制器配置经比对是一致的，不是问题所在。

### bug 3：反归一化用错了统计量（决定性的一个）

`DexMimicGenPandaDexDataConfig` 所有 action key 用的是 `min_max` 归一化，
逆变换应是 `(x+1)/2*(max-min)+min`。而客户端用的是 **q01/q99**。

这对末端姿态维度尤其致命——q99 跨度只有 min-max 的 34%–70%，
即每一步的手腕旋转指令都被压缩到三分之一到一半，
翻盖子这类需要重定向的动作根本做不出来。修复前后是 0/12 与 4/12 的差别。

此外 `unnorm_key` 写成了 `dexmimicgen_pandadex_v0`（实际键无 `_v0`），
而旧代码在键缺失时**静默返回未反归一化的动作**。已改为直接报错——
静默回退正是让前一个 bug 藏了这么久的原因。

### 评测协议的修正：配对设计

原脚本接收 `--seed` 但从不使用，`env.reset()` 完全未播种，
两个 checkpoint 会面对**不同的初始布局**。在成功率只有 30% 左右时，
这会把大部分统计功效浪费在场景难度的方差上。

`seed_episode()` 同时重置 `env.rng` 与摆放采样器持有的生成器（只改前者无效，
采样器在构造时就捕获了引用）。验证：同 seed 布局逐位相同，且与执行顺序无关。
现在试次 i 固定对应布局 `seed+i`，两臂可做 McNemar 配对检验。

## 评测保真度上限：真值回放只有 56%

修完上述问题后，用演示的真值动作回放：**14/25 = 56%**。
也就是说这套环境只能复现一半多的演示轨迹。

已排除的原因：初始状态分布（103 维逐维比对，最大偏移 0.39 个标准差，
恒定维度也无系统性偏移）；控制器内部状态残留（重置后 6/12 → 7/12，无差异）。

最可能的原因是版本漂移：`env_args` 记录 `env_version: 1.5.1`，
当前环境是 robosuite 1.5.2 + MuJoCo 3.3.2。接触密集的灵巧操作对
积分细节极其敏感，开环回放会放大微小数值差异。

**这个上限如何影响结论**：56% 是任何策略在此环境下的天花板，
所以绝对成功率会被系统性低估，不能与论文数字直接比较。
但两臂跑在**同一个**环境、**同一批**布局上，这个偏差对双方相同，
配对比较依然成立——只是功效被压低了。

## 策略本身是健康的：开环预测 nRMSE 0.046

为把"脚手架坏了"和"策略不行"分开，用演示观测做开环动作预测比对
（`eval_files/openloop_action_check.py`）：整体 nRMSE **0.046**，
即误差只有动作幅度的 4.6%，各分组均在 0.03–0.08。

所以策略确实学到了动作，闭环成功率低是环境保真度 + 误差累积所致，
不是模仿学习失败。

诊断工具已留在仓库里：
- `eval_files/replay_demo_check.py` —— 真值回放，判定脚手架是否可信
- `eval_files/openloop_action_check.py` —— 开环动作比对，判定策略是否健康
- `eval_files/closedloop_from_demo_init.py` —— 从演示初态跑闭环，隔离重置分布

---

## `use_state` 消融配置详情（2026-08-05 01:25 启动）

两份配置**只差两行**：`run_id` 与 `flow_cfg.use_state`。
全局批量两臂相同（8 × 1 GPU × accum 4 = 32）。

发起前已验证这是干净的单变量干预：翻转 `use_state` 只新增 4 个张量
（`enc_state.*`，34.7M），**不改变任何已有张量的形状**，因此两臂从
`lawam_pretrain` 载入完全相同的权重集合。训练日志实测确认：

| 臂 | 总参数 | 可训练 | GPU | 速度 |
|---|---|---|---|---|
| `dex_usestate_off` | 2555.179M | 1747.206M | 7 | 2.39 s/it |
| `dex_usestate_on` | **2589.848M** | 1781.875M | 6 | 2.51 s/it |

差值恰为 34.669M = `enc_state`，与预期一致。15000 步，ETA 约 10 小时。

`enc_state` 在 ON 臂是**随机初始化**的（pretrain 是 use_state=false 训的），
relaxed loader（`load_finetune_init_weights`，strict=False）按设计保留这一点。
这意味着 ON 臂天然带一点劣势（新模块要从零学），解读结果时要记住。

### 启动时踩到的两个环境坑（与实验无关，但会直接杀死训练）

1. `train_lawam.sh` 由 `DATASET_ROOT_DIR` 推导 `HF_HOME`，默认解析到
   `<repo>/../../datasets` = `/9950backfile/datasets`，**我们无写权限**；
   mkdir 失败触发 `set -e`，训练在打印任何日志前就死了（日志 0 字节）。
   必须显式 `export HF_HOME=/9950backfile/zhangyafei/LaWAM/.hf_cache`。
   **不要**退回默认的 `~/.cache/huggingface`：`/` 已 100% 满，仅剩 8.3G。
2. `train_lawam.sh` 调用裸 `accelerate`，在本机解析到 miniconda **base** 环境
   （python3.9，无 scipy），导入 AutoModel 时报错。必须把
   `/public/duyinglong/miniconda3/envs/openltm/bin` 放到 `PATH` 最前。

另：后台 `setsid nohup ... &` 启动后若立刻返回，进程可能在建立前被回收；
启动后需留足时间（约 200s）确认已进入训练循环再撒手。

### 本机 GPU 归属（2026-08-05）

`GPU 0–5` 是自己的 `res_world_v4` LIBERO 训练；**`GPU 6` 属于另一位用户**
（`chenjiahui`，evovila 环境，约 19GB）；只有 `GPU 7` 完全空闲。
ON 臂与他人作业共享 GPU 6（43.6GB + 19GB < 80GB）。若 6 卡 OOM，
改为在 7 卡上串行跑两臂。
