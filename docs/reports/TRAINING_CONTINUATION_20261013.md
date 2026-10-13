# 训练接续执行记录（2026-10-13）

用户要求继续推进训练。本次保留原 E2D/E1 配对，修复阻塞 GPU6 的评测调度，并启动可在当前显存条件下运行的 VAM2 条件训练修复。

**14:57终态核验**：VAM2于14:56:29完成400步修复，200/400步完整恢复检查点均通过核验；队列为`WAIT_GPU6_QUALITY_GATE_RESOURCES`。原E2D为17,657/25,000步，主队列和五臂等待队列均存活。原始状态与检查点SHA见 [`training_continue_state_20261013.json`](frozen_indices/training_continue_state_20261013.json)。

## 原配对训练

- GPU1/2/3/5 的 E2D-Flow 25k 持续运行。14:49 核验时约17.5k步，最近17500步 validation action MSE=0.00222918、future MSE=0.240275；这些离线值不代表闭环收益。
- 原训练的82个冻结源码文件校验一致，原环境和配置未改。E2D完成后原队列自动进入匹配 E1-Flow 25k。
- 五臂75k队列继续等待原配对完整终态，然后做world反事实诊断、五臂冒烟及逐臂训练；未提前启动或混用不同环境的配对结果。

## 评测累计重试修复

`batched_eval_runner.py` 原先只限制一次认领中的重试；专用worker可从failed列表再次取到同一个任务。改为从持久化 `infrastructure_events.jsonl` 读取累计基础设施失败数，跨任务认领和worker重启共享预算。默认每任务最多三次失败，耗尽后留在failed并推进其他任务；日志损坏时拒绝重置预算。事件追加加锁并落盘。

应用时核验旧worker5的完整命令、启动时间和子进程，先保存审计与备份，再终止无限重试。新的预算核验worker发现五个剩余任务均已耗尽预算，明确以失败状态退出，没有再启动仿真或策略服务。

- **45个已完成任务summary、全部50个partial文件的SHA保持不变**。
- 评测仍为 **45/50任务、2406/2500回合**；五项基础设施阻塞为 `move_stapler_pad`、`place_fan`、`place_mouse_pad`、`put_object_cabinet`、`stamp_seal`。
- 没有跳过已接受seed、改变渲染质量或新增策略失败记录。原生渲染停滞仍需定位，完整成功率不可用。
- 审计：`logs/local_a100/robotwin_retry_budget_20261013/{plan.json,applied.json}`；修复提交 `70dc952`。

## VAM2 省显存条件修复

旧等待队列尚未开始训练时，GPU6新增外部teacher service约22GiB占用。清理本项目恢复进程仍不足以容纳旧配置；外部进程保留。新增独立wrapper对每个Wan块启用 **non-reentrant activation checkpointing、preserve_rng_state=True**，不修改外部trainer或官方Wan源码。

该方式在反向时重算中间激活，保留冻结输入下的LoRA梯度。CPU检查覆盖冻结embedding输入、非零adapter梯度、dropout随机状态、推理结果和state-dict键的一致性；同一检查另在实际VAM2 Torch2.4环境通过。

真实5B两步冒烟结果：

| 检查 | 结果 |
|---|---|
| loss | 0.196058、0.193522，均有限 |
| LoRA grad norm | 0.035889、0.121094，均有限且非零 |
| 峰值allocated / reserved | 10.826 / 10.922GiB |
| 保存 | adapter、optimizer/训练状态、rank RNG齐备 |

400步修复于 **14:47:09（Asia/Shanghai）** 启动，从原S1 flowfix step10000 adapter重新初始化，没有继承两步冒烟权重。当前帧latent保持干净、当前token时间步为0、只对未来计算损失；沿用同512个训练片段、seed20261012、batch1×accum2、LR5e-5、400步预算。每200步保存可恢复检查点。

400步于14:56:29完成，最终记录loss=0.1406205、grad norm=0.0209961；41条已记录指标的loss/grad norm均有限，完整训练峰值allocated/reserved仍为10.826/10.922GiB。200/400步checkpoint均包含adapter、optimizer/训练游标与RNG，metadata核对条件训练目标、effective batch2、seed20261012和15GiB上限一致。

训练只在GPU6至少16GiB空闲时开始，CUDA allocator上限15GiB。原16窗口teacher门与256回合特征门仍按原代码、原质量标准执行；为满足原质量脚本的准入条件，队列现在等待GPU6已有占用低于2000MiB。资源不足只等待，不判作质量失败；脚本异常与真实质量FAIL也分别记录。E3不自动启动。

- 新清单：`manifests/vam2_conditioned_lowmem_20261013.json`，固定65个源码与530个资产文件，含512个训练latent、基础模型、初始adapter和两步冒烟证据。
- 新队列：`logs/local_a100/vam2_conditioned_lowmem_20261013/{queue.status,queue.log,training.log}`。
- 新运行：`/data/models/vam2-data-2/training_runs/vam2_robotwin_conditioned_lowmem_20261013`。
- 原等待队列：`logs/local_a100/vam2_conditioned_repair_20261012/superseded.json`，标记 `SUPERSEDED_BEFORE_TRAINING`；原冻结清单保留。

## 验证与结论边界

- 完整CPU回归 **190 passed、1 skipped**，日志 `logs/local_a100/training_continue_pytest_20261013.log`；另在实际VAM2 Torch2.4环境执行3项激活/梯度/RNG检查，通过。
- 真实5B两步冒烟和完整400步工程修复均已完成；训练指标不能替代held-out教师质量或闭环成功率，质量结果仍待资源释放后复测。
- `bash -n`、源码编译和 `git diff --check`通过。无新依赖安装；主配对的原82个源码哈希一致。

最新运行进度以队列状态和指标文件为准；后续补记只依据实际完整检查点与质量报告。
