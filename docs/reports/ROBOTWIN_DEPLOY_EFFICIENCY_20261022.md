# RoboTwin 同设备策略查询效率核验（2026-10-22）

GPU7上的五臂门控队列于01:26 `COMPLETE`。[独立汇总审计](frozen_indices/robotwin_deployment_efficiency_audit_20261022.json)为5/5臂`PASS`。五个validation-best部署包均对同一真实RoboTwin三相机256×256观测、16维状态和同一缓存命中指令做3次warmup、20次BF16策略查询；输入SHA-256均为`8d193c1817fb5282aa23142dc87e695ec3bdd21ff89e78f043a8deb042d5bdb1`，设备均为A100-PCIE-40GB。检查点和请求SHA由[基准脚本](/data/vam2_backbone_swap_20261018/experiments/run_scripts/benchmark_robotwin_deployment_20261022.py)逐臂校验，原始报告位于[效率结果目录](/data/models/vam2-data-1/AcrossWAM2.0_migrated/efficiency_20261022)。

| 已完成75k模型 | 动作时域 | 查询p50 / p95 (ms) | PyTorch推理峰值分配显存 (GiB) | p95≤400ms |
|---|---:|---:|---:|---|
| Qwen Flow36 direct-world | 36 | 94.43 / 96.49 | 1.76 | PASS |
| Qwen Flow36 no-world | 36 | 88.62 / 91.30 | 1.72 | PASS |
| Qwen L1-36 no-world | 36 | 78.58 / 84.34 | 1.72 | PASS |
| Qwen L1-12 no-world | 12 | 76.17 / 77.69 | 1.72 | PASS |
| VAM2双视角 L1-36 no-world | 36 | 274.79 / 278.65 | 12.96 | PASS |

VAM2相对Qwen Flow36 no-world在此固定请求上，p95约 **3.05倍**、峰值分配显存约 **7.51倍**。400ms只是30Hz控制下每12步重规划一次的策略查询间隔诊断；五臂通过该阈值，不等于端到端控制频率通过。测量不含WebSocket、图像获取、模拟器、原生渲染或规划，也不代表其他指令、任务和机器的p95。VAM2本次命中文本缓存；未覆盖缓存未命中UMT5载入的时间与显存。VAM2的模型权重还在首次warmup查询时惰性载入，因此报告中的`load_seconds=1.05`和`load_peak_allocated_gib=0.08`不能当完整冷启动开销；表中显存采用warmup后策略查询期间的PyTorch峰值。所有五臂原始报告均为`PASS`，VAM2记录`vam2_text_cache_hit=true`。

该结果关闭了**同GPU、同固定输入、warm-policy单次查询**的效率测量项；真实闭环吞吐、冷启动、缓存未命中与跨设备迁移仍需单独核验。闭环质量也不能由此表推断：VAM2 75k已完成的10×2筛查为3/20，Qwen Flow36 no-world/direct-world历史同seed筛查分别为6/20、14/20，均是描述性小样本。

[正式direct臂已完成任务的计时审计](ROBOTWIN_FORMAL_DIRECT_THROUGHPUT_20261022.md)进一步显示策略查询等待只占该任务顺序前缀的2.69%墙钟，仿真/桥接和观测等待合计约90.84%。这解释了固定请求p95达标仍不能预测正式50×50完成速度；实际端到端控制频率仍需逐动作时间戳测量。
