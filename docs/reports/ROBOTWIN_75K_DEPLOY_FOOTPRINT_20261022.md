# RoboTwin 75k validation-best 部署体量审计（2026-10-22）

**结论边界。** Qwen四个已完成的75k臂，其validation-best策略状态约为8.80–9.00亿个独立存储参数，均低于配置中的12亿预算。VAM2双视角主干替换的策略 `.pt` 只存储约4,082万个参数；它在推理时还从独立目录载入冻结的Wan DiT和VAE。新增逐张量形状审计计入这些外部权重及可能延迟载入的UMT5后，完整部署状态上界为**11,426,211,565个元素**，低于120亿预算**573,788,435**。LoRA已合并进DiT权重，不作为第二份常驻参数；文本缓存不是模型参数。该参数门通过，但仍未测单次推理延迟或峰值显存。

原始机器记录为[`robotwin_75k_deploy_footprint_20261022.json`](/data/vam2_backbone_swap_20261018/logs/robotwin_75k_deploy_footprint_20261022.json)，生成脚本为[`audit_robotwin_75k_deploy_footprint_20261022.py`](/data/vam2_backbone_swap_20261018/experiments/run_scripts/audit_robotwin_75k_deploy_footprint_20261022.py)。脚本逐项检查best指针、导出manifest的checkpoint身份与步数，并重新计算best `.safetensors` 和部署 `.pt` 的SHA-256；再从safetensors的形状统计独立存储参数，不把Qwen tied embedding alias重复计算。脚本SHA-256为`c2401975f35b101d561c6c0a5ff53c618c46657accd4e06e9b5d5a83b5872933`，结果JSON为`a711d89b39c74298c6107ff80dbc236c9c2e14835cf6398e75470a025b81af8b`。

| 75k validation-best | best步数 | 策略checkpoint独立参数 | 部署 `.pt` | 已声明预算 | 预算证据 |
|---|---:|---:|---:|---:|---|
| Qwen Flow36 no-world | 63,500 | 880,451,665 | 1.69 GiB | 1,200,000,000 | 存储参数PASS |
| Qwen Flow36 direct-world | 66,000 | 899,969,617 | 1.76 GiB | 1,200,000,000 | 存储参数PASS |
| Qwen L1-36 no-world | 74,000 | 880,179,281 | 1.69 GiB | 1,200,000,000 | 存储参数PASS |
| Qwen L1-12 no-world | 58,000 | 880,166,993 | 1.69 GiB | 1,200,000,000 | 存储参数PASS |
| VAM2 multiview L1-36 | 71,000 | 40,824,849（仅WAM策略状态） | 0.15 GiB | 12,000,000,000 | **完整部署状态上界11,426,211,565，PASS** |

VAM2部署配置中的 `model_path` 指向step10000 LoRA释放目录；推理适配器还读取独立的Wan2.2-TI2V-5B基座、VAE和文本缓存。当前文件层面的外部依赖合计约**21.35 GiB**，其中DiT三分片约18.63 GiB、VAE约2.63 GiB；如果指令不在511条已缓存文本中，适配器会延迟载入额外约**10.58 GiB**的UMT5文件。这些是磁盘文件大小，**不是**同一时刻的GPU常驻显存，也不是精准的已加载参数量。大文件SHA沿用[`vam2_conditioned_lowmem_20261013.json`](/data/models/AcrossWAM2.0/manifests/vam2_conditioned_lowmem_20261013.json)先前冻结的记录，本次重新核对了路径与大小、重新哈希了策略best/部署包以及小型LoRA与文本缓存；大文件本次未重新哈希。

新增[`VAM2完整部署参数审计`](/data/vam2_backbone_swap_20261018/logs/vam2_full_deployment_params_20261022.json)及其[`脚本`](/data/vam2_backbone_swap_20261018/experiments/run_scripts/audit_vam2_full_deployment_params_20261022.py)核对了当前推理代码使用的30层DiT全部825个权重名和形状、UMT5全部242个权重名和形状，以及VAE严格载入的196个张量；读取大权重时仅使用元数据/mmap，没有将完整模型加载到GPU。分量如下：

| 部署分量 | 状态张量元素 |
|---|---:|
| Wan DiT 30层（含LoRA合并后的目标权重形状） | 4,999,787,712 |
| Wan VAE | 704,688,668 |
| WAM策略checkpoint | 40,824,849 |
| **常规缓存命中路径上界** | **5,745,301,229** |
| UMT5缓存未命中时额外加载 | 5,680,910,336 |
| **含UMT5的完整部署上界** | **11,426,211,565** |

这里把状态张量元素全部相加，即使其中有非参数buffer或共享存储也未扣减，因此是保守上界。它只适用于本次冻结的VAM2释放目录和部署代码；不能推导出显存峰值或策略推理延迟。

**缓存未命中路径已出现实际运行证据。** 单独启动fastpath Python时确实无法找到`ftfy`，但活跃评测的`PYTHONPATH`包含overlay `third_party`，其中`ftfy`和`wcwidth`已通过符号链接指向本机安装包。GPU6 VAM2策略server日志明确记录UMT5权重载入，随后该覆盖作业完成了两个任务的2回合summary，未见`ModuleNotFoundError`或CUDA OOM；[运行时证据快照](/data/vam2_backbone_swap_20261018/logs/vam2_umt5_fallback_runtime_smoke_20261022.json)记录了进程路径、链接目标和日志。此前仅凭独立Python环境判断该路径“未通过”是错误的，现已更正。此证据证明当前服务器至少一次缓存未命中路径可运行，仍不代替所有指令的稳定性、峰值显存或延迟测试。为跨机器复现另在独立磁盘[预备真实依赖包](/data/models/vam2-data-1/runtime_dependencies/wan_umt5_fallback_20261022/manifest.json)并完成tokenizer smoke，未加入活跃评测的`PYTHONPATH`。

Flow12 no-world仍在训练，故没有进入这份已完成checkpoint审计。效率验收后续需在同一A100-40GB上对validation-best部署包测冷启动、热身后逐次策略推理的p50/p95、GPU峰值显存与30 Hz控制下的实际策略查询频率，并单列RoboTwin渲染/规划/RPC耗时。正在运行的50×2与正式50×50作业占用评测卡，不能把文件体量或仿真回合墙钟时间冒充策略推理延迟。该项仍在月度验收清单中开放。
