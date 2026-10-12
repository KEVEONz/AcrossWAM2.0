# AcrossWAM2.0 开发迁移指南（2026-10-04）

本指南面向把当前 **AcrossWAM2.0** 工作树迁移到另一台服务器后继续研发的场景。
迁移包保留 Git 历史和所有普通工作树文件（包括尚未提交的修改），但默认不捆绑数据集、模型权重、训练 checkpoint、日志和缓存。这样可以先快速迁移代码，而不把约 1.2 TB 的历史结果树混入源码包。

## 生成迁移包

在仓库根目录执行：

```bash
bash tools/acrosswam2/package_migration_bundle.sh \
  /path/to/output/AcrossWAM2.0_migration_YYYYMMDD
```

输出目录包含：

| 文件 | 用途 |
|---|---|
| `AcrossWAM2.0_dev_snapshot_*.tar.gz` | 代码、文档、配置、第三方源码、Git 历史和未提交工作树。 |
| `*.sha256` | 传输后完整性校验。 |
| `*.files.sha256` | 解包后工作树逐文件核验清单（`.git` 由归档 SHA-256 保护）。 |
| `AcrossWAM2.0_evidence_*.tar.gz` | 小型 JSON/CSV/Markdown 实验凭据；不含二进制权重。 |
| `EXTERNAL_ASSETS_TO_COPY_*.md` | 外部资产、用途和分级迁移建议。 |
| `OPTIONAL_CHECKPOINT_CATALOG_*.tsv` | 可选 final-model 候选及其大小。 |

脚本在归档前会核验暂存副本的 Git HEAD、工作树状态和 Git object database；如果打包期间源码发生变化，会停止而不是产生含糊快照。

## 目标服务器解包与核验

```bash
mkdir -p /workspace/AcrossWAM2.0-transfer
cd /workspace/AcrossWAM2.0-transfer
# 传入两个 tar.gz 及同名 .sha256 文件后：
sha256sum -c AcrossWAM2.0_dev_snapshot_*.tar.gz.sha256
tar -xzf AcrossWAM2.0_dev_snapshot_*.tar.gz
cd AcrossWAM2.0
git rev-parse --short HEAD
git status --short
```

`git status` 出现修改/未跟踪文件是预期行为：它们是本机尚未提交、但为了不中断研发而被原样迁移的工作。

## 需要单独复制或挂载的资产

1. **Qwen3.5-0.8B**：论文主主干；用于真实 Qwen3.5 训练和推理。
2. **OpenCLIP ConvNeXt-Large-D-320**：E2D/E2R/E2W 的目标特征编码器。
3. **数据集**：LIBERO、RoboTwin、DexMimicGen 按任务选择复制/挂载。
4. **训练状态**：若要断点续训，必须复制同一 run 的
   `checkpoints/best_step_*` 或等价完整训练状态；只复制
   `final_model/pytorch_model.pt` 通常只能做推理/评测。
5. **VAM2 生产端**：AcrossVAM2.0 保持独立版本库；WAM2 只通过 versioned
   `VAMInput/VAMOutput` / provider contract 接入，不能把未验证的 VAM2 源码
   当作本仓库依赖。

具体源路径和分级建议以打包输出目录中的
`EXTERNAL_ASSETS_TO_COPY_*.md` 为准。

## 路径与环境重建

当前训练 YAML 记录了源服务器的绝对路径
`/9950backfile/zhangyafei/...`。不要对整仓库批量替换（历史报告也含这些路径）；
在目标服务器复制将使用的 YAML，并仅更新：

- `model_path`（Qwen3.5 或其他 VLM）；
- `target.checkpoint`（OpenCLIP）；
- `vla_data.data_root_dir`（数据集根）；
- 脚本中明确的评测根路径。

训练前显式设置可写的 Hugging Face 缓存目录：

```bash
export HF_HOME=/data/cache/huggingface
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
```

然后按 `requirements.txt` / `pyproject.toml` 建立隔离环境，并先执行轻量测试和
模型加载 smoke；不要为了迁移直接升级系统 Python、PyTorch 或 CUDA。

## 不应迁移的内容

默认包排除 `results/`、`runs/`、`logs/`、W&B/cache、IDE 状态和
credential-shaped dotfile。它们要么可重建，要么体积巨大，要么不应随代码传播。
如果需要完整历史结果，请先确认目标服务器有超过 1.2 TB 的可用空间，再按照
checkpoint catalogue 或直接只读挂载源端结果树。
