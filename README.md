# AcrossWAM2.0

**A lightweight, backbone-adaptable, world-conditioned policy framework for embodied intelligence.**

> Status: research preview, active development (September 2026).  
> This repository is the new development home for AcrossWAM2.0. It is initialized
> from the AcrossWAM1.0/LaWAM codebase while keeping data, pretrained weights,
> caches and experiment outputs outside Git.

> Direction update (2026-09-11): the AcrossVAM1-DiT transitional track remains paused. The independently implemented StarVLA-based WAM2 core has passed unit, single-GPU and 4-GPU training gates. The E1-Lang candidate matches the E1 action-regression baseline and passes the first text counterfactual gate, but cross-task grounding and closed-loop success remain under evaluation. See the [current 30-day plan](docs/acrosswam2_month_plan_20260911_20261010.md).

## Goals

AcrossWAM2.0 evolves AcrossWAM1.0 along three axes:

1. **Cross-VLM framework** — isolate tokenizer, processor, query injection and
   native hidden-size differences behind family-specific adapters that emit a
   fixed `PolicyContext`.
2. **Replaceable world-model interface** — consume latent visual subgoals,
   AcrossVAM1-DiT offline caches and future AcrossVAM2.0 Video-DiT providers
   through the same `across-world/2.0` contract.
3. **Lightweight deployment** — use large world/video models as training-time
   teachers or optional providers while keeping the default policy checkpoint
   free of the full VAE/Video-DiT runtime.

```text
images + instruction + robot state
            │
            ▼
   VLM-family adapter ───────────────► PolicyContext [B,L,Dc]
            │                                  │
            │                                  ▼
            │                         World fusion/distillation
            │                                  ▲
            ▼                                  │
      action queries              VideoWorldProvider
            │                     ├─ LaWAM latent world
            ▼                     ├─ AcrossVAM1-DiT cache
   lightweight flow expert        └─ AcrossVAM2 provider (reserved)
            │
            ▼
       action chunks
```

## Current implementation

- Existing LaWAM training, deployment, LIBERO and RoboTwin pipelines are kept as
  the reproducible AcrossWAM1.0 baseline.
- Qwen3-VL-2B and Qwen3.5-0.8B baseline/transfer assets are included.
- `starVLA/model/worlds/` defines the dependency-light video-world contract,
  offline cache reader, provider and fixed-width WAM adapter.
- `starVLA/config/world_provider/vam1_dit_offline.yaml` configures the first
  AcrossVAM1-DiT producer.
- Provider/cache contract tests are available in
  `tools/test_video_world_provider_contract.py`.
- `tools/vam1_dit/` now provides deterministic full-cache construction,
  online held-out validation, whole-condition text dropout, the
  correct/shuffled/zero text gate, validation-selected checkpoints and
  PSNR/SSIM/LPIPS plus persistence/video evaluation.
- The formal AcrossVAM2.0 provider is intentionally not hard-coded yet; it must
  satisfy the same schema without exposing Wan/VAE/DiT internal shapes to WAM.

The earlier 253-clip AcrossVAM1-DiT pilot validates the engineering path but
**does not establish held-out text-conditioned video quality**. Its validation
flow loss showed overfitting, so it must not be presented as a positive WAM2
result. The deterministic 2,419/103 train/validation protocol has now completed
three 10,000-step seeds and all three pass the flow-loss text gate. Generation
quality and closed-loop WAM claims remain gated on decoded-video evaluation.

## Repository layout

```text
starVLA/                    Policy backbone, dataloaders, framework and configs
starVLA/model/worlds/       Canonical world contract and provider adapters
latent_action_model/        Legacy latent-world teacher components
deployment/                 Policy serving and evaluation integration
examples/LIBERO/            LIBERO closed-loop evaluation
examples/Robotwin/          RoboTwin training/evaluation bridge
experiments/run_scripts/    Reproducible launch scripts
tools/                      Export, verification and contract tests
docs/                       R&D plans, interface decisions and daily schedule
```

## Key documents

- [Self-developed WAM2 implementation-path survey](docs/acrosswam2_self_research_paths_20260908.md)
- [AcrossWAM2.0 R&D plan](docs/acrosswam2_rd_plan.md)
- [Current rolling daily schedule and progress (2026-09-11—2026-10-31)](docs/acrosswam2_schedule_update_20260922.md)
- [Historical 30-day plan baseline (2026-09-11—2026-10-10)](docs/acrosswam2_month_plan_20260911_20261010.md)
- [Historical September execution plan](docs/acrosswam2_daily_plan_202609.md)
- [AcrossVAM1-DiT bridge plan](docs/vam1_dit_bridge_execution_plan.md)
- [AcrossVAM1-DiT full-data training status](docs/vam1_dit_full_training_20260905.md)
- [VAM2/WAM2 alignment memo](docs/vam2_wam2_alignment_memo.md)
- [Repository migration manifest](docs/repository_migration.md)
- [AcrossWAM1.0/LaWAM legacy README](docs/legacy/AcrossWAM1_LaWAM_README.md)

## Setup

```bash
git clone git@github.com:KEVEONz/AcrossWAM2.0.git
cd AcrossWAM2.0

conda create -n acrosswam2 python=3.10 -y
conda activate acrosswam2
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

Large model weights and datasets are deliberately not versioned. Configure
their local paths explicitly; never commit machine-specific absolute paths,
tokens or symlinks to private storage.

## Contract smoke tests

The independent AcrossWAM2 core can be checked on CPU without pretrained weights:

```bash
CUDA_VISIBLE_DEVICES="" NO_ALBUMENTATIONS_UPDATE=1 python -m pytest tests/acrosswam2 -q -rs
python tools/acrosswam2/run_contract_smoke.py --output /tmp/acrosswam2-contract-smoke.json
```

The historical checkpoint parameter audit is skipped when its external run
artifacts are absent. The recorded parameter report and the audit's tensor
counting logic are still tested. Frozen config hashes are checked against files
in the current checkout, so migration does not require the original host path.

AcrossWAM2 training now uses dataset timestamps and boundary masks for future
frames, includes the observation at the action-window endpoint, and seeds model
initialization before building the framework. See the 2026-10-12 entry in
[the development log](docs/dev_log.md) for the protocol change and validation.

Legacy provider checks:

```bash
python tools/test_video_world_provider_contract.py
python tools/test_merge_compatible_checkpoint.py
python tools/test_qwen35_transfer_config.py
```

The world-provider smoke does not require AcrossVAM to be imported. This is a
design constraint: producer and consumer communicate through schema-versioned
cache/manifest artifacts.

## Development rules

1. New VLM special cases belong in adapters, never in the policy/world core.
2. VAM2-General receives video/text/reference inputs, not robot actions, state,
   success labels or ground-truth future frames.
3. Train/validation/test manifests are immutable and hash-recorded.
4. Test results cannot be used for checkpoint selection or hyperparameter tuning.
5. Every reported number must trace to a config, commit, dataset manifest,
   checkpoint hash and raw result file.
6. Training-only teachers must be removed with tensor-level deployment audits.

## Data and checkpoint policy

The repository excludes:

- `dataset/`, `weights/`, `results/`, `runs/`, caches and checkpoints;
- `*.safetensors`, `*.pt`, `*.pth`, `*.bin`, `*.ckpt`;
- local Hugging Face/Triton caches and experiment videos.

Store large artifacts in managed storage and publish only manifests, checksums
and acquisition instructions.

## Upstream

AcrossWAM2.0 is initialized from local AcrossWAM1.0/LaWAM commit
`25e3c9824fea9a082a00c481072406e559b618ae`. Original LaWAM attribution,
paper links and setup notes are preserved in the legacy README.
