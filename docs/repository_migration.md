# AcrossWAM2.0 Repository Migration Manifest

> Created: 2026-09-04  
> Target remote: `git@github.com:KEVEONz/AcrossWAM2.0.git`

## Provenance

The clean baseline was exported from the tracked tree of:

```text
/9950backfile/zhangyafei/AcrossWAM
commit 25e3c9824fea9a082a00c481072406e559b618ae
```

Using the tracked Git tree rather than a recursive filesystem copy prevents
local datasets, weights, checkpoints, caches and unrelated uncommitted paper
artifacts from entering the new repository.

## WAM2 overlays intentionally migrated

- `docs/acrosswam2_rd_plan.md`
- `docs/acrosswam2_daily_plan_202609.md`
- `docs/vam1_dit_bridge_execution_plan.md`
- `docs/vam2_wam2_alignment_memo.md`
- `starVLA/model/worlds/*.py`
- `starVLA/config/world_provider/vam1_dit_offline.yaml`
- Qwen3.5-0.8B transfer config and reproducible RoboTwin run scripts
- world-provider, checkpoint-merge and transfer-config tests/tools

## Deliberately excluded

- datasets, model weights, checkpoints, generated cache and training results;
- Python/IDE/build caches;
- uncommitted AcrossWAM1.0 paper binaries and generated figures;
- demo videos;
- AcrossVAM source code (kept as a separately versioned producer project);
- the failed/diagnostic VAM1-DiT checkpoints.

## Compatibility rule

AcrossVAM1-DiT and future AcrossVAM2.0 are external producers. AcrossWAM2.0
must not import their model internals. Interchange is limited to the versioned
`across-world/2.0` schema, manifest, cache/provider request and canonical tokens.

## First follow-up tasks

1. Add the canonical `PolicyContext` protocol and move Qwen-specific processing
   behind adapters.
2. Move compatibility tests into a tracked test package (the legacy `.gitignore`
   ignores the root `tests/` directory).
3. Add CI for lightweight schema/config/tool tests.
4. Add environment lock files for the production VLM and Qwen3.5 stacks.
5. Add result registry templates without committing local result payloads.

