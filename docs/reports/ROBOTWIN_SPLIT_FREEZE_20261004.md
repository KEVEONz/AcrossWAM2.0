# RoboTwin episode split freeze and AcrossWAM2 smoke preparation — 2026-10-04

## Outcome

The merged RoboTwin LeRobot-v3 dataset now has a **deterministic, content-addressed episode-level train/validation manifest**, and the dataset loader has an optional fail-closed path to consume it. A 200-step AcrossWAM2 E1 smoke configuration is prepared. This is data/config engineering only: **no RoboTwin policy training, validation loss, simulator rollout, randomized evaluation, or success-rate result has been produced**.

Frozen artifact: `manifests/robotwin_merged_task_stratified_seed2026.json`  
Manifest SHA-256: `f8456f2206082e2a5269fd5dc8b78fb91d0e963cfff71aea41cdfb12be7f3dd9`

## Split contract and observed counts

| Item | Result |
|---|---:|
| Dataset | `robotwin_merged`, LeRobot v3.0, ALOHA, 30 FPS |
| Episodes / frames | 27,500 / 6,077,247 |
| Episode-level train / validation | 25,707 / 1,793 |
| Train / validation frames | 5,626,631 / 450,616 |
| Requested ratio / seed | `0.01` / `2026` |
| Actual validation episode fraction | **6.52%** |
| Normalized instruction groups | 23,597 total; 21,804 singleton; 1,793 repeated |
| Repeated-group episodes | 5,696 |
| Validation instruction groups | 1,793; one held-out episode per repeated exact instruction |
| Episode overlap / unassigned episodes | 0 / 0 |

The split exactly reuses `select_validation_episode_ids(..., strategy="task_stratified")` from the LeRobot loader: stable SHA-256 ordering of episode IDs within normalized exact instruction groups, at least one validation example for each repeated group while retaining at least one training example. Singletons remain in train. This is a checkpoint-selection split over repeated instruction strings, **not** a task-disjoint or semantic-generalization benchmark; train and validation intentionally share exact instruction groups. Because the per-group minimum dominates a nominal 1% ratio, it would be incorrect to describe the realized split as “1% validation.”

The manifest hashes only `meta/info.json`, `meta/modality.json`, `meta/tasks.parquet`, and `meta/episodes/**/*.parquet`; it does not hash/copy the large `data/` or video payloads. Before using the optional loader setting `datasets.vla_data.episode_split_manifest`, the loader verifies manifest self-hash, dataset name, metadata SHA-256s, ratio/strategy/seed, exact episode/task coverage, split partition, and agreement with the current selector. Any mismatch raises an error. The framework-level `dataset_manifest` field points to the same self-hashed artifact for experiment provenance.

## RoboTwin short-smoke config

Prepared config: `starVLA/config/training/acrosswam2_robotwin_e1_smoke.yaml`.

- Qwen3.5-0.8B backbone; AcrossWAM2 E1 / no world branch.
- Exact `action_dim=16`, `state_dim=16`, preserving RoboTwin source dimensions instead of LIBERO's 32-D padding.
- 30 FPS × `sec_chunk=0.4` seconds = a 12-step action horizon; this explicitly avoids silently reusing the LIBERO 50-step horizon.
- Uses the frozen split above, validation-best checks every 50 steps, and a 200-step cap. It is labeled as a smoke config, not a formal result or a randomized rollout protocol.

## Reproduction and checks

```bash
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/acrosswam2/freeze_robotwin_split.py
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/acrosswam2/freeze_robotwin_split.py --verify
```

Both freeze and verification completed successfully on the real dataset. The focused manifest/data/selector run passed **9 tests**; after adding direct production-loader train/val/all-mode contract checks and the full-50 protocol contract, the complete `tests/acrosswam2` regression passed **123 tests, 2 SWIG deprecation warnings in 266.05s**. The 200-step smoke has **not** been launched: current Codex GPU access remains unauthorized, and no alternate GPU route was used.

## Remaining before claiming RoboTwin progress beyond data readiness

1. Run the prepared smoke only through the supported, authorized GPU channel; report DDP/load stability and validation statistics separately from control success.
2. Freeze the simulator task list, randomized seeds, initial states, camera settings, action timing and success checker.
3. Run paired AcrossWAM2 candidate and WAM1 original-loader rollouts on identical task/episode keys; randomized closed-loop results remain pending.

