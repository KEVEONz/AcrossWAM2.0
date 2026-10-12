# WAM1 LIBERO-10 baseline readiness check (2026-10-04)

## Verdict

**A concrete WAM1 checkpoint is present and its original WAM1 production loader passes CPU materialization; the matched closed-loop evaluation has not been run.** This report contains no WAM1 success-rate result. The next evaluation must use the original AcrossWAM loader/server, not the WAM2 loader path described below.

## Checkpoint and CPU evidence

- Candidate: `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/deploy/libero_qwen35_0p8b_sft_slim/final_model/pytorch_model.pt`.
- File size: 4,184,989,936 bytes; SHA-256: `02978af5846a4205939b9e37655b42968e90e58c13ae4d98e3bcac5549073578`.
- Its `export_manifest.json` lists 1,472,646,976 serialized parameters; the matching CPU loader smoke through `/9950backfile/zhangyafei/AcrossWAM/tools/smoke_deploy_checkpoint.py` also materializes `LaWAMFramework` with 1,472,646,976 parameters and required inference components present. Machine result: `docs/reports/frozen_indices/wam1_slim_candidate_cpu_smoke_wam1_loader_20261004.json` (PASS). This is a model-load/component smoke, not an action-quality or simulator result.
- Qwen3.5-0.8B is the configured backbone, action horizon is 50, and the WAM1 action expert uses 10 flow-inference steps. WAM2's seed-0 E1 deployment contains 1,815,060,590 bytes.

## Important loader/config incompatibility

The WAM1 deployment's `config.yaml` sets `framework.action_model.lam_inference_only: true`, but the sibling `config.json` omits that key. The original AcrossWAM loader reads `config.yaml`; the current AcrossWAM2 `read_mode_config()` prefers `config.json`. A CPU load attempt through the WAM2 loader therefore materialized 1,883,794,848 parameters—411,147,872 above the WAM1 export's recorded model—and is **not accepted as an equivalent WAM1 inference load**, even though the generic component-presence smoke printed PASS. Diagnostic: `docs/reports/frozen_indices/wam1_slim_candidate_wam2_loader_diagnostic_20261004.json`. Use the original WAM1 server/loader for baseline evaluation unless this config-resolution discrepancy is fixed and weight coverage is explicitly re-audited.

## Comparability boundary

The WAM1 and WAM2 E1 deployment normalization tensors match exactly for both `franka.action` and `franka.state`; hashes are in `wam1_baseline_readiness_20261004.json`. However, WAM1 was trained with `train_split_all: true` and reports 1,693 trajectories / 273,465 transitions, while mature WAM2 uses its frozen task-stratified split of 1,653 training trajectories / 266,574 transitions (`train_split_all: false`). Thus a common evaluation is a useful **existing-product checkpoint comparison**, but not a same-data training-controlled ablation. State this training-exposure difference in any result.

## Evaluation contract (pending GPU authorization)

After supported access to the approved evaluation GPU is available, run the candidate with the original WAM1 server while reusing the WAM2 LIBERO-10 client/evaluation protocol: 10 tasks × 10 episodes/task, simulator seed 0, correct task text, execution chunk 8. The prepared launcher freezes the current LIBERO-10 task/episode → `init_state_idx` modulo schedule, each current `.pruned_init` and BDDL SHA-256, task order/source hashes, and the exact WAM2 reference `episodes.jsonl` SHA before starting the original WAM1 server. The old WAM2 `episodes.jsonl` schema does **not** record `init_state_idx`; therefore this schedule cannot retroactively prove which historical initial-state asset bytes were used. Pairing can verify exact `(task_id, task_name, episode_idx)` keys and task text, plus the future run's frozen state schedule; disclose the historical asset-byte limitation. Fail closed if the runner, current LIBERO assets, key schedule or chunk differs. Since this is one pre-existing WAM1 checkpoint, do not represent its 100 episodes as three WAM1 training seeds or claim training-seed-level significance.

Launcher: `experiments/run_scripts/run_wam1_matched_libero10_gpu4.sh`. `bash -n` and `DRY_RUN=1` pass; dry-run does not inspect a GPU or start an evaluation. The new CPU-only schedule generator is `tools/acrosswam2/create_libero_init_state_manifest.py`; it was executed against the frozen WAM2 E1 seed-0 episodes and produced 100 validated assignments. The actual GPU launcher/evaluation remains unrun.

Current GPU authorization is unavailable; no GPU evaluation was started. Machine-readable state: `docs/reports/frozen_indices/wam1_baseline_readiness_20261004.json` (`CHECKPOINT_READY_EVALUATION_NOT_RUN`).
