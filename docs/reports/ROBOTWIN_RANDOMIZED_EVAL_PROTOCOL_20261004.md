# AcrossWAM2 RoboTwin randomized evaluation protocol — frozen, not run

## Status

The evaluation contract is now frozen in `manifests/robotwin_randomized_full50_seed0_protocol_v1.json` (SHA-256 `050231cc8ec6b4e66ddad19cf66087453ac28e2dc0aad63cd204b89c0966d423`). The freeze/verify utility ran successfully and confirms **50 tasks × 50 episodes per method = 2,500 planned episodes per method**. This is a protocol result, **not** a training or rollout result.

The benchmark cannot be launched yet: there is no AcrossWAM2 policy trained on RoboTwin, the current E1 YAML is only a 200-step engineering smoke config, no formal E2D RoboTwin config/checkpoint exists, and this Codex session does not have authorized GPU access. The WAM1 comparison checkpoint is identified below; its full multi-gigabyte weight SHA-256 remains a required pre-run check.

## Evidence motivating the freeze

- `AcrossWAM/examples/Robotwin/eval_files/robotwin_eval_common.py` defines 50 unique tasks and both AcrossWAM1 and AcrossWAM2 copies are byte-identical in the audited script set.
- The registered `demo_randomized.yml` enables background/table/light randomization and fixes the ALOHA-AgileX embodiment plus D435 head/wrist cameras. Its exact config hash is in the machine manifest.
- Existing WAM1 **clean** official evaluation has 50 tasks × 50 episodes/task. The WAM1 **randomized** archive found here is only a two-task screen (`hanging_mug`, `open_microwave`), 50 episodes/task; there is not yet a full-suite randomized WAM1 baseline.
- Existing wrappers disagree on test count: the single-node script defaults to 14, while distributed evaluation defaults to 50. Therefore every formal run must explicitly set `ROBOTWIN_TEST_NUM=50`; never rely on wrapper defaults or `episode_num` alone.
- The WAM1 and WAM2 copies of `robotwin_eval_common.py`, `batched_eval_runner.py`, `robotwin_batch_bridge.py`, `model2robotwin_interface.py`, and `deploy_policy.yml` have identical SHA-256s in the protocol manifest. Task modules and the relevant external RoboTwin task/eval/config sources are also content-hashed because this installed RoboTwin tree has no root Git metadata.

## Frozen comparison

| Arm | Intended artifact | Role / caveat |
|---|---|---|
| WAM1 Qwen3.5-0.8B Robotwin SFT | `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/robotwin/20260828_230420+robotwin_qwen35_0p8b_sft/final_model/pytorch_model.pt` | Existing WAM1 product checkpoint; use AcrossWAM's original framework loader. Config identifies `robotwin_merged`, but original loader defaults `train_split_all=true`; it may have seen all 27,500 episodes. This is a checkpoint-level product comparison, not a matched-training ablation. |
| AcrossWAM2 E1 | No RoboTwin checkpoint yet | Train with frozen episode manifest and select from validation; current 200-step smoke config is not a final model. |
| AcrossWAM2 E2D | No RoboTwin checkpoint or formal config yet | Candidate direct-world variant; create and validate the formal config only after E1 data/model pipeline passes. |

E2R is excluded from the primary external comparison because the three-seed LIBERO G3 decision was NO-GO for a residual success-rate claim. If later run diagnostically, it must remain labeled exploratory/negative-result follow-up, not an assumed winner.

## Evaluation and pairing contract

1. **All 50 frozen task names**, in the source order; `task_config=demo_randomized`; exactly 50 valid episodes per task; base runner seed `SEED=0`. The result is reported per task and as the unweighted macro-average over tasks.
2. The runner's base seed is not an environment episode seed. For base seed 0 it starts candidate seeds at 100,000 and advances; invalid demo candidates are skipped when `plan_success && check_success` is false. Record the accepted environment seed from every `summary.json` episode.
3. The mandatory pairing key is `(task_name, accepted_environment_seed)`. Require identical **sets** of accepted seeds for every task across WAM1, E1 and E2D; local `episode_id` order may differ because slots run concurrently. Any set mismatch blocks the paired aggregate; do not silently intersect away unmatched episodes. If the seed prefilter or simulator is nondeterministic, first add an explicit frozen accepted-seed list/runner support and rerun.
4. Task success is the task's own `eval_success` / `check_success` decision. Report exact valid counts and failures; candidate seeds rejected by the demo planner are not policy failures and must be reported separately.
5. Primary uncertainty is a hierarchical bootstrap over task clusters and then episodes within task. Exact paired McNemar may be added only on identical task/seed keys; 2,500 episode samples must not be treated as 2,500 independent task types.

## Matched inference/control settings

- Same A800 physical GPUs **4/5/6/7**, runs serialized method-by-method; one policy-server worker/GPU, four RoboTwin slots per worker.
- Same BF16 inference, `ROBOTWIN_SAVE_VIDEO=0`, `ROBOTWIN_ACTION_ENSEMBLE=0`, `ROBOTWIN_SKIP_GET_OBS_WITHIN_REPLAN=1`.
- RoboTwin dataset is 30 Hz; AcrossWAM2 smoke config uses 16D actions and 12 predictions (`0.4 s`). Set `ROBOTWIN_REPLAN_STEPS=12` for all arms. WAM1's historical 50-prediction output must be truncated to the same 12 actually executed actions; do not compare with a WAM2 12-step chunk while leaving the WAM1 client at its wrapper-default 36-step replan.
- This matches the executed control/query interval, **not** training exposure or original prediction horizon. WAM1 and WAM2 training histories differ, so success-rate interpretation is checkpoint/product comparison.

## Post-run aggregation gate

`tools/acrosswam2/aggregate_robotwin_paired_eval.py` is the fail-closed aggregator for future full-suite artifacts. It verifies protocol/run metadata, required worker BF16 server-log evidence, checkpoint data/framework/action dimensions, every task's 50 episode records, control settings, summary/result consistency, and exact accepted-seed **set** equality for each task before producing any comparison. It does not silently intersect away unmatched seeds. Its synthetic CPU tests verify expected aggregation and rejection paths; **no real RoboTwin run has been aggregated**.

## Pre-run blockers/checklist

- [ ] Obtain supported GPU authorization and perform a per-device free-memory gate on physical IDs 4–7.
- [ ] Train E1 on RoboTwin using the 25,707/1,793 frozen train/validation episodes; validation-best checkpoint and SHA-256 required. Smoke success alone is not formal.
- [ ] Define/validate a formal E2D target representation, training config and validation-best checkpoint.
- [ ] CPU/server preflight: verify WAM1 original loader and WAM2 loader each emit finite 16-D compatible EEF actions; record WAM1 checkpoint full SHA-256 (5,830,028,553 bytes) and every WAM2 deployment hash.
- [ ] Set `ROBOTWIN_TEST_NUM=50` explicitly; ensure runner reports all 50 tasks and 50 completed episodes/task; save actual accepted environment seeds.
- [ ] Run WAM1, E1 and E2D sequentially on the same four GPUs, exact task/config/seed contract; confirm pair gate before statistics.

Reproduction of the protocol snapshot:

```bash
/9950backfile/zhangyafei/envs/qwen35vla311/bin/python \
  tools/acrosswam2/freeze_robotwin_eval_protocol.py --verify
```

