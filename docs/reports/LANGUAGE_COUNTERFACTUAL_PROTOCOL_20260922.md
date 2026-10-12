# AcrossWAM2.0 LIBERO language counterfactual protocol (2026-09-22)

## Purpose and causal contrast

Measure whether a frozen Qwen3.5-0.8B policy's **closed-loop actions/outcomes respond to instruction text**, while holding the environment task, task initial state, checkpoint, evaluation seed, image/state inputs and execution chunk fixed. This is a diagnostic for language dependence, not by itself proof of obeying a wrong instruction. A shuffled instruction may describe a different task in the same environment; original-task success under that instruction cannot distinguish faithful alternative-task execution from failure. Any claim of conditional adherence requires manual/automated outcome labels for both original and alternative goals, with blinded video review or task-specific probes.

## Frozen three arms

1. `correct`: send the true task description to the policy.
2. `shuffled`: send a deterministic cyclic derangement of the public task descriptions (`task_id → next task_id`, wrap around), frozen in `manifests/libero10_language_counterfactual_v1.json`. Every replacement is a valid description of a *different* task and the mapping is a permutation with no fixed points.
3. `zero`: send the empty text string to the policy. No true task-language bytes enter the policy request.

Only the policy-bound `lang` and its cache/reset identity change. The LIBERO environment, task definition, initial-state index, success detector, robot state, camera observations, action unnormalization and chunk length are untouched. The wrapper supports both serial `step` and coordinated `step_batch`; source examples are not modified in place. The evaluator checks the mapping against the live LIBERO suite at startup and freezes its SHA-256 in each arm's `summary.json`. A manifest changed during a run fails closed. The source manifest is derived only from task IDs and descriptions, never from success labels or videos.

## Staged admission

- **Engineering smoke**: `libero_10`, first 2 tasks × 1 trial, seed 0, execution chunk 8; E1 validation-best checkpoint first, then E2D. This verifies model loading, empty-text preprocessing, serial control, three-arm episode pairing and result metadata; it is too small for a causal effect conclusion.
- **Paired screen**: same 10 tasks × 10 trials used by the seed-0 mature comparison, same checkpoint hash and episode keys, correct/shuffled/zero; evaluate E1 and E2D. An independent `GPU4` lane is permitted while GPU5/6/7 remain reserved for matched training. Recheck GPU4 free memory before each launcher run; never evict another process.
- **Analysis**: exact episode-key equality, per-task success, Wilson/task bootstrap intervals and paired McNemar. Record both directions of discordance and retain all raw JSONL. Do not select checkpoints or hyperparameters using counterfactual test outcomes.

`experiments/run_scripts/run_language_cf_gpu4.sh` performs validation-best checkpoint SHA-256 verification, resource admission, immutable protocol logging, exact arm metadata checks and paired aggregation. Existing default eval remains `correct` with no manifest and is not silently altered. The small-smoke result will be appended only after all three arms are terminal and paired.

## Limits and next gate

The current success metric checks the original environment goal only. It can establish response sensitivity but not positive adherence to a shuffled goal; videos/probes would be needed for that stronger claim. No altered text is used during training or checkpoint selection. Qwen3.5 remains the primary backbone; VAM2 fixture work is orthogonal.

## First real GPU4 engineering smoke

The E1 validation-best package completed three arms on 2026-09-22 (`libero_10`, tasks 0–1, one episode each), with all arm status files 0 and exact paired keys. Correct/shuffled/zero original-goal successes were **1/2, 0/2, 1/2**; exact McNemar correct-versus-shuffled `p=1.0` at this tiny size. Empty-text Qwen3.5 preprocessing, server request/response and the environment loop all executed. This is **only a two-episode engineering gate** and neither proves language grounding nor a success-rate effect. Source: `results/eval_runs/libero/acrosswam2_language_cf_gpu4/20260922_language_cf_e1_libero10_t2e1/paired_summary.json` and per-arm `summary.json`/`episodes.jsonl`.

The matching E2D validation-best three-arm smoke also completed with exact pairing and all status files 0: correct/shuffled/zero original-goal successes **2/2, 0/2, 1/2**. Source: `results/eval_runs/libero/acrosswam2_language_cf_gpu4/20260922_language_cf_e2d_libero10_t2e1/paired_summary.json`. At this size, those counts are an interface/admission result, **not** evidence of a population-level advantage or conditional adherence.

Both small smokes passed the full-screen admission gate; `run_language_cf_full_queue_gpu4.sh` started the 10-task×10-trial E1→E2D queue on physical GPU4. The full queue saves all arm videos (not only failures) so alternative-goal adherence can later be reviewed. It remains **in progress**, with no full-screen effect numbers yet.
