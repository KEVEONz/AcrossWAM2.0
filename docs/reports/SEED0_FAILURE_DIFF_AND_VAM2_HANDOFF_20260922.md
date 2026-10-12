# Seed-0 paired failure delta and VAM2 handoff (2026-09-22)

## Evidence and immutable inputs

This is an **objective outcome difference** from frozen, exactly paired 100-episode-per-arm evaluator JSONL. It is not a visual diagnosis or a manual failure-type annotation. The reproducible indexer is `tools/acrosswam2/freeze_failure_index.py`; each output records the source paired-summary SHA-256 and each arm's `episodes.jsonl` SHA-256. It rejects changed success counts, nonpaired keys, and video paths outside the run directory.

| Suite | Frozen index | Video inventory | Status |
|---|---|---|---|
| `libero_spatial` | `docs/reports/frozen_indices/mature_gpu567_s0_spatial_failure_video_index.json` | E1/E2D/E2R/E2W failure videos present 2/1/3/0; missing 0 | PASS |
| `libero_10` | `docs/reports/frozen_indices/mature_gpu567_s0_libero10_failure_video_index.json` | E1/E2D/E2R/E2W failure videos present 13/12/16/23; missing 0 | PASS |

Successful episodes have no recorded rollout video in these raw JSONL files; the index says `not_recorded`, not `missing`. Video existence is checked, but frame content/codec and physical failure causes have **not** been reviewed. Do not infer a failure taxonomy from filenames. The raw index includes every episode's four outcomes, pairwise disagreement flags, and available failure-video paths for subsequent blinded annotation.

## Task-level differences

| Suite | Outcome summary | Paired discordance versus E1 |
|---|---|---|
| Spatial | Four-arm success E1/E2D/E2R/E2W = 98/99/97/100. E2R loses one success on each task 2 and 4, gains one on task 8; E2D gains one on task 8. | E2D: E1-only 1, E2D-only 2; E2R: E1-only 3, E2R-only 2; E2W: E1-only 0, E2W-only 2. |
| LIBERO-10 | Success = 87/88/84/77. E2R's largest task deficit is task 0 (E1 9/10 vs E2R 5/10), while E2R gains on task 7 (8/10 vs 10/10); E2D gains most on task 4 (6/10 vs 10/10). | E2D: E1-only 12, E2D-only 13; E2R: E1-only 11, E2R-only 8; E2W: E1-only 19, E2W-only 9. |

These per-task observations are descriptive and selected **only for failure audit**, not for test-facing hyperparameter tuning or a claim of significance. No episode failed for all four arms in either suite. The LIBERO-10 E2R minus E1 global difference remains −3 percentage points at seed 0, without evidence of multi-seed stability.

## VAM2 → WAM2 handoff checklist, reviewed

**Locally implemented now:** WAM-side `VAM2Request/VAM2Response` identity/capability/cache-key/mock protocol and schema gap matrix (`docs/reports/VAM2_NATIVE_INTERFACE_GAP_20260922.md`). The Qwen3.5-0.8B primary policy does not depend on VAM2 at inference. The VAM2 report's source path `/root/AcrossVAM2.0` remains inaccessible here; no native source import, real runner, feature tap or golden checkpoint has been verified.

**Needed from the VAM2 colleague for actual interoperability:**

1. A readable source snapshot or installable package containing the exact versioned `VAMInput`, `VAMOutput`, `AMSTBatch`, `AttentionMode` definitions and serialization fixture; identify commit/version, required dependencies, license/use constraints and any field-name changes.
2. At least one **context-only** golden request and corresponding output (or a callable `vam.forward()` runner), with camera IDs, timestamps/time origin, sampling settings, tensor shapes/dtypes, VAE scaling, feature-tap names/widths, AMST validity/confidence/types and streaming-state reset semantics.
3. Hashes/identities for Video DiT, VAE, text encoder, feature projector and preprocessing so WAM cache/projector compatibility can fail closed on mismatches.
4. Explicit behavior for unsupported representation, partial output, timeout, stale session and changed episode/camera boundaries. Action/proprio/embodiment/value remain WAM-owned; no GT future or future robot state may enter test-time VAM context.

**Next implementation:** 9/23 WAM-owned `WAMInput/WAMOutput` v0.1 and fixture adapter; 9/24 C6 mock/fixture shape, time/view, no-leakage and fallback checks. Real-source/golden validation remains separate and conditional on the above handoff. No mock output will be reported as a VAM2 effect result.
