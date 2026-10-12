# VAM2 → WAM2 C6 fixture conformance report (2026-09-24)

## Verdict

**C6-FIXTURE: PASS. C6-REAL: BLOCKED / NOT TESTED.**

The WAM-owned bridge passes the reported-schema fixture contract and negative tests without a VAM2 checkpoint or source import. This means WAM2 has a versioned, fail-closed integration surface ready for native field reconciliation. It does **not** mean AcrossVAM2.0 is runtime-compatible, that a real Video DiT forward works, or that VAM2 improves control.

## Tested implementation

- `starVLA/model/framework/acrosswam2/vam2_native_bridge.py`
  - WAM-owned `WAMInput/WAMOutput` v0.1.
  - Context video `[B,V,T,3,H,W]`, view IDs, absolute observation/context/target time, validity masks and task text.
  - Reported 48-channel video latent layout, optional RGB, named feature taps and AMST `[B,T,N,D]` with validity/confidence/type IDs.
  - Rejects nonfinite values, shape/time/view mismatch, stale episode/segment identity, invalid AMST confidence and empty response.
- `starVLA/model/framework/acrosswam2/vam2_fixture_runtime.py`
  - Episode/segment-scoped streaming state; changed identity resets state.
  - Backward observation time fails as stale instead of reusing cache.
  - Explicit `unsupported`, `timeout`, `partial`, `stale` and `error` fallback; fallback returns no fabricated world output.
  - State/action perturbations remain WAM-owned and are absent from the VAM-facing payload.

## Leakage and fallback evidence

| Gate | Fixture result | Evidence boundary |
|---|---|---|
| Context-only video | PASS | Any valid context timestamp after `observation_time_s` is rejected. No `future_video` field is exported. |
| Robot state/action separation | PASS | Perturbing WAM `state/actions` produces the same VAM-facing context payload; those fields are excluded. |
| Time/view mapping | PASS | Camera count/uniqueness, `[B,V,T]` mask/time and strictly future target-time checks. |
| 48-channel video latent | PASS | Fixture parser requires `[B,48,T,H,W]` and exact requested target times. Scaling/normalization remains unknown without native artifacts. |
| AMST validity/confidence/type | PASS | Shape/dtype, confidence `[0,1]`, zero confidence for invalid tokens. Native token layout remains unverified. |
| Streaming isolation | PASS | State passes only within the same episode+segment and monotonic observation time; new episode/segment resets. |
| Partial/timeout/unsupported/error | PASS at fixture level | Each becomes explicit fallback with no output. Mock timeout is cooperative, not a process/RPC hard deadline. |
| Native serialization/import | NOT TESTED | Actual VAM source/package is not readable in this workspace. |
| Golden request/response | NOT TESTED | No colleague-provided golden tensor fixture/checkpoint is available. |
| Real `vam.forward()` | NOT TESTED | No callable runner or checkpoint supplied. |

Dedicated tests: `test_vam2_native_bridge.py`, `test_vam2_fixture_runtime.py`, and `test_vam2_provider.py`. They cover fixture shape/identity/mask/leakage/cache/fallback behavior. After the parameter-audit and multi-seed postflight contract additions, the full AcrossWAM2 suite passed **98 tests with 2 warnings** on 2026-09-24.

## Required real-VAM handoff

To promote C6-REAL from blocked, obtain a readable commit/package with exact `VAMInput`, `VAMOutput`, `AMSTBatch`, `AttentionMode`; a context-only golden request/output; VAE scaling and latent range; feature tap names/width/time-grid; streaming reset semantics; model/preprocessor hashes; and either an isolated callable runner or RPC service with an enforceable deadline. The native adapter must compare a golden result to the fixture route before E3. Mock/fixture outputs are prohibited from the paper's model-effect table.

## Default deployment invariant

The Qwen3.5-0.8B policy remains functional without this provider. Default deployment does not import/load VAM2 DiT, VAE or text encoder. Provider absence or failure must return to E2/E1 behavior rather than stopping robot control; real fallback latency still needs runtime validation after a provider exists.
