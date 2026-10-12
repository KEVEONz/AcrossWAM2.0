# VAM2.0 → WAM2.0 Native Interface Gap (2026-09-22)

## Evidence grades and scope

- **User decision**: Qwen3.5-0.8B remains the AcrossWAM2.0 primary policy backbone. VAM2.0 is a separate optional video-world/teacher provider; Qwen3-VL-2B is a secondary VLM conformance target, not the replacement backbone.
- **Colleague report, not locally verified source**: `/home/zhangyafei/.codex/attachments/0b854496-fdb1-4bc7-8dc7-39bb592699bd/VAM2.0创新性_继承关系及WAM2.0接口汇报.pdf` (dated 2026-09-21) says the VAM side already has versioned `VAMInput`/`VAMOutput` schema and `AMSTBatch`/`AttentionMode`, while a full callable `vam.forward()` runner, stable feature-tap names and streaming-state format are not yet delivered. Its reference path `/root/AcrossVAM2.0` is not readable in this WAM workspace; schema compatibility must be checked against the actual source/fixture when supplied.
- **Locally verified WAM source**: `starVLA/model/framework/acrosswam2/vam2_provider.py` has `VAM2Request`/`VAM2Response`, capability/cache identity and a mock provider. The separate `vam2_native_bridge.py` implements WAM-owned `WAMInput/WAMOutput` v0.1 and a **provisional fixture-only** mapping of reported VAM fields; shape/time/view/AMST/leakage negative tests pass. `vam2_fixture_runtime.py` adds fixture session isolation plus unsupported/timeout/partial/stale/error fallback tests; the timeout relies on a cooperative mock and is **not** an enforceable real-model deadline. Field names and serialization have **not** been checked against native VAM source or a real runner. No real VAM runtime has been connected.

## Non-replacement architecture

```text
Observations + instruction + state
      ├── Qwen3.5-0.8B policy backbone → PolicyContext[64,512] → world student/fusion/action head
      └── optional VAM2 provider (offline teacher / controlled experiments)
            VAMInput(context video,text,camera,optional AMST,attention mode)
               → VAMOutput(video_latents / feature_taps / predicted_amst / RGB / streaming_state)
               → versioned WAM projector + alignment/mask checks → distillation/diagnostics
```

The default deploy path remains Qwen3.5-0.8B + reachable lightweight WAM modules; it must not load VAM2 VAE/DiT/text encoder/teacher. VAM2's 48-channel latent is never used as a slot to concatenate robot action/state. WAM action, proprio, embodiment and value semantics remain WAM-owned.

## Mapping and gaps to close

| VAM2 report field | WAM2 current field/state | First adapter action | Gate |
|---|---|---|---|
| `VAMInput.context_video`, `text`, `camera_condition`, optional `amst_condition`, `attention_mode` | `VAM2Request` is metadata-only; `WAMInput` now holds `[B,V,T,3,H,W]` context, mask/times/camera/text in a provisional fixture | Reconcile fixture field names, mode enum and serialization with actual native source; never insert GT future | Fixture shape/leakage tested; real schema pending |
| `VAMOutput.video_latents [B,48,T′,H′,W′]` | Fixture bridge checks rank/channel/batch/time; no latent scale/projector is connected | Versioned latent projector, VAE scale/hash and time mapping; train-time teacher only | Fixture shape tested; normalization/golden sample pending |
| optional `rgb_video` | `clean_future_rgb` kind exists, no pixel metric bridge | Keep RGB for visualization and PSNR/SSIM/LPIPS only when truly decoded | Decoder identity/range test |
| `predicted_amst` tokens, validity/confidence/types | Fixture `AMSTOutput` preserves `[B,T,N,D]` tokens, masks, confidence and type IDs | Reconcile native layout, variable token count and optional AMST projection | Invalid-mask tested; native partial test pending |
| `feature_taps` layer→tensor | `dit_hidden` kind exists, no named taps | Negotiate tap names/width/temporal-grid before projector; reject unknown taps | Capability negotiation |
| `streaming_state` | No typed KV/cache state in provider | Define opaque versioned state + episode/segment identity and reset/stale rules | Streaming continuity/leakage |
| metadata: version, time/view, sizes, hashes | WAM request has IDs/hashes/times; response validates some identities | Add explicit per-camera/time/slot map and immutable source/model/projector hashes | Cache identity/negative tests |
| action/proprio/embodiment/value/future state | WAM policy handles action/state; `WAMInput` v0.1 now excludes optional WAM-owned state/actions from outgoing VAM fixture | Add control mode, coordinate frame, units, normalization ID and FUTURE_STATE branch without test-time leakage | Fixture exclusion tested; fuller WAM schema pending |

## Adaptation timetable and evidence gates

| Date | Deliverable | What may be claimed |
|---|---|---|
| **9/22** | Start schema comparison and gap matrix (this document); freeze Qwen3.5 as the primary backbone | Interface design started, not runtime compatibility |
| **9/23** | Begin coding `WAMInput/WAMOutput` v0.1 and native `VAMInput/VAMOutput` bridge using a schema fixture; compile-time/mask/time tests | WAM adapter implementation in progress |
| **9/24** | C6 mock/fixture smoke: VAM original path equivalence, optional action/proprio branches, no-future leakage and fallback | Schema-level compatibility only |
| **9/25–9/29** | During 3-GPU policy training, CPU contract/negative tests, cache/streaming identity and projection registry; prepare real-source import tests | Tested WAM-side bridge, no VAM quality or control gain |
| **9/30–10/3** | First actual VAM code/runner + feature-tap/AMST/time conformance if accessible; otherwise fixed schema fixture and explicit dependency report | Real integration only if executable source or artifact passes |
| **10/5** | Golden request/response against versioned real VAM provider/checkpoint if delivered | Golden-sample interoperability only |
| **10/6** | G4: real E3 200-step smoke only after golden/hash/leakage gates; else provider stress/fallback report | E3 effect claim remains blocked without real teacher and matched baseline |

The reported VAM schema is enough to begin WAM-side adapter work immediately; lack of a callable VAM `forward()` or accessible source blocks only **runtime** verification, not schema implementation. No REST/gRPC endpoint is assumed. A source snapshot or golden fixture from the VAM colleague is needed before the real-source import/golden stages can be certified.
