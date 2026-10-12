# Second VLM Capability Audit — 2026-09-14

## Decision

选择本地 `/9950backfile/zhangyafei/AcrossWAM/results/Checkpoints/qwen3_weights` 作为第二个**真实模型架构**适配对象。它是 `Qwen3VLForConditionalGeneration` / `Qwen3VLProcessor`，而首发底座是 `Qwen3_5ForConditionalGeneration`，两者模型类、视觉塔、processor、special token 和原生 hidden width 均不同，足以验证 AcrossWAM2 的 adapter/core 解耦是否真实可执行。

但两者仍属于 Qwen lineage。因此本轮通过后只能表述为“Qwen3.5 与 Qwen3-VL 两种架构共享同一 WAM2 core”，**不能**单凭这两个模型宣称 vendor-diverse、任意 VLM 或完全通用。对 `/9950backfile/zhangyafei` 的有界本地目录扫描没有找到完整 MiniCPM-V、InternVL、SmolVLM、LLaVA、PaliGemma 或 Idefics 权重；按月计划约束，本轮不临时下载大模型。

机器可读证据：`manifests/qwen3vl_2b_backbone_capabilities_20260914.json`。

## Asset identity

| Field | Verified value |
|---|---|
| Asset | Qwen3-VL-2B-Instruct |
| License | Apache-2.0（本地模型卡元数据） |
| Model / processor | `Qwen3VLForConditionalGeneration` / `Qwen3VLProcessor` |
| Weight | `model.safetensors`, 4,255,140,312 bytes |
| SHA-256 | `7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0` |
| Header | 625 tensors, 2,127,532,032 BF16 elements |
| Text tower | width 2048, 28 layers, 16 heads |
| Vision tower | width 1024 → 2048, depth 24, 16 heads, patch 16, merge 2 |
| Visual fusion | DeepStack indexes 5/11/17 |
| Image token | 151655 |
| Vision metadata | `image_grid_thw` |
| Runtime | local `transformers==5.3.0`; both Qwen3-VL and Qwen3.5 classes resolve |

Full hashes were computed with low I/O priority while the E1 run remained live. Config, preprocessor, tokenizer and chat-template hashes are frozen in the manifest.

## Capability differences and adapter ownership

| Concern | Qwen3.5-0.8B primary | Qwen3-VL-2B candidate | Owner |
|---|---|---|---|
| Native width | 1024 | 2048 | family adapter projection |
| Model class | Qwen3.5 multimodal causal model | Qwen3-VL causal model | adapter loader |
| Visual encoding | Qwen3.5 native vision path | Qwen3-VL ViT + DeepStack | model/adapter |
| Image placeholder | family config ID | 151655 | adapter only |
| Grid metadata | `image_grid_thw`/family signature | `image_grid_thw` | adapter only |
| Padding | forced left | forced left | adapter processor setup |
| Downstream interface | 56 content + 8 language, D=512 | exactly the same | canonical contract |
| World/action modules | unchanged | unchanged | shared core |

Qwen3-VL adapter maps every contiguous image-placeholder run to the corresponding canonical camera row. A mismatch between placeholder runs and the declared camera count raises an error. This is stricter than silently assigning every visual token to camera 0 and is required for later multi-view evidence.

The backend no longer has a Qwen3.5-only conditional. Family selection resides in `adapters.build_vlm_family_adapter`; world student, fusion and action expert receive only `PolicyContext` and contain no Qwen3-VL native width or token IDs.

## Current gate status

### C0 — PASS

- Local-only `AutoConfig` resolves `Qwen3VLConfig`.
- Local-only `AutoProcessor` resolves `Qwen3VLProcessor`.
- A real two-image 224×224 preprocessing smoke produced `input_ids=[1,144]`, `pixel_values=[512,1536]`, two `image_grid_thw=[1,16,16]` rows and 128 image placeholders.
- Safetensors header and the full 4.25 GB checkpoint SHA-256 were verified.

### C1 — PARTIAL, not yet claimable

Implemented and unit-tested:

- fixed 512-D canonical context and explicit 56/8 content/language layout;
- train forward/backward through a model-shaped fixture;
- multi-camera image-run mapping and mismatch fail-closed behavior;
- inference chat-template path;
- frozen, adapter-only, full and last-K trainability semantics;
- family-neutral backend factory.

Still required for C1 PASS:

1. load the real 2B checkpoint on an allowed GPU when its free-memory threshold is met;
2. run real processor → real backbone → resampler forward and backward;
3. verify BF16 dtype, peak memory, train/inference preprocessing identity and checkpoint serialization round-trip;
4. rerun the common conformance suite and record raw output/hash.

Mock tests are engineering evidence only and do not satisfy real-model C1.

### C2 — PENDING

After C1, execute the same LIBERO contract as the primary backbone: 2-step smoke, fixed 200-step training and resume+1 from a complete checkpoint. Record loss, finite gradients, exact resolved config, memory, throughput, checkpoint hash and a stratified text gate. The world/action core may not receive family-specific changes. No cross-VLM performance claim is allowed before this evidence exists.

## Resource and claim boundary

The real Qwen3-VL C1/C2 jobs may start as soon as the requested GPU has sufficient free memory; zero utilization is not required. They must not terminate another user's process or overlap with an evaluation whose isolation contract forbids overlap. The currently running E1-MATURE training is not restarted by these source additions; its loaded Qwen3.5 adapter and checkpoint semantics remain unchanged.
