# AcrossWAM2.0 seed-0 deployment parameter audit (2026-09-22)

`tools/acrosswam2/audit_s0_deploy_params.py` reads the frozen **validation-best** `.safetensors` tensor shapes, checks complete checkpoint and deployment-export identity, and sums unique stored tensor elements. Its machine-readable output is `docs/reports/frozen_indices/mature_gpu567_s0_parameter_audit.json`. Tied Qwen weights are stored once in safetensors; the deploy `.pt` reconstitutes a key alias that shares storage, so the unique-parameter count is not doubled. No OpenCLIP target encoder, VAE or VAM2 teacher tensor appears in these deployment states; unexpected top-level keys cause the auditor to fail.

| Arm | Unique stored parameters | World / action expert | Best checkpoint bytes | Reduction vs local WAM1 slim |
|---|---:|---:|---:|---:|
| E1 no-world | 880,202,849 | 0 / 17,172,512 | 1.690 GiB | 40.23% |
| E2D Direct | 899,720,801 | 19,517,952 / 17,172,512 | 1.763 GiB | 38.90% |
| E2R Residual | 899,720,801 | 19,517,952 / 17,172,512 | 1.763 GiB | 38.90% |
| E2W equal-capacity action | 899,719,334 | 0 / 36,688,997 | 1.763 GiB | 38.90% |

All four are below the pre-registered **1.20B unique-parameter budget**. E2D and E2R have exactly equal counts; E2W differs from E2R by only 1,467 parameters. The local WAM1 Qwen3.5 slim reference is **1,472,646,976 unique parameters**, from the already verified CPU load smoke in `docs/metrics/libero_qwen35_0p8b_slim_load_smoke.json`. This is a **parameter-only comparison** across different checkpoints; it does not prove same-hardware latency, peak GPU memory, control-frequency or success-rate superiority. Those need the scheduled Oct 9 matched runtime audit and multi-seed closed-loop evidence.

The source checkpoint SHA-256 values in the JSON are those recorded by the previously completed validation-best exporter; this parameter audit reads tensor headers but **does not recompute multi-gigabyte source hashes**. It checks the export manifest points to exactly the selected best source. The auditor counts all stored deployment tensors, including E1's dormant fusion weights, making the E1 package count conservative rather than subtracting modules by reachability.
