# NVFP4 routed correctness follow-up — 2026-10-08

Both Sparks pass the complete routed-expert synthetic regression after seven integration corrections. This qualifies the tested scalar/prefill integration, not an NVFP4 model service or a performance improvement.

The previous FFN gate covered descriptors and projection primitives, leaving the full expert path untested. A new nonzero, full-sized fixture failed on the unchanged implementation: owner output was `0` instead of `0.00134277344`. Its W2 weights deliberately contribute only through the second half of the logical intermediate dimension.

## Corrections

- Use all 2304 logical W2 inputs; the packed width of 1152 is a storage extent. Apply route weight inside SwiGLU before W2 activation quantization, matching the admitted prefill contract.
- Preserve NaN/Inf failure through activation clipping and reject nonfinite prefill partials before publishing them.
- Gather prefill source rows on the device, accumulate scalar routes in the same expert-ID order as prefill, and wait for side-stream combine before reusing output-ring slots.

The new path keeps separate source calibration scalars and fixed caller-owned workspace. No source-weight conversion, hot-path device allocation or changed legacy numerical contract was introduced. Independent review accepted all seven fixes. Its additional ring-fixture finding was corrected and both hosts reran successfully.

## Bounded actual GPU checks

| Check | spark-2a59 | spark-33bb |
| --- | --- | --- |
| Corrected NVFP4 FFN/projection regression | PASS, 1.075 s | PASS, 1.075 s |
| Legacy FP4 GEMV + default 2K prefill + host planner/backend checks | PASS, 12.600 s | PASS, 12.593 s |
| Maximum sampled temperature across final checks | 56 C | 59 C |
| Observed SM clock | 2405 MHz | 2405 MHz |
| Thermal slowdown observed | No | No |

The NVFP4 test uses actual owner-subset launch and prefill route/expert/partial/finish calls. Exact-byte comparisons cover distinct source rows, non-unit weights, order-sensitive three-expert accumulation, opposite expert arrival orders, repeated execution, and 1025 rows wrapping a 1024-pair output ring. The wrapped row differs from the overwritten row, verified explicitly. NaN/Inf input must fail without exposing a partial. Existing native projection M=1/16/17/513/4096 cases remain included; assertions are enabled with `-UNDEBUG`.

Legacy default prefill compared 977,356,007 values per host with zero mismatches. An earlier controller-selected `--rows=32` attempt exceeded the test's supported workspace geometry and failed; the raw failed result is preserved alongside the corrected default invocation.

Builds used CUDA 13.0, SM121a and CUTLASS `0b55a2f691d69981583568fd9eb69687b1f0de8a`. Tests ran with finite time/temperature/memory guards; children stopped, with no guard-triggered shutdown. The native projection static libraries are byte-identical across hosts (SHA-256 `1f62045d977223f99a1e87d120b8b1755f7d63f4e8961b5e86b9a1658b5b95b8`). The incremental test executables have different hashes between the inherited host build trees. Reproducible release artifacts remain a separate build gate.

[Machine-readable results](2026-10-08-v41-nvfp4-routed-correctness.metrics.json) contain source-file hashes, pass/fail receipts, log output and sampled telemetry summaries. The test runner's elapsed seconds include setup and teardown and are not tok/s or a model benchmark.

## Remaining qualification

The authenticated full NVFP4 model has not been acquired or served. Resident-stage production, overlay application, four-bank real allocation, same-target model/TP2 exactness, quality and Claude Code tests, and paired performance measurement remain pending. CPU 1M capacity and synthetic correctness do not establish filled-1M operation, eight-way throughput or long-run stability. Services remain stopped as requested.
