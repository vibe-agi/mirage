# GLM5Next Adapter: exact Router and routed-layer pilot

Date: 2026-09-03  
Status: model-Adapter experiment, not Runtime core

This experiment validates the generic Runtime seams with GLM-5.3-Flash. All model
constants and kernels live under `runtime/experiments/glm5_next` and are disabled in
the default build. The Runtime itself resolves immutable kernel IDs through
`KernelPluginV1`.

## Automatically detected Router contract

The Model Adapter inspected the checkpoint and emitted:

```text
storage       BF16 [288, 4096]
compute       FP32
accumulation  FP32
scoring       sigmoid + FP32 correction bias
selection     Top-8, renormalize, routed scale 2.5
```

The resident Router image is 2,363,392 bytes including alignment. It preserves the
2,359,296-byte BF16 checkpoint weight instead of assuming all Routers are FP32.

For a deterministic hidden vector, the self-written SM121 Router produced exactly
the same Top-8 IDs as a scalar resident reference:

```text
[108, 111, 53, 239, 94, 46, 169, 75]
```

Maximum logit error was `2.02656e-6`, maximum score error was `5.36442e-7`, and
Router kernel median was 9.328 µs. Six selected Experts belong to owner 0 and two to
owner 1.

## Routed Top-8 execution

Both owner partitions were present locally for this single-node correctness pilot.
The Runtime allocated exactly eight 25,174,016-byte Arena slots, faulted the real
Router-selected blocks through owner-local file offsets, executed the CUDA Expert
kernel, and retained the blocks for a second warm pass.

| Metric | Result |
|---|---:|
| Cold Expert filesystem reads | 8 |
| Router/Expert activation prewarm | 0.294 / 0.199 ms |
| Target Router after prewarm | 0.010 ms |
| Cold routed-Expert read/materialize time | 27.424 / 27.432 ms |
| Cold complete MoE CUDA time | 1.749 ms |
| Cold exposed total | 29.181 ms |
| Warm complete MoE CUDA time | 1.703 ms |
| Full-resident complete MoE CUDA time | 1.627 ms |
| Warm filesystem reads | 0 |
| Fixed Arena bytes | 201,392,128 |
| Fault-path weight H2D copies | 0 |
| Full-resident reference setup | 2 copies / 226,566,144 bytes |
| Scalar W8A8 reference normalized RMSE | `8.7205e-6` |
| Reference cosine similarity | `1.0` |
| Cold/warm maximum difference | `0` |
| Full-resident/Fault maximum difference | `0` |

This proves that the generic Fault/Arena/Page-Table shape can execute a real route
spanning multiple owners. The Adapter now implements the checkpoint's dynamic W8A8
activation contract. Its 128-element quantizer produced exactly the same 4,096 FP8
bytes and 32 FP32 scales as vLLM's independent helper. The same kernel produced
bitwise-identical routed output from mapped Fault blocks and an ordinary
device-resident copy.

The 25,174,016-byte shared Expert is compiled through the same operand ABI but held
outside the evictable Arena as Resident Core state. It is included in the scalar,
cold, warm, and full-device-resident outputs. The two routed-owner files are
colocated in this pilot; network transport is deliberately outside the active
single-node goal.

Before execution, the package-shaped descriptor was resolved through the generic
Kernel Registry as
`glm5-next-fp8-block128-swiglu-w8a8-pilot-v1`; the Plugin validated target SM,
quantization ID, slot/workspace size, operand count, offsets, and dtypes. Runtime
core contains none of those GLM constants.

## Nsight timeline

The checked-in Nsight Systems trace labels the production-shaped path independently
from the slow scalar validation:

- `target_router`: 14.800 µs in the profiled run after explicit prewarm;
- eight `blockstore_direct_read` ranges: 2.326 ms median, 18.700 ms total;
- eight `page_table_publish` ranges: 0.360 µs median;
- eight `cold_expert_execute` ranges: 196.136 µs median;
- complete warm layer: 1.762 ms;
- complete device-resident reference layer: 1.647 ms.

Nsight recorded three H2D copies: 0.016 MB input plus the explicitly labelled
201.392 MB routed and 25.174 MB shared setup for the full-resident validation path.
There is no weight memcpy inside any Expert Fault. The scalar CPU reference is a
separate `scalar_reference_validation` range and is excluded from latency claims.

Evidence:

- [final package contracts](../../reports/glm53-final-package-contracts.json)
- [Router image descriptor](../../reports/glm53-router-image-index.json)
- [Router parity](../../reports/glm53-router-probe.json)
- [routed-layer parity](../../reports/glm53-routed-layer-pilot.json)
- [vLLM quantizer conformance](../../reports/glm53-w8a8-vllm-quant-conformance.json)
- [shared Expert package verification](../../reports/glm53-shared-expert-verification.json)
- [Nsight summary](../../reports/glm53-full-layer-nsys-stats.txt)

The raw Nsight trace remains machine-local because the format embeds hostnames,
environment variables, SSH addresses, and absolute command paths.
