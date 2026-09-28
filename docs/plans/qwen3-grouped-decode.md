# Qwen control: cross-Expert grouped Decode

2026-09-12. The preceding turn is progress: real batched Prefill, complete
generation/reset/tail and three paired timings. Latest human priority remains
the full-resident control, not the superseded753B micro-optimization queue.
Current gap is about96% decode; no new cache/network/hash work is in this slice.

## Fixed Interface / ownership

Use the already user-agreed Execution Package -> Generic ModelRuntime ->
RoutedExpertKernelPluginV1 seam. Public ABI, Package identities, exact Block
bytes, route order, and C1024 Prefill are unchanged. Target remains official
Qwen3-30B-A3B-FP8 revision d206ba732169f29bb77fbf80fc2c4b81d4d30782 for this
fully resident control; it does not replace the ultimate753B/1M target.

The candidate is a Build-selected private Plugin implementation of T1 in the
existing C1024 descriptor. C1 remains the retained serial path; T>1 remains the
qualified batch path. No Runtime model branch or user-facing schema addition.

- Main owns shared/Plugin integration, artifact_contract.hpp, CMake, tests at
  the Plugin seam, plans, complete-model runs, GPU scheduling and final review.
- native owner: only `runtime/backends/qwen3_moe_resident/routed/indirect/`.
  Pinned upstream header overlay + two AOT GEMMs, two small glue kernels, bundle
  embed/receipt, source revision/change list/license. No GPU without Main.
- numeric owner: only `routed/tools/native_probe.cpp` after Main confirms the
  private scratch contract. Reuse its existing input/Oracle; no new framework.

## Candidate mechanics

Original measured DeepGEMM MGroupedContiguous MMA/scheduler/epilogue stay intact.
Decode activation rows are512=8*64: each original route ordinal owns one64-row
padded segment; only its first row is valid. grouped_layout[first]=ordinal,
padding=-1. A/SFA/CD are contiguous512-row workspace; weights never move.

Original B/SFB descriptors presume contiguous E*N/E*packs dimensions, which is
incompatible with independent Expert Blocks. The private candidate kernel
instead accepts one const `__grid_constant__` by-value descriptor package:
`B[8], SFB[8]`, each CUtensorMap128bytes, total2048bytes/alignment128. It selects
the ordinal's descriptors and uses *local* n and scale-k offsets, removing both
old Expert offsets. A/SFA/CD remain three ordinary descriptors. Driver parameter
packing must be checked from the actual compiled entry, not guessed. No device
descriptor upload, new borrowed host lifetime, launch allocation or JIT.

Keep original w13/w2 template shape/tile/stages/rounding (N1536/K2048 and
N2048/K768, M dynamic, BLOCK_M64/N128/K128, stages3, F1). Restrict the copied
header overlay to this admitted grouped family; do not pretend every upstream
GEMM mode supports the new parameters. Native body has only addressing changes.

Private scratch, all complete padded footprints, fits existing45,920,256B:

| Span | Offset | Bytes |
|---|---:|---:|
| A1 FP8[512,2048] | 0 | 1048576 |
| SF1 I32[512,4], column-major | 1048576 | 8192 |
| indices I32[512] | 1056768 | 2048 |
| W13 output BF16[512,1536] | 1058816 | 1572864 |
| A2 FP8[512,768] | 2631680 | 393216 |
| SF2 I32[512,2], column-major | 3024896 | 4096 |
| route output BF16[512,2048] | 3028992 | 2097152 |
| complete footprint |  | 5126144 |

Two helper entries: quantize/replicate the same hidden into eight first rows,
validating current GPU route IDs/weights against held bindings; SwiGLU/quantize
each route's first row with the original BF16 cast and UE8M0 padding arithmetic.
The existing original-order reduction reads route_output[ordinal*64]. Expected
pipeline: quantize -> one grouped w13 -> SwiGLU -> one grouped w2 -> reduce.
No claim that5launches imply5x speed; full decode decides usefulness.

## Acceptance / order

1. Freeze source hash and small overlay; preserve licenses/revision/changes.
   AOT SASS-only, finite resource requirements; reject unknown source/geometry.
2. Original actual eight-Expert Oracle, all unweighted outputs and available
   intermediate bytes; exact guards/read-only/generation/route permutation.
   No new easier precision/reference. Host Release/SAN + actual Driver/memcheck.
3. Same real C1024 Package -> all48layers ->1024input/256output and reset;
   preserve IDs and all6144 resident Experts/zero timed I/O/retirement.
   Diagnose the first differing intermediate if results disagree.
4. At least three baseline/candidate interleaved runs using immutable binaries
   and same Package/request; unprofiled full decode medians, not a microkernel
   percentage. Profile only to explain the measured change.
5. Retain only an actually correct/useful candidate. Complete intermediate/route,
   full GPU/UMA and old753B gates remain separate and cannot be inferred from a
   single Oracle or matching generated IDs. No commit/push or730GB rebuild.

Actual first NVCC attempt rejected the provisional64-byte descriptor alignment:
the installed CUTE/Driver type requires128. No bundle was published. The private
type, host assertion and compiled-parameter check now require128; size remains
2048B. Do not bypass the failure by merely weakening the alignment assertion.

## Completed bounded slice

The candidate now passes the same eight-Expert Oracle (all8 intermediate rows,
all unweighted outputs/final), actual Driver memcheck and real48layer model/reset.
Three interleaved same-Package pairs improve decode31.028→37.571tok/s (+21.09%
throughput, -17.41% latency); all generated IDs equal, zero timed reads/Faults.
CUPTI confirms96 rather than768 Expert GEMMs per complete decode. Main and
independent source/bundle review pass; configure-time admission was hardened and
actual stale-header/incremental-mutation negatives verified without changing
the resulting static library bytes. [Evidence and remaining gates](../../reports/qwen3-fully-resident-control/indirect-decode.md).

The old753B20% latency gate, full intermediate/route qualification and full GPU/
UMA audit remain open. Preserve baseline and candidate binaries for later work.
