# Qwen control: real batched Prefill through v1

2026-09-12. Next implementation slice from the measured
[initial diagnosis](../../reports/qwen3-fully-resident-control/initial-diagnostic.md),
not a return to the paused753B micro-optimization queue. The preceding turn made
concrete progress: complete resident model execution and the first large-cost
breakdown. Its raw Packages, references, binaries and runs remain immutable.

## Fixed integration Interface

Main owns shared headers/CMake, Model Plan, generation, GQA, Package integration,
GPU scheduling and final review. Public Package/Plan/Plugin schemas stay v1.
Existing ModelRuntime already accepts run(tokens) and token-major Top-K demand;
do not add model/dtype/phase branches there.

The first native batch capacity is **C=1024**, with actual **1<=T<=C**. This
covers the real1024-token prompt in one forward; shorter/tail chunks use their
true T. Single-token decode must retain its current mathematical path.

- Token input: I64[C]. All intermediate hidden/norm tensors are BF16[C,H].
  QKV[C,5120], Q[C,32,128], K/V[C,4,128], attention[C,4096].
- Residual: BF16[C,H], initialized from embedding at layer0 on every run.
  Per-layer KV remains the admitted BF16[512,4,16,256] physical-NHD layout.
- Router logits BF16[C,128], IDs I32[C,8], weights F32[C,8]; actual bindings are
  token-major T*8, while Runtime leases the unique Demand Set. Duplicate Experts
  across different tokens are valid and must not be rejected/skipped.
- Final norm reads the last valid input/residual row (T-1), output BF16[1,H].
  LM head/greedy remain BF16[1,V] and I64[1]. Intermediate prompt logits are not
  requested; no per-input token head or host readback is needed.
- Position remains ResidentLaunchV1.position: the first token's position.
  QK/RoPE uses position+i. GQA appends exactly T valid rows, sees history+T, and
  enforces bottom-right causal masking. Reset clears the existing session state.
- All weight views and finalized Expert Block bytes stay unchanged. New Plan,
  workspace/capacity descriptors and Package identities are published separately;
  no edits to an old Package while quoting its receipt.
- Workspace capacities are supplied by actual native layouts/measurements.
  No guessed zero, no source parsing/repacking, allocation or JIT in launch.

## Isolated ownership / useful parallel work

1. Basic owner: `runtime/backends/qwen3_moe_resident/basic/` only. Batched
   embedding, row-wise norms, batched BF16 gate, Top8 per token, final-row-only
   final norm. Preserve M1 behavior and the frozen arithmetic.
2. Linear/QK owner: `linear/` and `qk_rope/` only. Capture the necessary normal
   QKV/O prefill specializations; bounded dynamic-row input quantization and
   scale footprints. Reuse original QK cubin with dynamic q_rows/k_rows and a
   bounded position-vector/V-copy helper. Do not regenerate QK arithmetic.
3. Routed owner: `routed/` only. Gather valid token routes per demanded Expert,
   execute each unique Expert once for its rows using existing native grouped
   cubins where supported, scatter to original token/ordinal, then original-order
   FP32 weighted reduction. Directly consume independent Expert Blocks; no
   weight restacking, omitted Experts or per-token fallback disguised as batching.
4. Main: batch-capacity Plan and last-row output graph; token-span generation;
   actual paged causal GQA prefill; metadata-only weight reuse where verifiable;
   integrated build and full-model tests. No competing GPU experiments.

## Acceptance / order

- Compiler and ModelSession seams: T bounds, mixed prefill/decode position,
  prompt consumed once, correct last-token/EOS behavior, reset/cancel/failure.
- Selected CUDA paths: complete padded footprints, causal KV, original route
  ordinal, immutable weights, bounded workspace; numerical comparisons against
  the same pinned providers. Do not replace the reference with easier rounding.
- Preserve the1024-input/256-output M1 baseline. First integrate real batch
  execution, locate the first real error/divergence, then fix it; do not expand
  a standalone test framework instead of running the model.
- Complete all48 layers/6144 Experts, zero timed reads/Faults; independent output,
  Router and numerical checks, Release/sanitizers/device checks proportional to
  changed paths, followed by at least three interleaved performance pairs.
- Separate first diagnostic/greedy agreement from full numeric/performance
  qualification. Report new prefill forward count, TTFT, decode latency and
  memory; never call 1024 repeated run(1) calls a batch.

No arbitrary speed target is used to loosen correctness. Prioritize the measured
Prefill gap; grouped decode, graphs, allocator/cache/network/prediction work stay
later unless they block this path. Do not close old D4/D5/D6 or M4/M5/M6.
No commit/push.

## Actual integration progress (2026-09-12)

- Complete C1024 Plan/Package and span generation are implemented through the
  existing seams. QKV/O1024, routed65/1024, Basic17/1024/1 and causal GQA at four
  extents match the fixed providers bit-for-bit. QK1024/3/1 guard/V/position and
  replay checks pass; that check does not claim an independent QK numeric Oracle.
- Old C1 Package, binary, Bindings and receipts are unchanged. Independently
  copied final bytes31,428,448,256B (no repack), new root
  `49bcf3a7d69333b14cfb7b963f9071bce25d1e0fe4ccc6cc5b81606b4bda7759`,
  Plan`03754f8b00aea8ebed116263a91c84dce740cd8ff8ae1c7d12e4cb2833d052eb`.
- First complete run and reset: exactly one1024-token Prefill and255decode
  forwards each, identical256 generated IDs versus C1/reference, all6144 Experts
  resident; no timed weight Faults/reads, no leaked ExecutionPlatform resources.
  Warm TTFT0.331573s, decode30.8496tok/s, request8.597584s. This is a diagnostic,
  not yet the three-pair score or complete intermediate/route qualification.
- Main independent selected host Release/SAN tests and generation boundary
  regression pass (LSan disabled explicitly on macOS). Actual Linux Release
  build and the first full GPU run exit0/non-OOM. Three interleaved diagnostic
  pairs now complete: median TTFT0.332/0.186s, decode30.99/52.71tok/s (Mirage/vLLM),
  all output IDs equal. Selected device memcheck (QKV/O1024, routed65, QK1024/3)
  has zero errors/leaks. Full15*65+49-token chunking and256outputs/reset also
  preserve reference IDs and zero timed reads/Faults. This is not complete-model
  memcheck or Basic/GQA-specific device sanitization. No grouped-decode rewrite started.
- Main review tightened the offline proof reader to require exact positive
  extents, nine distinct Basic cases and complete geometry/output checks. The
  same retained actual proofs pass. The original specializer used for the first
  Package is retained separately; the old Package/receipt is not rewritten or
  relabeled as produced by the later source.
