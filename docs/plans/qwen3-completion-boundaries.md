# Full-resident Qwen: same-stream completion control

2026-09-12. The host-memory experiment is complete and negative for Decode.
Next investigate the measured CPU/GPU gaps, not minor Prefill tuning. Preserve
the earlier GLM E2a negative result: its I/O-bound753B workload did not benefit.
This is an independent test of the same scheduling concept in the now fully
resident Qwen regime, not a claim that fewer barriers must be faster.

Reuse the existing generic implementation/tests retained in
`reports/glm53-753b-dual-node/d5-engineering-stream/source-changes.patch` after
Main reads the full diff and checks applicability. No new scheduler framework,
model/dtype branch, kernel, prediction, v1 ABI or Package change.

Main exclusively owns ModelRuntime/Loader/shared CMake and integration. The
four candidate files are backed up before applying; existing binaries and
all Packages are immutable. If the three-pair full-model result is not useful,
restore only these four files with source-SHA checks and preserve evidence.

## Fixed Interface / acceptance

- Every node gets activation-time stable host launch/array storage. Borrowed
  arguments live through the next actual stream completion or error quiesce.
  Loader admission must account for these exact additional host payloads before
  any native allocation; no new allocation inside run().
- Consecutive Resident/Router operations share stream order. Completion remains
  before CPU route-ID reads, before releasing routed Leases, and before run()
  returns. Do not rely on caller readback/reset/destruction to finish work.
- Keep failed-launch/record/wait, cancellation, poison/reset and quiesce-before-
  release rules. Preserve real Router IDs, per-token Top-K and original order.
- Reuse delayed-borrow synthetic tests plus Loader budget rejection: first RED
  on retained per-node implementation, then GREEN. Host Release/SAN followed by
  actual same Package,1024-input/256-output/reset and reference output comparison.
- Candidate must preserve6144 ready Experts, zero timed reads/Faults, no runtime
  heap allocation and resource retirement. Check variable T/tail generation too.
- Three same-hardware/Package/kernel/request interleaved baseline/candidate
  process pairs. Separate timing from GPU trace. Retain only measured useful
  behavior, never infer gain by static completion count.

Full intermediate/route/GPU/physical UMA and old753B parent gates remain open.
No commit/push or730GB rebuild. The default host-memory policy remains pinned.
