# Fully resident device Arena control

2026-09-12. Continue the same-model vLLM comparison. No change to numerical
semantics, Package/Plugin v1, ModelRuntime scheduling or grouped kernels.

The real LM-head diagnostic and complete Resident-copy run justify checking
the remaining host-mapped Expert weights. This is an opt-in **fully resident**
activation experiment, not an out-of-core cache implementation or a753B result.

Main owns PackageRuntime, shared headers/CMake, composition and integration.
Use one activation-only Interface on the existing PackageRuntime: copy an
entire already-ready Arena into aligned CUDA device memory under an explicit
additional-allocation bound. Keep the original verified host Arena/FD owner.
The ModelPackageLoader ExpertStoreFactory reserves32GiB before activation;
Resident-copy separately reserves3GiB. No unbudgeted second allocation.

Publish new device addresses only after complete copy/readback comparison.
Reject incomplete cache, prior acquire, active demand/I/O, repeated placement,
shutdown or insufficient budget. Keep Expert keys, generations, slots and
Lease validation unchanged. Device storage belongs to the same RuntimeState
as Leases, and cannot be freed while a Lease exists. Default stays mapped.

## Ordered acceptance / todos

- [x] Real tiny Package -> promotion -> acquire: CUDA device pointer type,
  complete bytes, page-table/Lease address consistency, zero new I/O.
- [x] State/budget rejection, copy failure rollback and resource cleanup.
- [x] Main full diff review; Release, host sanitizer and GPU memcheck at
  the actual PackageRuntime Interface. No Python/vLLM online dependency.
- [x] One complete1024-input/256-output/reset run with fixed reference IDs,
  all6144 Experts ready, no timed Fault/read, byte-verified copies.
- [x] Three interleaved same-binary Resident-only versus Resident+Expert copy
  pairs; tail65+49 to decode; retain all failed and successful evidence.
- [x] Compare to frozen vLLM and profile the remaining gap if still material.
  44.97 vs52.71tok/s; still open parity. See device-residency report. This
  completed controlled experiment does not qualify the entire model numerics.

No full numerical/physical-UMA qualification inferred merely from matching
generated IDs or cgroup counters. No commit/push,730GB rebuild or new branch
of prediction, cache policy or network work.
