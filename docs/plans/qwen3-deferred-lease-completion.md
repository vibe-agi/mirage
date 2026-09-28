# Coalesce Expert completion with following Resident work

2026-09-12. Latest full-model device-weight control is44.97tok/s median,
versus frozen vLLM52.71. One whole decode trace has20.66ms GPU activity union
within23.55ms NVTX span:2.89ms uncovered, not all removable CPU overhead.

Keep the same Package, Plugin kernels, route validation and memory placement.
At the existing ModelRuntime/ExpertStorePort seam, keep one current Lease Set
until the next genuine host dependency: completion before reading the next
Router IDs, or final run completion. Enqueue intervening Resident nodes on the
same stream while those Expert weights remain pinned. Release before another
acquire so demand slots and cache capacity do not increase. A failure still
quiesces first, releases every demand, then poisons the session.

Main owns both Runtime and tests. No new ABI/Plan fields, scheduler, allocation,
model branch or CUDA kernel. Old binaries/source and negative753B evidence stay.

- [x] Test real agreed execution seam with delayed Resident AND Expert work,
  borrowed argument storage, exact output/route order, no heap, no early release.
- [x] Error after Expert enqueue, cancellation, reset and final return retire
  both pending work and Leases; all host Release/SAN and native tests.
- [x] Same full1024/256/reset, zero timed I/O, fixed reference IDs.
- [x] Three interleaved before/after process pairs.
  Keep only useful measured behavior; do not infer speed from fewer barriers.

Result:44.8317→45.1063tok/s, only0.612% median throughput change. This is not
the remaining major gap. The production scheduling candidate was **withdrawn**;
its exact source/binary/pairs are retained. The enhanced delayed-Expert lifetime
tests remain with the original completion schedule. Candidate-specific tail
and trace are intentionally not expanded after this negative priority decision;
the retained device-weight baseline already passed tail/Release/SAN/memcheck.
Next attribute normal vLLM graph execution rather than continuing fence tuning.

Full numerical/route/UMA qualification and old753B parent gates remain open.
