# Full-resident control: host-visible memory policy

2026-09-12. Previous turn is progress: independent-Block grouped decode is
numerically checked and improves31.03→37.57tok/s across three pairs. Preserve
all binaries/Package/evidence. This slice investigates a remaining major data
path difference, not old753B cache/network/SHA micro-optimization.

## Evidence and bounded question

Resident Pack uses `ExecutionPlatform::allocate(host_mapped)` and production
CudaApi uses `cudaHostAllocMapped`. Expert Arena already uses
`posix_memalign+cudaHostRegisterMapped`; it is **not** the same allocation path.
Activation/workspace/KV use cudaMalloc. No claim that either is slower merely
because of its name or that CUDA/UMA means identical cache policy.

NVIDIA's [Tegra memory selection guide](https://docs.nvidia.com/cuda/cuda-for-tegra-appnote/index.html#memory-selection)
distinguishes GPU caching for pinned allocations and host registrations; the
latter depends on full coherency and NUMA locality. This is a reason to test,
not a measured GB10 result or permission to assume all Tegra behavior applies.
[Spark's CUDA porting guide](https://docs.nvidia.com/dgx/dgx-spark-porting-guide/porting/cuda.html)
also warns that cudaMalloc memory cannot simply be CPU/PCIe-dereferenced.

## Fixed implementation Interface / tests

Keep Package/Plan/KernelPlugin v1 and Generic ModelRuntime unchanged. Extend the
existing CUDA backend factory with an explicit `HostMemoryPolicy`:
`pinned` (default, retained semantics) or `registered` (opt-in). Only CudaApi's
host allocation/release methods vary; device allocation, GPU arithmetic and
stream/event behavior do not. This is a generic memory backend policy, never a
model/dtype branch. Main exclusively owns factory headers/production/CMake and
the private control executable integration.

Registered mode requires actual CUDA HostRegister support, uses page-aligned
and page-rounded POSIX memory + cudaHostRegisterMapped, obtains its device alias
with the existing CUDA call, and unregisters before free. Reject overflow,
unsupported policy/device, allocation/register/unregister failures. No fallback
and no policy mutation within an activation. Both aliases must retain the
existing coherence/lifetime contract. No allocate/register during forward.

The agreed test seams remain the existing CudaApi/ExecutionPlatform and full
ModelRuntime entry; test CUDA at its external SDK boundary, not by mocking
the memory-policy implementation. Preserve default behavior and verify failed
registration cleanup, failed unregistration ownership, distinct aliases,
page alignment/span and resource retirement.

The private Qwen request may select `host_memory_policy` without changing any
model request other than that policy. It affects all platform host-visible
allocations (Resident Pack **and** route buffers), not the already-registered
Expert Arena. Report that scope honestly, along with actual CUDA capabilities;
do not label any gain solely a Resident cache effect without further isolation.

## Acceptance and sequence

1. Host failing test → implementation → Release/SAN and old default tests.
2. Actual supported-device smoke and complete1024-input/256-output/reset through
   the same fully resident Package and grouped binary kernels; compare reference
   IDs, fault/read counters, resource retirement, memory and native errors.
3. If correct, three same-binary interleaved pinned/registered pairs. No other
   GPU work, offload, source checkpoint, precision change, repack or runtime JIT.
4. Separate unprofiled timing from one diagnostic GPU trace. Adopt only if actual
   results justify it; document a negative result and retain baseline otherwise.
5. Full intermediate/route/GPU/UMA and old753B/D0–D6 gates remain open. No public
   default or Package change solely from one sample. No commit/push/730GB Build.

## Actual outcome

Complete generation/reset and three same-binary pairs pass. Decode37.4889→
37.4714tok/s is effectively unchanged; Prefill−8.62% translates to only0.387%
request latency improvement. Keep pinned default and the original preferred
grouped baseline. Do not spend the next turn tuning this minor Prefill effect.
Actual capabilities and test/evidence scope are recorded in
[the report](../../reports/qwen3-fully-resident-control/host-memory.md).

Main/independent review and the complete same-binary data comparison pass.
Final Linux Release and ASan/UBSan/LSan host tests each2/2 pass, including the
real Platform rollback after alias failure. The standalone CUDA module's
missing JSON dependency target was corrected without changing Runtime behavior.
