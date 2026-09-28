# Generic C++ Package Runtime v1 on DGX Spark

Date: 2026-09-03  
Scope: one DGX Spark, one real Target-routed MoE layer  
Result: complete with an owner-approved R5 relative-gate amendment; Runtime
Activation, synchronous reference, `io_uring`, recovery, and absolute latency pass

## What this milestone replaces

The earlier layer probe manually received two owner pack paths and inferred
ownership with an Expert-ID threshold. The v1 Runtime now receives one machine-
local [Activation Manifest](../activation-manifest.md). During activation it:

1. validates Execution Package schema/identity and Local Binding receipts;
2. derives every `Expert Key -> file/range/page` entry from package indexes;
3. validates one package-owned Kernel Descriptor through the registered Plugin;
4. opens each pack once and retains its descriptor;
5. allocates and maps a fixed Expert Arena, Page Table, workspaces, completion
   records, and bounded Demand contexts; and
6. creates either the synchronous `O_DIRECT` reference Adapter or the optimized
   fixed-file/fixed-buffer `io_uring` Adapter.

The request path receives only a Demand Set. It canonicalizes duplicate keys,
coalesces concurrent loading pages, submits all cold reads before waiting, publishes
only matching generations, and returns one RAII Expert Lease Set. It does not parse
JSON, open paths, allocate heap memory, reconstruct tensors, or copy Expert weights
H2D.

## Final package contract

There is only one public Execution Package contract: schema v1. Development-time
package directories with other suffixes were A/B experiments, not released schema
versions. The final v1 fields distinguish:

- `kernel_id`;
- `kernel_plugin_abi`;
- `quantization_id`; and
- optional physical-only `pack_gap_bytes`.

The accepted package set contains 288 layer-3 Experts across two opaque owners.
Each fixed Arena slot is 25,174,016 bytes; one Top-8 Demand reads 201,392,128 bytes.
Exact identities are in
[`package-runtime-v1-contracts.json`](../../reports/package-runtime-v1-contracts.json).
Independent full-pack/block/view verification results are
[`owner-a`](../../reports/package-runtime-v1-owner-a-verification.json) and
[`owner-b`](../../reports/package-runtime-v1-owner-b-verification.json).

## Why Activation prewarms eight blocks

Repeated first-batch experiments exposed two distinct states on the Spark NVMe/UMA
path. Without I/O preconditioning, the real fixed Top-8 often took about 23 ms even
though a randomized no-replacement sweep ran near 14 ms. A deterministic startup
Fault of eight catalog-ordered blocks moved the subsequent, still-all-cold real
Top-8 into the stable fast state.

`io.prewarm_blocks=8` is therefore explicit and separately metered. It costs about
23 ms once during Runtime Activation and occupies the initial eight Arena slots.
The Target Router remains authoritative; the measured real Demand still performs
eight filesystem reads and evicts the prewarm set. This optimization is suitable
for a long-lived personal Runtime where restart time is not part of per-request
latency. It does **not** mean startup plus first Demand costs only 13.8 ms.

The option defaults to zero in generic manifests. Setting it to eight is an
evidence-backed Spark deployment choice, not a model-family constant.

## Real Target Top-8 result

The Target Router selected:

```text
[108, 111, 53, 239, 94, 46, 169, 75]
```

One hundred twenty paired trials across two independent 60-pair runs alternated which complete
layer process ran first. Both engines used the same v1 packages, exact route,
8-block Activation prewarm, mapped Arena, Resident Router/shared Expert fixture,
CUDA context, pinned resident memory, and CUDA Kernel Plugin. This is the
acceptance environment rather than an isolated file-reader microbenchmark.

| Engine | Demand reads | Top-8 p50 | Top-8 p95 | Warm layer p50 |
|---|---:|---:|---:|---:|
| synchronous `O_DIRECT` | 8 | 16.7910 ms | 18.5717 ms | 1.7206 ms |
| `io_uring` fixed file/buffer | 8 | 13.8707 ms | 14.3078 ms | 1.7208 ms |

The final same-binary p50 reduction is **17.39%**. The 13.871 ms absolute result is
well below 22 ms, but the preregistered relative gate requires at least 20%, so R5
does **not** pass that original criterion. On 2026-09-03 the project owner explicitly
accepted the measured 17.39% after the storage-ceiling attribution below, closing
R5 by an acceptance amendment rather than by rounding the result. Every
cold/warm/resident comparison remains bitwise equal. Raw
paired samples are in
[`package-runtime-v1-real-top8-paired.json`](../../reports/package-runtime-v1-real-top8-paired.json).
Separate activation/warm distributions are in
[`package-runtime-v1-real-top8.json`](../../reports/package-runtime-v1-real-top8.json)
and the synchronous counterpart is
[`package-runtime-v1-sync-prewarmed-top8.json`](../../reports/package-runtime-v1-sync-prewarmed-top8.json).

An additional Runtime-only 60-pair diagnostic deliberately omits the Resident
Router/shared Expert fixture and fresh process state. Under that different memory
condition, synchronous p50 improves to 16.3734 ms while `io_uring` remains near its
media ceiling at 13.8073 ms, a 15.67% reduction. This does not replace the real
layer acceptance result, but is retained in
[`package-runtime-v1-runtime-only-paired.json`](../../reports/package-runtime-v1-runtime-only-paired.json)
so the narrower adapter-only result is not hidden.

The two independently summarized 60-pair batches produced 18.37% and 16.66%
reductions. Earlier
development runs crossed 20% only when the synchronous path happened to enter a
slower device state. The final report stops at the predeclared 120 pairs rather
than extending until a favorable sample appears. The result is therefore an
honest hardware/measurement boundary, not a claim rounded up to 20%.

## Whole-layer closure

The unprofiled acceptance path performs:

```text
Target Router
  -> PackageRuntime.acquire(real Top-8)
  -> eight Kernel Plugin launches + weighted accumulation
  -> resident shared Expert
  -> warm re-acquire with zero reads
  -> full-device resident reference
```

The tracked representative run reports eight cold reads, zero warm reads, zero
Fault-path weight H2D calls, and zero cold/warm or resident/fault difference in
[`package-runtime-v1-layer.json`](../../reports/package-runtime-v1-layer.json).

## Queue-depth and full-catalog checks

A seeded no-replacement permutation touched all 288 Experts exactly once per
engine in 36 Top-8 sets. It is a direct-I/O cold-like test, not a claim that the
NVMe controller cache was flushed. QD8 was retained because it is the smallest
depth and remains within 3% of every measured alternative:

| Queue depth | `io_uring` p50 | `io_uring` p95 |
|---:|---:|---:|
| 8 | 13.7197 ms | 13.8565 ms |
| 16 | 13.7769 ms | 13.9641 ms |
| 32 | 13.8106 ms | 13.9275 ms |

Evidence:

- [`QD8/full sweep`](../../reports/package-runtime-v1-cold-sweep.json)
- [`QD16`](../../reports/package-runtime-v1-qd16.json)
- [`QD32`](../../reports/package-runtime-v1-qd32.json)

## Trace and syscall evidence

Nsight separates the activation prewarm, real Expert Fault, Page Table publication,
Target Router, cold Expert kernels, warm layer, and resident reference. In the
representative trace:

- Activation I/O prewarm: 23.159 ms;
- real `expert_fault_batch`: 13.755 ms;
- real Page Table publication: about 0.584 microseconds;
- eight cold Expert CUDA ranges: 1.593 ms total;
- warm layer: 1.761 ms;
- resident reference: 1.698 ms.

The redacted summary is
[`package-runtime-v1-nsys-stats.txt`](../../reports/package-runtime-v1-nsys-stats.txt).
The raw `.nsys-rep` remains machine-local because Nsight embeds hostnames,
environment variables, SSH addresses, and absolute command paths.

`strace` confirms one 8-SQE submit for Activation and another for the real Demand.
In each batch two completions were already visible before blocking, so one wait
requested the remaining six. Both package descriptors and the complete
201,392,128-byte Arena are registered once. After ring setup there are zero
`openat` and zero `pread64` calls. The redacted counter record is
[`package-runtime-v1-syscalls.json`](../../reports/package-runtime-v1-syscalls.json).

## Correctness, failure, and resource evidence

The interface suite covers:

- duplicate/unsorted Demand keys and caller-order restoration;
- mixed hit/miss and all-hit/all-miss paths;
- same-key concurrent Fault coalescing into one physical read;
- simultaneous disjoint Demand callers;
- pinned-Arena exhaustion and device Page Table invalidation on eviction;
- negative/short completion, injected partial-batch exception, stale generation,
  same-inode mutation, and shutdown during I/O;
- prefetch refusing to evict demand-ready state;
- rename while active and restart/rebind after relocating an intact package;
- 10,000 synchronous fault/eviction cycles with heap allocation forbidden;
- 1,000 real-ring batches / 3,030 fixed reads after warm-up; and
- a second synthetic package with another Kernel/quantization ID, operand role,
  slot size, pack offset, and owner name.

Release stress has zero post-warm-up RSS-page growth. ASan, UBSan, and LSan pass;
the pure CPU Arena also passes local Clang TSan. GCC TSan on the Spark host itself
cannot start because that aarch64 runtime reports an unexpected memory mapping.
Machine-readable stress evidence is in
[`package-runtime-v1-stress.json`](../../reports/package-runtime-v1-stress.json)
and [`package-runtime-v1-asan.json`](../../reports/package-runtime-v1-asan.json).

## Rejected optimizations

The following were measured and removed or left non-default:

- `IORING_SETUP_IOPOLL`: ext4 returned `EOPNOTSUPP`;
- forced `IOSQE_ASYNC`: lower CPU, worse latency;
- SQPOLL: much lower CPU, worse p50/p95;
- one fixed buffer per slot: no latency gain and higher CPU;
- QD16/QD32: no material p50 gain over QD8;
- hashed SQE order, file-aware round-robin SQE order, and 4+4 waves: no meaningful
  gain; the predeclared 24-set file-aware diagnostic produced 13.811 ms p50;
- 4 MiB sub-request segmentation (56 SQEs per Top-8): no latency gain and more
  completion/state complexity;
- `RWF_HIPRI`: rejected by the ext4 direct-I/O path for these package reads;
- `IORING_SETUP_COOP_TASKRUN` / `TASKRUN_FLAG`: no I/O latency improvement;
- combining submission and completion wait into the first `io_uring_enter` did not
  remove the media-dominated stall (13.865 ms p50 over a fixed 24-set diagnostic);
- userspace CQ busy-polling returned 13.834 ms p50 while increasing request-thread
  CPU p50 to 12.358 ms;
- replacing `posix_memalign + cudaHostRegisterMapped` with `cudaHostAllocMapped`
  returned 13.847 ms p50 and did not improve the Runtime path;
- `MADV_HUGEPAGE` for the registered Arena: no read improvement and slower
  activation/test setup;
- striped ownership, eight physical pack shards, and 4 KiB inter-block gaps: no
  repeatable real-route improvement;
- per-file threaded `pread` and multiple rings: first-batch behavior was worse than
  the single optimized ring.

These negative results matter: the retained Runtime is smaller than the explored
implementation, and future work should not repeat them without new hardware facts.

## Storage-ceiling attribution

The Spark has one physical NVMe device. Both 3.625 GB owner packs are ext4 files
with only three extents each, so pack fragmentation is not the missing 2.61
percentage points. The real route reads six blocks from one pack and two from the
other, sustaining 14.519 GB/s at 13.871 ms.

A predeclared 30-pair diagnostic then replaced only the Demand keys with eight
physically adjacent, all-cold blocks from one pack. Read count, submitted bytes,
registration, Arena, engine, and disjoint eight-block Activation prewarm remained
the same. This deliberately favorable layout reached 13.551 ms (14.862 GB/s), but
the accepted synchronous p50 requires at most 13.433 ms (14.993 GB/s) to claim a
20% reduction. It is a lower-bound diagnostic, not a substitute Target route.

CPU affinity was also rejected as a gate mechanism: pinning to a lower-frequency
core raised the apparent reduction to 19.61% by slowing synchronous `pread`, while
the ring remained at 13.810 ms. That violates the comparison's intent. The complete
machine-readable attribution is
[`package-runtime-v1-storage-ceiling.json`](../../reports/package-runtime-v1-storage-ceiling.json).

Under the frozen one-device, eight-read, 201,392,128-byte workload, no remaining
Runtime-only optimization has demonstrated a route to the relative gate. Closing
R5 therefore required an explicit scope decision. On 2026-09-03 the owner selected
accepting the current result; storage/media and workload changes remain future,
separately measured optimizations rather than retroactive changes to this result.

## Final implementation review

The final pass reviewed the complete Runtime seam rather than only the benchmark.
It found and fixed six material issues before closure:

- unsafe `SINGLE_ISSUER`/deferred-task ring flags when callers change threads;
- a borrowed `KernelPluginV1` object that could outlive its registration scope;
- one shared workspace per Demand that could alias concurrent CUDA launches;
- incomplete v1 range/aggregate/source/unknown-field validation;
- CQ recovery that could re-consume already-processed completions after a later
  completion failed; and
- a mixed Demand miss that could evict a later hit before that hit was pinned.

The final failure-path audit made stale, duplicate, excess, and overflow completion
state terminal for that ring; it advances recovery from the exact processed CQ
cursor and drains every already-submitted request before a failed batch can release
or reuse its Arena slots. This prevents a late DMA completion from targeting
storage that has already been reassigned to another Expert generation.

The retained design now owns the registered Plugin descriptor and ID strings,
copies the validated launch entry point, gives every
workspace-using Demand entry separate bounded storage, supports zero-workspace
Plugins, pins all Demand hits/loading reservations before selecting any eviction
victim, and closes package data/padding/gap accounting. File descriptors and ring
registrations are destroyed before the Arena; shared Runtime state keeps resources
alive while an in-flight caller drains; every failed batch releases reservations,
pins, and loading pages. CUDA launches remain asynchronous, so a Lease must outlive
the streams using it—this is explicit API behavior rather than an implicit
device-wide synchronization.

Integer products used for Arena/workspace allocation and byte ranges are checked;
JSON inputs are bounded and schema v1 rejects unknown fields. The generic default
build exposes no model experiment target, and a second synthetic package contract
exercises different owner, offset, role, slot, quantization, and zero-workspace
facts without adding a Runtime branch.

No in-scope correctness or resource-lifetime defect remains in this review. The
known boundaries are explicit: Linux/CUDA only, one local ring serializes physical
I/O batches, callers retain Leases through asynchronous stream completion, and the
milestone is still one real routed layer rather than a full model. The strict 20%
relative criterion remains numerically unmet and is closed only by the documented
owner amendment. The complete machine-readable check matrix is
[`package-runtime-v1-validation.json`](../../reports/package-runtime-v1-validation.json).

## Reproduction shape

```bash
mirage validate-activation \
  --manifest /path/to/activation.json \
  --output /path/to/activation-validation.json

CUDACXX=/usr/local/cuda/bin/nvcc cmake \
  -S runtime -B /tmp/mirage-runtime \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-runtime -j
ctest --test-dir /tmp/mirage-runtime --output-on-failure

/tmp/mirage-runtime/mirage_experiment_glm5_routed_layer \
  /path/to/activation.json \
  /path/to/router.bin \
  /path/to/shared-expert.pack
```

The CMake dependency is a pinned nlohmann/json v3.12.0 release tarball with a
declared SHA-256. On machines with a local dependency mirror, standard CMake
`FETCHCONTENT_SOURCE_DIR_NLOHMANN_JSON` avoids network access.

## Accepted boundary and remaining scope

Correctness, bounded resources, warm behavior, and absolute latency are closed, but
the same-binary relative result is 17.39% rather than the original 20%. The owner
accepted that measured boundary on 2026-09-03; the raw gate remains false. This
milestone proves only one exact routed layer, not a complete 42-layer model or
serving endpoint. Tensor Core kernel work, full Resident Core scheduling, prefill,
dual-node transport, another Model Adapter, predictive prefetch, and alternate
storage paths remain separate future goals.
