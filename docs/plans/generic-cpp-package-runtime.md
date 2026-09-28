# Generic C++ Package Runtime and concurrent Expert Fault plan

Status: complete with owner-approved R5 amendment (`01a00576-beb4-74a0-9eb8-aa4988f4d909`)  
Date: 2026-09-03  
Predecessor: [Direct-disk Exact EVM](direct-disk-exact-evm.md) (complete)  
Scope: one DGX Spark, one real routed layer, generic Runtime, no predictor

## Outcome

Replace the current experiment-only wiring with a production-shaped C++ Runtime
Activation. Given an Activation Manifest, the Runtime must:

1. validate compatible Execution Package indexes and Local Bindings;
2. derive every `Expert Key -> owner/file/offset/kernel descriptor` mapping from
   package data rather than model constants;
3. open and register package files and allocate all bounded memory before inference;
4. resolve a Target Router Demand Set through warm hits and concurrent cold Expert
   Faults;
5. return one RAII Expert Lease Set only after every demanded Expert is executable;
6. execute the existing Kernel Plugin with bitwise-identical routed output; and
7. leave no Python, JSON parsing, path lookup, file open, tensor reconstruction,
   allocation, or weight H2D copy on the request/Fault path.

The measured optimization target is to reduce the current real Top-8 direct-read
median from about 27.4 ms toward the measured 17--20 ms media limit. The hard gate
is both a same-workload improvement of at least 20% and a Top-8 direct-read p50 no
greater than 22 ms. Results must report p95 and raw distributions rather than only
the best run.

### Owner-approved acceptance amendment

On 2026-09-03, after the frozen 120-pair result and storage-ceiling attribution
were complete, the project owner explicitly selected option 1: accept the measured
17.39% same-workload reduction as this milestone's relative result. The original
20% criterion remains recorded and is not reported as passed. The absolute 22 ms
gate, correctness gates, bounded-resource gates, and all other R0--R6 requirements
remain unchanged. This amendment closes R5 by an explicit acceptance decision,
not by rounding, slowing the reference, changing the workload, or adding samples.

## Scope and non-goals

Included:

- routed-Expert Execution Packages and their Local Bindings;
- arbitrary owner names and any number of locally bound owner packs;
- a generic in-memory Expert catalog and Package Kernel Descriptors;
- synchronous direct I/O as the reference Adapter;
- Linux `io_uring` direct I/O using registered files and, where the Spark kernel
  permits it, registered Arena buffers;
- batched/deduplicated/coalesced demand acquisition;
- cancellation, short-read, stale-generation, and shutdown recovery;
- the current GLM-5.3-Flash layer only as an Adapter/Plugin acceptance fixture.

Explicitly deferred:

- a Tensor Core rewrite of the W8A8 CUDA kernel;
- the 42-layer Resident Core and end-to-end decode/prefill;
- remote Expert Owners and dual-node transport;
- Predictor-driven prefetch;
- vLLM/Anthropic serving integration;
- commit or push unless separately requested.

## Deep module and interface

The external seam is one `PackageRuntime` module. Callers learn package activation,
demand acquisition, optional explicit prefetch, and snapshots; they do not learn
file descriptors, `io_uring`, offsets, slots, completion queues, or owner layout.

```cpp
class PackageRuntime {
 public:
  static std::unique_ptr<PackageRuntime> activate(
      const std::filesystem::path& activation_manifest,
      KernelRegistry& kernels);

  ExpertLeaseSet acquire(std::span<const ExpertKey> demand);
  PrefetchReceipt prefetch(std::span<const ExpertKey> hints);
  RuntimeSnapshot snapshot() const;
  void shutdown();
};

class ExpertLeaseSet {
 public:
  void launch(std::size_t demand_index, const void* input, void* output,
              std::size_t tokens, void* stream) const;
};
```

Interface contract:

- `activate` is the only path-aware operation. It validates all schemas,
  compatibility, identities, bindings, Kernel Plugins, ranges, budgets, and Linux
  capabilities; retains descriptors; creates the page catalog; preallocates Arena
  and I/O resources; and then becomes immutable.
- `acquire` accepts unsorted and duplicate Expert Keys, canonicalizes them into a
  Demand Set, coalesces concurrent Faults for the same key, and either returns a
  complete RAII Expert Lease Set or throws a typed error with no leaked pin,
  `loading` page, or reusable-slot violation.
- All cold reads for one Demand Set are submitted before waiting for completions.
  A completion may publish only the exact ticket generation it owns.
- `prefetch` is best effort, never makes an Expert authoritative, never evicts a
  pinned/demand page, and reports accepted/rejected/coalesced keys.
- Destruction drains or cancels in-flight work before closing descriptors or Arena
  storage.
- `snapshot` contains counters and timings only; it cannot mutate Runtime state.

`PackageRuntime` may have private seams for package parsing and I/O. Two real I/O
Adapters justify the internal seam:

```text
PackageRuntime
  +-- PackageCatalog / Local Binding validation (activation only)
  +-- ExpertArena + device Page Table
  +-- DirectPreadEngine       reference/fallback
  `-- IoUringDirectEngine     optimized Linux path
```

No I/O Adapter type appears in the public acquisition result. Tests exercise
observable behavior through `PackageRuntime`; Adapter-specific tests are retained
only for Linux capability and completion semantics.

## Required artifacts

The implementation is expected to add or graduate these model-independent files;
exact private filenames may change if the resulting interface becomes smaller:

```text
runtime/include/mirage/package_runtime.hpp
runtime/src/package_runtime.cpp
runtime/src/package_catalog.cpp
runtime/src/local_binding.cpp
runtime/src/direct_pread_engine.cpp
runtime/src/io_uring_direct_engine.cpp
runtime/tests/package_runtime_test.cpp
runtime/tests/package_activation_test.cpp
runtime/tests/io_uring_direct_engine_test.cpp
```

The Offline Compiler/CLI must emit an Activation Manifest fixture that references
package identities and Local Binding receipts. C++ must consume existing generic
package facts; it must not infer model dimensions or owner partitions.

## Baseline and measurement protocol

The frozen real acceptance fixture is the already compiled layer-3 package set:

- two 144-Expert owner packs;
- one fixed 25,174,016-byte Expert Block per slot;
- Target Router Top-8 `[108, 111, 53, 239, 94, 46, 169, 75]`;
- owners derived from the two package indexes, never from `expert_id < 144`;
- current direct-read time: 27.4241 ms for 201,392,128 useful bytes;
- current cold complete MoE: 29.1805 ms;
- current warm complete MoE: 1.70339 ms;
- fault/resident output maximum difference: 0.

Evidence sources:

- `reports/glm53-routed-layer-pilot.json`;
- the machine-local raw Nsight trace summarized by
  `reports/glm53-full-layer-nsys-stats.txt`;
- `reports/glm53-final-package-contracts.json`.

Performance comparison rules:

1. Build synchronous and `io_uring` engines from the same revision and flags.
2. Use identical randomized Demand Set sequences across all 288 Experts for the
   queue-depth sweep. For the hard Target-route gate, alternate complete layer
   processes so both engines see the same Resident Router/shared Expert, CUDA
   context, pinned-memory, and startup conditions.
3. Use `O_DIRECT`; do not describe it as physical-cold because NVMe controller
   cache cannot be flushed reliably.
4. Record at least 30 Top-8 sets per engine after an explicitly reported warm-up.
5. Report per-block submit-to-complete, whole-set readable, publish, exposed stall,
   CPU time, useful/submitted bytes, queue depth, syscall counts, p50/p95/max, and
   every raw sample in machine-readable JSON.
6. Profile one representative cold, warm, and resident path with NVTX/Nsight.
7. Never compare a scalar validation kernel against an optimized Runtime path as a
   performance result.

## Acceptance gates

### R0 -- Freeze contract and reproduce baseline

- [x] Write an Activation Manifest schema with explicit package/index/binding paths,
      expected Package Identities, local owner role, Arena slots, I/O mode, queue
      depth, bounded concurrent Demand slots, and integrity mode.
- [x] Confirm the schema can represent both current owner packages without ordinal
      assumptions and rejects duplicate Expert Keys.
- [x] Probe the Spark kernel for `io_uring`, `O_DIRECT`, fixed-file registration,
      registered-buffer support for the chosen UMA Arena allocation, and required
      memlock limits without changing host configuration.
- [x] Re-run the synchronous real Top-8 baseline from a clean build and save JSON.
- [x] Record the exact compiler, CUDA, kernel, filesystem, NVMe, and mount facts.

Gate evidence:

```bash
cmake -S runtime -B /tmp/mirage-runtime-baseline \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-runtime-baseline -j
ctest --test-dir /tmp/mirage-runtime-baseline --output-on-failure
```

R0 stops if fixed files or direct I/O are unavailable. Registered-buffer failure is
not fatal: the plan must then measure unregistered `io_uring` directly into the
same UMA Arena and document the kernel constraint rather than introduce a weight
staging/H2D path.

Evidence: [R0 experiment](../experiments/package-runtime-r0.md),
[`capabilities`](../../reports/package-runtime-r0-capabilities.json),
[`activation`](../../reports/package-runtime-r0-activation.json), and
[`baseline`](../../reports/package-runtime-r0-baseline.json).

### R1 -- Package catalog and Runtime Activation

- [x] Implement a bounded parser using a pinned, reviewed parser dependency; do not
      hand-roll general JSON parsing.
- [x] Validate schema version, Package Identity, index digest, model/revision,
      owner, target SM, kernel ABI/ID, quantization ID, alignment, slot/workspace
      sizes, pack size/digest, block/view ranges, and unique Expert Keys.
- [x] Validate cross-package compatibility and build one deterministic dense page
      catalog sorted by `(layer_id, expert_id)`.
- [x] Resolve and validate each Kernel Plugin once during activation.
- [x] Verify each Local Binding against the accepted index and `fstat`, then retain
      exactly one descriptor per pack for the Runtime lifetime.
- [x] Allocate Arena, device Page Table, workspace, completion storage, and request
      bookkeeping before activation succeeds.
- [x] Fail atomically: any error closes all opened resources and returns no Runtime.
- [x] Prove rename-after-activation still works and stale/replaced bindings fail on
      the next activation.

Required negative fixtures: truncated/oversized integers, path escape, duplicate
keys, overlapping ranges, pack past EOF, wrong owner, incompatible slot sizes,
wrong SM/kernel, stale receipt, and conflicting package identities.

Evidence: [Package Runtime v1](../experiments/package-runtime-v1.md), package
activation fixtures, and full
[`owner-a`](../../reports/package-runtime-v1-owner-a-verification.json) /
[`owner-b`](../../reports/package-runtime-v1-owner-b-verification.json) integrity
verification.

### R2 -- Reference synchronous deep module

- [x] Move synchronous direct reads, ticket ownership, publication, leases, and
      Plugin launch behind `PackageRuntime` before adding `io_uring`.
- [x] Implement Demand Set canonicalization and result mapping back to caller order.
- [x] Return warm hits without filesystem calls.
- [x] Reserve all required slots before starting any new read; fail without partial
      submission when the Demand Set cannot fit.
- [x] Add a batch RAII transaction so exceptions leave zero new `loading` pages and
      zero leaked pins.
- [x] Coalesce two concurrent callers demanding the same absent Expert into one
      physical read and two valid Lease Sets.
- [x] Refactor the real GLM probe to supply only the Activation Manifest, Router
      result, and generic Plugin registry. Delete its manual pack-offset and owner
      selection logic.
- [x] Preserve exact Router IDs and bitwise fault/warm/resident output parity.

The synchronous implementation is the behavioral oracle for the optimized Adapter.
It remains available as a diagnosable fallback, not as duplicate scheduling logic.

### R3 -- `io_uring` concurrent Fault Adapter

- [x] Create the ring during activation with an explicitly recorded queue depth.
- [x] Register all retained pack descriptors as fixed files.
- [x] Register fixed Arena buffers if R0 proves the UMA allocation is accepted; use
      direct Arena pointers without staging in either case.
- [x] Submit every cold block in a Demand Set before the first completion wait.
- [x] Correlate CQEs to `(page, slot, generation, file, offset, length)` without
      heap allocation on submit/completion paths.
- [x] Treat negative CQEs, zero/short reads, stale generations, duplicate CQEs, and
      ring overflow as typed failures; never publish their pages.
- [x] Cancel/drain outstanding operations on batch failure and Runtime shutdown.
- [x] Demonstrate one Top-8 set spanning both package files with eight concurrent
      reads and no `open`, path lookup, allocation, or weight H2D copy.
- [x] Keep the synchronous and `io_uring` outputs bitwise identical.

Linux tests must include an injected fake completion source for deterministic error
ordering plus a real-ring test on Spark. The fake is an internal test seam, not a
public Runtime option.

### R4 -- Failure, concurrency, and bounded-resource closure

- [x] Inject one failure at each lifecycle point: after slot reservation, after SQE
      preparation, after partial submission, after another CQE succeeds, before
      publication, and during shutdown.
- [x] Assert Page Table/Arena generation agreement after every injected failure.
- [x] Assert no descriptor, ring, registered buffer, lease, pin, or `loading` page
      leaks under sanitizers.
- [x] Exercise duplicate keys, mixed hit/miss, all-hit, all-miss, no-evictable-slot,
      simultaneous same-key, and simultaneous disjoint-key callers.
- [x] Run at least 10,000 randomized hit/fault/evict/acquire/release cycles with a
      fixed allocation count and zero post-warm-up RSS/UMA growth.
- [x] Run at least 1,000 real-ring batches over reusable small aligned blocks and a
      288-block sweep over the real package.
- [x] Verify a Runtime restart rebinds an intact relocated package without rebuild.

Gate commands include generic ASan/UBSan/LSan locally and on Linux. TSan is used for
the CPU state machine where supported; CUDA paths are checked separately because
CUDA and TSan are not a reliable combined configuration.

Evidence: [`Release stress`](../../reports/package-runtime-v1-stress.json) and
[`ASan/UBSan/LSan`](../../reports/package-runtime-v1-asan.json).

### R5 -- Performance closure on Spark

- [x] Run the frozen comparison protocol and publish raw synchronous/`io_uring`
      JSON plus a concise Markdown interpretation.
- [x] Resolve both I/O gates for the real 201,392,128-byte Top-8 Demand Set: p50
      `13.871 ms <= 22 ms`; the original 20% relative criterion measured 17.39%
      and was accepted by the owner under the amendment above after bottleneck
      attribution.
- [x] Keep warm complete-MoE p50 <= 1.80 ms and introduce zero warm-path reads.
- [x] Keep fault/resident and synchronous/`io_uring` routed outputs bitwise equal.
- [x] Show with trace/syscalls that overlap, rather than omitted work, explains the
      speedup.
- [x] Report queue-depth sweeps and retain the smallest depth within 3% of the best
      p50 to avoid gratuitous concurrency.
- [x] Record any failure to register UMA buffers and quantify its measured effect.

The original relative timing criterion failed, so R5 remained open through
bottleneck attribution (media, filesystem, ring submission, page migration, and
publication). It closes only through the dated owner amendment above; the raw
relative gate remains false in the measurement report.

Evidence: the [v1 experiment](../experiments/package-runtime-v1.md), raw
[`paired real Top-8`](../../reports/package-runtime-v1-real-top8-paired.json),
[`cold sweep`](../../reports/package-runtime-v1-cold-sweep.json), and
[`syscall`](../../reports/package-runtime-v1-syscalls.json) reports. Fixed-buffer
registration succeeded, so there is no fallback-effect measurement to report. A
separate [`Runtime-only diagnostic`](../../reports/package-runtime-v1-runtime-only-paired.json)
records the narrower memory condition and is not substituted for the complete-layer
acceptance fixture.

### R6 -- Genericity review and handoff

- [x] The default C++ build contains no `glm`, `deepseek`, expert-count, hidden-size,
      Top-K, tensor-role, or owner-partition constants.
- [x] A synthetic second package fixture with different owners, Expert counts,
      offsets, view roles, and slot size passes activation/acquisition without a new
      Runtime branch.
- [x] GLM-specific code remains under its Model Adapter/Kernel Plugin experiment.
- [x] Public interfaces are smaller than the removed experiment wiring and tests
      cross the `PackageRuntime` seam.
- [x] Update `CONTEXT.md`, package/runtime docs, experiment reproduction commands,
      reports, and the next-stage dependency map.
- [x] Review the complete diff for correctness, resource lifetime, integer/range
      safety, model leakage, portability, and stale documentation.
- [x] Run the complete Python suite, lint/build, generic C++ build, experiment C++
      build, sanitizer matrix, and Markdown/JSON/sensitive-data checks.

Suggested closure commands (adapt build paths on Spark):

```bash
uv run ruff check .
uv run python -m unittest discover -s tests -v
uv build
cmake -S runtime -B /tmp/mirage-core -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-core -j
ctest --test-dir /tmp/mirage-core --output-on-failure
cmake -S runtime -B /tmp/mirage-model \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-model -j
ctest --test-dir /tmp/mirage-model --output-on-failure
```

## Execution order

1. Complete R0 and freeze its evidence before changing the probe.
2. Complete R1 activation and negative fixtures.
3. Complete R2 through the synchronous Adapter; this freezes behavioral semantics.
4. Implement R3 as a replaceable internal Adapter, not a second Runtime.
5. Close R4 before performance tuning so failed I/O cannot corrupt measurements.
6. Tune and close R5 using the frozen workload.
7. Perform R6 as an end-to-end review; do not mark the goal complete merely because
   the timing target passes.

## Stop conditions

- Do not add a model-family branch to generic Runtime code.
- Do not put JSON parsing, file open, allocation, repacking, or tensor lookup on an
  Expert Fault.
- Do not add a host-staging plus weight-H2D path to make registered buffers pass.
- Do not silently fall back from requested `io_uring`/direct mode.
- Do not call O_DIRECT data physically cold or claim GDS/zero-copy without a trace.
- Do not begin Tensor Core, full-model, dual-node, or prediction work while any R0--R6
  gate remains open.
- Do not commit or push this work unless the user requests it separately.

## Definition of done

R0--R6 are all checked with linked machine-readable evidence; a clean checkout can
reproduce the generic and model-fixture test matrices; the real layer obtains its
owner/file/range/descriptor only from accepted package data; Top-8 cold I/O meets
the absolute gate and carries the explicit relative-gate amendment above; all
output parity is bitwise exact; memory and resource use stay bounded; and the final
review finds no model-specific knowledge in Runtime core.
