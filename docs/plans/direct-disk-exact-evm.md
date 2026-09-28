# Direct-disk Exact EVM implementation plan

Status: complete (single-node milestone, 2026-09-03)  
Scope: generic Runtime on one DGX Spark, using one real GLM-5.3-Flash MoE layer as
the first Adapter acceptance fixture, no predictor  
Deferred: dual-node transport, serving integration, 1M end-to-end inference

All G0–G6 acceptance gates below are satisfied. Completion refers only to the
declared single-node, one-real-layer Exact EVM milestone; the explicitly deferred
items remain future goals rather than hidden completion claims.

## Outcome

Prove that a Target-routed Expert can fault from an immutable NVMe Execution
Package into a strictly bounded Arena and execute an SM121 CUDA kernel with the
same numerical result as the resident reference. The Runtime must open package
files once, address blocks by validated file ID and offset, and perform no
checkpoint parsing or weight repacking on an Expert Fault.

## Module shape

The external Runtime interface remains:

```text
acquire(Expert Keys) -> Expert Lease
prefetch(Expert Keys) -> Hint Receipt
release(Expert Lease)
```

Filesystem identity, descriptors, I/O adapters, integrity, alignment envelopes,
completion queues, Arena slots, and the device Page Table stay behind this
interface. The Block Store is an internal seam with at least two measured adapters:
buffered `pread` and Linux direct I/O. A GDS adapter is added only if the Spark
platform probe proves it is supported.

## Acceptance gates

### G0 — Decisions and terminology

- [x] Exact Target Router is the sole correctness authority.
- [x] Source Owner Pack and kernel-native Execution Package are distinct.
- [x] Package Identity is content-based; inode information belongs to Local Binding.
- [x] Prior art and implementation ownership are documented.
- [x] Model-family logic is isolated in Offline Compiler Adapters and Kernel Plugins;
      the default Runtime build contains no GLM/DeepSeek constants.

Evidence: ADR-0001 through ADR-0003, `CONTEXT.md`, prior-art report.

### G1 — Portable identity and persistent file binding

- [x] Bind a pack only after schema, size, owner, and content digest validation.
- [x] Emit a Local Binding receipt containing package digest and local file identity.
- [x] Open every data file exactly once and use positional reads thereafter.
- [x] Rename after activation continues to read through the retained descriptor.
- [x] Same-inode mutation and different-content replacement fail on reactivation.
- [x] A byte-identical copy with a different inode can be verified and rebound.

Gate command:
`PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_block_store_binding.py' -v`.

### G2 — Measured I/O adapters

- [x] Buffered `pread` and Linux `O_DIRECT` satisfy the same Block Store contract.
- [x] Direct reads handle alignment by an explicit envelope and report amplification.
- [x] Benchmark output is machine-readable and records controlled first/repeat
      p50/p95, useful/aligned-submitted/returned bytes, throughput, open/read syscall
      counts, and CPU time.
- [x] No adapter is selected by assumption: the fastest valid Spark result becomes
      the default, and an unsupported direct path fails explicitly.

Gate evidence: [Spark experiment](../experiments/glm53-direct-disk-io.md) and its
machine-readable JSON reports. Direct I/O is selected for cold Faults; an explicit
Arena, rather than the OS page cache, owns warm residency.

### G3 — One-layer Execution Package compiler

- [x] Pin model/revision, source hashes, owner, SM, dtype/quantization, kernel ABI,
      compiler version, alignment, workspace, and block checksums.
- [x] Compile one GLM MoE layer into contiguous, owner-specific, kernel-native Expert
      Blocks and publish it atomically.
- [x] Every block can be read without safetensors parsing, tensor-name lookup,
      transpose, interleave, scale packing, or temporary BF16 weight construction.
- [x] Storage bytes, physical read bytes, Arena bytes, and workspace bytes are
      reported separately.

Gate evidence: package inspector output and source-to-package parity tests.

Result: the real pilot emits one fixed 25,174,016-byte slot per Expert, verifies all
package/source hashes, and reduces six reads to one. The full 144-Expert owner
partition of layer 3 builds in 15.73 seconds with 126,184 KiB peak RSS and verifies
independently. The first SM121 CUDA consumer reads its four operand views directly
from the slot with no weight H2D copy. See [format](../execution-package-format.md),
[CUDA evidence](../experiments/glm53-direct-arena-kernel.md), and
[I/O evidence](../experiments/glm53-execution-layout-io.md).

### G4 — Bounded Arena and device Page Table

- [x] Allocate a fixed number of slots before inference; no Expert allocation occurs
      on the hot path.
- [x] A live Expert Lease prevents slot reuse; generation checks reject stale slots.
- [x] Demand Faults may evict only unpinned blocks; speculative prefetch may never
      evict demand state.
- [x] Arena + staging + in-flight I/O remain within the configured hard budget over
      at least 10,000 forced fault/eviction cycles, with no monotonic RSS/UMA growth.

Gate evidence: invariant suite, sanitizer run, and memory timeline.

Progress: the allocation-free C++ state machine passes 10,000 forced cycles, and a
single preallocated 25,174,016-byte registered UMA slot has cycled through 144 real
blocks while a CUDA checksum consumed it through the Page Table. ASan, UBSan, and
LeakSanitizer pass. A 10,000-cycle O_DIRECT/CUDA stress run reports zero RSS growth
after setup and 9,999 evictions. G4 passes. See
[native evidence](../experiments/glm53-direct-arena-kernel.md).

### G5 — SM121 CUDA single-layer closure

- [x] A real Target Router selects the exact Expert Keys used by the reference.
- [x] Both warm-hit and cold-fault paths execute the declared SM121 Expert kernel.
- [x] Route IDs are exact; output error is no worse than the measured repeatability
      envelope of the resident reference, with dtype-specific tolerance recorded
      before the comparison.
- [x] Nsight evidence shows Router, I/O, materialization, Page Table publication, and
      Expert execution as separately attributable intervals.
- [x] A cold Fault reports time-to-readable, time-to-executable, and total exposed
      stall; a warm hit performs no filesystem read.

Gate evidence: reproducible Spark command, JSON result, Nsight trace, parity report.

Progress: the Adapter's dynamic W8A8 quantizer is bitwise identical to vLLM for all
4,096 test values and 32 scales. The detected BF16→FP32 Router selects an exact
Top-8 spanning both owner packs. Fault, warm, and full-device-resident executions
use the same Plugin; fault versus resident routed output is bitwise identical, with
zero weight H2D copies on the Fault path. The compiled shared Expert now remains
outside the evictable Arena and is included in every reference/output path. A
complete Nsight trace separates Router, direct reads, Page Table publication,
execution, warm hits, resident setup, and scalar validation. G5 passes. See
[Adapter evidence](../experiments/glm53-router-routed-layer.md).

### G6 — Failure and recovery

- [x] Interrupted package compilation resumes only from a durable receipt and never
      publishes a partial package.
- [x] Short read, checksum mismatch, stale binding, wrong owner/SM/kernel ABI, and
      unavailable Expert all fail closed without publishing a ready Page Table entry.
- [x] Runtime restart can rebind an intact relocated package without rebuilding it.

Gate evidence: fault-injection tests and the
[real SIGKILL/rebind experiment](../experiments/execution-build-recovery.md).

## Execution order

1. Complete G1 locally using the existing Source Owner Pack as the first adapter.
2. Implement G2 and run both paths on Spark with synthetic aligned blocks, then real
   Source Owner Pack ranges.
3. Reverse-engineer only the selected resident GLM/vLLM Expert operand contract and
   complete G3 for one layer.
4. Implement G4 in C++20/CUDA behind the existing `acquire/prefetch/release` seam.
5. Close G5 on Spark; optimize only measurements that appear on the critical path.
6. Complete recovery matrix G6, review all package and Runtime invariants, then
   decide whether single-node evidence justifies the dual-node milestone.

## Stop conditions

- Do not add prediction before G5 passes without it.
- Do not claim GDS or zero-copy until a Spark trace proves the actual data path.
- Do not call Source Owner Packs CUDA-ready.
- Do not infer Router execution dtype from storage dtype alone; a model Adapter must
  declare and validate storage, compute, accumulation, and scoring semantics.
- Do not advance to dual-node execution if one-node cold-fault time, numerical parity,
  or bounded-memory behavior is unresolved.
