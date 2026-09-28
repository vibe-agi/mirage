# Native q_b / indexer-q_b provenance

This private `ResidentKernelPluginV1` implements
`glm_moe_dsa.fp8_q_b.v1` and `glm_moe_dsa.fp8_indexer_q_b.v1` on SM 12.1 / 48 SMs.
It consumes finalized Resident
operands directly; it does not parse checkpoints, repack weights, select a
kernel online, use an Expert Block, or depend on the QKV/shared Driver bundles.
The M=1 evidence below does not qualify the new C2/M=2 source admission.

## Source and build evidence

The original q_b module was measured in
[q-b-measurement.json](../../../../reports/glm53-753b-plan-review/q-b-measurement.json),
SHA-256 `cf93a1520c0b19402db76f8f994567135616000219279c43ea7826c69afaf01b`.
The input is the real normalized_q_c from the externally bound Norm/RoPE
measurement, and the two finalized operands were read from the published
Package and compared byte-for-byte with the installed vLLM module. The complete
32768-byte q agrees with the real layer's subsequent latent-BMM input storage.
These are reference/measurement facts, not qualification of this native Plugin.

`cuda/gemm_m1.cu` is the unmodified 606-byte generated instantiation,
SHA-256 `ea281c6d40cff1f8afa029dfaf4c93da5f2dbb400b4de7865893c678a1bc05e6`.
It includes DeepGEMM at revision `8b1392b978f5a03c828dd1711090d7fb50958b8a`;
the original implementation header's SHA-256 is
`21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef`.
The two-ID q_b/indexer-q_b GEMM now uses the same narrowly admitted,
GEMM-only [stage-release overlay](../qkv_a/PROVENANCE.md#narrow-stage-release-correction)
as QKV-A: modified SHA
`e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022`.
The original tree, quantizer, generated `.cu` instantiation, short seed, physical
operands and numerical reference remain unchanged. Header provenance records
the exact original and effective inventories separately; a modified inventory
cannot be passed off as the original. q_b's bounded repetition checks do not
automatically qualify indexer-q_b or an entire layer.
The build attester verifies the complete measured 55-file DeepGEMM and
802-file CUTLASS/CuTe inventories, not merely the presence of an include root.
CUTLASS is pinned to `f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`, with canonical
header-map SHA-256
`f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0`.

Quantization compiles the existing `../cuda/shared_m1_glue.cu` unchanged,
SHA-256 `d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03`.
Only `mirage_glm_shared_quantize_hidden_m1` is loaded/called; the other two
entries in that cubin are unused. One 256-thread CTA processes 2048 BF16
elements and initializes the complete 64-byte packed scale storage. No new
quantization math, Oracle resizing, or scale repacking is introduced.

The original two fresh-JIT cubins are **not byte-identical**: only their
`.strtab` internal random names differ. Their unchanged evidence and the
subsequent compiler investigation are recorded in
[q-b-measurement-repeat-check.json](../../../../reports/glm53-753b-plan-review/q-b-measurement-repeat-check.json).
The earlier long seed `0xea281c6d40cff1f8` did not reproduce byte-identical
cubins across three fresh real CMake builds: `.strtab` still differed. Fixing
the working directory or adding `--keep` did not resolve it; the cause is not
established. The current AOT-only policy instead adds
`--frandom-seed=0xea281c6` (the source SHA's first seven hex digits) to the
measured CUDA 13.0.88 flags and keeps the same resolved source path. Two
independent diagnostic compilations with the short seed were byte-identical.
Main's subsequent [three-fresh-CMake-build review](../../../../reports/glm53-753b-plan-review/q-b-plugin-build-review.json)
passes for Release, repeat and host-sanitized builds with the fixed compiler,
source/includes and resolved source path; it also compares every allocated GEMM
ELF section to the original reference. This is not relocation-independent
reproducibility or numerical acceptance.
Neither source nor cubin is stripped/rewritten, and the original Oracle is
unchanged. The attester records actual compiler/source/cubin hashes, the source
path, exact entry symbols and a single SM120 ELF without PTX; it does not claim
to have observed the compiler invocation or independently proved repeated
builds/allocated-section equality. Those remain separate Main build checks,
followed by native numerical and memory gates. No original cubin SHA is
treated as the sole allowed AOT file hash.

DeepGEMM's MIT license is retained at
[LICENSE.deepgemm.txt](../../../../third_party/native-kernels/LICENSE.deepgemm.txt).
The unchanged CUTLASS BSD-3-Clause license is retained at
[CUTLASS-BSD-3-Clause.txt](../qkv_a/LICENSES/CUTLASS-BSD-3-Clause.txt).
The reused original Mirage quantizer's Apache-2.0 and pinned vLLM semantic
references are recorded in [the parent provenance](../PROVENANCE.md) and
[vLLM-Apache-2.0.txt](../LICENSES/vLLM-Apache-2.0.txt). No vendor implementation
is copied here; only the measured template instantiation and own wrapper are new.

## C2/M=2 source admission and bounded native gates

Four fresh parent/worker measurements are retained on Head under
`/tmp/mirage-qb-indexer-m2-measure.ymrtVt` and locally in
[`q-b-measurement`](../../../../reports/glm53-753b-layer0-m2-prefix/q-b-measurement).
The build attester's explicit `--tokens 2` binds all four unchanged roots;
omitting `--tokens` retains the M=1 source, measurement identity and build fields.

| Run | Measurement SHA-256 |
| --- | --- |
| `q_b-a` | `c9c39ab39f39df468a645a6ff52983bacc4f0e0165b761704e0f755341913f39` |
| `q_b-b` | `bda15c6c424e22b29a80fa2c67ecba3b0286d09d51a433f3ebc7672d090316cb` |
| `indexer_q_b-a` | `617da99433b39d2876fea3b78b027b22aba0f107f6c2e2e7b06fc3dac1ae0ede` |
| `indexer_q_b-b` | `2d68934e958bfc0667e8eaed9b6d5da43251666c404c24b4de7015201a95d8b3` |

Both projections consume the frozen official suffix `normalized_q_c`
BF16 `[2,2048]`, SHA
`3a1a798aca59ffcc01b66c6b1b07fd9ea20b5083420a5b105f606395f2c5e12e`.
The readonly prefix-1 Package remains rooted at
`1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4`;
this does not assert that its old C1 Plan executes C2.

`cuda/gemm_m2.cu` is byte-for-byte the common 606-byte generated source from
all four measurements, SHA
`f616c4147d8e64a58f16894379e850901758c497f108287c8bb0032517207f86`.
Its template fixes `n=2`, K=2048 and F=1; effective `(m,n,k)` is
`(16384,2,2048)` for q_b and `(4096,2,2048)` for indexer-q_b.
Both measured GEMM launches are grid `(48,1,1)`, block `(384,1,1)`, 98816
dynamic shared bytes, PDL disabled. The real allocation observer found no
split-K scratch. The logs/source bindings are not an observation of the
Driver parameter array.

The same complete 55 DeepGEMM / 802 CUTLASS-CuTe headers and the narrowly
admitted stage-release overlay above apply. M2's AOT-only naming policy is
`--frandom-seed=0xf616c41`, with the same resolved source path for repeated
builds. The original generated source and numerical Oracle are not modified.
The retained DeepGEMM MIT and CUTLASS BSD-3-Clause licenses above still apply.

The independent Mirage Apache-2.0 `cuda/quant_m2.cu`, SHA
`e5c963345a464228a35ce8d5916c08a0a507178a73861ffb410ed1658603fa7b`,
has only `mirage_glm_q_b_quantize_hidden_m2`. It specializes the existing
QKV-M2 group-128 UE8M0 arithmetic to 2048 columns. Grid `(1,4,1)`, block
`(256,1,1)` quantizes two independent rows and clears the two TMA padding
rows. It does not alter or reuse the old shared-M1 glue binary.
M2 workspace is 4160 bytes: 4096 FP8 bytes followed by the complete 64-byte
scale footprint, with 256-byte base alignment. The Oracle allocation is
only 56 bytes, shape `[2,4]`, strides `[1,4]`; no 64-byte Oracle over-read or
Oracle resizing is permitted. The independently prepared candidate scale
contains 32 mathematical bytes and 32 zero-padding bytes.

The frozen v1 C2 descriptor has token capacity 2 and supports actual launches
of 1 or 2 tokens using the respective M=1/M=2 modules; C1 remains unchanged.
The source-admission attester deliberately leaves numerical and repeat-build
acceptance false. Main's separate [M2 native and M1 regression report](../../../../reports/glm53-753b-layer0-m2-prefix/README.md#q_bindexer-m2-native-数值与-m1-回归)
now records three identical fresh AOT builds and twelve direct-Package cases:
both kernel IDs, M1/M2, and Release/host-sanitized/device-memcheck. All raw
intermediates and outputs are byte-identical to their frozen references;
each case checks 100 launches across two instances and guarded/exact allocations.
All four device-memcheck cases report zero errors and leaks. M2 requires
bitwise equality; M1's historical metric gate is unchanged, but this independent
recheck also requires M1 byte equality. This does not qualify full ModelRuntime
layers, allocation tracing, batch throughput or MTP commit/rollback.

## Exact M=1 physical contract

Input: contiguous BF16 `[1,2048]`, 4096 bytes. W: FP8 E4M3 `[16384,2048]`,
strides `[2048,1]`, 33554432 bytes. Packed W scale: INT32 `[16384,4]`, strides
`[1,16384]`, 262144 bytes. Output: contiguous BF16 `[1,64,256]`, strides
`[16384,256,1]`, 32768 bytes. There is no mutable state. IDs and finalized
Resident offsets are opaque, and all nodes of this fixed shape can share one
activation instance.

Workspace is exactly 2112 bytes, aligned to 256: FP8 input at `[0,2048)` and
packed input scale at `[2048,2112)`. The original Oracle's actual scale span is
52 bytes; native storage owns all 64 bytes, with 16 mathematical bytes at
offsets 0/16/32/48 and 48 zero padding bytes. All five complete launch ranges
are nonnull, overflow-safe, pairwise disjoint; external tensors are at least
16-byte aligned. No combined-output buffer, reduction or split-K scratch exists.

Five stack-local, 128-byte-aligned TMA descriptors have rank 2, unit element
strides, no interleave/OOB fill, and L2 promotion 256B. Outer strides are bytes:

| Map | Type | Global dimensions | Outer stride | Box | Swizzle |
| --- | --- | --- | --- | --- | --- |
| W | UINT8 | `[2048,16384]` | 2048 | `[64,128]` | 64B |
| Quantized input | UINT8 | `[2048,1]` | 2048 | `[64,16]` | 64B |
| W scale | INT32 | `[16384,4]` | 65536 | `[128,1]` | none |
| Input scale | INT32 | `[4,4]` | 16 | `[16,1]` | none |
| Q descriptor | BF16 | `[16384,16384]` | 32768 | `[16,128]` | none |

The measured swap-AB/CD-swizzle=0 specialization only prefetches the last
descriptor; there is no CD TMA payload access. Its declared extent is not the
output allocation capacity. GEMM writes directly into the 32768-byte Q.
The 18 arguments are D, six null 64-bit pointers (including scratch); six
UINT32 values `16384,1,2048,1,16384,0`; then all five maps by value. The
nonzero `stride_cd_n=16384` is required. Geometry is one quant CTA of 256
threads, followed by 48 GEMM CTAs of 384 threads and 98816 dynamic shared
bytes. The frozen template is BM/BN/BK 128/16/64, ten stages, 128 TMA plus
256 math threads, store-BM128 and F=1. Ordinary Driver launches do not request
PDL; the original Oracle quant wrapper's fixed PDL attribute is a distinct
reference-path fact, not silently attributed to the entire pipeline.

## M=1 ownership and verification boundary

Create validates every selected node and the current owned context, retains
its actual shared_ptr control block, loads/preloads both modules/functions
once, and prepares GEMM shared memory. Alias-of-empty owners fail; real owning
aliases, including stored-null aliases, are valid. Partial preparation unwinds
loaded modules in reverse order while keeping the context owner alive.
Destroy establishes the owned context if needed (even after a failed current
query), unloads both modules, restores/validates the popped context, then drops
the owner. Any failed push/unload/pop or wrong popped context terminates rather
than returning with uncertain cleanup.

Launch stores no stream/session/position/buffer pointers in the instance. All
checks and five TMA encodes precede the first submission. The wrapper performs
no C++ heap allocation, module load, file I/O, device allocation, synchronization
or JIT in launch. After a partial submission failure the caller must still
drain every submitted stream before reusing borrowed memory or destroying the
instance; the Plugin owns no workspace or completion event. Vendor/Driver
internal allocation behavior is an independent tracing gate, not established
by this source-level statement or by the host tests.

Host tests exercise the real v1 callbacks with only the external Driver faked:
exact arguments/TMA, descriptors/ranges, owner aliases, every preparation
failure, five TMA failures, two submission failures, five fork-isolated cleanup
death cases, and two threads making 1000 interleaved launches each with C++
heap allocation forbidden. Release and Debug ASan/UBSan pass locally. They
prove contract/control flow, not device execution or asynchronous completion.

`tools/native_probe.cpp` accepts only the three readonly raw inputs and emits
34880 bytes (FP8 + complete native scale + Q) after complete normal retirement.
On a repeatability failure it retains two such diagnostic sets and exits
nonzero; those 69760 bytes are never a successful result or receipt.
It performs 50 guarded and 50 exact-sized workspace/output launches across two
instances, requiring all intermediate bytes to remain identical, all 48 scale
padding bytes to be zero, all guards unchanged, and full readonly readback.
All allocations/preloads precede the loops; pageable HtoD uploads are explicitly
fenced before using a nonblocking stream. Optional `MIRAGE_Q_B_TRACE` adds one
`q_b.activation` range around both creates and 100 `q_b.online` ranges around
Plugin launches only. The default binary has no NVTX calls. The harness is
not ModelRuntime or full-layer execution; GPU numerical/memcheck/trace receipts
are issued independently by Main.
