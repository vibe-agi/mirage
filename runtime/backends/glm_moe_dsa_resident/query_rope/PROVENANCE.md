# Query/RoPE: bounded native Driver and Resident Plugin

The original isolated numerical/device-memory gates pass for official GLM-5.3 FP8 revision
`187fb9fff6319062325ff825627ef6db084d9bc6`, layer 0, token 42, position 0,
the full indexer and BF16 MLA query. Those immutable receipts do not qualify
the shared-indexer Plugin extension described below, or a complete layer.
No online Python, JIT, weight repack or checkpoint access is introduced.

The unmodified `_fused_q_kernel` is compiled offline from
`vllm/models/deepseek_v32/common/kernels.py` at vLLM revision
`487ecf187d3dfe74d2cf6119a92881dba403c219` (Apache-2.0).
Triton 3.7.1 (MIT), its recorded compiler dependencies, and ptxas 13.0.88
produce the retained single `sm_121a` ELF with one entry and no embedded PTX.
Source, compiler, libraries, complete licenses and actual call provenance are
bound in `reports/glm53-753b-plan-review/query-rope-measurement.json`.
Two fresh captures have identical 34 artifacts, including cubin
`674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0`.
No upstream kernel source has been edited. CMake embeds this exact cubin;
it neither invokes Triton nor compiles PTX online.

The pinned image's sparse-attention backend differs from pristine upstream.
The existing immutable image binding explicitly records that difference;
the capture retains both source hashes and the full diff. Only the unchanged
BF16 query concat with `rope_pad=0` is used here. This reconciliation is **not**
numerical approval of the patched attention implementation.

Mirage's harness compares original strided inputs/separate RoPE output with
Plan-shaped inputs/direct query-suffix output. It uses Driver device-to-device
2D copies for concat on the same stream, rather than another kernel. The
original grid, arithmetic and 32-parameter ABI are preserved. Parameters
14–20 and 30–31 are unused in this compiled specialization; the Plan-layout
case passes null for unused pointer arguments and verifies the complete output.
All allocations, module/function loading and fixture uploads precede execution.
Guarded and exact-size allocations must both pass, including full read-only
input checks. Expected results never enter the native process.

Passing this harness is an operator/layout subgate only. Package → ModelRuntime
layers 0/3/6, full Build, 78 layers, continuous generation and unique-UMA
acceptance remain gated independently.

The separate `plugin_probe.cpp` exercises the real `ResidentKernelPluginV1`
with the same input/output wire: two owned activations, guarded/exact-size
outputs, two launches per case, complete readonly/guard checks and retirement
before result publication. Its [Release, sanitized and memcheck evidence](../../../../reports/glm53-753b-plan-review/README.md#queryrope-formal-plugin-numerical-and-memory-gate)
matches the independent Driver and original capture byte-for-byte. No kernel
arithmetic or cubin bytes changed; Mirage supplies only validation, native
arguments, the Driver prefix copy, and the existing activation lifecycle.
In that original position-0 gate the position tensor agrees with
`ResidentLaunchV1.position=0`; validation does not read a device index back to
the CPU. A separate [all-CUDA-API trace](../../../../reports/glm53-753b-plan-review/query-rope-plugin-trace-review.json)
closes eight source-anchored enqueue windows with no observed CUDA allocation,
loading or synchronization calls. It verifies the original kernel and prefix
copy on the caller's nonblocking stream; it is not proof of host allocation,
hidden Driver internals, file I/O, UMA, or complete-model execution.

## C2 shared-indexer extension: host contracts, not CUDA numerical approval

The same v1 Kernel ID now accepts exactly two complete physical descriptors:
full `5 inputs / 3 outputs / 0 states / 1 operand`, or shared
`3 inputs / 1 output / 0 states / 1 operand`. Names/layer numbers never choose
a variant. Dimensions, all element strides, dtype, allocation bytes, RoPE
capacity, target and workspace are validated before activation touches CUDA.
Mixed selected nodes preload both modules exactly once; a single-variant
activation cannot launch the other variant. Launch has no module loading,
allocation, repacking or JIT. Failed second-module preparation retires all
owned modules; partial enqueue failure leaves borrowed storage with the caller,
which must drain its stream before reuse or destruction.

The shared binary is the genuine upstream `HAS_INDEXER=False` specialization,
not the full binary supplied with dummy indexer tensors. Its two independently
captured receipts are SHA-256
`200a8e40012fd9656c8e6d34e755cae85c52d466c4a98fb42208429e1c2c33a6`
and `458b837335ca7ae313e41e51bcec45bdfe305353446965c69bd4cf4a86c845e7`.
The original capture at positions `0, 1, 63, 64` consistently produces cubin
`0492745295c4a75d197b1d58d8cbcbd83c1e4f12cae1f09cb0d682c7d0c2ed1f`
(single `sm_121a` ELF, one `_fused_q_kernel` entry, no embedded PTX).
The diagnostic PTX SHA is
`7ae475213bbf3933afd0729b4d59a942c08ef1be059478cbd686cf463fa1962d`.
This uses the same upstream revision and unmodified source SHA
`9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0`
as the full binary. No upstream source or captured binary bytes were changed.
Both license files remain required: vLLM Apache-2.0 SHA
`c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`,
Triton MIT SHA
`92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`.

The False Driver ABI has 26 parameters (24 non-constexpr plus two zero-byte
scratch pointers), grid `(3, 1, 32)`, block `(32, 1, 1)`, no dynamic shared
memory. Only arguments `0–5` and `17–19` are loaded by its PTX. Mirage binds
the real position, `q + 384 bytes`, q element strides `16384 / 256`, RoPE
stride `64`, and projects the RoPE output directly to `query + 1024 bytes`
with query element strides `36864 / 576`. Dead pointers are null; dead scalar
ABI fields keep their captured values. The same-stream prefix copy remains
`width=1024, height=64, srcPitch=1024, dstPitch=1152`. The required numerical
gate must compare the whole 73,728-byte query, not only its RoPE suffix.
The caller must keep the device position equal to `ResidentLaunchV1.position`
within `[0,128)`; the Plugin's host range check is not a device-content guard.

Host RED→GREEN used the public Plugin callbacks and an external Driver fake
that distinguishes the two embedded binaries. Release and ASan/UBSan tests
cover literal full/False parameter tables, real-sized 3/1 host binding arrays,
mixed preloading/rollback, hybrid and physical-descriptor rejection, complete
buffer overlap/overflow, wrong contexts, partial submissions, and concurrent
launches with host `new` forbidden and no Driver load/preload. Local macOS
sanitizer execution disables unsupported LeakSanitizer (`detect_leaks=0`).
These checks do not execute CUDA math, prove device-memory safety or qualify
the shared Plugin numerically; Main's independent GPU Oracle remains required.

The build requires both complete license artifacts (`vllm.LICENSE` and
`triton.LICENSE`) with their pinned hashes. Preserve these and the source
reconciliation diff when redistributing the compiled artifact. CUDA Driver is
linked under NVIDIA Toolkit terms; no CUDA library source is copied.

## Full-indexer capacity 2: measured original M2 and native gate

The historical section's “C2 shared-indexer” is an old milestone label, not
batch capacity. The current full descriptor supports capacity 1 or 2 with
128 or 2112 RoPE rows; shared remains capacity 1 / 128 rows only. Public ABI,
Kernel ID and both original cubins are unchanged. The actual M2 full cubin
is byte-identical to the original `674f2237…ddb0` artifact above.

Two fresh original suffix processes restored the frozen 2048-token prefix and
executed tokens `[358,2776]` at positions `[2048,2049]`. Their 45 raw artifacts
are byte-identical, including complete logical and backing input bytes and
three initialized logical outputs. Output padding is not read. The original
1M-row RoPE table is larger than the 2112-row KV fixture; its complete 128 MiB
logical/backing captures are each stored in two 64 MiB parts, without changing
the shared publisher or the reference computation. These parts are evidence,
not Mirage online Package files. The bound helper/source/compiler/license
chain and unchanged full-suffix results are independently checked in
[the M2 report](../../../../reports/glm53-753b-layer0-m2-prefix/README.md).

The actual M2 launch is grid `(3,2,32)`, block `(32,1,1)`, the same 32-parameter
ABI, PDL false, and measured shared/global/profile scratch all zero. Original
input index weights have token stride160; adjusted output now has stride32.
Mirage's contiguous Plan weights use stride32 for both. Its native prefix
copy covers `64*tokens` rows with unchanged pitches1024→1152; the kernel writes
the suffix directly into each complete query row. No online repack is added.
Inactive capacity rows are not touched. Full descriptor bytes, not only the
active rows, participate in overflow/overlap validation. Activation copies
selected capacity/table bounds; launch cannot expand them or load a variant.

Main's nine actual GPU cases (C1/T1, C2/T2, C2/T1 × Release, ASan/UBSan,
memcheck) all passed: 72 launches, all active outputs equal to the independent
official Oracle, all inactive tails `a5`, complete readonly/guard checks,
and zero device-memory errors/leaks. C2/T1 uses the actual historical M1
position0 reference, not row0 of an M2 calculation. Two instances/streams
alternate with synchronization; this is not a concurrency/performance result.
Expected outputs never enter the native executable. No complete-layer,
ModelRuntime, full Package or 1M online qualification is implied.

CMake now assigns the shared generated full header to one producer target,
with both native consumers depending on it. This fixes an observed parallel
Make race without weakening the crash-safe verified-cubin publisher or its
source/license/hash checks. Release and sanitized builds passed after the fix;
the rejected build log is retained. No upstream source or binary was modified.
