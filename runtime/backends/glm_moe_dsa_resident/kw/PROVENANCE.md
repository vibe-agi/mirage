# Native BF16 KW Plugin

This directory implements only `glm_moe_dsa.full_indexer_kw.v1` through the
existing `ResidentKernelPluginV1`. It calls the installed native cuBLAS public
entry point, not a copied vendor implementation, a Python/Torch path, an AOT
Expert bundle, or a general BLAS abstraction. No NVIDIA implementation sources
or binaries are vendored here; the linked libraries retain the licensing terms
of their installed CUDA distribution.

## Source and measurement identity

The successful offline, single-call upstream measurement is
`reports/glm53-753b-plan-review/kw-package-measurement.json`, SHA-256
`4490c86ab3890f2e7ddf61f09ef935e9630a13fdf888f22b4cba98732856cc98`.
Its public cuBLAS log is `kw-public-cublas.log`, SHA-256
`8ef4900f84897ee762bebb776e00ba7a08ad2120572aafac0a554f75d7413568`.
The measurement binds the published prefix-1 Model Package root
`1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4`,
official GLM-5.3 revision `187fb9fff6319062325ff825627ef6db084d9bc6`, and
the actual upstream `MergedColumnParallelLinear` / `UnquantizedLinearMethod`
dispatch. It is a measurement, not Plugin parity or complete-layer execution.
The earlier worker that corrupted its heap with detailed Lt logging is not
acceptance evidence. This Plugin does not enable either vendor logger.

After the shared offline publisher's durability correction, a fresh measurement
under the current, identical QKV/KW Worker profile is retained as
`reports/glm53-753b-plan-review/kw-package-measurement-current.json`, SHA-256
`562d7d5e36cae48a1abe1dc4d085a0eb4ffc9677463d1540ce4698a5bfb357d2`.
All seven raw tensor artifacts equal the earlier measurement byte-for-byte;
the profile's sole change is the publisher helper's source hash. The native
verifier uses the fresh receipt. Historical receipts have not been relabelled.

Native dependency qualification uses image
`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`,
cuBLAS 13.1.1.3 (`cublasGetVersion` value 130101):

| Installed library | SHA-256 |
| --- | --- |
| `libcublas.so.13` | `4e346a7b60a01552bd9bf4bbc6c862e11eb851559c3da3572293345de6aaed75` |
| `libcublasLt.so.13` | `930418840b747413584867cb7167dd5911dcf4184135589e0334527e9abbac9f` |

The image's CUDA toolkit and Python-distribution copies of these two libraries
were byte-identical. The Plugin does not read files or hash dependencies at
launch; the native executable's qualification must bind the libraries actually
loaded. Relinking against a different vendor build requires new qualification.

## Frozen operation and physical storage

The operation accepts current SM121 / 48-SM owned context, one contiguous
BF16 `[1,6144]` input and one finalized row-major BF16 `[160,6144]` Resident
weight. It submits `cublasGemmEx(T, N, 160, 1, 6144)` with BF16 A/B/C,
`lda=ldb=6144`, `ldc=160`, FP32 compute, `DEFAULT_TENSOR_OP` (99),
`DEFAULT_MATH`, host scalars `alpha=1`, `beta=0`. It does not infer or select a
public Lt algorithm from the vendor's incomplete internal diagnostic log.

Runtime supplies a 256-byte-aligned 33,554,944-byte workspace: first 33,554,432
bytes belong to the submitted cuBLAS call; the final 512-byte slice holds the
320-byte combined BF16 result. Two same-stream DtoD copies produce independent
contiguous BF16 `[1,128]` and `[1,32]` outputs in Plan order. The final 192-byte
padding is not an output. Full input/weight/output/workspace ranges are checked
for null, required alignment, overflow and every pairwise overlap, including
padding. There is no mutable state, online repacking, or expected-output upload.

## Activation, asynchronous lifetime and failures

`KwActivationInput` retains a real shared ownership control block for its
explicit CUDA context; alias-of-empty owners are rejected. Creation validates
all selected nodes, establishes one handle, and runs one exact-shape warmup on
an owned nonblocking stream. One temporary 35,533,312-byte device allocation
contains the full workspace, 12,288-byte input and 1,966,080-byte weight. Only
the two operands are zero-initialized; no numerical Oracle enters the Plugin.
The warm stream is drained before the allocation and stream are retired, on
both successful creation and recoverable preparation failure.

One per-instance mutex serializes the complete submission transaction across
Sessions. `SetStream(request.stream)` precedes `SetWorkspace`, then Ex, then
`SetStream(nullptr)` clears the borrowed stream and resets the handle to its
internal workspace pool, as specified by
[cuBLAS 13.1 SetStream](https://docs.nvidia.com/cuda/archive/13.1.1/cublas/index.html#cublassetstream).
The reset is required even after a failed binding or Ex call. Output copies
remain on the original request stream. No Session pointer remains configured
on return; queued operations still require Runtime to retain every borrowed
buffer until its original-stream completion fence, including after failure.
There is no launch-time allocation, synchronization, file access, JIT request,
handle creation or heuristic-query call in this wrapper's own code.

Runtime must drain all submitted work before destroy. Handle destruction and
warmup rollback establish the owned context if necessary and restore the
caller's context afterward. Failed drain, native free/destroy, binding reset,
context push/pop, or an unexpected popped context terminates fail closed:
the noexcept callbacks do not return ownership after unproven cleanup.

## Qualification limits

Warmup prepares this exact call but is not itself proof that vendor internals
will never allocate, load code, access files, or synchronize on a later call.
The 32-MiB borrowed workspace also does not include the vendor handle/default
pool, internal host/device allocations, loaded library storage, or activation
warmup peak. Those costs require separate measured accounting in the activation
budget. Stream, pointer-alignment and environment combinations admitted for
production need real native qualification; the host fake cannot establish it.

Host tests use the real Plugin callbacks with only CUDA/cuBLAS entry points
replaced. They cover physical admission, ownership, preparation rollback,
exact Ex arguments, independent output copies, no wrapper C++ allocation,
two concurrent callers sharing one handle, and isolated fail-closed cleanup
cases. They do not emulate GEMM or constitute numerical acceptance. Actual
asynchronous multi-stream parity, full API tracing, disabled PTX JIT, and device
memory checking belong to the separate native probe qualification.

That bounded qualification now has root Release/ASan/UBSan 31/31 tests, identical
100-launch native results and clean device memcheck. The all-API trace has
100 online ranges, two nondefault streams with 50 calls each, correct GEMM/copy
correlation, and no online CUDA allocation/code loading calls. It observes no
CPU/GPU cross-stream overlap; do not infer native shared-handle contention
coverage from the two threads alone. Unified Memory tracing is unsupported in
this driver/configuration. The path-free receipts and these limits are in
`reports/glm53-753b-plan-review/kw-native-*.json` and that directory's README.
