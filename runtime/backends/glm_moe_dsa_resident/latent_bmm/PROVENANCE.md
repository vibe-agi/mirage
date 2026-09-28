# Native latent BMM Resident Plugin

This private Plugin implements only `glm_moe_dsa.q_latent_bmm.v1` and
`glm_moe_dsa.value_latent_bmm.v1` through the unchanged `ResidentKernelPluginV1`.
It is an original C++ wrapper around installed cuBLAS, not copied NVIDIA kernel
source, a CUDA math port, a Python/Torch runtime, or a general BLAS framework.
No vendor source or binary is vendored; installed libraries retain their CUDA
distribution license. Creation, submission and cleanup follow the existing KW
Plugin's owned-context lifecycle.

## Bound numerical reference

- Official Target: `zai-org/GLM-5.3`, revision
  `187fb9fff6319062325ff825627ef6db084d9bc6`; GB10 SM121 / 48 SMs.
- vLLM revision: `487ecf187d3dfe74d2cf6119a92881dba403c219`;
  `vllm/models/deepseek_v32/attention.py:425,531` calls the two original BMMs.
- Torch revision: `cf30153c4c131c8164ee7798e5022d810682e2cb`;
  `aten/src/ATen/native/cuda/Blas.cpp:656` and CUDA BLAS support establish
  host scalars `alpha=1`, `beta=0`. Log scalar addresses are not scalar values.
- `reports/glm53-753b-plan-review/latent-bmm-measurement.json`:
  `8c87880226e1a6d8e1d4d4a0ad56524c09b37cff5ee1ace97c63e8ec34bde064`.
- Its `latent-bmm-cublas.log`:
  `06d6bed92e10fc2c4d3fc368385bac7487cd8a5ff8acb5a9020251a669f37d52`.
- Externally bound prefix-1 Model Package root:
  `1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4`.

The measurement is one official layer-0 token-42 / position-0 execution under
the recorded Worker profile, including BF16 reduced-precision reduction enabled.
It includes diagnostic synchronization and copies; it is not an unhooked-chain
or complete-layer approval. The historical Package root binds the operands;
its Plan predates the explicit BMM workspace. The isolated probe constructs the
current Plugin descriptors. Activating a complete Model Package requires the
new Plan/root/binding, not an assertion that this historical root already works.

Main independently qualified both original shared-storage calls and both actual
Package-contiguous calls, with every output byte equal to the reference:

| Direct-BLAS receipt under `reports/glm53-753b-plan-review/` | SHA-256 |
| --- | --- |
| `latent-bmm-native-release.json` | `aac1ffe761bb61e55c9300457610d46a37d8e22a0fd2e4690118945e8fc9fd2a` |
| `latent-bmm-native-sanitized.json` | `ae6d352fe84a9f0d4b47742f40b8238f0ffab4ebdc85b3a7992551f3abee8962` |
| `latent-bmm-native-memcheck.json` | `303aa1b5de7893ac2fe8fc9d75f072bad216a9a2302294b05f5c9ebb7681d0d7` |

These are direct-BLAS evidence, not this new Plugin's acceptance receipts.

The qualified image is
`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`.
Its CUDA-toolkit and `nvidia/cu13/lib` copies were independently byte-equal:
`libcublas.so.13` SHA `4e346a7b60a01552bd9bf4bbc6c862e11eb851559c3da3572293345de6aaed75`,
`libcublasLt.so.13` SHA `930418840b747413584867cb7167dd5911dcf4184135589e0334527e9abbac9f`.
Relinking another vendor build requires renewed qualification. The offline
verifier records source/header/probe and binary hashes; Main's build and loaded
library evidence must bind them. The Plugin itself does not read or hash files.

## Exact physical contract

All tensors are BF16, capacity C=1 or C=2, rank 3, with zero unused fourth
shape/stride entries. Actual launch tokens must be in `[1,C]`; a C1 activation
cannot launch C2 descriptors. The table below records the original C1 sizes;
for C2 only the Runtime tensors' first dimension and byte size double, not
their element strides or the Resident weights.
There is one input, one output, one Resident view, and no mutable state.

| ID suffix | Input shape / strides / bytes | Resident shape / strides / bytes | Output shape / strides / bytes |
| --- | --- | --- | --- |
| `q_latent_bmm.v1` | `[1,64,256]` / `[16384,256,1]` / 32768 | `[64,192,512]` / `[98304,512,1]` / 12582912 | `[1,64,512]` / `[32768,512,1]` / 65536 |
| `value_latent_bmm.v1` | `[1,64,512]` / `[32768,512,1]` / 65536 | `[64,512,256]` / `[131072,256,1]` / 16777216 | `[1,64,256]` / `[16384,256,1]` / 32768 |

Both use `cublasGemmStridedBatchedEx(N,N)`, BF16 A/B/C, FP32 compute,
`CUBLAS_GEMM_DEFAULT_TENSOR_OP`, `CUBLAS_DEFAULT_MATH`, host alpha 1 / beta 0,
batch count 64. In column-major order:

- Q: `m/n/k=512/1/192`, `lda/ldb/ldc=512/192/512`,
  `strideA/B/C=98304/256/512`.
- Value: `m/n/k=256/1/512`, `lda/ldb/ldc=256/512/256`,
  `strideA/B/C=131072/512/256`.

For actual M=2, Q uses `n=2, ldb=16384, ldc=32768`; Value uses
`n=2, ldb=32768, ldc=16384`. The other Package-layout parameters stay unchanged.
Both outputs are directly token-major. Original Torch Q output is head-major;
only the offline verifier transposes that reference for comparison. No online
transpose, input repack or observed-weight-storage upload is introduced.

The Plugin checks the full declared Q address range; the BLAS call consumes only
the first 192 channels per 256-channel head. It does not slice/repack that input.
Package UV has no original shared-storage 192-element offset. Output goes
directly to the Runtime output: no KW-style combined row, extra 512-byte scratch,
or DtoD split. Workspace is exactly 33554432 bytes, aligned to 256, not a claim
of the vendor's minimum requirement. Other pointers and Resident offsets require
16-byte alignment. Full half-open writable ranges must not overlap inputs,
Resident data or each other; readonly sharing and adjacent ranges remain legal.
Names are opaque; no layer-ID or Oracle-sample whitelist is a routing policy.

## Ownership, setup and qualification limits

`LatentBmmActivationInput` must retain a real shared ownership control block and
its explicit current SM121/48-SM context. Creation validates every selected node,
prepares one handle and warms both operations for every allowed token count on
an owned nonblocking stream (two calls for C1, four for C2).
One temporary allocation contains workspace, a `65536*C`-byte input,
a 16777216-byte weight and a `65536*C`-byte output: 50462720 bytes for C1,
50593792 for C2. Only input/weight are initialized;
no numerical Oracle is uploaded. All temporary work is drained before successful
publication or recoverable rollback. No descriptor pointer is retained.

A per-instance mutex encloses `SetStream`, `SetWorkspace`, BatchedEx and
`SetStream(nullptr)`. The last call resets the vendor workspace and clears
borrowed bindings even on failure. Runtime must still retain all original
buffers until its original-stream completion fence, including failed enqueue,
and drain every submission before destroy. Wrong current context is rejected,
not silently migrated. Cleanup establishes/restores the owned context;
unproven drain/free/destroy/binding-reset/push/pop terminates fail closed.

The wrapper issues no launch-time allocation, synchronization, JIT, loader or
file operations. Warmup and borrowed workspace do not prove the absence of
vendor-internal allocation/loading, nor account for handle/default-pool storage.
Those remain native tracing and activation-budget gates. Host tests replace
only external Driver/cuBLAS entry points and are not numerical evidence.

`tools/native_probe.cpp` uses two instances, two explicit nonblocking streams and
two rounds, with eight actual Plugin launches, full exact-size readonly readback,
256-byte output/workspace guards, repeat equality and finite checks. All uploads
are explicitly completed before launch; poisoning uses the consumer stream.
Only `98304*C` Q/Value bytes are published after complete retirement; inactive
capacity rows must retain their poison bytes and are not called computed output.
`MIRAGE_LATENT_BMM_TRACE` adds the existing NVTX pattern: two
`latent_bmm.activation` ranges and eight `latent_bmm.online` ranges.

The offline verifier reuses the pinned measurement admission, retained-FD
Package reader and BF16 metric function. It never duplicates Q/Value outputs to
pretend they are the four observed/Package layouts. Numerical acceptance keeps
finite outputs, cosine >= 0.9999, normalized RMSE <= 0.01; bit-exact and max-abs
are recorded without tuning the BLAS algorithm. Failed execution, numerical
checks or final Package hash verification retains diagnostics but publishes no
accepted `receipt.json`. No complete-layer or ModelRuntime claim is made.

Main's scheduled Plugin runs have now reported exact equality for all 32768 Q
and 16384 Value BF16 elements, with cosine 1, normalized RMSE 0 and max-abs 0.
The device memcheck reports zero errors and zero leaks. These are the bounded
two-instance/two-stream/eight-launch runs above, not additional token, layer-3/6,
or concurrent CPU-submission coverage. Their receipts are retained on Head
below `/tmp/mirage-layer0-reference.63xssP/`:

| Run directory (`receipt.json`) | SHA-256 |
| --- | --- |
| `latent-bmm-plugin-native-release` | `adf0a1c1d497d9585ff09f0c3649e382327f6edd2b135dfc2fddf05c50d26215` |
| `latent-bmm-plugin-native-sanitized` | `9e2c7a2bec111ef625ac7b8e6b8ebf263bf6087eea38ed905a19f9027117d41c` |
| `latent-bmm-plugin-native-memcheck` | `ac631774ba0d6ac86d826ed785f54800a91d682fd82c6c3744eea6b6803d1bc7` |

Main independently rechecked all 98,304 raw output bytes per run and archived
these three receipts under `reports/glm53-753b-plan-review/`. The separate
`latent-bmm-plugin-trace-review.json` binds the all-CUDA-API trace and again checks
the traced binary's outputs. Eight online ranges contain 56 successful CUDA API
calls, eight kernels on the two supplied nonblocking streams, no online CUDA
allocation/free/code loading, and no GPU memory events between the first and
last range. Five cross-stream kernel pairs overlap; CPU submission ranges do not.
Activation's allocations/loads remain separate. This does not prove absence of
all host allocations/file access, a unique-UMA ledger, or a complete layer.

## M2 qualification (2026-09-16)

The new evidence is under `reports/glm53-753b-layer0-m2-prefix/`, not a rewrite
of the historical M1 measurements above. `latent-measurement/a` and `b` bind
two fresh original layer-0 suffix executions at positions 2048/2049, each with
28 byte-identical artifacts and unchanged frozen full-suffix/cache results.
Receipt SHAs are `2421f0b80cb3093863b814da6b29097a254c7a2d5b3a779e98d4f321cb81d1fb`
and `ea9c0a5b2093e11952be5f89c24c666448aac383bcf214069db3def1e5f36a36`.
The actual vendor log binds 33554432-byte workspaces for both original calls;
it does not expose minimum algorithm scratch or scalar values from addresses.
`check-latent-measurement.py` independently checks those logs and all raw views.

`latent-native-build/m2-{release,sanitized,memcheck}` run the actual Plugin
with real retained-FD Package UK/UV, not the observed shared-weight storage.
Each run uses two instances, two streams and eight launches. All 196608 output
bytes match the original M2 reference after the offline Q layout conversion,
including each token separately: cosine 1, NRMSE 0, max-abs 0. All three raw
SHA-256 values are `42a8b4c1808e57210f5150cb53d49be09db67b1c979065b93cff14aa3fcacfb1`.
Device memcheck reports zero errors and zero leaks. The same builds pass default
M1 in all three modes with the historical 98304 output bytes unchanged.

The verifier binds today's Package reader `a7813b2f…` independently from the
historical producer `d4f34de2…`; the old receipt is neither modified nor claimed
to originate from today's source. Full source/ELF hashes, comparison results and
raw evidence are retained in each new receipt. Linux Release and ASan/UBSan/LSan
host contract tests pass, as do seven Python verifier tests. This first set
qualifies the measured full C2/T2 case; C2/T1 and a fresh M2 trace are covered
below. Full-layer Runtime and performance gates remain separate. Historical
M1 trace evidence does not prove M2 allocation behavior.

The subsequent `m1-c2-{release,sanitized,memcheck}` runs additionally qualify
C2/T1 against real historical M1 inputs and outputs, not the first row of an
M2 reference. Only inactive input rows are padded. Active results remain exactly
the historical 98304 bytes; both inactive output rows retain `a5`, and memcheck
is clean. Full-capacity output SHA is
`2c65c83f89210b9eae5f71e61a149ef3ece1fe521daba67f3a160d4c02d47ea7`.
The small existing verifier now accepts `--capacity 2`; default C1 comparison
results remain unchanged. Five M1 verifier tests plus three M2 tests pass.

The fresh M2 all-CUDA-API trace binds the same source with NVTX instrumentation
and again matches all 196608 output bytes. Eight online ranges contain 56
successful CUDA calls and eight correlated kernels on the two caller streams;
no allocation/free/loading/synchronization API or inter-range GPU allocation
event was observed. Activation allocations and library loading remain outside
these ranges. `latent-native-build/trace-review.json` retains the raw trace,
SQLite, ELF and result hashes. The verifier parent's no-CUDA warning is separate
from the native child's unsupported Unified Memory tracing warning. This does
not prove absence of UMA migrations, host allocations or file I/O, or establish
throughput from instrumented durations.
