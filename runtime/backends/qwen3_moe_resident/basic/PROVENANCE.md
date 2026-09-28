# Qwen3 basic Resident native candidate

This directory implements the nine basic operations in the frozen
[native integration contract](../../../../docs/plans/qwen3-native-integration-contract.md)
through the existing `ResidentKernelPluginV1`. It is a first-instance native
candidate, not a complete layer, Model Plan, Qwen ModelRuntime, or numerical
qualification. No public ABI, parent CMake, GLM backend or reference is changed.

Target identity: official `Qwen/Qwen3-30B-A3B-FP8`, source revision
`d206ba732169f29bb77fbf80fc2c4b81d4d30782`, H=2048, E=128, V=151936,
legacy C=1 or batched-prefill C=1024 with actual 1<=T<=C,
SM121/48-SM GB10. Recognition/weight preparation belongs to the Offline Adapter.
These constants live only in this backend and its test fixtures.

## Sources, attribution and changes

- Numerical semantics use vLLM revision
  `487ecf187d3dfe74d2cf6119a92881dba403c219`, matching the selected normal
  reference's source pin. The locally available `vllm/ir/ops/layernorm.py` was
  read in full. Its FP32 residual/variance and BF16 narrowing semantics are
  implemented in native CUDA, not by linking/copying the Python runtime.
  [Pinned IR definitions](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/ir/ops/layernorm.py).
- Token I/O is Mirage-owned code following embedding row-copy and finite-logit
  first-index argmax semantics. Descriptor/context/rollback patterns reuse
  Mirage's existing GLM token I/O, norm, native Driver and LM-head code; the
  old GLM norm arithmetic, tensor sizes and numerical receipts are not reused.
- Top8 is a narrow adaptation of the same pinned vLLM
  [topkGating implementation](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/moe/topk_softmax_kernels.cu),
  itself derived from NVIDIA TensorRT-LLM v0.7.1. Its vLLM/NVIDIA copyright
  notices remain in the CUDA source and Apache-2.0 is retained in
  [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt).
  Changes: fixed BF16 rows, 128 Experts, eight results per row, no bias,
  padding, EP range, routed scaling, source-row tensor, Torch dispatcher or
  generic template family. Only 16 active lanes in each 32-thread row block run;
  the explicit shuffle mask is `0xffff`. Nonfinite real-token inputs trap
  before that row's output writes instead of using upstream graph-padding
  sanitation. Other submitted rows may already have written; a failed forward
  must never publish its partial outputs.
- `cmake/embed_cubin.cmake` is a small namespace adaptation of Mirage's
  existing build-only ELF embedding helper. It records source/cubin hashes;
  it is not a new package/receipt publisher or an independent artifact attestor.
- cuBLAS is used through the installed native Driver/cuBLAS libraries. No
  vendor implementation code is copied. Record actual library/compiler hashes
  with each native qualification. This directory does not authenticate the
  reference's provider merely by using the same library interface.

No Torch, Python, vLLM extension, checkpoint parser, JIT, online weight cast,
repack, or source read appears in Plugin activation/launch. The raw native test
entry reads already-prepared fixture operands before execution only.

The [batched-prefill slice](../../../../docs/plans/qwen3-batched-prefill.md)
adds row dispatch only: original norm/Top8 per-row arithmetic, weight layouts,
kernel IDs and v1 ABI are retained. New source/cubin/Plan identities must not
overwrite or inherit numerical qualification from the retained M1 artifacts.

## Exact logical ports and arithmetic

Every kernel ID has prefix `qwen3_moe.` and suffix `.v1`; every descriptor has
target `sm_121`, workspace alignment 256 and contiguous element strides, with
all unused trailing shape/stride axes zero. Resident offsets must be 16-aligned
and overflow-safe. They are already resolved in launch pointers, not added twice.

| Operation | Inputs | Output | Mutable state | Resident operand | Workspace |
|---|---|---|---|---|---|
| embedding | I64 `[C]` | BF16 `[C,2048]` | none | BF16 `[151936,2048]` | C=1: 0; C=1024: 256 B |
| initialize_residual_rmsnorm | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 gamma `[2048]` | 0 |
| input_residual_rmsnorm | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 gamma `[2048]` | 0 |
| post_attention_residual_rmsnorm | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 `[C,2048]` | BF16 gamma `[2048]` | 0 |
| final_rmsnorm | two BF16 `[C,2048]`, read row T-1 | BF16 `[1,2048]` | none | BF16 gamma `[2048]` | 0 |
| router_gate | BF16 `[C,2048]` | BF16 `[C,128]` | none | BF16 `[128,2048]` | 33,554,432 B |
| router_softmax_top8 | BF16 `[C,128]` | I32 `[C,8]`, then F32 `[C,8]` | none | none | 0 |
| lm_head | BF16 `[1,2048]` | BF16 `[1,151936]` | none | BF16 `[151936,2048]` | 33,554,432 B |
| greedy_argmax | BF16 `[1,151936]` | I64 `[1]` | none | none | 0 |

C is exactly 1 or 1024, not an arbitrary maximum. All row ports on a node must
share C, except final norm's singleton output. Launch touches only [0,T) rows;
inactive capacity rows remain unchanged and may contain invalid/NaN poison.
Head/greedy descriptors remain singleton but receive the complete forward's T.
They accept T up to the maximum row capacity selected in this same Basic
instance; an isolated legacy instance still rejects T>1. Launch additionally
requires the operation/capacity pair admitted by create, so swapping an
unprepared C=1024 descriptor into a C=1 instance cannot bypass preloading.

Norm epsilon is `1e-6`. The initialize operation copies input BF16 bits into
residual on **every** launch, regardless of position/session. Add variants keep
the FP32 input+residual values in registers through FP32 square/variance and
normalization; the separate residual store narrows to BF16. Final norm does
not modify either input. The normalized value narrows to BF16 **before** the
gamma product, which narrows again to BF16. It never substitutes the GLM
rounded-residual-before-variance or single-cast normalize×gamma algorithm.
The candidate uses 256-thread reduction with eight values per thread and an
explicit tree; reduction/provider composition against the normal fused IR path
remains to be measured. Compiler contraction is disabled, no fast-math flag is
silently enabled, and `rsqrtf` still needs native numerical comparison.

Router/head use bias-free `cublasGemmEx(CUBLAS_OP_T,CUBLAS_OP_N,width,rows,2048)`,
with rows=T for gate and rows=1 for head, BF16 A/B/C,
`lda=ldb=2048`, `ldc=width`, FP32 compute, host alpha=1/beta=0,
`CUBLAS_DEFAULT_MATH`, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`. The row-major Resident
weight is consumed directly through transpose semantics, not restacked. The
32-MiB supplied workspace is a conservative candidate budget, not a measured
minimum or inherited GLM qualification. Native full-output parity is still open.
Gate launches a single batch GEMM, never a host loop of T M1 GEMMs.

Top8 follows the pinned BF16/E128 specialization's 16-lane group, eight
contiguous values per lane, FP32 max/subtract/exp/sum/reciprocal/softmax, and
XOR reduction order 8/4/2/1. Repeated maxima prefer smaller Expert IDs. The eight
selected scores are summed in route order; all are multiplied by the reciprocal
selected sum. Ordered I32 IDs and F32 weights remain separate. This is neither
sigmoid routing nor top-k-only softmax. GPU parity and normal provider selection
are not established by this source inspection.

Embedding is a BF16-bit row copy. T=1 preserves the original single kernel,
including from a C=1024 descriptor. For T>1, one prevalidation CTA scans only
the T token IDs and sets a flag in supplied workspace before T gather CTAs run
on the same stream. No embedding output can race validation of another row.
Greedy rejects every NaN/Inf and chooses the
lowest vocabulary ID on equal finite values, including signed zero. Invalid
device tokens and nonfinite selection input trap; the caller must observe the
CUDA completion error and retire/rebuild the context. A session reset cannot
recover a context-fatal error. Such tests must run in separate processes.

## Lifetime, loading and error contract

Register `basic_plugin()` with immutable `BasicActivationInput{expected_context,
context_owner}`. Create validates all selected descriptors, accepts only the
current owned SM121/48-SM context, retains its owner, loads one embedded ELF and
preloads only selected functions using `cuFuncLoad`. Selected BLAS operations
share one prepared handle and a short host submission mutex. Gate shapes for
every T=1..selected gate capacity and the single selected head shape are warmed
before publication. Warmup allocates the full largest selected
BF16 weight/input/output plus supplied workspace and drains before freeing it,
including failed/partial enqueue paths. It is preparation, not an Oracle.

Launch rejects wrong tokens, special/null stream values, null/misaligned/
overflowing ranges, write/read or write/write overlap, incompatible descriptors,
unselected operation/capacity pairs, and foreign context before enqueue. Read/read aliases
are allowed. BF16 pointers have natural 2-byte alignment except GEMM pointers,
which require 16; I32/F32 require 4 and I64 require 8. BLAS workspace requires 256.
Unused Runtime pointer arrays/workspace are not dereferenced.

No explicit CUDA/C++ allocation, native load, synchronization, JIT or repack is
performed by launch. BLAS binds stream then workspace and clears both borrowed
handle bindings after submission, including failure. Clearing bindings is not
completion: Runtime must retain and drain every borrowed view before destroy.
No C++ exception crosses a v1 callback. Unproven drain, failed native retirement,
or lost context restoration terminates instead of releasing active resources.
Driver/cuBLAS internal lazy allocations need independent actual-device tracing;
host fakes do not establish their absence.

## Build, raw fixture entry and outstanding acceptance

Host contract tests replace only external CUDA/cuBLAS calls and do no tensor
arithmetic. They use the real v1 callbacks, descriptor validation and native
ownership/submission code. The development sequence ran failing tests before
implementing descriptor, lifetime, BLAS and Top8 slices. Host passes are not GPU
numerical, device memory-safety, Package or complete ModelRuntime passes.

Standalone host build:

```sh
cmake -S runtime/backends/qwen3_moe_resident/basic -B /tmp/qwen-basic-host -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/qwen-basic-host -j2
ctest --test-dir /tmp/qwen-basic-host --no-tests=error --output-on-failure
```

For Main's native build, set `MIRAGE_QWEN3_MOE_BASIC_ENABLE_CUDA=ON` with CUDA
13+. CMake invokes NVCC `--cubin -arch=sm_121 -std=c++17 -O3 --fmad=false` and
embeds the ELF into the native C++ library. Main must inspect the resulting
artifact, its actual architecture/no-PTX contents and all source/library pins.
Targets: `mirage_qwen3_moe_basic_plugin`, `mirage_qwen3_moe_basic_native_probe`.
Parent CMake and registry/Plan integration remain Main-owned.

```text
native_probe FULL_KERNEL_ID RAW_FIXTURE_DIRECTORY NEW_OUTPUT_DIRECTORY [REPETITIONS [CAPACITY TOKENS]]
```

The directory supplies `input0.bin`, optional `input1.bin`, optional
`weight0.bin` and optional `state0.bin` according to the table, with exact raw
byte sizes. Omitted capacity/tokens retain C=1/T=1. For a batch fixture pass
`2 1024 T`; head/greedy fixtures still have singleton raw files. Their probe
selects an additional never-executed C=1024 norm descriptor to reproduce the
real shared-instance forward-T admission. Initialize norm also requires a poisonable `state0.bin` fixture to
show that initialization ignores its old values. No expected outputs are read.
Use original finalized/reference captures, not checkpoint-layout FP8 operands.
The harness validates bounded regular-file identity/size, preallocates native
buffers/guards, executes only the real Plugin, checks complete read-only bytes
and output/state guards and inactive-row byte preservation, resets mutable input for identical-operand repetition,
and emits `output0.bin`, optional `output1.bin`/`state0.bin` after native scope
retirement. Its receipt explicitly says `numerical_reference_checked=false`.
Output files must be new; no fixture/reference/Package file is overwritten.

Main must compare these computed bytes with the unchanged normal reference:
all four norm ports including cancellation/rounding-sensitive sums and gamma,
embedding boundary tokens, greedy ties/nonfinite fresh-process failures,
Top8 exact ordered IDs and FP32 weights (ties/near ties), and complete BF16
router/head outputs. Then compose against actual normal fused providers and
the complete layer/48-layer ModelRuntime. Preserve any first difference and
fix the native candidate; do not change the reference or weaken the gate.
