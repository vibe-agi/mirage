# Native kernel decision matrix for official GLM-5.3 FP8

Status: implementation decision; bounded integrated GB10 FFN Bridge passed, full layers open  
Target: `zai-org/GLM-5.3@187fb9fff6319062325ff825627ef6db084d9bc6`  
Reference runtime: `vllm-project/vllm@487ecf187d3dfe74d2cf6119a92881dba403c219`  
Target device: NVIDIA GB10, compute capability 12.1 (`sm_121`)

This document closes the P1 decision matrix in the
[native execution workplan](../plans/glm53-753b-native-execution-workplan.md).
It does **not** claim that M5 is complete. The direct-layout scalar correctness
backend and the production rooted DeepGEMM AOT data plane have now run on GB10.
Their fixed-route and shared-only evidence is now supplemented by an independently
checked real-Router/PackageRuntime integrated FFN Bridge. None establishes a
complete layer. See the [verification scope](#current-verification-state) below.

The subsequent [QKV-A operator gate](../../reports/glm53-753b-plan-review/README.md#p6-measured-qkv-a-native-projection)
also passes on GB10: native M=1 normal-NT uses AB swap, F=2 split-K and a
32,768-byte preallocated workspace, including **192 full input-scale bytes** and
20,992 FP32 intermediate bytes. Both those intermediates and all 2,624 BF16
outputs match the unified Worker reference exactly; Release/ASan/UBSan each
pass 30/30 integrated tests, with clean isolated device memcheck. This implements
row 3 only, not other DeepGEMM shapes or a complete layer. Old zero-workspace
Plans cannot activate this Plugin. Row 4's [current qualified KW measurement](../../reports/glm53-753b-plan-review/kw-package-measurement-qualified-elf.json)
now identifies public `cublasGemmEx`, BF16 operands/output, FP32 compute,
default math and the reference's 32 MiB caller workspace. The isolated native
Plugin now matches all 160 BF16 values and both split outputs in 100 launches
per harness; root Release/ASan/UBSan each pass 31/31 tests and device memcheck is
clean. The bounded trace verifies two nondefault streams and zero online CUDA
allocation/loading calls, but observes no overlapping execution and cannot
establish complete native/UMA accounting. See the
[qualified scope](../../reports/glm53-753b-plan-review/README.md#p6-kw-native-plugin-and-reference-refresh).
Do not replace
this measured call with a guessed public cuBLASLt algorithm. The Adapter now
declares 33,554,944 KW workspace bytes (32 MiB plus a 512-byte output region);
archived zero-workspace Packages also need this bounded v1 correction.
Those test totals record the initial operator gates. The
[latest safety regression](../../reports/glm53-753b-plan-review/README.md#p6-upload-ordering-and-native-tma-alignment)
includes the formal Norm/RoPE Plugin, correct SDK TMA alignment and explicit
fixture upload dependencies: 32/32 root tests in Release and ASan/UBSan, with
fresh QKV/KW/Norm-RoPE native numerical and device-memcheck results. Earlier
passes are not evidence that the superseded 64-byte TMA object alignment was safe.

## Decisions that change the implementation

1. DeepGEMM at the pinned revisions is not a native library that Mirage can
   link in its online runtime. Its public C++ surface takes `torch::Tensor`, its
   extension is CPython-specific, and its CUDA kernels are JIT compiled. vLLM
   explicitly tracks AOT compilation as unfinished work in
   [issue 42431](https://github.com/vllm-project/vllm/issues/42431) and in its
   [DeepGEMM CMake integration](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/cmake/external_projects/deepgemm.cmake).
   Mirage therefore splits DeepGEMM into an offline AOT producer and a small
   CUDA Driver launch backend. It does not carry DeepGEMM's Python, Torch, or
   JIT lifecycle into `ModelRuntime`.
2. The upstream grouped-MoE kernel requires one contiguous weight tensor
   `[G,N,K]`. Mirage's cache intentionally contains independently faulted,
   interleaved 38,043,648-byte Expert Blocks. Packing eight selected Blocks
   into a temporary grouped tensor would copy about 290 MiB per decoded token
   and violate the no-online-repack invariant. The exact first implementation
   therefore quantizes the hidden row once and launches the ordinary AOT
   DeepGEMM twice per active Expert page, with Plugin-owned SwiGLU, requantize,
   and FP32 weighted reduction. A pointer-indirect grouped kernel is a later
   performance optimization, not a correctness prerequisite.
3. The pinned `GateLinear` does not classify SM120/SM121 as eligible for its
   specialized or cuBLAS router tiers. On GB10 it falls through to
   `ReplicatedLinear/F.linear`, produces a BF16 GEMM result, and only then casts
   it to FP32. A direct BF16-by-BF16-to-FP32 cuBLASLt epilogue is not numerically
   identical. Mirage must first reproduce **BF16 D followed by BF16-to-FP32**;
   direct FP32 output is allowed only after an independent full route oracle
   proves that it preserves every Expert ID.
4. FlashInfer 0.6.17 does contain the exact GLM sparse-MLA family. Its
   `DSV3_2/GLM_NSA` path instantiates `d_qk=576`, `topk=2048`, and 8/16/32/64/128
   heads for decode; prefill also instantiates GLM `topk=2048`. The open DSV4
   fall-through problem in
   [FlashInfer issue 4541](https://github.com/flashinfer-ai/flashinfer/issues/4541)
   concerns the separate `d_qk=512` DSV4 dispatcher and is not a GLM blocker.
5. Router scoring and complete routed-Expert execution are resident operations
   at the model-graph level, but only the latter needs an Expert-fault seam.
   Dispatch, permutation, two GEMMs, activation, requantization, and weighted
   reduction remain one model Plugin operation. Generic Runtime must not
   interpret any of those steps.
6. Dense/shared and routed SwiGLU are different numerical paths at this pin.
   `DeepseekV2MLP` uses `SiluAndMul`: SiLU is rounded to BF16 **before** multiplying
   by `up`, the product is rounded to BF16, then the next FP8 linear invokes the
   native packed group-128 quantizer. Routed `DeepGemmExperts` instead calls
   `_silu_mul_quant_fp8_packed_kernel`: SiLU and multiply stay FP32 until the
   product's BF16 rounding, followed by Triton's scale calculation and packing.
   Shared/dense use native exponent/mantissa UE8M0 rounding, not the routed
   activation's `ceil(log2)`/`exp2` path. Preserve both the BF16 round points and
   each quantizer's arithmetic; identical shapes/packed output do not justify
   reusing the routed glue for dense/shared.
7. RMSNorm's Python class name is not its numerical provider. The pinned IR
   defaults to `native` unless the worker's resolved priority is installed.
   P6's isolated Norm Oracle must observe `vllm_c` dispatch on every call,
   with TP=1 and batch invariance disabled. Earlier layer-streamed reference
   receipts are not silently relabeled as this native-kernel profile.
8. RoPE is an explicit shared Resident operand, not Runtime-generated state.
   The official CUDA/BF16 constructor uses rotary dimension 64 and theta
   8,000,000; its `[1048576,64]` table is rounded to BF16. The bounded Plan
   stores a `[128,64]` prefix once (16,384 bytes), shared by attention and
   indexer consumers. Two fresh CUDA captures produced identical prefix
   bytes and complete-table hashes. CPU trigonometry is not this byte Oracle.
9. MLA cache scales and indexer scales are different formats: MLA uses four
   ordinary FP32 group-128 scales in its 656-byte AoS record; indexer scales
   are FP32 powers of two, in a separate 256-byte scale plane following the
   8,192-byte key plane of each 64-slot block. A 132-byte-per-token size does
   not imply a 132-byte AoS stride. Preserve the index-query weight's two
   ordered scale multiplications rather than algebraically folding them.

## Frozen upstream set

| Component | Immutable source | License | What Mirage uses |
|---|---|---|---|
| vLLM | [`487ecf187`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219) | Apache-2.0 | Reference call graph, vLLM CUDA kernels selected below, numerical oracle only; never an online dependency. |
| DeepGEMM | [`8b1392b97`](https://github.com/deepseek-ai/DeepGEMM/tree/8b1392b978f5a03c828dd1711090d7fb50958b8a) (`2.6.1`) | MIT | Offline code generation/heuristics and SM120 kernel source; generated cubins plus a pure Driver-API launcher online. |
| DeepGEMM CUTLASS submodule | [`f3fde5837`](https://github.com/NVIDIA/cutlass/tree/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8) | BSD-3-Clause | Build-only headers for the pinned DeepGEMM generator. |
| vLLM CUTLASS | [`da5e086da`](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) (`4.4.2`) | BSD-3-Clause | Build-time CuTe DSL/AOT source for fused query kernels where accepted. |
| FlashInfer | [`a0a6b019b`](https://github.com/flashinfer-ai/flashinfer/tree/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7) (`0.6.17`) | Project umbrella Apache-2.0 plus NOTICE; selected NVIDIA sparse-MLA files are BSD-3-Clause | Compile/link the raw SM120 sparse-MLA CUDA implementation with a thin C++ wrapper; no TVM FFI or Python online. Preserve both the selected files' BSD headers/terms and the project-level license/NOTICE. |
| cuBLAS / cuBLASLt / CUDA Driver | CUDA 13.0 reference compiler; loaded cuBLAS 13.1.1.3 libraries independently hash-bound by the KW measurement | NVIDIA CUDA Toolkit EULA | Native BF16 GEMM/BMM and loading/launching frozen cubins. KW uses the measured public `cublasGemmEx` call; other shapes must be measured separately. Caller-owned workspace and activation-time function loading are required. |

The reference image reports CUDA 13.0, Torch `2.13.0+cu130`, Triton 3.7.1,
FlashInfer 0.6.17, 48 SMs, and capability 12.1. These versions describe the
oracle environment; Torch and Triton are not Mirage runtime dependencies.

Primary source anchors used for the decisive paths are the pinned vLLM
[DeepGemmExperts](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py),
[GateLinear](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/router/gate_linear.py),
[grouped Top-K](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/router/grouped_topk_router.py),
and [GLM/DSv3.2 fused kernels](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/deepseek_v32/common/kernels.py);
the dense/shared
[DeepseekV2MLP](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/deepseek_v2.py#L232-L276)
and [native SiLU/multiply](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/activation_kernels.cu#L20-L75)
versus the routed [packed Triton activation/quantizer](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L180-L213);
DeepGEMM's pinned
[SM120 FP8 implementation](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp)
and [Driver loader](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit/handle.hpp);
and FlashInfer's pinned
[GLM/DSv3.2 decode dispatcher](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/csrc/sparse_mla_sm120_decode_dsv3_2.cu)
and [prefill dispatcher](https://github.com/flashinfer-ai/flashinfer/blob/a0a6b019b9b27d49d209f85d028a1ae5a9b347d7/csrc/sparse_mla_sm120_prefill.cu).

## Adoption vocabulary

- **Link**: call an upstream, independently buildable native library.
- **Build/AOT**: use the pinned generator or DSL only during package/kernel
  Build and ship immutable native code plus a launch recipe.
- **Thin wrapper**: retain the upstream native kernel and replace its
  Torch/FFI entry with raw pointers, explicit shapes, and caller-owned buffers.
- **Port**: move a narrowly scoped upstream native algorithm behind Mirage's
  Plugin, preserving license and provenance.
- **Own**: a small independent CUDA implementation whose oracle remains the
  pinned upstream path.

## Native operation families (23 v1 Kernel IDs)

The input-norm family now has two explicit IDs: one first-layer initializer
and one residual-add operation for the remaining layers. Both execute on every
token; Generic Runtime does not branch on layer or position. This is a v1
semantic correction, not a new architecture or proof that either kernel runs.

Every allocation statement below distinguishes the pinned vLLM wrapper from
the selected Mirage launch path. All output, temporary, KV, and workspace
buffers in Mirage are allocated during activation/session creation. `launch`
may enqueue copies or kernels but may not JIT, call Python/Torch, parse model
files, repack resident weights, or allocate CUDA memory.

| # | Mirage operation and pinned vLLM call chain | Physical operands and result | Workspace and allocation behavior | JIT / pure C++ / GB10 | Decision and license |
|---:|---|---|---|---|---|
| 1 | `embedding.v1`: `UnquantizedEmbeddingMethod.embedding` → `torch.nn.functional.embedding` → ATen CUDA gather | I64 token IDs; BF16 row-major weight `[154880,6144]`; BF16 contiguous `[T,6144]` | vLLM allocates the result through Torch; kernel needs no opaque workspace. Mirage receives a preallocated output. | Upstream framework dispatch, no source JIT; not directly usable without ATen. Straightforward on SM121. | **Own** bounds-checked row gather and TP slice handling if enabled. Oracle: ATen. Mirage code license. |
| 2 | `initialize_residual_rmsnorm.v1` / `input_residual_rmsnorm.v1`: `RMSNorm.forward_cuda` → plain RMSNorm or `ops.fused_add_rms_norm` → vLLM `layernorm_kernels.cu` | BF16 hidden/residual `[T,6144]`, BF16 gamma; F32 norm reduction. Initializer overwrites residual from the current embedding and normalizes without add; later layers add residual. Official epsilon is 1e-5. | No explicit workspace; Torch wrapper owns tensors. Raw kernel does not allocate. | AOT CUDA in vLLM extension; raw C++/CUDA wrapper is viable on SM121. | **Port/thin wrapper**; preserve Apache-2.0. No position-zero initialization shortcut. Optional TP collective belongs to a later communication Plugin. |
| 3 | `fp8_qkv_a.v1`: `Fp8LinearMethod.apply` → `DeepGemmFp8BlockScaledMMKernel` → dynamic group-128 quant → DeepGEMM normal NT | BF16 `[T,6144]`; FP8 E4M3 weight `[2624,6144]`; packed UE8M0 I32 scale `[2624,12]`, element strides `[1,2624]`; BF16 `[T,2624]` split 2048/512/64 | Upstream allocates activation quant/scales/output and transforms scales. Mirage stores finalized weight/scales and preallocates activation quant, packed scales, and output. | Pinned DeepGEMM is runtime-JIT and Torch-bound; its SM120 kernel supports GB10. Frozen cubin is pure Driver-API launchable. | **Build/AOT + thin launcher** DeepGEMM; vLLM Apache reference, DeepGEMM MIT, CUTLASS BSD. No online scale transform. |
| 4 | `full_indexer_kw.v1`: actual `MergedColumnParallelLinear` → `UnquantizedLinearMethod` → `default_unquantized_gemm/F.linear` → public `cublasGemmEx` | BF16 row-major weight `[160,6144]`, BF16 hidden; M=1 BF16 `[1,160]` split to key `[1,128]` and weights `[1,32]` | Measured reference configures 32 MiB vendor workspace; this is not a claim that the selected algorithm needs all of it. Mirage reserves 33,554,944 aligned bytes including the combined row. Create owns/prewarms the handle; launch serializes handle submission and uses caller-owned stream/workspace. The fixed-case trace sees zero online CUDA allocation/loading calls, not a full UMA ledger. | Pure C++ library call on GB10. Cold native tracing observed library loads, so activation prepares them before online launch. | **Link cuBLAS**, exactly T/N, M=160/N=1/K=6144, BF16 A/B/C, FP32 compute, default math, `CUBLAS_GEMM_DEFAULT_TENSOR_OP`. Isolated native parity/memcheck and host lifecycle tests passed; real-device overlapping submissions and full-layer integration remain open. No source redistribution. |
| 5 | `fused_norm_rope_cache.v1`: `fused_norm_rope` → Triton `_fused_norm_rope_kernel` | BF16 q/kv/kpe and position; full-indexer K LayerNorm uses FP32 gamma/bias, epsilon 1e-6, then FP32 RoPE without intermediate BF16 rounding. Writes packed U8 MLA 656 bytes/position and index-key 132 bytes on 21 owner layers; BF16 q output. | Caller-owned output/caches, zero node workspace; captured kernel needs 16B dynamic shared memory and zero implicit scratch. Full-indexer M=1, 128-slot envelope only. | Two independent offline captures yield one identical sm_121a ELF/no PTX and exact 37-parameter ABI. Three raw Driver modes plus the formal Resident Plugin pass bit-exact Q/cache parity and isolated device memcheck. | **Build/AOT + thin Driver launcher**, bounded position-0 full-indexer Plugin gate passed. Other positions/no-indexer variant and full-layer gates remain open. A separately rounded BF16 LayerNorm output is not equivalent. vLLM Apache/Triton build-tool provenance retained. |
| 6 | `fp8_q_b.v1`: observed original FP8 linear → native packed quant → DeepGEMM normal NT | BF16 `[1,2048]`; FP8 weight `[16384,2048]`; packed scale `[16384,4]`, strides `[1,16384]`; BF16 `[1,64,256]` | 2,112-byte workspace: 2,048 FP8 + full 64-byte input-scale footprint, not its 52-byte logical span. Measured F1 needs no split-K scratch/reducer. | Observed 48×384 GEMM, 98,816B smem, SM120f AOT. Two captures have identical numerical artifacts; original cubins differ only in internal symbol names. Three fresh CMake builds pass with short seed `0xea281c6` and fixed resolved source path; the earlier long seed has six counterexamples. | **Build/AOT + thin launcher** DeepGEMM. Reference/compiled-ABI capture and isolated build gates pass; formal Plugin numerical/device gate remains open. Reuse shared quantizer, no online repack. |
| 7 | `q_latent_bmm.v1`: actual `torch.bmm(q_nope, W_UK_T).transpose(0,1)` → public `cublasGemmStridedBatchedEx` | BF16 `q_nope[64,T,192]`, BF16 `W_UK_T[64,192,512]`; actual weight strides `[448,1,28672]`, versus finalized Package `[98304,512,1]`; BF16 `[64,T,512]`, then view `[T,64,512]` | Actual M1 reference sets 32 MiB workspace. This is a configured bound, not a measured minimum. Output/workspace must be preallocated and declared per node. | Observed T/N, m=512/n=1/k=192, batch=64, BF16 A/B/C, FP32 compute, default math, algorithm 99. Formal Plugin trace observes one cuBLAS CUTLASS WMMA kernel per call, no online CUDA allocation/loading in the bounded case. | **Link cuBLAS**. Contiguous Package requires N/N, lda=512, strideA=98304, not the original lda=28672/strideA=448. Actual Package operands now pass the formal two-ID Plugin bit-exact Release/ASan/UBSan/device memcheck and stream/API-trace gates. Complete ModelRuntime activation remains open. No online repack. |
| 8 | `fp8_indexer_q_b.v1`: observed original FP8 linear → quant → DeepGEMM normal NT | BF16 `[1,2048]`; FP8 weight `[4096,2048]`; packed scale `[4096,4]`, strides `[1,4096]`; BF16 `[1,32,128]` | Measured F1 shares #6's 2,112-byte quant/full-scale workspace, not QKV-A's split-K workspace. The current Plan's zero reservation still needs correction before activation. | Actual reference, original source and allocated cubin sections match #6; runtime M and W/SF/CD maps differ. Query consumes the same 8,192 result bytes. | **Reuse #6's AOT launcher**, not another implementation. Native indexer Plugin execution remains open, as does #6's repeatability gate. |
| 9 | `fused_query_rope_quant.v1`: actual `fused_q` → Triton `_fused_q_kernel` and unchanged BF16 backend concat; `supports_quant_query_input=false` | BF16 q_pe/q_latent and explicit BF16 RoPE table; full-indexer BF16 q/weights; BF16 MLA query `[1,64,576]`, FP8 index q `[1,32,128]`, F32 adjusted weights `[1,32]` | Three caller-owned outputs, zero node workspace. Driver 2D copies materialize concat; the Plan variant writes RoPE directly into the query suffix. All resources preallocated. | Two captures have identical 34 artifacts and one sm_121a ELF/no PTX, 32 parameters, grid `[3,1,32]`, block `[32,1,1]`, zero smem. Pure Driver original/Plan layouts and the actual two-instance Resident Plugin, guarded/exact-size, pass byte-exact Release/ASan/UBSan and device memcheck (311,808 bytes per run). | **Embed the original offline-compiled cubin + thin Driver wrapper**, no rewritten math or new kernel. The bounded full-indexer position-0 Plugin numerical/memory gate passes; eight source-anchored API envelopes also have zero observed allocation/loading/sync calls and correct nonblocking-stream placement. Nonzero/shared-indexer variants, hidden Driver internals, UMA and full-layer integration remain open. vLLM Apache/Triton MIT and exact compiler/source/license evidence retained. |
| 10 | `sparse_indexer_topk.v1`: `sparse_attn_indexer` → DeepGEMM `mqa_logits` → vLLM persistent/radix Top-K CUDA | FP8 query/key cache with packed scales, F32 score weights; I32 positions `[T,2048]`; logits are a regular transient. Exact first-index/tie semantics are part of the oracle | 1,048,576-byte vLLM radix/persistent Top-K workspace per active ubatch. vLLM/Torch also allocates gathered keys/scales/logits. Mirage declares all four classes explicitly and reuses one preallocated workspace. | DeepGEMM logits are JIT/Torch-bound; vLLM Top-K is AOT CUDA. Both have SM120 paths. Raw Top-K kernel is viable after removing Torch entry wrappers. | **Build/AOT** DeepGEMM MQA logits; **port/thin wrapper** vLLM `topk.cu`/`persistent_topk.cuh`. DeepGEMM MIT, vLLM Apache. |
| 11 | `sparse_mla_attention.v1`: vLLM `FlashInferMLASparseSM120Impl.forward_mqa` → FlashInfer `trtllm_batch_decode_sparse_mla` → `launch_sparse_mla_decode_dsv3_2` / prefill dispatcher | BF16 query `[T,64,576]`, packed U8 KV records `[*,656]`, I32 selected positions `[T,2048]`; BF16 latent value `[T,64,512]`, F32 LSE. `ModelType::GLM_NSA`, page block 64 | Reference wrapper lazily owns 413,138,944 bytes process-wide and allocates output/index conversion. Raw FlashInfer launch consumes caller `mid_out`, `mid_lse`, output, LSE and performs no `cudaMalloc`; it does query/set device attributes, which Mirage moves/caches at activation. | Native CUDA templates, not JIT at the selected raw surface. The pinned DSV3.2/GLM decode has all `topk=2048` instantiations; prefill has the same GLM specialization. Pure C++ wrapper is viable on SM121. | **Compile/link selected FlashInfer sources + thin wrapper**. Preserve the NVIDIA BSD-3-Clause file headers/terms and FlashInfer's umbrella Apache-2.0/NOTICE. Exclude TVM FFI/Python. |
| 12 | `value_latent_bmm.v1`: actual `torch.bmm(x, W_UV, out=out)` → public `cublasGemmStridedBatchedEx` | BF16 latent `[64,T,512]`, BF16 `W_UV[64,512,256]`; actual weight strides `[448,28672,1]`, storage offset 192, versus finalized Package `[131072,256,1]`; BF16 `[64,T,256]` viewed `[T,64,256]` | Actual reference sets 32 MiB workspace and writes the original `out` object. Same explicit budget policy as #7; workspace is not proven minimal. | Observed N/N, m=256/n=1/k=512, batch=64, BF16 A/B/C, FP32 compute, default math, algorithm 99. | **Link cuBLAS**. Contiguous Package requires lda=256/strideA=131072 and no extra 192-element offset. Same formal Plugin numerical/device/API-trace gate as #7; actual Package output is bit-exact. Full layer, arbitrary positions and unique-UMA accounting remain open. |
| 13 | `fp8_attention_output.v1`: FP8 linear → quant → DeepGEMM normal NT | BF16 `[T,16384]`; FP8 weight `[6144,16384]`; packed scale `[6144,32]`, strides `[1,6144]`; BF16 `[T,6144]` | Same as #3. | Same as #3. | **Build/AOT + thin launcher** DeepGEMM. |
| 14 | `post_attention_residual_rmsnorm.v1`: same vLLM fused add+RMSNorm path as #2 | BF16 `[T,6144]`, BF16 gamma; updates residual; F32 norm reduction | No opaque workspace. | AOT CUDA, pure native wrapper viable, SM121. | **Reuse the #2 port**; vLLM Apache. |
| 15 | `fp8_dense_swiglu.v1`: `DeepseekV2MLP.forward` → FP8 gate/up linear → `SiluAndMul` → FP8 down linear with native packed input quant | Gate/up FP8 `[24576,6144]`, packed scales `[24576,12]`; down FP8 `[6144,12288]`, packed scales `[6144,24]`; BF16 SiLU result, BF16 SiLU-times-up result, BF16 output | Upstream Torch owns quant/intermediate/output. Mirage Plan supplies activation quant/scales, BF16 GEMM1, FP8 activation, scales, GEMM2 output, and any AOT-kernel workspace. | DeepGEMM is JIT/Torch-bound. The activation is native `SiluAndMul`, not routed packed Triton; the down linear separately uses native group-128 packed UE8M0 quantization. The larger dense GEMM shapes still need their own AOT recipes and oracle. | **Build/AOT DeepGEMM twice + port/own AOT native SiLU/multiply and packed quant semantics**, preserving both BF16 round points. Reuse the shared semantic family, not routed activation glue. DeepGEMM MIT/CUTLASS BSD; vLLM reference Apache. |
| 16 | `router_gate_fp32.v1`: `GateLinear.forward`; on pinned GB10 it bypasses CuTe/specialized/cuBLAS tiers → `ReplicatedLinear/F.linear` → BF16 result → FP32 cast | BF16 hidden `[T,6144]`, BF16 row-major weight `[256,6144]`; semantically BF16 temporary `[T,256]`, then F32 logits `[T,256]` | vLLM allocates BF16 output and F32 cast. Current Mirage M=1 candidate stages BF16 in the first 512 bytes of the preallocated F32 output, then expands in place; zero node workspace. | The current AOT candidate ports vLLM's fixed Router GEMM, which is not the actual GB10 `F.linear` dispatch tier. BF16 D alone does not establish equivalent reduction. | Existing **port + own cast** has only the fixed-official-input Router gate below; broader route parity remains open. If that candidate fails the complete-layer gate, measure and link the actual `F.linear` BLAS call with BF16 D then cast; do not assume it uses cuBLASLt. Direct F32 D is not accepted. |
| 17 | `router_sigmoid_noaux_topk.v1`: `GroupedTopKRouter` → `ops.grouped_topk` → vLLM `grouped_topk_kernels.cu` | F32 logits/correction bias `[T,256]`; sigmoid, corrected group selection, unbiased gather, normalize, scale 2.5; I32 IDs `[T,8]`, F32 weights `[T,8]` | Outputs caller-owned; no opaque workspace or launch-time allocation. | Mirage's fixed M=1, one-group implementation is AOT CUDA following the pinned native semantics. | **Own fixed-shape CUDA**, vLLM Apache semantic reference. The fixed official input passes; broader ID/tie/weight equivalence is not inferred from it. |
| 18 | `fp8_routed_expert.v1`: `RoutedExperts.forward_modular` → `DeepGemmExperts.apply` → packed native input quant → Triton `deepgemm_moe_permute` → grouped w13 → Triton packed SwiGLU/requant → grouped w2 → Triton `deepgemm_unpermute_and_reduce` | Inputs BF16 hidden `[T,6144]`, I32 IDs/F32 weights `[T,8]`. Each directly faulted Block has four final views: FP8 w13 `[4096,6144]` at 0; I32 scale `[4096,12]`, strides `[1,4096]`, at 25,165,824; FP8 w2 `[6144,2048]` at 25,362,432; I32 scale `[6144,4]`, strides `[1,6144]`, at 37,945,344. Total 38,043,648 bytes. BF16 output `[T,6144]` | Frozen one-token Top-8 node workspace remains 12,582,912 bytes. The current private AOT layout uses a 115,200-byte prefix, including full 192/64-byte input/activation scale footprints. Upstream grouped workspace/permutation allocations are not reproduced online; no weight copy or repack. | Upstream grouped DeepGEMM is JIT/Torch and assumes contiguous `[G,N,K]`. Mirage now has normal SM120-family AOT cubins and separate AOT CUDA glue for direct pages. | **Implemented bounded path:** quantize once, two ordinary AOT DeepGEMMs per route, own SwiGLU/requant/reduction; 26 launches. The historical fixed 0–7 gate and the separate real-Router, faulted-Expert FFN Bridge both pass. **Later only if needed:** pointer-indirect grouped kernel. |
| 19 | `fp8_shared_expert.v1`: shared `DeepseekV2MLP` → two FP8 linears around native `SiluAndMul`, then routed/shared add | FP8 w13 `[4096,6144]` + scale `[4096,12]`; FP8 w2 `[6144,2048]` + scale `[6144,4]`; BF16 output `[T,6144]` added to routed result | M=1 workspace is 16,896 bytes, 256-byte aligned. Four finalized Resident views are passed directly; no synthetic Expert Block or fault/binding array. | The two fixed AOT projections are shared with #18, but SiLU/multiply and both packed quantizers follow the native dense family in #15, not routed packed Triton. | **Implemented: Build/AOT DeepGEMM + own shared-native glue**. Standalone eight-stage evidence uses a frozen reference routed output. The separate integrated FFN Bridge now compares directly captured shared output and its sum with actual Mirage routed output; both pass bit-exact. |
| 20 | `final_rmsnorm.v1`: residual add → vLLM RMSNorm CUDA | BF16 hidden/residual `[T,6144]`, BF16 gamma, BF16 normalized output; F32 norm reduction | No opaque workspace. | AOT raw CUDA viable on SM121. | **Reuse #2 native port**, vLLM Apache. |
| 21 | `lm_head_logits.v1`: `LogitsProcessor._apply_head` → quant-method linear, or `torch.mm(out_dtype=...)` if effective head dtype differs | BF16 normalized hidden `[T,6144]`, BF16 row-major head `[154880,6144]`; capture effective head dtype, TP=1, no bias, full output and vocabulary truncation at the real processor call | vLLM allocates logits. Mirage must preallocate output and measured workspace; API/compute/algorithm remain unmeasured for this shape. | Native BLAS candidate on GB10; loading cuBLASLt does not prove this operation uses Lt. | **Measure original processor call, then link its native BLAS baseline**. No early chunking or inferred dispatch; preserve fixed output/argmax semantics and the Plan contract. |
| 22 | `greedy_argmax.v1`: `torch.argmax` over final vocabulary | BF16 logits `[T,154880]`; I64 token. First index wins ties | ATen may use internal framework temporaries. Mirage declares a bounded reduction workspace or uses two fixed CUDA passes. | No online JIT in selected own kernel; architecture-generic SM121 CUDA. | **Own deterministic CUDA/CUB-style reduction**, explicitly comparing `(value, -index)` so ties select the lowest index. Oracle: ATen. |

## DeepGEMM AOT boundary

The selected design does not rename JIT as AOT. A package/kernel Build running
the pinned toolchain on the target architecture must:

1. enumerate each accepted `(M,N,K, dtype/scale recipe, major layout, split-K,
   SM count)` bucket from the Plan and declared batch envelope;
2. execute the pinned DeepGEMM heuristic and code generator offline;
3. compile the pinned target-compatible cubin (currently DeepGEMM
   `compute_120f` / `sm_120f` for the GB10 `sm_121` target), reject embedded PTX,
   and record its SHA-256, generated source SHA-256,
   compiler/toolkit identity, kernel symbol, static/dynamic shared memory, grid,
   block, cluster/launch attributes, and exact argument schema;
4. freeze scale-layout and TMA recipes. Package/Resident Build has already
   produced the final packed UE8M0 weight scales, so the online path must bypass
   `transform_sf_pair_into_required_layout`;
5. independently run the cubin against the pinned vLLM/DeepGEMM oracle before
   publishing the kernel bundle.

Activation loads and resolves every cubin/function through the CUDA Driver,
constructs immutable launch records, caches device/SM facts, and allocates the
largest declared workspace. Static Resident tensor maps may be encoded here.
Expert Arena addresses are dynamic, so routed launch encodes stack-resident
`CUtensorMap` values from the frozen recipe and each pinned direct Block pointer
(or caches them per page/generation later), then calls `cuLaunchKernelEx`.
Encoding a descriptor is allowed; allocating, transforming tensor contents, or
choosing a new kernel is not. No NVRTC/NVCC, filesystem source lookup,
heuristic, Torch tensor wrapper, Python object, or CUDA allocation exists in
this path.

DeepGEMM's normal SM120 small-M path may swap A/B. The AOT receipt must freeze
that decision and the matching transformed scale/TMA layout rather than repeat
the upstream host decision during every launch. Split-K, if selected, likewise
becomes an explicit package property with a declared reduction workspace.

## Routed Expert Plugin seam derived from the kernel

The legacy `ExpertLaunch` is per Expert. Calling it eight times loses the
operation boundary: no single Plugin receives route weights, the complete
Top-K binding set, dispatch order, or the final reduction destination. Generic
Runtime would have to implement model behavior to compensate. Public ABI v1
now also provides the complete batched routed-operation seam below.

The frozen public v1 shape is one **batched routed-operation launch**:

```cpp
struct RoutedExpertBindingV1 {
  std::uint32_t layer_id;
  std::uint32_t expert_id;
  std::size_t page_index;
  std::uint64_t expected_generation;
  const void* device_block;      // pinned direct Arena address
  std::size_t block_bytes;
};

struct RoutedExpertLaunchV1 {
  const ResidentNodeDescriptorV1* descriptor;
  const RoutedDomainDescriptorV1* domain; // layer/range/Top-K
  const RoutedExpertBindingV1* routes; // row-major [tokens, top_k]
  std::size_t route_count;       // exactly tokens * top_k
  const void* const* inputs;     // hidden, device route IDs, route weights
  void* const* outputs;          // complete weighted routed output
  void* const* mutable_state;
  const void* const* resident_operands;
  void* workspace;
  std::size_t workspace_bytes;
  std::size_t tokens;
  std::uint64_t session_id;
  std::uint64_t position;
  void* stream;
};
```

The direct `device_block` is not redundant with a device page table for this
baseline: ordinary DeepGEMM kernels require host-supplied B/SFB pointers. It
also hides the page-table memory placement from the Plugin. Runtime constructs
`routes` and the acquire request from one immutable host copy of Router IDs, so
the repeated key is provenance for the capability rather than a second routing
decision. Duplicate Experts across tokens repeat a route binding in row-major
order, while Runtime stable-deduplicates only the acquire set and keeps every
unique page pinned through the completion event.

The descriptor's three inputs remain the numerical truth; the Plugin owns
permutation/dispatch, SwiGLU, requantization, both GEMMs, and FP32 weighted
reduction. Runtime owns only Plan order, demand acquisition, pointers,
workspace, stream/event, and lease lifetime. The Plugin must fail closed on
wrong layer/domain, route count, Block size, null address, unsupported token
bucket, or insufficient workspace.

The public function-pointer Plugin provides `create`/`destroy` and passes one
per-activation opaque context to `validate_node`/`launch`, so loaded CUDA
libraries, function handles, immutable launch recipes, and pre-encoded metadata
are not process globals. `PackageKernelDescriptor` also carries the frozen
Block alignment and workspace token envelope; the concrete backend factory can
reject a Package for which it has no AOT recipe.

The GLM implementation and host negative/lifecycle tests live under
`runtime/plugins/glm_moe_dsa/`. Its activation adapter creates one backend
instance per PackageRuntime and contains no mutable global selector.

## FlashInfer GLM support verification

Pinned FlashInfer source, not issue-title inference, establishes support:

- `sparse_mla_sm120_decode_dsv3_2.cu` declares the V32/GLM layout with
  `d_qk=576`, `page_block_size=64`, and all combinations of heads
  `{8,16,32,64,128}` and Top-K `{128,512,1024,2048}`;
- `sparse_mla_sm120_prefill.cu::dispatch_v32` requires and instantiates
  `topk=2048` for `ModelType::DSV3_2` and `ModelType::GLM_NSA`;
- these raw launch functions take typed pointers, dimensions, caller-owned
  intermediates/output, and `cudaStream_t`. They do not allocate device memory;
  the Python/TVM binding and vLLM lazy 394 MiB buffer are separable wrappers.

The installed reference image's vLLM
`flashinfer_mla_sparse_sm120.py` has SHA-256
`d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01`,
whereas the pristine pinned vLLM source has
`dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808`.
That image-local difference is already bound by the native reference receipt;
Mirage must not silently describe the pristine file as the executed oracle.

## Source integrity index

These hashes bind the files inspected for this matrix. Revision pins remain the
portable source identity; SHA-256 catches a dirty checkout or image-local patch.

| Source | SHA-256 |
|---|---|
| vLLM `model_executor/kernels/linear/scaled_mm/deep_gemm.py` | `26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8` |
| vLLM `model_executor/layers/fused_moe/experts/deep_gemm_moe.py` | `16911a64a72eafc26a1bcb544a91f90144d85dc41e3ee57cf20e89925227bbb7` |
| vLLM `model_executor/layers/fused_moe/deep_gemm_utils.py` | `bfe74bf4c15bc25c27c27031ce708cb0f66d0c1ab1178c4e3f41afa1edd78b6b` |
| vLLM `model_executor/layers/quantization/utils/fp8_utils.py` | `ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90` |
| vLLM `model_executor/layers/quantization/input_quant_fp8.py` | `b16ee19f3f75affbaad6feb2099583932f8e4d5c51616b84d8aa5316a72b6ef2` |
| vLLM `models/deepseek_v32/nvidia/model.py` | `e3b329da4d411ae9ef54043a3a664dc5defef1271a9aae4ff77267165a9e8574` |
| vLLM `model_executor/models/deepseek_v2.py` | `58d8916458de7c6f73b40bfef9d2f57bdd6fa0fb79be9e269331af6e66149fe2` |
| vLLM `model_executor/layers/activation.py` | `157cb7610fba4237350daf7ec3b58c34c7f3fb38de8ff7b9e55584a69ca475c3` |
| vLLM `csrc/libtorch_stable/activation_kernels.cu` | `4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7` |
| vLLM `models/deepseek_v32/common/kernels.py` | `9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0` |
| vLLM `models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py` | `548992905e056e4021e052609664f422c753f24a3eaaac46963957442c2ba808` |
| vLLM `model_executor/layers/fused_moe/router/gate_linear.py` | `6fca8c7fba361ac79418dd56d6d3c281ef04f34ebfdd2044cb1d12e1fa9e70d7` |
| vLLM `model_executor/layers/fused_moe/router/grouped_topk_router.py` | `6a541bfdcf9e9a09fc888ea3f4a2e9689181e889e3a3ac9f49716d8d59cca142` |
| vLLM `csrc/libtorch_stable/moe/grouped_topk_kernels.cu` | `6b025758e54dda2db992cd685ff12f32998085f133feadb081f2af7d108ddc2e` |
| vLLM `csrc/libtorch_stable/layernorm_kernels.cu` | `2041b5da8fa2e2868c1ef6133a46d4ae85ffdbc599a8a5da0c5e66cb91c573f6` |
| vLLM `csrc/libtorch_stable/topk.cu` | `2d0288facc79a50569cbd76e4445e8ebf800ed1a495296aa5ac6dba9ad7e8f60` |
| vLLM `csrc/libtorch_stable/persistent_topk.cuh` | `18e03d5258fbe1fd8b29d2c62b1ec67ebbbe970d59d0f98e5db988a46b85e37e` |
| vLLM `csrc/libtorch_stable/quantization/fused_kernels/fused_silu_mul_block_quant.cu` | `67af0e598f5fb710697bb6efb3a3ad834114e47aae1686114ac8bf1eead04dab` |
| vLLM `csrc/libtorch_stable/quantization/w8a8/fp8/per_token_group_quant.cu` | `1ad4e18b627643a32108a40219e21e7fd517aee5ff82f04f3ff7e5e282f34105` |
| vLLM `model_executor/layers/sparse_attn_indexer.py` | `22d1d98bd475b1dc22de85d0e414d0490860de50c8bbd26371175e5ea6411116` |
| pristine vLLM `v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py` | `dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808` |
| vLLM `model_executor/layers/vocab_parallel_embedding.py` | `b3e8a07296607153424b4b7ca5f75f00dcec1bce0f49e54b5eff6262fdf80201` |
| vLLM `model_executor/layers/logits_processor.py` | `46c9e079b5428e8d6a0140042c827206ce4b50050b515ebe8cf8f65c6e96da89` |
| DeepGEMM `csrc/apis/gemm.hpp` | `37979be10a3ac6dc2caf81f6b0959a4d148a4d82de6f24a839690d0091eb6a3a` |
| DeepGEMM `csrc/jit/compiler.hpp` | `47ed54531ada33fd4d34c7877c66e90c779cc06fcf121a42d7d8a9aee235fce6` |
| DeepGEMM `csrc/jit/handle.hpp` | `e7c7601a4a21e2846adfefcaf88ed99c473a34fb89e7831cf9bebac0b2b7d26f` |
| DeepGEMM `csrc/jit/kernel_runtime.hpp` | `94453293fe1b360b51c3327d8e1587ac52b58c7a958907ed5cdce213f927b366` |
| DeepGEMM `csrc/jit_kernels/impls/runtime_utils.hpp` | `a1ae170d9f2ccccdca6a9f5bc320489c4e5522c7987a02375b2d5c398d52f01a` |
| DeepGEMM `csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp` | `0ff0f7afd92db27634296337ab1191fab47acbbfbfa615bfbdcc6d043f5d389c` |
| DeepGEMM `csrc/jit_kernels/impls/sm120_mqa_logits.hpp` | `f9e26f8889f35ec389effd36eafca45102676f0a88163a62bb8ea323b0c4fffe` |
| DeepGEMM `csrc/python_api.cpp` | `3f67dbf5fcf9b5973f574307f8ef487db5864974f11849ca6905879656951576` |
| DeepGEMM `CMakeLists.txt` | `0ae0f439cf28be571d42c696f20876786f82cd2839aa56098499be16b16a642f` |
| FlashInfer `csrc/sparse_mla_sm120_decode_dsv3_2.cu` | `a38740b891e23f3eb1c38d1fa9e3156d9a490a59adde7b57ebef726e5115d5ab` |
| FlashInfer `csrc/sparse_mla_sm120_prefill.cu` | `db91ab92b3f69b4cdaad27d495eb4a3f0931fb4b58c7a803eddffdfbf9b0242b` |
| FlashInfer `csrc/sparse_mla_sm120.cu` | `3c135ec47cace678ca4141e46076cac17e3f9a1787198c1b91bfc62d184e42be` |
| FlashInfer `csrc/sparse_mla_sm120_jit_binding.cu` | `c5f0b225f0c5391c9f11fd25d8883c644c4de46a8db2a60ea9c71ff70c799b1f` |
| FlashInfer `flashinfer/aot.py` | `5327b634acea8fd7f8ede1a98a7f14cb9a0d7289bd41063591c3335ba5ddb1d2` |
| FlashInfer `LICENSE` / `NOTICE` | `d76ef6f903c7545978e93f91d8a4c7c7574c3f9e80fc5bfba7412f60ad730184` / `90bb9e1dec06f26a34f8f8ce98c53ded10b4fd8e1a9e91e2360e6be354e81db3` |
| Extracted NVIDIA sparse-MLA BSD-3-Clause receipt | `c0ecf38c2ec9852aa6ccfdba2d5e0aa78c0a7f07632074ecff0fc3ba2ce4ff82` |

## Current verification state

Recorded GB10 results on 2026-09-05 are bounded by each receipt's source,
binary, input and launch identity; they are not a blanket pass for later edits:

- The [scalar P4 comparison](../../reports/glm53-753b-p4-routed-expert/p4-comparison.json)
  passes the fixed layer-3 Experts 0–7 floating gate (cosine
  `0.9999999961731154`, normalized RMSE `0.00008749573101992066`), but is not
  bit-exact. It is no longer the only implemented native backend.
- The [rooted AOT numerical result](../../reports/glm53-753b-deepgemm-aot-routed-m1/numerical-result.json)
  passes for M=1 and the same eight fixed Experts: input quantization/scales,
  captured last-route w13/activation, all eight w2 outputs and the final
  6,144-element BF16 reduction are bit-exact. The
  [two-freeze receipt](../../reports/glm53-753b-deepgemm-aot-routed-m1/reproducibility.json)
  records byte-identical bundles, one `sm_120` ELF/no PTX, and complete 192/64-byte
  scale footprints. This is a pre-materialized-Block Driver harness, not a
  Router/PackageRuntime fault test.
- The [independent shared comparison](../../reports/glm53-753b-plan-review/shared-comparison.json)
  passes all eight stages for one official layer-3 shared input. Its shared
  output and shared-plus-**frozen reference routed output** are both 6,144/6,144
  BF16 exact. [Isolated-allocation memcheck and reproduction evidence](../../reports/glm53-753b-plan-review/README.md)
  does not cover inter-slot safety inside a registered Expert Arena.
- A separate fixed-official-input Router-only run on Head was reported passing
  256/256 logits, 8/8 weights and ordered Top-8 exactly. Its temporary receipt is
  `/tmp/mirage-router-integration.GoYJe0/official-router-current/result.json`;
  it is not yet archived here and predates subsequent activation-owner guard
  changes. It is not a current-binary, integrated-Bridge or general Router
  equivalence claim.
- [Generic Runtime integration](../../reports/glm53-753b-runtime-integration/receipt.json)
  records GB10 Release and ASan/UBSan 8/8 CTests with a preinitialized primary
  context and an io_uring-permitting container. Those synthetic lifecycle/I/O
  tests do not establish native model numerical parity. The production AOT
  backend and v1 activation adapters now exist; current-source integration
  acceptance remains separate from these historical reports.

Still open and deliberately not reported as passed:

- general Router/logit parity beyond the one official captured input; the
  integrated Bridge below proves ordered IDs and selected weights, not all
  intermediate logits or other inputs;
- process-restart/full-activation behavior and registered Expert-Arena TMA
  safety; the bounded Bridge's cold/warm/reset/failure tests do not subsume them;
- enumerate/build/oracle-test remaining dense/attention/indexer AOT shapes and
  native operations, including nonzero KV positions and layer/token semantics;
- prove the integrated no-JIT/no-online-allocation and unique-owner memory
  budget with source/binary-matched evidence; unchanged free-memory counters
  and host sanitizers alone are insufficient;
- complete official single-layer, then full-model/token acceptance. Fixed-input
  bit-exact observations above do not close M5 or the complete layer.

The current [integrated Bridge review](../../reports/glm53-753b-plan-review/native-bridge-review.json)
binds both final binaries, their actual cold/warm/post-reset results, selected
source hashes and root test logs. Native IDs `[250,82,183,102,248,160,140,211]`
drive eight real direct-I/O faults; no expected output is uploaded. In each
build, 15 raw artifacts independently equal the pinned fixture. This supplements
rows 16–19's historical standalone scopes; it does not replace or relabel them.
The current native Plan separately binds the strict offline RMS/RoPE profile
and a shared CUDA-ready RoPE table. It does not replace this historical Bridge
Plan/hash. The [isolated Norm/table evidence](../../reports/glm53-753b-plan-review/README.md#p6-isolated-native-norm-and-offline-rope)
now passes eight actual-native Norm cases, 14 byte-exact output/state comparisons,
readonly final-state checks, and two independent RoPE generations. Complete
attention/indexer and layers 0/3/6 still remain P6; these subgates do not close it.
