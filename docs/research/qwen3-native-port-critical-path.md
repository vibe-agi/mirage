# Qwen3 native port: two critical paths

2026-09-11. Research only; no implementation, GPU execution, new weight download,
or change to the [active architecture/plan](../plans/fully-resident-engine-comparison.md).
This supplements the [numerical contract](qwen3-resident-numeric-contract.md)
with the minimum native entry points needed by the actual reference.

## Evidence boundary and recommendation

Main's [reference admission 2](../../reports/qwen3-fully-resident-control/reference-admission-2/)
completed the full official Qwen model with normal compilation and graphs.
Its actual log identifies `DeepGemmFp8BlockScaledMMKernel`, E8M0 and FA2;
configuration retains `FULL_AND_PIECEWISE`, `fuse_norm_quant=true`,
`fuse_act_quant=true`, and IR RMSNorm priority `native`. This is not yet paired
Mirage numerical qualification. A fusion flag is permission to run a pass,
**not proof that every matching-looking boundary was fused**.

The shortest faithful route is:

1. Compile a **small BF16 head-128 FA2 native target** plus a raw-pointer
   parameter/append wrapper; do not load the Torch extension online.
2. Reuse Mirage's AOT publication, module ownership and launch mechanisms, but
   measure/freeze **new normal GEMM and grouped-MoE launch contracts**. Do not
   rename the fixed GLM bundles or manufacture split-K/workspace constants.
3. Match the running reference's actual norm/activation rounding and state
   boundaries before composing a complete layer. No alternate eager/precision
   reference to make the port easier.

All vLLM source links below are pinned to
`487ecf187d3dfe74d2cf6119a92881dba403c219`. Seven relevant installed Python files
already match that commit byte-for-byte; the earlier note records their hashes.
Other public source below is a bounded implementation candidate until actual
installed bytes or dependency provenance are authenticated.

## 1. FlashAttention2 GQA: native entry and state

### Source and build boundary

The pinned vLLM build declaration defaults to
`JaredforReal/flash-attention@2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c`.
`VLLM_FLASH_ATTN_SRC_DIR` can override it. Main found the installed FA2 DSO but
no original source checkout/build cache, so **the default tag is not proof of
that DSO's build revision**. Record its actual DSO/interface hashes and qualify
a newly compiled native candidate against the unchanged running reference.
[Dependency declaration](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/cmake/external_projects/vllm_flash_attn.cmake#L24).

For that candidate, the kernel interface is already largely Torch-free:
`Flash_fwd_params` contains raw pointers, element strides, lengths, page-table
pointers, scale values and flags. Dropout state is opaque specifically to avoid
ATen headers in a dropout-disabled binary. The useful C++ template entry is
`run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t,128,Is_causal>(params, stream)`
for paged KV, with its split-align and combine instantiations. The ordinary
`run_mha_fwd_` entry is a separate non-paged/non-forced-split branch, not the
only FA2 entry needed. [Parameter struct](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/src/flash.h#L20),
[dispatcher](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/flash_api.cpp#L287).

Compile the selected native headers/instantiations, **not** `flash_api.cpp` or
`flash_api_torch_lib.cpp`: those are Tensor allocation/registration wrappers.
The standalone target needs an explicit raw-pointer equivalent of their checked
parameter construction and a tiny host error adapter: `src/cuda_check.h` still
uses Torch stable/C10 error macros. `hardware_info.h` uses CUDA Runtime calls
and exits on error; prepare/validate device facts at activation and preserve
Mirage's typed failure behavior. These host-only adaptations must be recorded,
not hidden as unchanged upstream. No need to replace attention arithmetic.
[Error shim dependency](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/src/cuda_check.h),
[hardware helper](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/src/hardware_info.h).

Build only the needed BF16/128 causal and noncausal paged trees, including
`flash_fwd_split_hdim128_bf16{,_causal}_sm80.cu` and corresponding
`flash_fwd_split_align_*` units. The `_sm80` filename describes the kernel
family, not evidence of which GPU binary was embedded. Pin NVCC flags (upstream
uses `--use_fast_math`), prepare function shared-memory attributes/modules
before inference, and emit/admit a compatible SASS image without an online PTX
JIT dependency. Reuse existing no-PTX/artifact checks. Do not blindly copy the
upstream full Torch CMake target or its `8.0+PTX` distribution policy.
[Selected split instantiation](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/src/flash_fwd_split_hdim128_bf16_sm80.cu),
[build flags/targets](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/CMakeLists.txt#L119).

Attribution: the candidate FA source is BSD-3-Clause; retain its file headers,
LICENSE and relevant author attribution. Its CUTLASS submodule is
`62750a2b75c802660e4894434dc55e839f322277`, **not** Mirage's historical
DeepGEMM CUTLASS pin. Pin that include tree and its own license separately.
[FA license](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/LICENSE),
[actual submodule link](https://github.com/JaredforReal/flash-attention/tree/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc),
[CUTLASS revision](https://github.com/NVIDIA/cutlass/tree/62750a2b75c802660e4894434dc55e839f322277).

### KV, append, causal range and bounded scratch

The pinned vLLM FA backend declares logical KV shape
`[blocks, KV_heads, page_tokens, 2*head_dim]`. Actual storage can be NHD or HND;
K/V views are obtained by transposing head/page axes and splitting the final
dimension. For this model, head_dim=128, KV_heads=4. Preserve actual element
strides; do not assume two independent contiguous `[B,N,H,D]` allocations.
[Physical layout selection](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/v1/attention/backends/flash_attn.py#L139).

Append is a **separate operation** before attention in this vLLM backend:
`reshape_and_cache_flash` uses INT64 `slot_mapping`; negative slots are padding,
and nonnegative slot `s` maps to block `s/page_tokens`, offset `s%page_tokens`.
It copies the already-normalized/rotated K and projected V into the selected
BF16 views. A narrow specialization of the existing vLLM CUDA cache kernel can
be compiled without its Tensor dispatcher; retain its Apache-2.0 attribution.
Bound-check slots/page capacity in the Plugin/descriptor path, order append
before attention on the same stream, and retain the existing state lifetime.
Do not move RoPE into FA's optional append feature and apply it twice.
[Actual append call](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/v1/attention/backends/flash_attn.py#L1179),
[CUDA cache kernel](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/cache_kernels.cu#L264).

The FA call consumes Q `[total_q,32,128]`, K/V paged views, INT32 cumulative
query offsets, INT32 actual KV lengths and INT32 block table. Page size is a
multiple of 16; tensor last stride is 1. GQA maps Q head `h` to KV head `h/8`.
Causality is **bottom-right aligned**: query index `i` may see
`k <= i + seqlen_k - seqlen_q`. Use true valid lengths, not allocated KV capacity;
future/unwritten tokens remain inaccessible. These checks and state reset are
necessary even for batch1. [vLLM call/causal contract](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/vllm_flash_attn/flash_attn_interface.py#L176).

Two native details must survive removal of Torch allocation:

- For single-token GQA decode, FA2's wrapper changes Q from 32 heads × one
  position into four heads × eight groups/positions, disables the redundant
  causal mask, changes strides/length flags, and restores output ordering.
  With caller-supplied output, the original wrapper still allocates a temporary
  BF16 output and copies back. Preallocate the corresponding native region;
  do not call the ordinary unswapped kernel and assume bitwise equivalence.
- Python rejects an explicitly supplied `num_splits>1`, but **zero still lets
  the C++ decode heuristic select multiple splits**. It then allocates FP32
  LSE partials `[F,b,h',q']` and output partials `[F,b,h',q',128]`, and launches
  a combine kernel. For batch1 swapped decode, `h'=4`, `q'=8`, giving
  `F*32*4` plus `F*32*128*4` bytes, excluding final LSE/BF16 output/padding.
  Prefill paged calls also use the split-KV kernel family even when F≤1.
  The F=0 and F=1 dispatches use different tile choices in this candidate;
  setting F=1 is not a neutral simplification.

Sources: [decode transform, allocations and dispatch](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/flash_api.cpp#L639),
[split heuristic and scratch](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/flash_api.cpp#L301),
[split-align selection](https://github.com/JaredforReal/flash-attention/blob/2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c/csrc/flash_attn/src/flash_fwd_launch_template.h#L163).

Reserve final LSE, any reordered output, actual/max split partials and metadata
before launch. The upstream heuristic uses a small `std::vector`; evaluate it
at setup or reproduce its bounded arithmetic without per-launch allocation.
Freeze the normal reference's **captured** decode selection as well as prefill
selection: CUDA graph replay need not rerun the host heuristic for each token.
No online Torch allocator, RNG/dropout, JIT or source reads are needed by the
selected CUDA kernel itself.

## 2. DeepGEMM: reuse the AOT machinery, not the old shape gates

vLLM's declared DeepGEMM default is
`8b1392b978f5a03c828dd1711090d7fb50958b8a`; source-dir overrides are possible.
This matches the historical Mirage research pin, but the actual extension and
effective headers for this run still need their own identity check. Do not
infer them from version `2.6.1` or from an old GLM receipt.
[Build declaration](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/cmake/external_projects/deepgemm.cmake#L3).

| Qwen operation | Logical GEMM `[M,N,K]` | Native route to freeze |
|---|---|---|
| QKV | `[T,5120,2048]` | Selected `DeepGemmFp8BlockScaledMMKernel` → normal FP8 GEMM |
| Attention output O | `[T,2048,4096]` | Same normal GEMM interface, separate measured specialization |
| Expert gate/up W13 | Per Expert `[tokens_e,1536,2048]` | Actual MoE uses aligned/permuted **M-grouped contiguous** GEMM |
| Expert down W2 | Per Expert `[tokens_e,2048,768]` | Same grouped family, after E8M0 SwiGLU/quantization; ordered unpermute/reduce |

The normal API swaps A/B for eligible `1 <= M <= 16` contiguous-output,
non-accumulating FP8 calls. Thus decode QKV/O may expose effective `[N,M,K]`
and strided output stores, while 1024-token prefill does not use that small-M
route. It selects tiles first, then computes split-K from geometry, SM count,
SF tile divisibility and a workspace bound. When F>1, it allocates
`[F,m_effective,n_effective]` FP32 and launches a separate BF16 reduction.
Freeze its final template/launch, not just a pre-selection config log.
[Normal API swap](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/apis/gemm.hpp#L85),
[actual workspace/reduce](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp#L186),
[split heuristic](https://github.com/deepseek-ai/DeepGEMM/blob/8b1392b978f5a03c828dd1711090d7fb50958b8a/csrc/jit_kernels/heuristics/sm120.hpp#L298).

The Qwen grouped Expert route also requires actual `M_sum`/per-Expert alignment,
permutation/inverse-permutation, Expert-index layout, intermediate BF16/FP8
buffers and scale views. Normal split-K policy is not automatically applied to
this grouped family. A scalar per-Expert normal-GEMM probe can test a projection,
but does not establish equivalence to the normal vLLM grouped execution.
[Actual DeepGemmExperts workspace/apply](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py#L199).

Existing Mirage seams to reuse:

- [`aot_freeze_support.py`](../../runtime/backends/deepgemm_aot/tools/aot_freeze_support.py):
  exact compiler-command/source checks, cubin/ELF/no-PTX checks, attributed
  artifacts and atomic publication. Caller supplies shape/entry policy.
- [`DriverKernelBundle`](../../runtime/backends/deepgemm_aot/src/driver_bundle.cpp):
  preloaded module/function ownership, by-value TMA arguments, capacity/alias
  checks and launch. Its [receipt reader](../../runtime/backends/deepgemm_aot/src/receipt.cpp)
  and [historical freezer](../../runtime/backends/deepgemm_aot/tools/freeze_w2_m1_bundle.py)
  currently accept only GLM W13/W2, M=1, split-K=1. They are not Qwen admission.
- The [GLM QKV backend](../../runtime/backends/glm_moe_dsa_resident/qkv_a/src/plugin.cpp)
  demonstrates quant → GEMM → FP32 partials → reduction → split outputs,
  preallocated in 32,768 bytes. Its N=2624/K=6144/F=2 and offsets are evidence
  for that old shape only. The [O backend](../../runtime/backends/glm_moe_dsa_resident/attention_output/src/plugin.cpp)
  demonstrates the separate F=1/no-partials route for another old shape.

One concrete reuse hazard: Qwen W2 K=768 has six groups of 128, requiring
**ceil(6/4)=2** packed scale words per logical row. The old freezer contains
`K//512` formulas valid for its old dimensions; copying them would under-size
this case. Derive full physical padding from the actual finalizer/TMA view,
including four-row alignment, not logical strided span. Similarly, preserve
alignment/tails when reusing the existing clean-room E8M0 quant/SwiGLU glue.
Do not transplant GLM's 192/64-byte artifacts, shared-memory size, tile, F or PDL
setting. Parameterize only the narrow Plugin/build specialization needed by
this model family; no new model logic in Generic Runtime.

The minimal new measurement is the two normal shapes at real prefill/decode M,
and one real grouped MoE call, with finalized operands, all temporary tensors,
actual generated source/cubin/launch and intermediate outputs captured. Compile
those specializations offline, provide their bounded buffers in the existing
Plan and launch without the Torch/JIT orchestrator. Preserve the exact
DeepGEMM MIT/CUTLASS licenses and any measured header overlay; the historical
SM120 stage-release patch is not silently part of the new reference's identity.
[Existing attribution/overlay boundary](../../third_party/native-kernels/README.md).

## 3. Fusion does not authorize changing BF16 rounding

The actual log's RMSNorm `native` priority means **the IR native definition**,
not necessarily `_C.rms_norm`. The IR definition accumulates variance in FP32,
normalizes in FP32, narrows to the weight dtype before multiplying gamma, then
returns the input dtype. Its residual variant computes variance from the FP32
sum and separately stores a BF16 residual. Replacing it with a kernel that
rounds the residual before variance, or does normalize×gamma entirely in FP32
before one final cast, changes this reference.
[IR native definitions](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/ir/ops/layernorm.py#L9).

The grouped norm+quant CUDA helper preserves the normalized-value narrowing
before gamma and the FP32 residual sum for variance; this is the relevant
rounding structure for the IR native path. That does not prove bitwise equality
of every reduction/compiler implementation. Its ordinary block-scale interface
is FP32 scales, so global fusion flags alone also do not prove it consumed the
actual packed-I32 E8M0 path.
[Group fusion pattern](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/compilation/passes/fusion/rms_quant_fusion.py#L288),
[kernel dispatch](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu#L275),
[rounding/variance helper](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/quantization/fused_kernels/layernorm_utils.cuh#L234).

SwiGLU has a more concrete distinction in this pin:

| Path | Rounding visible in source before quantization |
|---|---|
| Standalone `_C.silu_and_mul` | SiLU result narrows to BF16, then multiply by up and narrow again |
| DeepGEMM UE8M0 `_silu_mul_quant_fp8_packed_kernel` | SiLU and multiply in FP32, then **one** BF16→FP32 round before absmax/E8M0/FP8 conversion |
| General `_C.silu_and_mul_per_block_quant` graph-fusion kernel | Keeps SiLU×up in FP32 through group-max and FP8 quantization; no intervening BF16 round in this implementation |

These are not interchangeable merely because all use the word SiLU. The actual
DeepGemmExperts E8M0 branch directly selects the packed kernel independently of
the generic graph-fusion flag. Its default alpha=1/beta=0/no-clamp path is what
must be reproduced if confirmed in the executed grouped call. Existing Mirage
[routed glue](../../runtime/backends/deepgemm_aot/routed/cuda/routed_m1_glue.cu)
already has the FP32 product → one BF16 round pattern, but still needs Qwen
shape/tail and numerical qualification. Preserve normal vLLM as the oracle;
do not turn off fusion or switch to standalone BF16 as the acceptance reference.
[Standalone CUDA](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/activation_kernels.cu#L20),
[actual E8M0 branch](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/experts/deep_gemm_moe.py#L225),
[packed arithmetic](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L175),
[general fused arithmetic](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/quantization/fused_kernels/fused_silu_mul_block_quant.cu#L53).

## Exact remaining inputs for Main, not another framework

- Installed `vllm/vllm_flash_attn/{flash_attn_interface.py,__init__.py,_vllm_fa2_C.abi3.so}`
  hashes/actual loaded DSO and architecture contents; installed
  `vllm/v1/attention/backends/flash_attn.py`. If original build provenance stays
  unavailable, say so and qualify the explicitly pinned new FA candidate.
- Actual selected DeepGEMM `_C` module path/hash (not all CPython variants),
  `vllm/third_party/deep_gemm/include/deep_gemm/impls/{sm120_fp8_fp4_gemm_1d1d.cuh,sm120_split_k_reduce.cuh}`,
  selected include tree and available build metadata. The public default pin
  is a candidate source lock, not a reconstructed original build attestation.
- Installed `vllm/ir/ops/layernorm.py`, the actual FP8/MoE helper paths above,
  and compiled graph/kernel evidence of which norm/act fusions executed.
- Reference-side read-only captures for the four GEMMs and attention: actual
  tensor dtype/shape/element-strides/padded storage, QKV split, post-norm/RoPE K,
  page size/layout, valid KV lengths, append slots, selected split values and
  partial/output buffers. Keep all producer/source/profile identities together.

The proposed work targets only these two native gaps against the same complete
model. This research does not
change ABI versions, lower numerical gates, start a performance optimization
branch, or claim that the new native FA/DeepGEMM paths already execute correctly.
