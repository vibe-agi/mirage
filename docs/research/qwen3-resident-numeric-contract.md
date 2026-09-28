# Qwen3 resident control: numerical and native-operand contract

2026-09-11. Bounded primary-source research for the
[current plan](../plans/fully-resident-engine-comparison.md), not a new model
selection or performance workstream. No weights downloaded and no GPU experiment
performed by this research task.

## Conclusion

The existing **Adapter → CUDA-ready Package → Generic ModelRuntime → Plugin →
native backend** boundary remains suitable. Qwen needs a new architecture /
FP8-serialization-family Adapter and missing native operation contracts; it is
not a different configuration of the already-qualified GLM Plugin.

The main numerical trap is **checkpoint FP8 ≠ final CUDA operand**. vLLM can
requantize the weights while converting FP32 block scales to UE8M0, or choose a
different finalizer with a different gate/up order. Freeze the actual selected
provider and its post-load operands before making Mirage's numerical reference.
Do not combine one backend's weights with another backend's activation quantizer.

## Source identity and limits

- Official Target: `Qwen/Qwen3-30B-A3B-FP8`, revision
  `d206ba732169f29bb77fbf80fc2c4b81d4d30782`.
- Locally rehashed official metadata: config 7,156 bytes, SHA-256
  `d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae`;
  index 3,565,670 bytes, SHA-256
  `a717fb908d242fd5cca4b1323ceb33e3f4cabf66bca8997df802bee728f22519`.
  [Pinned config](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json),
  [pinned index](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/model.safetensors.index.json).
- Main's CPU image inspection reports image
  `sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`,
  vLLM `0.1.dev20051+g487ecf187`, Torch `2.13.0+cu130`, FlashInfer `0.6.17`.
  The version's public full commit resolves to
  [`487ecf187d3dfe74d2cf6119a92881dba403c219`](https://github.com/vllm-project/vllm/commit/487ecf187d3dfe74d2cf6119a92881dba403c219).
  All vLLM links below use this commit, **not latest/main or v0.29.0**.
- Independently compared the seven complete local image-extracted Python files
  under [vllm-image](../../reports/qwen3-fully-resident-control/vllm-image/)
  against that public commit: all seven matched. This closes these source bytes,
  not the GPU's selected backend, compiled DSO implementation or executed kernel.

| Image-extracted source, relative to `vllm/` | SHA-256 |
|---|---|
| `model_executor/models/qwen3_moe.py` | `7d4a4a7db4b64b4f59b18e394ac80ef239697cd80309e6507e5c47cc44203b6f` |
| `model_executor/layers/quantization/fp8.py` | `2be6e530b0a9ba4388b17db3a810b7dbd0bf493846b8549e0c7a41e01d026dc9` |
| `model_executor/layers/fused_moe/oracle/fp8.py` | `a4cab17ac95c380dc74df908fb554def104a75a9cce8d78363bd3e31a832083c` |
| `model_executor/layers/quantization/utils/fp8_utils.py` | `ba29e79fa8ef4060b49111257550643223dbc8047ccde09ca66cb601d279bd90` |
| `model_executor/layers/quantization/utils/flashinfer_utils.py` | `4e7c4ab6bf4bc58804ed8ab564a593b43625ccaa74d5ff700d5be5469b56ac76` |
| `utils/deep_gemm.py` | `ad35146abb793b6d3e05cb4accb2dbd114b54ef9cc68b11e644f6374e28a954b` |
| `model_executor/kernels/linear/scaled_mm/deep_gemm.py` | `26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8` |

Supporting router, normalization and attention sources were inspected at the
same public commit; their installed compiled implementations have not been
independently authenticated by this note. No claim that `sm_121` selects
DeepGEMM, FlashInfer CUTLASS, TRT-LLM or a particular attention backend follows
from a model name, source priority list or successful CPU import.

## Complete graph and required operations

The frozen config has 48 identically structured MoE decoder layers. Its
`decoder_sparse_step=1` and empty `mlp_only_layers` mean **layer 0 is already
MoE**; do not carry over GLM's initial dense layers. There are 6,144 logical
Experts, all required for this complete control. The actual index has 781 keys
per layer plus three global weights: `48 * 781 + 3 = 37,491`. Each layer has
128 Experts × three projections × weight/scale, four attention weight/scale
pairs, four norm weights and one Router weight. The index establishes names and
shard membership; it does **not** establish individual tensor shapes/dtypes or
authenticate weight payloads. [Config](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json),
[index](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/model.safetensors.index.json).

Logical operations for TP=1, where `T` is the actual token batch and weights are
shown as `[output,input]` before backend finalization:

| Stage | Required shape / behavior |
|---|---|
| Embedding | IDs → `[T,2048]`; weight `[151936,2048]` |
| Pre-attention RMSNorm | Width 2048, epsilon `1e-6`; residual add at the preceding MoE boundary |
| QKV linear + split | Q `[4096,2048]`, K/V each `[512,2048]`; packed output `[T,5120]`, split **4096/512/512** |
| Q/K head RMSNorm | Separate learned length-128 weights; Q `[T,32,128]`, K `[T,4,128]`; epsilon `1e-6`; V is not normalized |
| RoPE | Q/K only, full 128 dimensions, absolute positions, base `1,000,000`, no scaling extension |
| Causal GQA + KV | 32 Q heads, four KV heads, eight Q heads/KV head; attention scale `128**-0.5`; no sliding window |
| Attention output projection | `[2048,4096]` → `[T,2048]` |
| Residual + post-attention RMSNorm | Width 2048, epsilon `1e-6` |
| Router | Unquantized bias-free `[128,2048]` linear; softmax → Top-8 → renormalization |
| Routed Experts | Each gate/up `[768,2048]`, down `[2048,768]`; SwiGLU; weighted sum of the eight selected outputs |
| Final residual + RMSNorm; LM head | Width 2048; **untied** LM head `[151936,2048]`; valid-vocabulary logits, fixed greedy/EOS contract |

These dimensions are derived from the config and the model implementation, not
hardcoded requirements for Generic Runtime. In particular, explicit
`head_dim=128` overrides `hidden_size/num_heads=64`. Qwen's graph requires no
GLM DSA indexer, compressed MLA projections, shared Expert or speculative/MTP
path for this run. [Qwen model and attention](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/qwen3_moe.py#L130),
[decoder and complete model](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/qwen3_moe.py#L343).

The implementation carries `hidden_states` and `residual` separately, uses fused
add/RMSNorm at layer boundaries, and consumes the last MoE output in the final
norm. Match the actual residual rounding points; an algebraically equivalent
all-FP32 residual accumulator is not automatically the same reference.
[Decoder forward](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/models/qwen3_moe.py#L402).

## FP8, exclusions and loader casts

1. The checkpoint declares dynamic activation quantization, E4M3 FP8 weights
   and **128×128 weight blocks**, with BF16 model dtype. vLLM's block method
   creates E4M3FN weights and FP32 `weight_scale_inv` tensors. The scale is used
   as a **dequantization multiplier**: `W = float(W_fp8) * scale[row//128,col//128]`.
   Its `_inv` suffix is not an instruction to invert it again.
   [FP8 parameter construction](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/fp8.py#L301),
   [actual dequantization](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L987).
2. The explicit 145 exclusions are `lm_head` and each layer's
   `input_layernorm`, `mlp.gate`, `post_attention_layernorm`. Q/K norm,
   final norm and embedding are also not thereby FP8 linear weights: the
   quantization method dispatch is type-specific. Preserve both the exclusion
   mapping and operation type; do not quantize every unlisted tensor.
   [Config exclusions](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json),
   [method dispatch](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/fp8.py#L151),
   [embedding fallback](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/vocab_parallel_embedding.py#L280).
3. **Unquantized does not mean FP32 online.** ReplicatedLinear allocates the
   model/default parameter dtype and copies the checkpoint into it; RMSNorm
   and embeddings also use the resolved model/default dtype. With the intended
   BF16 model context, preserve that load-time cast even if a source tensor is
   F32. Do not substitute GLM's FP32 Router simply because both gates are
   excluded from FP8. Loaded Router/logit dtype and GEMM accumulation/provider
   must be recorded separately.
   [Linear construction/loading](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/linear.py#L166),
   [RMSNorm dtype](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/layernorm.py#L46).
4. Dynamic block W8A8 quantizes each token's groups of 128 activation channels;
   it is not one scale for the entire token or a static checkpoint input scale.
   The Expert method declares `kFp8Dynamic128Sym`. There is a second activation
   quantization boundary after SwiGLU for down-projection. Preserve its input
   rounding, max/epsilon, division/multiplication, FP8 cast and scale layout.
   The inspected per-group path uses epsilon `1e-10`; UE8M0 selection adds
   power-of-two rounding. A W8A16 Marlin fallback is a different activation
   precision and must not silently count as the same W8A8 control.
   [Activation quantizer](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/input_quant_fp8.py#L84),
   [per-group implementation](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L534),
   [MoE quantization selection](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/oracle/fp8.py#L574).

Before finalization, one Expert's joined W13 is `[1536,2048]` with scale
`[12,16]`; W2 is `[2048,768]` with scale `[16,6]`. W13 initially means
`[gate;up]`, not `[up;gate]`. These are logical loader shapes, **not** a final
Package layout/stride/footprint promise.
[Expert allocation](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/fp8.py#L506),
[gate/up loader ordering](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/routed_experts.py#L476).

### Finalizer decisions that change the contract

| Selected path | Actual post-load transformation in the pinned source |
|---|---|
| DeepGEMM block FP8 with E8M0 enabled | Reconstructs FP32 blocks from old FP8/FP32 scales; recomputes FP8 weights using power-of-two scales; then transforms/possibly packs scales into the architecture-required layout |
| DeepGEMM without E8M0 | This finalizer skips that requantization, but still transforms scale layout; not interchangeable with a packed-I32-only consumer |
| FlashInfer block FP8 MoE | Swaps W13 and its scale halves to W31; clamps block scales to at least `1e-10` |
| FlashInfer TRT-LLM block FP8 MoE | Additionally shuffles weights into its BlockMajorK layout; not the DeepGEMM Expert Block |

Sources: [finalizer dispatch](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/oracle/fp8.py#L463),
[DeepGEMM finalization](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/fp8_utils.py#L1059),
[FlashInfer finalization](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/quantization/utils/flashinfer_utils.py#L425).

The DeepGEMM weight recast computes block absmax with a `1e-4` floor, divides by
the platform FP8 maximum, rounds the scale upward to a power of two, then casts
the rescaled weight to FP8. **Both scale values and FP8 weight bytes can change**;
this is not lossless metadata repacking. Scale storage can be FP32, FP32 carrying
power-of-two values, or packed exponent bytes in I32, depending on the actual
DeepGEMM decision. The DeepGEMM linear backend uses this same finalizer and a
compatible activation quantizer. [Recast and format selection](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/utils/deep_gemm.py),
[linear backend](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/kernels/linear/scaled_mm/deep_gemm.py).

Consequently, the first reference must include **post-load** weight/scale bytes
and dtype/shape/element-strides/padded-capacity, in addition to original-source
provenance. Do not match only dequantized approximate values or reuse the old
GLM Block SHA. Perform finalization in Offline Build, never on a timed fault or
online launch. These transformations explain why the same official checkpoint
alone is not sufficient to establish identical effective numerical execution.

## Router, normalization, RoPE and GQA/KV boundaries

- Router logic is `softmax(logits)` over 128 Experts, Top-8, then selected-weight
  renormalization. Defaults have no group routing, correction bias, shared
  Expert, extra routed scaling, or input-side Router-weight multiplication.
  The runner actually applies the gate before routing; the model's
  `router_logits=hidden_states` argument is not already-computed logits.
  [Factory defaults](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/layer.py#L99),
  [runner](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/runner/moe_runner.py).
- In the inspected **modular vLLM CUDA TopK** path, input logits are promoted
  to FP32; softmax is computed before ranking; outputs are FP32 weights and
  integer IDs. The 128-Expert specialization repeatedly selects the maximum,
  breaking ties toward smaller Expert IDs, then normalizes selected weights.
  Preserve the ordered `(ID,weight)` pairs and route ordinals through execution
  and reduction; a set of the same eight IDs is insufficient. This specific
  kernel sanitizes nonfinite softmax entries unconditionally (a padding-related
  fix); that is not a license to accept nonfinite real-token numerical evidence.
  [Router allocation](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/router/fused_topk_router.py#L80),
  [CUDA selection/normalization](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/moe/topk_softmax_kernels.cu#L408).
- A monolithic MoE backend can perform routing internally. Similarly, weighted
  reduction may be internal, delegated, or a separate operation; multiplication
  and accumulation rounding must follow the selected path. Do not claim its
  ties/reduction are authenticated merely by reading the modular kernel.
  The mathematical target is `sum_j p_j * Wdown_j(SiLU(Wgate_j*x)*(Wup_j*x))`;
  backend cast boundaries make reassociation nontrivial.
  [Monolithic/modular branch](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/runner/moe_runner.py),
  [reduction implementations](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py).
- Q/K norm is per head, **before RoPE**, with independent learned weights.
  Native RMSNorm uses FP32 variance accumulation and casts output to its input
  dtype; fused residual add has its own stored-dtype rounding. vLLM's IR/provider
  dispatch can select an implementation, so freeze actual norm/fusion selection
  rather than assuming a fresh PyTorch formula is the kernel oracle.
  [Normalization dispatcher](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/layernorm.py#L74),
  [native CUDA math](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/layernorm_kernels.cu#L15).
- RoPE defaults to NeoX/split-half style, not adjacent-pair interleaving.
  Its table is generated from FP32 frequencies/trigonometry then converted to
  the selected dtype. The source warns CPU/GPU table generation can differ.
  Freeze normalized `rope_parameters`, table bytes/dtype and actual rotary
  provider; do not fall back to the helper's generic base 10,000 when converting
  the checkpoint's legacy `rope_theta=1,000,000` config.
  [RoPE defaults](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/rotary_embedding/__init__.py#L33),
  [table and application](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/rotary_embedding/base.py#L44).
- This is ordinary full causal **GQA**, not MLA/DSA. Store the post-QK-norm,
  post-RoPE K and unchanged projected V with absolute positions and valid
  lengths; attend only to valid causal history. BF16 KV is the intended control
  contract, independently of FP8 weight quantization. Actual cache dtype,
  page shape/strides, update ordering, prefill/decode backend and scratch/split
  policy must be recorded. A quantization scale object on Attention does not
  itself establish FP8 KV. [Attention dtype/backend/cache update](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/model_executor/layers/attention/attention.py#L252).

## Reuse boundary and minimum remaining freeze

| Reuse | Not covered by existing GLM qualification |
|---|---|
| Generic Plan/Package/Resident lifecycle, explicit view/stride/capacity contracts, preallocation and stream/Lease lifetime | New Qwen family recognition and full graph; no GLM/model/dtype branch in Runtime |
| Native Driver loading/launching an AOT cubin, explicit tensor maps and complete padded operand ranges | Existing private DeepGEMM receipt gate only accepts the frozen GLM M=1 projections; Qwen shapes, scale strides, cubins and prefill `M>1` need their own accepted contracts |
| Existing norm, dense GEMM, embedding/logit and gated-Expert building blocks where their descriptors/math truly match | Q/K width-128 norm, 32/4 GQA with its KV state, ordinary RoPE, softmax Router and selected FP8 finalization; old MLA/DSA or sigmoid Router cannot substitute |
| Offline provenance, finalizer oracle and licenses/source-revision process | Old GLM weights, receipts, workspace constants and numerical references do not qualify a Qwen operator |

Local evidence: [Driver launch descriptor](../../runtime/backends/deepgemm_aot/include/mirage/backends/deepgemm_aot/driver_bundle.hpp),
[fixed receipt admission](../../runtime/backends/deepgemm_aot/src/receipt.cpp)
(`expected_shape`, currently around lines 498–518),
[physical scale capacity check](../../runtime/backends/deepgemm_aot/src/driver_bundle.cpp)
(around lines 233–245). In particular, require the full TMA-padded scale
footprint, not its logical strided span; do not reuse GLM's 192/64-byte values
for different K dimensions. Keep all public contracts v1. Reuse upstream native
libraries or clearly sourced native code, not Python/Torch allocation/JIT paths.

Only the following bounded facts remain necessary before accepting the new
numerical reference; these are not additional performance projects:

1. Actual loaded model/Router/norm/LM-head dtype and official tensor inventory;
   resolved RoPE config/table; BF16 KV; no speculative path or offload.
2. Actual linear and MoE backend **for both decode and prefill shapes**, E8M0
   policy, all finalizer outputs, activation quantization and SwiGLU/reduction
   boundaries. Record a shape-specific fallback if used; do not assume one
   provider from startup logging covers every operation.
3. Selected attention/norm/Router native implementations and their real
   workspace, precision, ordering and state-update contracts. No assumptions of
   `split-K=1`, zero workspace, or existing GLM tensor-map layouts.
4. One pinned reference configuration spanning embedding → all 48 layers →
   final logits, with intermediate QKV/norm/RoPE/KV/Router/Expert boundaries
   sufficient to locate the **first** discrepancy. Require exact ordered
   Expert IDs and use the plan's agreed numerical/output gate; do not lower it
   or switch reference precision/provider independently for each operation.

These facts can be captured during Main's actual image/model admission. They do
not require redesigning Generic Runtime, resuming the old 753B micro-optimizations,
or claiming that source inspection has already demonstrated a working `sm_121`
Qwen native path.
