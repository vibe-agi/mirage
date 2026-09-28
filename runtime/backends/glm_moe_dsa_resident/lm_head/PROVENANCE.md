# Native BF16 LM-head candidate

Private `glm_moe_dsa.lm_head_logits.v1` implementation. No public ABI, Runtime,
Plan, quantizer or alternative mathematical reference is introduced.

The official prefix0 head capture completed in Main's pinned image:

- First receipt: `0839df137012cca9579bc93f1d2ca75918b35f934b65fbb3e1bc8696edc5971f`.
- Public cuBLAS log: `7e9321a669137a42fe74c37d506f87c812f1a87239061cb4bf1b45d06c9e3973`.
- Main's independent repeat: `09432f749c96c67951896e27475b2f0cb2ba660e6eb4fe1ce781ffc2c8156ace`;
  the five raw artifacts were reported byte-identical.
- Complete BF16 logits: 309,760 B,
  `d69eea640d7540abb115e7bb375d5968180998f76b5a65c189ae538eeb06744d`.
- Input is the independently captured native final Norm after layer0, receipt
  `3e42753563ae70c126024a8ec47abdae9a743cff2370930730a587434498cf17`,
  not a 78-layer final hidden state.

The observed public call is `cublasGemmEx(T,N,154880,1,6144)` with BF16 A/B/C,
`lda=ldb=6144`, `ldc=154880`, `CUBLAS_COMPUTE_32F(68)`,
`CUBLAS_GEMM_DEFAULT_TENSOR_OP(99)` and `CUBLAS_DEFAULT_MATH(0)`.
The source row-major weight `[154880,6144]` is passed directly as A with T;
the plugin writes C directly into the complete output buffer. No quantization,
explicit transpose or output-copy kernel is added.

The vendor log records alpha/beta **addresses**, not their values. This candidate
supplies host FP32 alpha=1/beta=0 and explicitly selects host pointer mode. Their
correctness must be established by Main's independent full-logits numerical gate.
Likewise, the reference ran on its default stream; the Plugin uses the Runtime's
owned nonblocking stream and requires a fresh native numerical/stream gate.

The 33,554,432 B, 256-aligned borrowed workspace reproduces the original provider's
supplied budget. It is **not** an algorithm-minimum claim. The measured mappings
include cuBLAS 13.1.1:

- `libcublas.so.13`: `4e346a7b60a01552bd9bf4bbc6c862e11eb851559c3da3572293345de6aaed75`.
- `libcublasLt.so.13`: `930418840b747413584867cb7167dd5911dcf4184135589e0334527e9abbac9f`.

Activation uses the reviewed KW lifecycle pattern, not the KW Plugin. One handle
and a short submission mutex serve compatible nodes/Sessions. A complete-shape
warmup precedes publication and temporarily allocates **1,937,041,920 B**
(approximately 1.804 GiB): workspace 33,554,432 + input 12,288 + weight
1,903,165,440 + output 309,760. This excludes vendor-owned handle/module/pool
overhead. All temporary operands are zero-initialized; this is preparation, not
an Oracle. Every possibly submitted warmup is drained before freeing memory.

Launch rejects descriptor/range/alignment/overflow/alias violations and special
stream values 0/1/2 before submission. It sets stream before workspace, invokes
the one public GEMM, and clears the handle's borrowed bindings via the pinned
SetStream reset behavior. Clearing those bindings does not drain queued work:
the Runtime still owns and must drain each Session's buffers before retirement.
Unproven warmup drain, handle cleanup or context restoration terminates instead
of releasing potentially active resources. There is no CPU fallback.

Host tests replace only external Driver/cuBLAS APIs. They exercise v1 callbacks,
full geometry, partial failure rollback, context ownership, all four pointer
ranges, direct output, nine fatal cleanup cases, and two concurrent callers with
1,000 submissions each while C++ heap allocation is forbidden. They do not prove
GPU numerics, native lazy-load/allocation behavior, device memory safety, complete
ModelRuntime layer0, full78 generation or the 96 GiB UMA budget. Main owns the
independent native harness, strict CUDA build and remaining numerical/device gates.
