# Native GQA candidate: source, math and qualification scope

Mirage compiles the unchanged device functions in FlashAttention source
`JaredforReal/flash-attention@2b84100f50e1d2a8726a86c86d14c2f9c9e5a67c`,
using its CUTLASS revision `62750a2b75c802660e4894434dc55e839f322277`.
The source inputs are external, not a vendored Torch runtime:

- FA archive SHA-256 `d228464fcdf3152e4922b64ad821e76785bd62b2836e9c88ad1f19be06792fd4`;
- CUTLASS archive SHA-256 `78816d6c6d97793b5b59ef2a702174cb85b78dfcefc8fe2489964de2e42f17d2`.

Keep the exact BSD-3-Clause licenses in `LICENSES/` and the upstream file headers
with any distributed source/artifacts. This source candidate is vLLM's declared
dependency; the original installed FA2 DSO's source checkout was not recovered.
The original DSO remains the independent numerical reference, not a claimed
bit-identical build of this new library.

`cuda/gqa.cu` is a Mirage-owned host/metadata/kernel-entry wrapper. It calls
`compute_attn_splitkv` and `combine_attn_seqk_parallel` from the upstream
`flash_fwd_kernel.h`, with the exact observed BF16/D128/64x128/split traits.
It does not compile `flash_api.cpp`, ATen/Tensor registration, or the Torch error
shim. Source device arithmetic is not rewritten. Own metadata/append code fills
an identity block table, actual valid length, and the current BF16 K/V slot.

The initial Plugin contract is M=1, Q heads32/KV heads4, D128, max positions8192,
page size16, packed NHD K/V. Its mutable logical view is `[512,4,16,256]` with
element strides `[16384,256,1024,1]`. It applies the source's single-query GQA
head/group reinterpretation; K/V must already have the model's norm/RoPE applied.
Attention reads only the valid prefix. No RoPE is applied a second time.

For this fixed capacity/48-SM device the upstream heuristic
`num_splits_heuristic(4,96,64,128)` selects22, matching the actual reference grid
`[1,22,4]`. Combine uses `[8,1,1]` and the max32 specialization; its log2 template
parameter5 is not interpreted as an actual split count32. FP32 split scratch,
LSE, BF16 temporary output and metadata total **374,016 bytes**, all provided by
the caller before launch. No runtime Tensor allocation/shape parsing/JIT occurs.

Main's pure C++/CUDA build and actual Plugin oracle passed four positions
0/17/1024/8191: 4096/4096 BF16 outputs each bit-exact, max_abs0, cosine1. The
whole KV buffer matched the independent expected append, and position8192 was
rejected without updating it. This is synthetic-input operator qualification,
**not** a complete layer, complete ModelRuntime execution or a performance score.
GQA-specific ASan/UBSan, device memcheck and broader failure/lifetime gates remain
open. The test explicitly uses a non-default owned CUDA stream.

Build emits one `sm_121` ELF and no PTX. The linked test library depends on CUDA,
C++ and system libraries only, not Python/Torch/vLLM. Full commands, raw logs,
reference output and scope are in
[`gqa-build-3`](../../../../reports/qwen3-fully-resident-control/gqa-build-3/).
The first premature-transfer admission and the missing `flash.h` compile failure
remain separate failed attempts; neither is counted as a numerical run.
