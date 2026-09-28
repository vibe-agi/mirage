# Selected Sparse MLA native backend

This is the existing `ResidentKernelPluginV1` boundary for
`glm_moe_dsa.sparse_mla_attention.v1`, not a new runtime. Descriptor admission
is bounded to C1/128 or C2/2112 on SM121 with 48 SMs. C1 uses one Q row and
two cache pages; C2 uses up to two Q rows and 33 pages. The selector supplies
unique ascending causal positions, then -1 padding, with at most 2048 valid
positions per row. The Plugin does not copy IDs to CPU for validation.
The historical gate below concerns M1 position0; the new C2 gate is separate.

## Native source and unchanged numerical reference

FlashInfer is pinned to `a0a6b019b9b27d49d209f85d028a1ae5a9b347d7`.
`cuda/attention_m1.cu` contains only explicit instantiations of the unchanged
`sparse_mla_decode_dsv3_2_kernel<GLM_NSA,64,2048,64>` and
`sparse_mla_decode_dsv4_merge_kernel<64,512,64,8>` from its native headers.
No upstream kernel source is vendored or modified. The original
[measurement](../../../../reports/glm53-753b-plan-review/sparse-mla-measurement.json)
binds the selected 18 headers and original native-library identity; Build
checks these exact hashes. Source-only checks run before NVCC, with separate
source/header/ELF/entry attestations after compilation. This selected-header
check is not a whole FlashInfer repository or SDK inventory claim.

The original mapped `sparse_mla_sm120.so` is SHA
`2f1c8752be9142895ec01c10f6a0f5eb3d1323fe9eff66b714667a4fa185a4df`.
Its raw CUDA-13 runtime launch was observed after replaying the unchanged
frozen query/cache/indices. The resolved chunks-per-block value is **3**,
not an inferred default. Decode uses grid `(1,4,32)`, block `(288,1,1)` and
98,608 dynamic shared bytes; merge uses grid `(1,64,1)`, block `(64,1,1)` and
128 dynamic shared bytes. All four defined output/intermediate artifacts match
the unchanged reference. The offline interposer is not part of online execution.

Selected decode/merge `.text` bytes equal the original library's corresponding
CUDA sections. Merge occurs in two original translation-unit cubins with
identical code; it is not two different numerical providers. Two fresh CMake
builds produce byte-identical native attention and metadata cubins. Compiler
flags follow the pinned FlashInfer native `-use_fast_math` path, not a new
precision choice; no JIT/FFI/Python/PyTorch/vLLM runtime is linked online.

## Native storage and lifecycle

The private workspace is exactly **2,105,856 bytes**, aligned to 256:

| Offset | Region | Bytes |
|---:|---|---:|
| 0 | BF16 `[1,64,32,512]` mid-output | 2,097,152 |
| 2,097,152 | FP32 `[1,64,32]` mid-LSE | 8,192 |
| 2,105,344 | FP32 `[1,64]` output LSE | 256 |
| 2,105,600 | GPU I32 valid length | 4 |
| 2,105,604 | Unused alignment tail | 252 |

Mirage's Apache-2.0 `cuda/metadata_m1.cu` is a one-store scalar metadata kernel.
Launch enqueues metadata → original decode → original merge on the caller's
nondefault stream. No reference output is uploaded. Create retains an owned
current context, loads two modules/three functions, explicitly preloads them
and configures decode shared memory. Launch uses stack parameters and borrowed
buffers; Runtime must drain submitted work before reuse/destruction, including
after partial failure. Uncertain context/module cleanup terminates fail closed.

The [formal Plugin gate](../../../../reports/glm53-753b-plan-review/sparse-mla-plugin-native-review.json)
uses the already-frozen real Query/RoPE query, real two-page Norm/RoPE cache and
selected positions. Only cache slot 0 is selected; the rest of the cache has
the original diagnostic initialization, not a claimed full-cache equality with
the one-page attention reference. Release, ASan/UBSan and device memcheck each
complete 200 calls across guarded/exact allocations and two Plugin instances;
all 139,524 defined output/intermediate/metadata bytes are exact. The complete
readonly inputs and workspace tail remain unchanged.

This is fixed operator acceptance, not a complete ModelRuntime layer, multi-KV
or continuous-generation gate. The old zero-workspace Package is not made
compatible by this test: the measured workspace must appear in a newly built
Plan/Package/Binding before full-layer execution. Original receipts are retained.

## C2 extension (2026-09-16)

The attention instantiation and its pinned 18 NVIDIA headers are unchanged.
Mirage-owned metadata now exposes `mirage_sparse_mla_lengths(first_length,
tokens,output)`; each active row stores `min(first_length+row,2048)`. Its source
SHA is `2e6a7c35373aa20db5e8313f6aa7f5111b48618775257f168cb804c19e3ab061`.
Build admission checks that exact source and entry, without changing old receipts.

C2 workspace is 4,211,456 B: 4,194,304 B mid-output, 16,384 B mid-LSE,
512 B output LSE and one 256 B length region. Active tokens select grid.x=1/2
and chunks=3/6. Workspace offsets derive from capacity, not active row count;
inactive rows remain untouched. Create freezes admitted profiles and preloads
modules; launch retains no caller state and introduces no new allocation API.

[Actual C2/M1 gate](../../../../reports/glm53-753b-layer0-m2-prefix/README.md)
covers C2/T2 positions2048/2049 and real M1 position0 in C1/T1 and C2/T1.
All nine Release/sanitized/memcheck runs are byte-exact, with guards, inactive
rows and zero memcheck errors/leaks. It does not prove every position, complete
ModelRuntime execution, allocation tracing or performance. No new C2 Package
has been published by this operator gate.

## Licenses

The included native headers are NVIDIA BSD-3-Clause; copyright/SPDX headers
remain unmodified in the external source tree. Redistribution must retain the
[NVIDIA terms](../../../../third_party/native-kernels/LICENSE.flashinfer-sparse-mla-bsd.txt),
FlashInfer's [umbrella Apache-2.0 license](../../../../third_party/native-kernels/APACHE-2.0.txt)
and [NOTICE](../../../../third_party/native-kernels/NOTICE.flashinfer.txt).
The explicit instantiation, metadata kernel and own C++ wrapper do not copy
FlashInfer's Python or TVM-FFI lifecycle. See the source lock and modification
ledger in [native-kernels](../../../../third_party/native-kernels/README.md).
