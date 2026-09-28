# Measured native attention output projection

This private `ResidentKernelPluginV1` implements
`glm_moe_dsa.fp8_attention_output.v1` for the measured M=1 geometry on GB10.
It does not parse model config/checkpoints, select a provider or repack weights
online. Buffer/view/operation IDs stay opaque; incompatible physical descriptors
fail before CUDA submission.

## Frozen reference and source

The original [measurement](../../../../reports/glm53-753b-plan-review/attention-output-measurement.json)
has SHA `8e60aa8966f2878b0185d915f885811758f3551ba44146104d53c7907791ee0c`.
It reads actual final W/SF from the immutable `dc82…` Package, compares them to
the original native finalizer and calls the unchanged vLLM o-proj module under
the same Worker profile. Input is the existing value-latent-BMM output, SHA
`736a70692272c5f7ea7d84977bfcc9fb07181242fdcb3ec9c7ee77e0fca41719`.
Two fresh measurements match all ten raw artifacts. No 65-token reference was
rerun or replaced.

The generated 607-byte `cuda/gemm_m1.cu` is copied byte-for-byte from the actual
measured cache, SHA `c6645964b6748da8f6520d335a2edf1ecf455e34faad6b21e51b9d0a656fdd23`.
It includes DeepGEMM `8b1392b978f5a03c828dd1711090d7fb50958b8a` native headers;
the vendor implementation is not vendored. Build separately admits the original
55 DeepGEMM + 802 CUTLASS/CuTe header map, then applies the explicitly verified
[math-group stage-release overlay](../qkv_a/PROVENANCE.md#narrow-stage-release-correction)
only to GEMM. Quantization compiles the existing `../cuda/shared_m1_glue.cu`
unchanged (SHA `d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03`).
New-shape numerical/memory/repetition tests must qualify that reuse; previous
QKV/q_b success is not sufficient evidence by itself.

## Physical and launch contract

| Role | Physical representation | Bytes |
|---|---|---:|
| Input | BF16 `[1,64,256]`, contiguous flattened K=16384 | 32,768 |
| Output | BF16 `[1,6144]`, contiguous | 12,288 |
| W | FP8 `[6144,16384]`, strides `[16384,1]` | 100,663,296 |
| W scale | packed UE8M0 in I32 `[6144,32]`, strides `[1,6144]` | 786,432 |

Workspace is **16,896 bytes**, aligned to 256: FP8 activation `[0,16384)` and
complete packed scale `[16384,16896)`. The original Oracle's strided scale
span is 500 bytes; the separate 512-byte artifact adds only twelve zero padding
bytes and was not uploaded to that Oracle. The native quantizer must initialize
all 512 bytes. No split-K FP32 workspace exists for the observed F1 recipe.

The reused quantizer launches eight CTAs of 256 threads. GEMM has effective
MNK `(6144,1,16384)`, BM/BN/BK `128/16/64`, ten stages, grid `(48,1,1)`,
block `(384,1,1)`, 98,816 dynamic shared bytes and PDL disabled. Seven pointer
arguments (only D nonnull), six UINT32 values and five 128-byte-aligned TMA maps
are passed by value. TMA dimensions/strides/swizzles come from the actual log;
interleave/L2/OOB settings follow the pinned native source and are not falsely
labelled as observed raw TMA bytes. The CD map is only prefetched in this
specialization; its logical extent is not the output allocation size.

Create owns/preloads two modules/functions under the retained current context.
Launch validates complete borrowed ranges, then only enqueues quant→GEMM on
the caller's nondefault stream. It has no heap allocation, file access, JIT or
context switching. Runtime must drain submitted work before reuse/destruction;
uncertain native cleanup terminates fail closed. This linear operation does
not impose a position-0 restriction, but its fixed numerical evidence is not a
complete layer or multi-token generation claim.

## Attribution

Retain DeepGEMM's [MIT license](../../../../third_party/native-kernels/LICENSE.deepgemm.txt)
and the pinned [CUTLASS BSD license](../qkv_a/LICENSES/CUTLASS-BSD-3-Clause.txt).
The existing Mirage quantizer is Apache-2.0 with vLLM semantic sources recorded
in the [parent provenance](../PROVENANCE.md). Its current entry computes only
activation quantization, not routed/shared SwiGLU. The new wrapper does not
link the Python/PyTorch/vLLM runtime. Source admission is separate from native
numerical acceptance and full Package→ModelRuntime execution.

## Bounded native qualification

The [unseeded build diagnostic](../../../../reports/glm53-753b-plan-review/attention-output-native-initial-review.json)
is numerically exact but not cubin-reproducible. Adding only
`--frandom-seed=0xc664596` at the same resolved source path yields three
byte-identical trial compiles; allocated ELF sections equal the unseeded
barrier candidate, not the unmodified upstream implementation. Two fresh
formal builds and two subsequent root builds retain GEMM SHA
`ce751667374095a51e594f82e5cfaef842d1d814aae936eac143b3faee79937d`
and quantizer SHA
`386509620d0c87ccabbb8719e8fa59ca6f19a98e4ff86c481751aa802e31d775`.
Each contains one sm_120 ELF and no embedded PTX. This is measured build
reproducibility, not a claim to have diagnosed the compiler's root cause.

The [integrated-library/new-Package gate](../../../../reports/glm53-753b-plan-review/attention-output-new-package-native-review.json)
uses root `53ac677c…` with its measured 16,896-byte workspace. Release,
ASan/UBSan and device memcheck each make 100 calls over two instances and
guarded/exact allocations. All 16,384 FP8 bytes, 512 scale bytes and 6,144 BF16
outputs are bit-exact, with complete readonly readback and zero memcheck
errors/leaks. Integrated root Release and ASan/UBSan each pass 37/37 CTests.
No reference/provider/threshold changed; the coherent 65-token capture was
not rerun. This does not prove all positions, long stress, other GEMM shapes,
complete layer execution or the full ModelRuntime/UMA/purity gates.
