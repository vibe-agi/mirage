# Measured-M1 dense FFN candidate

This private `ResidentKernelPluginV1` implements the physical contract of
`glm_moe_dsa.fp8_dense_swiglu.v1`. It has no model config/checkpoint parsing,
provider selection, runtime repacking or routed/shared SwiGLU call. Operation,
view and buffer IDs remain opaque. No position-0 restriction is introduced;
the fixed M1 implementation is not numerical evidence for every layer/position.

## Original reference

The original [dense measurement](../../../../reports/glm53-753b-plan-review/dense-ffn-measurement.json)
SHA is `9c52c225a345a3faf46fac47f093d702ee6e5cd786087440502665e6508c773e`;
the [repeat measurement](../../../../reports/glm53-753b-plan-review/dense-ffn-measurement-repeat.json)
SHA is `3102633bd2049ab081cfe3accb3878a22124743225d56f038945aacadd391094`.
The reference calls original layer0 `DeepseekV2MLP` on the separately bound
native norm→FFN input receipt `f787c9ecb83b51620e18f16eaac14f93f08f222d329545e36a16c4ad56cd0f1c`.
All four Package W/SF views are compared to the original native finalizer and
reread unchanged. The Package root is
`53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442`.
The original 65-token receipt was neither rerun nor relabelled as containing
FFN input. Its independently extracted MLP output supplies an additional gate.

Original raw SHA identities are:

| Tensor | SHA-256 |
|---|---|
| BF16 FFN input | `70a5f60c8c695b2fa775d699ea63ea45cd95a943abdc6b9ded157d29941ebc8a` |
| BF16 gate/up | `05d30959aeb696900a8537db409274cd76adb6b8269729903c7796b2c7f35a33` |
| BF16 activation | `22295924fff17b85b56b07fe44f3bad8dda806757e911645262cee2f3cf301df` |
| BF16 MLP output | `6fd60f36bf060a29be86f8952035c9418b45e483d5650a1b86be31b0900389b1` |

The complete new Worker profile retains the explicitly reviewed historical
AOT-helper `614829…`→`e15f…` identity transition. No numerical/provider field
is exempted from comparison. The reference uses original vLLM
`487ecf187d3dfe74d2cf6119a92881dba403c219`, DeepGEMM
`8b1392b978f5a03c828dd1711090d7fb50958b8a`, CUDA 13.0.88 and original
DeepGEMM header `21b18f54…`, not the Mirage stage-release override.

## Physical contract and five submissions

Input/output are contiguous BF16 `[1,6144]`, 12,288 bytes each. Four ordered
Resident operands are required:

| Operand | Dtype, shape and element strides | Bytes |
|---|---|---:|
| gate/up W | FP8 e4m3 `[24576,6144]`, `[6144,1]` | 150,994,944 |
| gate/up SF | I32 packed UE8M0 `[24576,12]`, `[1,24576]` | 1,179,648 |
| down W | FP8 e4m3 `[6144,12288]`, `[12288,1]` | 75,497,472 |
| down SF | I32 packed UE8M0 `[6144,24]`, `[1,6144]` | 589,824 |

Both actually observed GEMMs are F1: effective MNK `(24576,1,6144)` and
`(6144,1,12288)`, BM/BN/BK `128/16/64`, ten stages, 48 CTAs × 384 threads,
98,816 shared bytes, PDL off. Neither has FP32 split-K workspace. Original
generated source SHAs are respectively `ffd68a7bb3b9f7f27fd337a345d8ed091ea5c550e6321bf25266c45311847662`
and `b2788c820124169fc72889cccf2e670b4bf5eece2180bcfe403e94390b6f5f9f`.
These identify measured source artifacts, not an assertion that a new AOT
binary or build command has already been validated.

The candidate reserved workspace is exactly **92,928 bytes, alignment 256**:

| Region | Half-open byte range |
|---|---|
| hidden FP8 | `[0,6144)` |
| hidden full SF | `[6144,6336)` |
| untouched padding | `[6336,6400)` |
| gate/up BF16 | `[6400,55552)` |
| activation BF16 | `[55552,80128)` |
| activation FP8 | `[80128,92416)` |
| activation full SF | `[92416,92800)` |
| untouched padding | `[92800,92928)` |

Submission order is existing hidden quantizer (3×256) → gate/up GEMM →
independent dense activation (48×256) → existing hidden quantizer (6×256) →
down GEMM. The reused quantizer initializes full 192/384-byte SF footprints;
the original Oracle had only 180/372-byte strided storage spans. Neither the
Oracle allocation nor its numerical reference is extended/substituted.
No generic memset/copy writes reserved workspace padding.

The ten TMA descriptors retain the measured dimensions, byte strides, boxes
and swizzles. Each GEMM has seven pointers (only D nonnull), six UINT32 values
and five 128-byte-aligned maps passed by value. Rank 2, interleave-none,
L2-256B and OOB-none are source-derived from pinned
`csrc/jit_kernels/impls/runtime_utils.hpp:145` (SHA
`a1ae170d9f2ccccdca6a9f5bc320489c4e5522c7987a02375b2d5c398d52f01a`).
Argument order/nullability/strides follow
`csrc/jit_kernels/impls/sm120_fp8_fp4_gemm_1d1d.hpp:102` and `:254` (SHA
`0ff0f7afd92db27634296337ab1191fab47acbbfbfa615bfbdcc6d043f5d389c`).
The receipt queried compiled parameter offsets separately after reference
completion; it did not observe original Driver argument values or raw TMA
bytes. F1/swizzle-CD=0 only prefetches the CD map; its large logical extent
is not the output buffer capacity.

## Activation and attribution

`cuda/activation_m1.cu` is a new scalar Mirage implementation, SHA
`2fce744cd790cf6ea9e03b11c75d81fb25f5057c4bff9dc8a6e433b2694efe7f`.
It does not copy or instantiate the native vectorized activation kernel.
Each of 12,288 threads reads gate `input[i]` and up `input[12288+i]`, writes
one BF16 activation, and touches no padding. It explicitly narrows SiLU to
BF16 RN before multiplication, then narrows the product to BF16 RN. The native
`up + 0.0F` beta addition is preserved. There is no old shared up-offset 2048,
fused quantization or routed FP32-only SwiGLU substitution.

Semantic primary sources are pinned vLLM
[`activation_kernels.cu`](https://github.com/vllm-project/vllm/blob/487ecf187d3dfe74d2cf6119a92881dba403c219/csrc/libtorch_stable/activation_kernels.cu#L50),
especially `packed_compute`, `packed_silu_kernel`, and the `silu_and_mul`
call with `act_first=true`, clamp off, alpha=1 and beta=0; source SHA is
`4b9339f37553bc6f1f369a2c4b2a2222536f638e73b61c9d5bda87d3a4e478d7`.
The BF16 conversion helper in `cuda_vec_utils.cuh` has SHA
`97255c093bda8d054185803d14930fd910ce0cdcdabe9157898c9ee9f4f33be4`.
The actual Oracle dispatched `SiluAndMul.forward_cuda`, `_C.silu_and_mul`,
from native library SHA `cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0`.
Internal SiLU values and its native device entry/launch were not separately
captured; source semantics are not device numerical acceptance.

The quantized-input entry is compiled from unchanged
`../cuda/shared_m1_glue.cu`, SHA
`d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03`.
Only `mirage_glm_shared_quantize_hidden_m1` is selected; no shared/routed
activation is invoked. Mirage glue is Apache-2.0; retain the semantic-source
[vLLM Apache license](../LICENSES/vLLM-Apache-2.0.txt),
[DeepGEMM MIT license](../../../../third_party/native-kernels/LICENSE.deepgemm.txt)
and [CUTLASS BSD license](../qkv_a/LICENSES/CUTLASS-BSD-3-Clause.txt).
GEMM source admission, any explicitly verified math-group header override,
and the four generated embedded headers are owned by the separate build
integration. This wrapper does not modify the image or upstream tree.

## Lifecycle and current evidence boundary

Create validates all selected descriptors and the owned current SM121/48-SM
context, loads/preloads four independent modules/functions and configures both
GEMM shared-memory limits. Launch validates all seven complete borrowed ranges
before CUDA, encodes both sets of maps before submitting, and stops immediately
after any failed submission. Null/legacy/per-thread default streams are rejected.
There is no hot-path heap allocation, module loading, JIT, file access, repack,
memory allocation, synchronization or context switching. Runtime must drain
even partially submitted work before destroying the instance or borrowed
storage. Cleanup reverse-unloads under the retained context and terminates
instead of returning ownership after uncertain unload/restoration.

Public-callback host tests passed with Clang C++20 Release (`-O2`) and
ASan/UBSan (`-O1 -g -fsanitize=address,undefined`). Tests use only an external
Driver fake, never synthetic GPU arithmetic. They cover the complete five-call
parameter chain, descriptor/range rejection, preparation/map/submission failure
points, context ownership, two-instance interleaving, no hot-path `new`, and
fail-closed cleanup death cases. No implementation/CMake outside the assigned
new files was changed by this task. No NVCC/SSH/GPU run was performed here.

The new activation, full-scale reuse, workspace padding, two AOT GEMMs and
the complete five-kernel chain still require Main's independent original-Oracle
comparison and native memory/repetition gates. The candidate 92,928-byte
budget is not claimed to be an approved Adapter Plan or full-layer/runtime gate.
