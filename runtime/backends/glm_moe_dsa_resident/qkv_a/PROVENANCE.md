# Measured M=1 native QKV-A

This private Plugin implements only `glm_moe_dsa.fp8_qkv_a.v1` on SM 12.1 with
48 SMs. It consumes finalized Resident operands directly through the existing
`ResidentKernelPluginV1`, not an Expert Block or a shared w13/w2 child bundle.
There is no online repacking, JIT, Python, checkpoint parsing, or algorithm
selection. Unsupported descriptors and pointer layouts fail closed.

## Frozen source and build

The actual fresh-JIT measurement is
[`qkv-a-package-measurement.json`](../../../../reports/glm53-753b-plan-review/qkv-a-package-measurement.json),
SHA-256 `e75663a8567bacfa48c01da6c11cf98e9c32dd56650fb953eac877adc1c274bc`.
It uses the published prefix0 Model Package rooted at
`1a28dd005b11bb32729ced6d8ecd520f3f5f9ced6a31798202fb33e44a3a3ee4`.
The measurement establishes the selected configuration, not native numerical
acceptance or execution of a complete model layer.

DeepGEMM is pinned to `8b1392b978f5a03c828dd1711090d7fb50958b8a`.
The two explicit template-instantiation files are byte-identical to its measured
generated sources. The original upstream CUDA implementations are admitted at
build time; the stage-release correction below is the sole permitted GEMM
header override. The C++ Driver wrapper supplies the fixed arguments and splits
the combined result into three caller-owned outputs.

For reproducible symbol naming, the GEMM build additionally fixes
`--frandom-seed=0x044b371` (the first seven hex digits of its measured `.cu`
SHA). Three fresh trial compiles are byte-identical and preserve every allocated
ELF section of the synchronized candidate. Without the seed, fresh CMake builds
differ in `.strtab`, `.symtab` and `.nv.merc.symtab`; those are not accepted as
byte-reproducible builds. As with q_b, repeat builds use the same resolved source
path. This Build-only naming policy is not a new numerical reference or proof
of path-independent reproducibility; formal native tests remain separate.

### Narrow stage-release correction

The GEMM-only offline build applies
[`sm120-math-stage-release.patch`](../patches/sm120-math-stage-release.patch)
to a separate, immutable single-header overlay. It inserts
`cutlass::arch::NamedBarrier(kNumMathThreads, 1).arrive_and_wait_unaligned()`
before the SF-major stage's lane0 releases. All 256 math threads participate;
the 128 producer threads do not. This is a synchronization correction, not a
new GEMM algorithm, changed precision or workspace contract. Reduce and quant
continue to use the original inputs. No installed upstream file is modified.

Original header SHA: `21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef`.
Modified header SHA: `e54e82782793b5bb2431616fcc504c445de9e339739c68105120de120168e022`.
The overlay carries the original DeepGEMM revision, both hashes, exact patch,
MIT license and build-admitter identity. The module attestation distinguishes
the original complete header inventory from the effective one. It does not
claim to have observed NVCC's command or linkage; independent fresh-build and
native numerical/memory evidence must do that. Use fresh build directories
when any overlay input changes; an existing immutable overlay is not overwritten.

The [paired and extended checks](../../../../reports/glm53-753b-plan-review/README.md#k32-trace-and-math-group-synchronization-candidate)
support this correction for the selected configurations, without proving the
underlying driver/tool root cause. Old failure receipts and the frozen numerical
reference remain authoritative history; no complete-layer gate follows.

| Input | SHA-256 |
| --- | --- |
| `cuda/gemm_m1.cu` (608 bytes) | `044b371084a89a6773c7ad1f6c8aed4d9c2350589bcf72a33f72059bb090b169` |
| `cuda/reduce_m1.cu` (272 bytes) | `ec2eae50d17dc7bc2afd4a6c16634c634838bd423764aba410235a4c1017cc84` |
| DeepGEMM `impls/sm120_fp8_fp4_gemm_1d1d.cuh` | `21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef` |
| DeepGEMM `impls/sm120_split_k_reduce.cuh` | `523c4ecd1d0935154b9d6101540b4b5c5832ddc327b9c8d6bf79c4c326f72091` |
| Reused `../cuda/shared_m1_glue.cu` | `d77d109c71d985be4222d278eb687cb054a9fddf0e1c15eaad07581097c3cc03` |

The original Mirage hidden quantizer is reused without copying its source or
loading `DriverSharedExpertM1Bundle`. Only its
`mirage_glm_shared_quantize_hidden_m1` entry is prepared and called; the two
other entries in that cubin are unused. Its Apache-2.0 source, pinned vLLM
semantic references and license are recorded in [the parent provenance](../PROVENANCE.md)
and [the retained vLLM license](../LICENSES/vLLM-Apache-2.0.txt).

DeepGEMM's complete MIT license is already retained, byte-identical to the pin,
in [LICENSE.deepgemm.txt](../../../../third_party/native-kernels/LICENSE.deepgemm.txt)
(SHA-256 `6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85`).
CUTLASS/CuTe native headers are pinned to
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`; all 802 files in `include/cutlass`
and `include/cute` were independently compared byte-for-byte with that checkout.
The canonical path-to-content-hash map SHA-256 is
`f842ecf2ab9e67846a0504a4195f59874797bde213f0ff78f2e2004178849fb0`.
Build admission enforces this map and all 55 DeepGEMM header hashes from the
measurement. The exact CUTLASS root license is retained in
[CUTLASS-BSD-3-Clause.txt](LICENSES/CUTLASS-BSD-3-Clause.txt), SHA-256
`80a7a18b73d41f64dd9ca881af35938f8de88b18c728703251f4c94d1299884d`.
No `python/CuTeDSL` files or its separate Python DSL runtime are used.

The opt-in build uses CUDA 13.0.88 and the measured compiler flags, emits SASS
without PTX, verifies the exact entry symbols, and embeds three cubins. Its
per-module build JSON binds source/compiler/cubin hashes and header identity;
the cubin hashes are build outputs, not inferred from the source hashes here.

## Exact physical and launch contract

The input is contiguous BF16 `[1,6144]`. Resident W is FP8 E4M3 `[2624,6144]`,
strides `[6144,1]`, 16,121,856 bytes. Resident S is packed UE8M0 in INT32
`[2624,12]`, element strides `[1,2624]`, 125,952 bytes. Outputs, in Plan order,
are independent contiguous BF16 `[1,2048]`, `[1,512]`, `[1,64]`. No mutable-state
binding is accepted. Buffer/view IDs and finalized Resident placement are opaque;
the Plugin does not parse layer names or require adjacent outputs.

Workspace is exactly 32,768 bytes, aligned to 256 bytes. All seven complete
launch ranges are nonnull, overflow-safe and pairwise disjoint; the six external
tensor ranges are at least 16-byte aligned.

| Workspace offset | Region | Useful bytes / reserved bytes |
| --- | --- | --- |
| 0 | Quantized hidden FP8 | 6144 / 6144 |
| 6144 | Packed hidden scale, including all TMA padding | 192 / 192 |
| 6336 | Alignment gap, untouched | 0 / 64 |
| 6400 | Combined Q/KV/KPE BF16 | 5248 / 5376 |
| 11776 | Two FP32 split-K partial planes | 20992 / 20992 |

The scale has 48 mathematical bytes at every fourth INT32 word. Its logical
strided row spans 180 bytes; the full TMA storage is 192 bytes. The existing
quantizer overwrites the complete storage, including all 144 padding bytes.
The 128 bytes after useful combined output are also untouched padding.

Five rank-2, non-interleaved TMA descriptors use element strides `[1,1]`,
L2 promotion 256B and no float OOB fill. Strides below are in bytes.

| Map | Data type | Global dimensions | Outer stride | Box | Swizzle |
| --- | --- | --- | --- | --- | --- |
| A = W | UINT8 | `[6144,2624]` | 6144 | `[128,128]` | 128B |
| B = quantized hidden | UINT8 | `[6144,1]` | 6144 | `[128,16]` | 128B |
| SFA = Resident S | INT32 | `[2624,12]` | 10496 | `[128,1]` | none |
| SFB = hidden S | INT32 | `[4,12]` | 16 | `[16,1]` | none |
| CD = combined output | BF16 | `[2624,2624]` | 5248 | `[16,128]` | none |

The frozen swap-AB, swizzle-CD=0 specialization only prefetches the CD
descriptor. It never uses that map for a global CD payload access; its declared
extent is therefore **not** the output allocation size. GEMM writes two complete
FP32 planes with stride 2624 elements. Reduction adds the two partials in order,
then narrows to BF16 into the actual 5248-byte combined output.

The 18 GEMM arguments are `D`, five null 64-bit pointers, FP32 scratch;
six UINT32 values `2624,1,6144,1,2624,0`; then the five 128-byte TMA descriptors
**by value**. In particular `stride_cd_n=2624` is not zero. Reduction takes
`D,scratch`, UINT32 `2624,1`, INT32 `1,2624`.

Launch order on the caller's stream is hidden quantization `(3,256,0)`, GEMM
`(48,384,95616)`, F=2 reduction `(11,256,0)`, and three DtoD copies of
4096/1024/128 bytes at combined offsets 0/4096/5120. Tuples mean
grid-x/block-x/dynamic-shared-bytes; other dimensions are one. The measured
GEMM has BM/BN/BK 128/16/128, five stages, 128 TMA and 256 math threads,
store-BM 128 and split-K factor **2**. No heuristic or alternate specialization
is retained. All native launches use ordinary `cuLaunchKernel`, without PDL
attributes. The offline reference's native quant wrapper used its own upstream
fixed PDL attribute; the measurement's `deepgemm_pdl=false` does not describe
that entire reference pipeline. Numerical equivalence requires separate evidence.

## Ownership, failures and verification boundary

`QkvAActivationInput` provides a current expected CUDA context and a retaining
`shared_ptr<const void>` control block. Empty and alias-of-empty owners fail;
real owning aliases, including a stored-null alias, are accepted. Create checks
every selected node and the actual device, loads all three modules/functions
once per activation, and opts the GEMM into 95,616 dynamic shared-memory bytes.
The copied owner outlives module unload. Destroy establishes the owned context
if needed, including when querying the current context fails. Failure to push,
unload any module, or pop and confirm the expected popped context terminates
fail closed: this `noexcept` cleanup cannot silently discard handles or return
with an unrestored context. Successful cleanup restores the caller's context
before releasing the owner. Six fork-isolated host death cases cover those
failure points; normal cross-context restoration remains covered separately.

The shared instance retains no per-launch pointers, workspace, stream, session
or position. Launch validates everything and prepares all five stack-local TMA
descriptors before the first CUDA submission. It has no C++ allocation, module
loading, file access or synchronization. Errors return a v1 status and prevent
subsequent stages. After partial submission, Runtime must still drain the stream
before reusing any borrowed buffer or destroying the instance; the Plugin owns
neither the workspace nor a completion event.

Host tests call the public v1 callbacks with only the external Driver boundary
replaced. Seven test groups cover descriptor admission/rejection, exact measured
arguments, owned/preloaded activation, all 16 preparation failures, five TMA
failures, six submission failures, context loss, overflow/alignment/alias checks,
and two threads each making 1000 interleaved launches across two instances with
C++ heap allocation forbidden. They prove host contract/control flow, not
numerical parity, GPU allocation tracing, device bounds or full-layer execution.
Release and ASan/UBSan host runs pass; hardware/Oracle acceptance is recorded
separately by the native integration runner.

```sh
cmake -S runtime/backends/glm_moe_dsa_resident/qkv_a -B /tmp/mirage-qkv-host -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-qkv-host -j
ctest --test-dir /tmp/mirage-qkv-host --output-on-failure
```
