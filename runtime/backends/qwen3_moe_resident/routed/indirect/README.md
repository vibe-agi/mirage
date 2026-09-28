# Private cross-Expert grouped Decode AOT candidate

Implements only the native artifact portion of
[`qwen3-grouped-decode.md`](../../../../../docs/plans/qwen3-grouped-decode.md).
Main owns Plugin/CMake/workspace integration and every GPU run. Public v1,
independent 4,759,552-byte Blocks and the previous C1/C1024 artifacts are not
rewritten. This directory does not implement another runtime or publisher.

## Source contract

`overlay.py` authenticates the **actual installed**
`deep_gemm/impls/sm120_fp8_fp4_gemm_1d1d.cuh` SHA
`21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef`.
The source is from the reference image's retained `native-source.tar`, not a
historical GLM patch. The complete consumer/MMA/epilogue suffix is byte-equal
after transformation; `scheduler/gemm.cuh` SHA
`3976bb0b8ab4eb527c61d063248ed7818f34305d2b581991d2417c5eed0b7037`
is never modified. The original header's MIT license is retained in the overlay.
Declared DeepGEMM revision is `8b1392b978f5a03c828dd1711090d7fb50958b8a`;
vLLM revision is `487ecf187d3dfe74d2cf6119a92881dba403c219`. These declarations
do not reconstruct an unavailable original source HEAD; exact source bytes
are the operative identity.

The new symbol is `deep_gemm::mirage_sm120_indirect_fp8_gemm`. It retains the
original27 template arguments, including kNumGroups128, M-dynamic, F1, BF16,
BLOCK_M64/N128/K128, three stages and all original arithmetic settings. It
compile-time-rejects other families/shapes. The only execution changes are:

- one by-value `alignas(128) {B[8],SFB[8]}` descriptor parameter;
- descriptor prefetch and bounded original-route-ordinal selection;
- local B N-coordinate and SFB scale-K coordinate, with no extra Expert offset.

The new fixed17 parameter order is seven original pointers, six original u32s,
then **A, Blocks, SFA, CD**. The actual cubin's parameter sizes, offsets,
nonoverlap, alignment and <=4KiB extent are checked from `cuobjdump -elf`;
the script does not turn a predicted struct size into actual ABI evidence.
The first actual NVCC build rejected the original64-byte alignment assumption:
the installed CUTE `TmaDescriptor` is128-byte aligned. The old failed build is
retained. The candidate now requires `alignas(128)` and `alignof(...) == 128`,
and parameter ordinals13–16 must have128-byte-aligned offsets; no weaker
`>=64` assertion is substituted. The by-value descriptor package remains2048B.
The two per-projection recipes still expose five physical maps in the existing
`GemmArtifact` order: A, one Block's B, SFA, one Block's SFB, CD.

The two independent Mirage glue entries preserve the admitted original
`routed/cuda/glue.cu` arithmetic, SHA
`819fb679d088e62b191e030620312298e0ff30fe522598c125ba859f315b1d5b`:

| Entry | Parameters | Grid / block |
|---|---|---|
| `mirage_qwen_indirect_quantize` | hidden,A1,SF1,indices,rows512,device IDs,8 IDs by value,weights | (4,8,1) / (128,1,1) |
| `mirage_qwen_indirect_swiglu` | gate/up,A2,SF2,rows512 | (8,1,1) / (256,1,1) |

Caller zeroes the complete5,126,144-byte `IndirectWorkspace` before quantize.
Each original ordinal uses row `ordinal*64`; padding remains zero/-1, scales
have the full512-row column-major footprint. The original reduction entry is
not rebuilt here and still reads route outputs at stride64 rows. Descriptors
are passed by value, not uploaded from transient host arrays. Actual Block
Leases remain held until all enqueued operations are complete.

## Main's compiler-only Build command

Use the original reference image with the actual installed DeepGEMM include
root (which already supplies CUTLASS/CUTE). Do not substitute another kernel
header in the installation. An optional `--cutlass-include` exists only for an
explicitly located actual dependency; no second root is needed in this image.
No Torch import, CUDA context creation, weight read or numeric execution occurs.

```sh
set -eu
python3 -B /source/runtime/backends/qwen3_moe_resident/routed/indirect/build.py \
  --deepgemm-include /usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include \
  --cuda-root /usr/local/cuda \
  --oracle /oracle/oracle.json \
  --oracle-sha256 d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619 \
  --output /build/indirect-bundle
```

The output parent must exist, and the output must not exist. Compiles run in
an exclusive staging directory; failures retain the staging/logs and do not
publish the root. Success publishes, using the existing crash-safe helper:

- `receipt.json`: source/consumer identities, original-reference pin, actual
  compiler argv and exit/log hashes, dependency hashes taken after each compile
  and a final byte reread before publication (not a claim that every transitive
  dependency was hashed before its compilation),
  actual cubin parameter metadata, all artifact SHA/bytes, tool-source hashes,
  original licenses and explicit `native_numeric_passed=false`;
- `qwen_indirect_artifacts.hpp`: final embedded, SASS-only native artifacts;
- `include/`, `sources/`, `binaries/`, `logs/`, `licenses/`, `overlay.diff`.

Receipt top-level `header` is `qwen_indirect_artifacts.hpp` and
`header_sha256` authenticates it. Main pins the actual `receipt.json` SHA
through `MIRAGE_QWEN3_INDIRECT_BUNDLE_SHA256` before admitting the header.
The header exposes existing-type `indirect_w13`, `indirect_w2`,
`indirect_glue_cubin`, `indirect_quantize_entry`, `indirect_swiglu_entry` in
`mirage::backends::qwen3_moe_resident::routed_embedded`.

Compiler dependency paths and argv retain their actual staging paths.
`actual_compile_staging_root` identifies that pre-publication prefix; generated
files are archived at the corresponding relative paths after atomic rename.
External include files remain source dependencies, not copies of vendor trees.

## Evidence boundary

`python3 -B -m unittest discover -s .../routed/indirect -p 'test_*.py'`
currently verifies the source-admission CLI, unchanged consumer suffix,
17-argument declaration, rejected unknown source/FIFO/existing output, and that
the reference file is untouched. These host checks are not successful NVCC,
GPU, numerical or performance evidence. Main must compile and replay against
the same already-frozen eight-Expert Oracle, then the complete model; do not
claim unchanged arithmetic source alone proves identical numerical output.
