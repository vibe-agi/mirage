# Qwen QK norm/RoPE: unchanged normal-graph AOT integration

This is the bounded C=1 / C=1024 integration module for
`qwen3_moe.qk_norm_rope.v1`, not a new norm/RoPE implementation, reference
selection, benchmark, or full-model qualification. The generic Plugin ABI and
parent CMake are unchanged.

## Exact arithmetic artifact

QK arithmetic is the unchanged SM121 cubin from the admitted normal vLLM
`487ecf187d3dfe74d2cf6119a92881dba403c219` / Torch `2.13.0+cu130` /
Triton `3.7.1` graph. No source-level eager substitute or hand-written
floating-point formula runs in this Plugin.

The selected artifact directory is
[STO7PHMF…](../../../../reports/qwen3-fully-resident-control/compiled-qk-source/STO7PHMFUTWCFJTTL5HITCMFOHEQJVJLV4RIZXM2PF2RT4RYACAA/).

| Existing file | SHA-256 |
| --- | --- |
| `triton_red_fused_2.cubin` | `9e05799b7985658e790b9493143969ca47ea44ebe344e00894510982cc7b3d55` |
| `triton_red_fused_2.source` | `3bbb07fe2398a74cb1cbeb41c5eb2753b47098c9b0edeaa7f087132fbaa38c44` |
| `triton_red_fused_2.json` | `807b99ddd7711a0875dcf14348a69693820604331ba873605a2c952b252bb3bf` |
| `triton_red_fused_2.ptx` | `481ea867f171974586ed19828b7ceaea8466440cd2e39379fdc354d0ab170b45` |
| `triton_red_fused_2.ttgir` | `26efc6a63f89176760799d0d3c0ab6586e9ea9ad3858dfef087ab468eae4ba90` |

This was not selected by its non-unique kernel name. Its TTGIR is
XBLOCK8/RBLOCK128, eight warps/256 threads. For M1, `ceil(32/8)+ceil(4/8)=5`
programs; for 1024 input tokens the grid is 4608. Those match the original
[normal trace](../../../../reports/qwen3-fully-resident-control/native-reference-1/profile/)
with 705 grid-5 and 47 grid-4608 launches, block256/registers42/shared0.
Other same-named cached configurations do not match both launch geometries.

PTX declares target `sm_121a`, entry `triton_red_fused_2`, `.reqntid 256` and
eleven parameters: QKV, q-gamma, device I64 position, BF16 cos/sin table,
k-gamma, Q output, K output, I32 q-rows=32, I32 k-rows=4, global-scratch and
profile-scratch pointers. The latter two are unused and explicitly zero;
the corresponding JSON sizes are zero. Launch is grid5/block256/shared0.
The original reduction, FMA, BF16 conversions and fused lowering are preserved
by using the original bytes, rather than inferring them from Python source.

## Minimal own CUDA and v1 ports

`cuda/prepare_v_m1.cu` retains its historical filename and now exports
`qwen3_qk_prepare_v_rows`: Mirage-owned Apache-2.0 scalar plumbing only.
One 512-thread block per actual row copies the 512 BF16 **bit patterns**
beginning at that row's QKV channel4608 to V and stores
`ResidentLaunchV1.position + row` into its already allocated I64 slot.
The normal cubin follows once on the **same** caller stream, with dynamic
q_rows=32T/k_rows=4T and grid=ceil(32T/8)+ceil(4T/8), i.e.4608 at T1024.
T1 uses the same unchanged normal arithmetic artifact and grid5.
No host-buffer asynchronous-copy lifetime, weight repack, dtype conversion,
online compiler, Torch, Python or Triton runtime is introduced.

- Input: contiguous BF16 `[C,5120]`, C is1 or1024; actual1<=T<=C.
- Outputs: Q `[C,32,128]`; K and V `[C,4,128]`; only valid T rows are written.
- Read-only operands: BF16 q/k gamma `[128]`; BF16 table `[capacity,128]`,
  cos64 followed by sin64. Table capacity is1..8192; position+T must fit.
- Workspace: **256 B(C1) or8192 B(C1024), alignment256**. The first8T bytes hold positions;
  it must not overlap any operand or output. Tensor pointers require16-byte
  alignment to honor the original compiled input assumptions.
- Read/read aliases are allowed; every writable range is disjoint from all
  other ranges. No mutable session-state port is added.

Create retains the owned current SM121/48-SM context and preloads both cubins
and functions. Launch performs no explicit allocation, file I/O, JIT, repack,
or synchronization. Failure of the normal submission can follow an enqueued
helper: Runtime must still drain the stream before releasing scratch/output
or destroying the activation. Partial module preparation rolls back both
modules; retirement restores the caller's prior context.

## Build and necessary native entry

The existing
[embed helper](../../../cmake/embed_cubin.cmake) is used
verbatim with unique symbol prefixes and the `qwen3_moe_resident::embedded`
namespace; the generated headers contain byte arrays only.
CMake checks all five frozen artifact hashes, and compilation checks the
embedded original cubin/source identities. The original cubin is not rebuilt.

```sh
cmake -S runtime/backends/qwen3_moe_resident/qk_rope -B /tmp/qwen-qk-native \
  -DCMAKE_BUILD_TYPE=Release -DMIRAGE_QWEN3_MOE_QK_ROPE_ENABLE_CUDA=ON \
  -DMIRAGE_QWEN3_MOE_QK_AOT_DIR=/path/to/STO7-artifacts
cmake --build /tmp/qwen-qk-native --target mirage_qwen3_moe_qk_rope_plugin \
  mirage_qwen3_moe_qk_rope_native_probe -j2
```

The static library exports `qk_rope_plugin()` and takes
`QkRopeActivationInput{expected_context, context_owner}`. Main owns parent
target linkage and complete Plan/Package composition.

```text
mirage_qwen3_moe_qk_rope_native_probe INPUT_DIR NEW_OUTPUT_DIR TABLE_CAPACITY POSITION [REPETITIONS [TOKENS]]
```

Specifying TOKENS selects C1024 buffers even when T=1; omission preserves the
old C1 probe. The entry reads only `input0.bin` and `weight0.bin`/`weight1.bin`/`weight2.bin`
with the exact sizes above. It reads **no expected outputs**. It guards every
allocation, checks all read-only bytes, verifies each stored position and V
bit-copy, untouched scratch/inactive-output tails, and fixed-position replay.
Only after Plugin/buffer/stream/context retirement does it emit computed
`output0.bin`, `output1.bin`, `output2.bin`. Its receipt explicitly leaves
numerical reference and full-model qualification false. Main schedules all
GPU execution; this task executed only host Plugin-seam checks.

`tools/generate_reference.py` remains the separate offline table-only exporter
under the actual pinned vLLM configuration context. It is not called by the
native build/entry; no eager or newly compiled subgraph replaces the frozen
normal-graph artifact. No new reference matrix or general freeze framework is
part of this batch integration. Host Plugin checks cover T1024, tail T3 and T1;
actual batched native arithmetic remains subject to Main's integrated run.

## Attribution and remaining qualification

The source arithmetic belongs to the pinned vLLM IR RMSNorm and
RotaryEmbedding/ApplyRotaryEmb definitions; the selected artifact was generated
by the normal Torch/Inductor/Triton toolchain. vLLM's contributor notices and
Apache-2.0 license are retained in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt),
byte-identical SHA `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
No upstream GPU arithmetic source is copied or rewritten. CUDA toolkit/Driver
and toolchain distribution licenses remain applicable to their own artifacts.

Host tests use fakes only at the external CUDA Driver seam; they do not prove
GPU numerics or hidden Driver allocation behavior. Main must build/run the
actual entry and integrate the complete existing Qwen Plan. This directory
does not claim that one correctly linked operation closes the full model.
