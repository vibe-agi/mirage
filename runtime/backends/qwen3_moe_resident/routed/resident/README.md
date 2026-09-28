# Single-layer resident routed Window

Current explicit tile experiments (`build.py --tile ...`) preserve the same
v1 Package/Plugin seams. `retained` remains the default; changing the tile is
not automatic tuning or permission to skip numerical admission. See
[the bounded plan](../../../../../docs/plans/qwen3-native-parity-tail.md) and
[measured outcomes](../../../../../reports/qwen3-fully-resident-control/native-parity-tail.md).

The native validator now checks all eight ordinals in parallel while retaining
the same exact error-bit union, actual PageTable checks, sticky caller status,
and complete indices write. Both serial and parallel helpers passed66 invalid
cases and66 same-context Oracle recoveries. Descriptions below of the original
one-thread validation remain historical where applicable; the contract is not
weakened by parallel execution.

This optional v1 Plugin extension replaces CPU Top8/weight-descriptor assembly
with a pre-admitted immutable all-Expert device table. It is not a graph runtime.
Main owns PackageRuntime's real complete-domain Lease, node identity checks,
Window retirement, caller status and device validation. Existing C1, indirect
and C1024 Prefill paths remain available and unchanged mathematically.

## Ownership and exact allocations

`RoutedExpertKernelPluginV1.resident` is enabled only when the private build
definition `MIRAGE_QWEN3_RESIDENT_ROUTED` is present. Its three-argument
`allocation_bound(parent,node,domain)` validates the C1024 Qwen descriptor and
returns `2*68608 + sizeof(ResidentWindow)`: one68608-byte device image, one
temporary68608-byte host staging image and the fixed persistent host object.
This is the default `global` mode. These are explicit requested allocations, not a complete accounting of opaque
Driver/allocator overhead. Parent activation preloads native modules once;
Windows share ownership so module/context resources cannot disappear early.

The device image is128-byte aligned:

| Region | Offset | Bytes |
|---|---:|---:|
| W13 B[128],SFB[128] | 0 | 32768 |
| W2 B[128],SFB[128] | 32768 | 32768 |
| Expected page/generation/address[128] | 65536 | 3072 |

`create` accepts all128 bindings in Expert-ID order for exactly one domain.
Every page index, generation, block size, address, alignment, span, uniqueness
and declared allocation limit is checked before native allocation. It reuses
the existing exact Block views and `cuTensorMapEncodeTiled`; weights are never
copied/repacked. The full table is uploaded once, and create waits for upload
completion before discarding staging. Failed upload also attempts a drain
before reclaiming the unpublished allocation.

No node/string pointer, domain pointer or bindings pointer from create is
retained. The Window copies the domain, fixed expected bindings and real
PageTable address/count; it rechecks `node_contract` at launch. PackageRuntime
is responsible for matching node identity to the prepared Window, and holds
the real Lease until Window destruction after all associated streams drain.
The PageTable/bindings/weights must not be mutated during the Window's active
device interval. Volatile GPU page reads do not replace that lifetime rule.

## Device path and fail-closed status

One decode call has six launches, all on the caller's stream:

1. Single CTA validates actual device Top8 IDs, weights and actual
   `DevicePageEntry` ready/generation/address against copied expected metadata.
   Each page index is bounded before access. Existing caller status is retained.
2. Quantize/replicate the hidden row into the eight first rows.
3. W13 grouped GEMM using global descriptors indexed by validated Expert ID.
4. Original post-product BF16 SwiGLU and UE8M0 quantization.
5. W2 grouped GEMM through the same immutable table.
6. Original-ordinal FP32 weighted reduction and BF16 output.

The validator only ORs failure bits into caller-owned status. Any failure makes
all512 grouped indices -1. The following kernels return without accessing
invalid descriptors or writing the output; no validation failure executes a
trap. Caller checks status after actual stream completion before accepting a
step. Only caller may clear it, once per step. Status, scratch and I/O ranges
must not alias each other, the immutable device table, the full checked
PageTable span, or any of the128 held Expert Blocks.

The old complete512-row `IndirectWorkspace` layout and mathematical formulas
are unchanged. The table is a separate activation allocation; per-launch
scratch clearing cannot erase it. Launch allocates/uploads nothing and performs
no CPU route readback or wait. It still builds six common A/SFA/CD descriptors;
only the weight B/SFB descriptors are immutable table entries.

## Global TensorMap synchronization

The overlay keeps the pinned original consumer/MMA/epilogue byte-identical and
does not change its scheduler. It changes the indirect private entry to
`mirage_sm120_resident_fp8_gemm`, with18 actual parameters: original seven
pointers, six u32s, A, device table pointer, SFA, CD, caller status pointer.

Each **actual TMA-issuing thread** executes
`fence.proxy.tensormap::generic.acquire.sys [descriptor], 128` for its selected
B and SFB maps. Global maps are never passed to `prefetch.tensormap`; the
original three parameter-space A/SFA/CD prefetches remain. Host-copy publication
requires `.sys`, not the original GPU-written-table helper's `.gpu` scope.
This follows the archived [CUDA13.0 Programming Guide](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-c-programming-guide/index.html),
"Using TMA to transfer multi-dimensional arrays" and its global TensorMap
publication example. Stream ordering alone is not substituted for the proxy
acquire.

Original source SHA remains
`21b18f54b16fdc4903638471ffc7c6185b52d94de3006e984d70749a979d4aef`;
consumer suffix SHA remains
`88c84134725bc5c64b290930bb5fed23684c0dc2a74e2bde9c0e10dc01c1723d`.
The overlay reuses the prior hash-admitted helper, MIT source attribution and
original licensing. New glue is Mirage Apache-2.0 code retaining the same
vLLM487ecf187/DeepGEMM reference arithmetic. No changed GLM header is used.

## Main's compiler-only build

Use the actual installed DeepGEMM include and the actual CUTLASS/CUTE include
used by the preceding successful Build. No weight download or new Oracle is
needed. The output is a fresh directory; previous evidence is not overwritten.

```sh
python3 -B /source/runtime/backends/qwen3_moe_resident/routed/resident/build.py \
  --deepgemm-include /usr/local/lib/python3.12/dist-packages/vllm/third_party/deep_gemm/include \
  --cutlass-include /actual/cutlass/include \
  --cuda-root /usr/local/cuda --oracle /oracle/oracle.json \
  --oracle-sha256 d2e5f4c4f601d4f773939d11036a5947089ea04d83049087f875c7c58cb5c619 \
  --output /build/resident-bundle
```

The compiler-only script creates two GEMM cubins and one four-entry glue cubin,
checks SASS-only ELF and actual18-parameter size/offset/alignment, retains source,
logs, dependency hashes after each compile and final reread, licenses and a
root-last receipt. The receipt kind is `qwen3-private-resident-grouped-build`;
header is `qwen_resident_artifacts.hpp`, authenticated by top-level
`header_sha256`. Main should pin the complete receipt SHA in CMake and pass its
verified absolute header as `MIRAGE_QWEN3_RESIDENT_HEADER`.

No CMake file was changed by this subtask. Main can add a host variant from the
existing `src/plugin.cpp` and `tests/plugin_test.cpp`, defining
`MIRAGE_QWEN3_RESIDENT_ROUTED=1`; `tests/fakes/qwen_resident_artifacts.hpp` is
explicitly only the external Driver boundary fixture, never native evidence.

Host Release tests pass for default, indirect, resident and combined builds;
combined ASan/UBSan with stack-UAR enabled also passes. Source CLI tests prove
the pinned source/unchanged consumer/global-map acquire/declaration contracts.
They do **not** prove GPU validation or arithmetic. Main's real Package layer0
128-Expert harness reuses the original8-Expert Oracle, compares all eight
intermediates/outputs and tests invalid IDs/weights/page metadata with same-context
recovery. Complete-model and performance qualification remain separate.

## Explicit affine candidate

`build.py --addressing affine` selects a separate native entry,
`mirage_sm120_affine_fp8_gemm`; omission keeps `global`. The existing consumer,
MMA, epilogue, scheduler,27 template arguments, six launches, validation/status,
512-row workspace and original-ordinal reduction are unchanged. In particular,
this does not set `GemmType::Batched` or make A/SFA/CD rank3.

Before any native allocation or map encoding, `create` proves every one of the
128 actual bindings equals `base + eid*S`: positive S, S>=BlockBytes,16-byte
multiple, below2^40, complete checked address span. All pre-existing capability,
uniqueness,4096-alignment and alias checks still apply. Non-affine domains are
rejected by this explicit candidate; there is no fallback, online repack or
assumption that S equals4759552. The host fixture deliberately uses S=8388608.

Only four immutable host maps are needed:

| Map | Dimensions | Byte strides | Box |
|---|---|---|---|
| W13 B | `[2048,1536,128]` | `[2048,S]` | `[128,128,1]` |
| W13 SFB | `[1536,4,128]` | `[6144,S]` | `[128,1,1]` |
| W2 B | `[768,2048,128]` | `[768,S]` | `[128,128,1]` |
| W2 SFB | `[2048,2,128]` | `[8192,S]` | `[128,1,1]` |

The GPU allocation is only3072 bytes of unchanged `ExpectedBinding[128]`, at
offset0. Its exact requested bound is `3072 + sizeof(ResidentWindow)`; the
Window includes its own512-byte host maps and copied metadata, with no separate
temporary upload image. Global mode retains its original68608-byte device
image and staging formula. Opaque Driver/allocator overhead is not claimed.

The private GEMM still has18 parameters; arg14 is now a256-byte,128-aligned
`{B,SFB}` by-value pair. Build checks actual ELF parameter sizes, offsets,
alignment and total<=4KiB before publication. The Driver copies these maps to
parameter space. Only B/SFB use the pinned `tma::copy<...,char,true>` entry,
with sanitized actual Expert ID as coordinate3, never original route ordinal.
Their box third dimension is1, retaining the exact per-stage transfer size.
Parameter maps use normal descriptor prefetch, without global-map proxy fences.
The selected [pinned CUTE3D implementation](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/include/cute/arch/copy_sm90_tma.hpp)
and [CUDA13.0 TensorMap constraints](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TENSOR__MEMORY.html)
are recorded in source admission. Real Driver acceptance and numeric results
remain Main's next gate; host tests are not GPU evidence or a speedup claim.

Generated header/receipt expose `resident_affine`, and the header sets the
private compile selector. Existing old global headers remain valid by default;
forcing affine against an old/global header fails compilation. No public ABI
or CMake file changes are needed to select the new authenticated bundle.
For the host fixture only, add `MIRAGE_QWEN3_RESIDENT_AFFINE=1` to the existing
resident Plugin test variant. Both modes declare position independence through
the already supplied `supports_device_position` callback capability.

Main's fresh build uses the same command above plus:

```text
--addressing affine --stage-name compile-stage --output /out/bundle
```

Keep content-derived seeds. For the two fresh reproducibility runs, separate
containers mount different new host output roots at the same `/out`, giving
NVCC the same canonical TU paths. Named staging uses exclusive mkdir and cannot
reuse an existing stage. Old artifacts are never overwritten. The original
8-Expert Oracle, high120..127 routes, invalid/stale cases and same-context
recovery remain the required GPU tests before full-model comparison.
