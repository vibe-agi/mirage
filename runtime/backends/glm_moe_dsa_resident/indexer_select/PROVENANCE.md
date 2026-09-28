# Bounded original-kernel indexer selector

This private backend implements the existing
`glm_moe_dsa.sparse_indexer_topk.v1` Resident Kernel Plugin seam. It introduces no
public ABI, adapter framework, profiler, online vLLM dependency, or reference
tensor input. Main owns binary admission, generated embedding headers, CMake,
Plan/Package rebuilding, and the composed native numerical gate. Host contract
tests below are not a GPU Oracle and do not qualify the composed selector.

## C2 bounded extension (2026-09-16)

C1/128 retains its original three modules and launches. C2/2112 additionally
loads the unchanged original M2 logits ELF (27,360 B, SHA
`1dbd0b968dc261c61ada4e6451826edf5682eed168e0160d2675d6f0e94a2c9b`),
bound to the actual DeepGEMM replay receipt
`54c493e1339b1fa45432d3152373b38877a09ddbc9497c90d3516a0659279ea8`.
DeepGEMM revision and MIT license below are unchanged. This is frozen binary
import, not a claim that the original fresh JIT builds are byte-reproducible.

The only authored CUDA addition is `cuda/metadata.cu` (Apache-2.0), SHA
`699e40079dbf09d280fb623229009d65b1bd263a78a5f5fd74dfa7f9aba7b236`.
Its integer sort implements the already-frozen reference's
`target_batch_reference.boundary._canonical_topk_order`: ascending token IDs,
with -1 moved to the tail. It does not change the selected set or floating
arithmetic. The two entries are `mirage_indexer_metadata` and
`mirage_indexer_canonicalize`; no upstream implementation is copied into this
file. Offline `nvcc -cubin -std=c++20 -O3 -arch=sm_120` yields the pinned SHA
`e6b0630a663366075a1c2d88f28fd7757fd519c792724bcb20ad05ead61c96f7` in independent
Release/sanitized builds. Every imported/built image is one SM120 ELF, no PTX;
the original TopK's full 19-entry image is deliberately retained.

C2 scratch is 25,344 B: logits [2,2304] F32 (18,432), two 3,088 B row states,
392 B schedule, two I32 lengths, 33 I32 page IDs, and 204 B tail alignment.
Launch only writes active rows; C2/T1 uses the original M1 logits kernel.
Metadata and canonical ordering run on the caller's stream with no allocation,
synchronization, Python, JIT or host readback in the Plugin launch.

Nine actual C1/T1, C2/T2, C2/T1 × Release/ASan+UBSan/memcheck gates passed.
Causal logits, schedule, lengths, table and canonical selected positions are
bit-exact; inactive rows and outer guards are unchanged. Active TopK scratch
and noncausal logits padding have no post-call Oracle and are not claimed as
verified outputs. Full raw data is preserved in
`reports/glm53-753b-layer0-m2-prefix/indexer-native-build/`.
This qualifies the bounded Plugin, not the full C2 layer or throughput. The
transitive upstream license audit/redistribution limitations below still apply.

## Original code and evidence

The three embedded modules must remain these complete original CUDA ELFs:

| Role | Bytes | SHA-256 |
| --- | ---: | --- |
| DeepGEMM scheduler | 12,664 | `2f7000390dd1eb165228c90106bb6b6fc23d17158134a29a2b964df5f3566aae` |
| DeepGEMM paged-MQA logits | 24,560 | `0eae50c0e7d59df82f0663141bd0e6792c1c7308dfa02a5160aea27a2a4c63a1` |
| Original vLLM TopK, DSO cubin ordinal 147 | 2,150,816 | `2dc6f4ac1e4371f3ac505691f9d1d5e627b034563c2452bd142c58772ec2af2c` |

Their existing evidence is:

- [Original measurement](../../../../reports/glm53-753b-plan-review/sparse-mla-measurement.json),
  SHA `68d82b4136345397d9ddb103cfcd076d9d8f4c6932e79a951067c2fd3b7ddb8f`.
- [Scheduler/logits Driver harness](../../../../reports/glm53-753b-plan-review/indexer-logits-driver.cpp),
  [independent verifier](../../../../reports/glm53-753b-plan-review/verify-indexer-logits.py),
  and [native review](../../../../reports/glm53-753b-plan-review/indexer-logits-native-review.json),
  review SHA `76ff34073b420ddeadfdca3cf99262cea198b10557a754ef6bd74f547658eb08`.
- [Explicit TopK Driver harness](../../../../reports/glm53-753b-plan-review/topk-explicit-driver.cpp),
  [independent verifier](../../../../reports/glm53-753b-plan-review/verify-topk-explicit-driver.py),
  and [native review](../../../../reports/glm53-753b-plan-review/topk-explicit-driver-review.json),
  review SHA `6eac5b3f419d658c0583e4d742e74cdd4b43d45b2dae4f1f03acbbacc79aac60`.

The scheduler/logits review covers original one-page/640-byte weight stride and
the current two-page/128-byte weight stride, nondefault streams, guarded and
exact allocations, and the complete 392-byte schedule plus four defined logit
bytes. The separate TopK gate uses the original frozen defined logit, a separate
1024-byte prepared backing, exact 8192-byte output and 3088-byte row state. Both
reviews retain their narrower scopes. Their success is not a prior measurement
of this Plugin's combined workspace or its actual upstream-produced tensor flow.

The original DSO is `vllm/_C_stable_libtorch.abi3.so`, 76,336,536 bytes, SHA
`cd14cceedf7799afff915fcfe52afb051b5d6c7e9040bd936bc8ad23bb5d4ae0`.
Only its extracted original cubin is embedded; the DSO is not an online dependency.
The separate CUPTI experiment's missing internal load-return association is not
an implementation prerequisite: this Plugin checks `cuFuncGetModule()` against
each `CUmodule` returned by its own explicit `cuModuleLoadData()`.

The artifact is original disk `sm_120`, executed on the measured `sm_121` /
actual compute capability 12.1, 48-SM device. Do not edit its architecture header
or substitute the separately observed loaded-image bytes. Preserve the
single-ELF/no-PTX checks and complete original hashes. A device-compatibility
observation is not permission for arbitrary architecture substitution.

## Pinned primary sources and license admission

DeepGEMM revision is `8b1392b978f5a03c828dd1711090d7fb50958b8a` and vLLM revision
is `487ecf187d3dfe74d2cf6119a92881dba403c219`. The reviewed local source checkout
is `/tmp/mirage-aot-upstream.cjUmmh/{deepgemm,vllm}`; the relevant files were clean.
Additional source context is retained in the earlier
[bounded indexer research](../../../../docs/research/layer0-native-indexer.md).

| Source | SHA-256 |
| --- | --- |
| `deepgemm/deep_gemm/include/deep_gemm/scheduler/sm120_paged_mqa_logits.cuh` | `f20bf2311af25b8d66d9c84f5ea2b5bd0af1c8d76a1ad7c63f34604472044185` |
| `deepgemm/deep_gemm/include/deep_gemm/impls/sm120_fp8_paged_mqa_logits.cuh` | `88bd13254c34d0a29824cc9ca702274469389e5a0a5d65d5bd61a586a07b984b` |
| `vllm/csrc/libtorch_stable/topk.cu` | `2d0288facc79a50569cbd76e4445e8ebf800ed1a495296aa5ac6dba9ad7e8f60` |
| `vllm/csrc/libtorch_stable/persistent_topk.cuh` | `18e03d5258fbe1fd8b29d2c62b1ec67ebbbe970d59d0f98e5db988a46b85e37e` |
| `vllm/csrc/libtorch_stable/topk_histogram_4096.cuh` | `b1c8901d5b580fade9cd57e8d0bd1920c8c36908a8ede174393c20d333231bd3` |
| DeepGEMM `LICENSE` (MIT) | `6c73a30c14a2938abaa6afe98ebb19e6d81dac5bd4ace0cb05c61c20afa37b85` |
| vLLM `LICENSE` (Apache-2.0) | `c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4` |

Host ELF symbol inspection of the unchanged original TopK image found 19 global
CUDA entry symbols: nine persistent specializations, nine filtered specializations,
and one CUB `EmptyKernel`. It also contains local histogram helpers and
CUDA/Thrust objects. Exactly one entry is selected for this Plugin, but the
admitted artifact is the complete original image, not a fabricated single-entry
rebuild. A single ELF is not the same thing as a single entry. Record the full
entry inventory and select the exact measured mangled symbol; do not strip
entries, internal names or architecture-bearing CUB namespaces to satisfy an
unrelated attester.

Binary admission must distinguish an imported original object from a reproducible
source rebuild. The original measurement lists `topk.cu`, `persistent_topk.cuh`
and project licenses, but not the complete original CCCL/CUB/Thrust/libcu++ include
inventory or a complete original DSO compiler invocation. The additional header
hash above is a current pinned-source observation, not a newly claimed original
build receipt. Do not relabel these inputs as a fully reproduced original build.

Current admission status is `transitive_license_audit_complete=false`; the
imported binaries are not approved for redistribution. Main's independent
upstream review includes CUB/libcu++, SGLang `sgl-kernel`, TileLang, and the
FlashInfer PR 2215 adaptation lineage. Retaining only vLLM's Apache license is
not a completed transitive license review.

For any future redistribution, retain the applicable DeepGEMM MIT notice, the vLLM Apache
license and applicable attribution/NOTICE material, and the exact third-party
notices for the whole imported object. The source also credits SGLang and
FlashInfer in `persistent_topk.cuh`; include those provenance relationships in
the dependency/license review. Apache's object redistribution conditions are in
[section 4](https://www.apache.org/licenses/LICENSE-2.0).
The binary's CUB/Thrust namespace identifies `300001`; the corresponding
[CUB 3.0.1 license](https://github.com/NVIDIA/cccl/blob/v3.0.1/cub/LICENSE.TXT)
requires copyright/conditions/disclaimer material with binary redistribution.
That namespace alone does not attest the exact original installed headers.
Complete that inventory/license check before a redistribution claim; this file
does not grant or invent an exception to an existing admission requirement.

## Frozen private physical contract

The private [activation header](include/mirage/backends/glm_moe_dsa_resident/indexer_select_plugin.hpp)
contains only the expected context plus its owning `shared_ptr` and the existing
Plugin accessor. `create` admits all selected descriptors before native work,
requires the current owned 12.1/48-SM context, loads all three original images,
checks actual function/module equality and all 20 observed parameter records,
preloads the functions, and sets logits/TopK dynamic shared-memory maxima to
68612/35968. No node/launch descriptor or input pointer is retained in the instance.

| Binding | Type / shape | Element strides | Complete bytes |
| --- | --- | --- | ---: |
| Input 0 | FP8 E4M3 `[1,32,128]` | `[4096,128,1]` | 4096 |
| Input 1 | F32 `[1,32]` | `[32,1]` | 128 |
| Input 2 | U8 `[2,64,132]` | `[8448,132,1]` | 16896 |
| Output 0 | I32 `[1,2048]` | `[2048,1]` | 8192 |

There are zero Resident operands and zero mutable-state bindings for this node.
The cache is borrowed read-only here; upstream Norm/RoPE owns its updates. Input
weights already include `q_scale` and the upstream attention scale factors.
No extra scale is applied by the selector. All unused descriptor axes are zero.

Workspace is exactly 4608 bytes, alignment 256. Other borrowed bases must be
16-byte aligned. Every complete borrowed range is non-null, overflow-checked,
and pairwise disjoint, including all readonly inputs, output and workspace.

| Workspace role | Half-open byte range | Bytes |
| --- | --- | ---: |
| Full logits backing, F32 stride 256 | `[0,1024)` | 1024 |
| One `RadixRowState` | `[1024,4112)` | 3088 |
| Complete scheduler output, I32 `[49,2]` | `[4112,4504)` | 392 |
| Current length | `[4504,4508)` | 4 |
| Linear two-page table | `[4508,4516)` | 8 |
| Untouched trailing padding | `[4516,4608)` | 92 |

The scheduler's `uint2` reads remain 8-byte aligned. Length/table are 4-byte
aligned. The 1024-byte backing is not reduced to the four numerically defined
logit bytes. Undefined logit padding is not called original reference data.

All four host TMA descriptors are prepared before the first submission, with
no per-launch allocation or retained pointer state. They have the exact tested
geometry (dimensions/box are fastest dimension first):

| Map | Base | Rank / dimensions | Byte strides | Box | Swizzle |
| --- | --- | --- | --- | --- | --- |
| Q U8 | input 0 | 2 / `[128,32]` | `[128]` | `[128,32]` | 128B |
| KV U8 | input 2 | 3 / `[128,64,2]` | `[128,8448]` | `[128,64,1]` | 128B |
| KV scales F32 | input 2 + 8192 | 2 / `[64,2]` | `[8448]` | `[64,1]` | none |
| Adjusted weights F32 | input 1 | 2 / `[32,1]` | `[128]` | `[32,1]` | none |

All element strides are one, interleave is none, L2 promotion is 256B, and float
OOB fill is none. The cache is an opaque page envelope: each page stores 8192
FP8 key bytes followed by 256 F32 scale bytes. A 132-byte interleaved-row TMA
interpretation would be wrong.

## Exact initialization, ABI and lifetime

`tokens==1`, `position==0`, and a non-special stream are mandatory. Stream
handles 0, 1 and 2 are rejected. Launch never changes context, allocates device
memory, loads code, uploads a reference tensor, synchronizes, or retires native
resources. Runtime supplies the stream and drains every borrowed range before
destruction, including after a partial submission failure.

After all validation/context/TMA preparation, the exact stream-ordered operations are:

1. `cuMemsetD32Async(length,1,1,stream)`.
2. `cuMemsetD32Async(table,0,1,stream)`.
3. `cuMemsetD32Async(table+4,1,1,stream)`.
4. `cuMemsetD8Async(output,0xff,8192,stream)`.
5. `cuMemsetD8Async(row_state,0,3088,stream)`.
6. Original scheduler: grid `(1,1,1)`, block `(32,1,1)`, dynamic shared 128.
7. Original logits: grid `(48,1,1)`, block `(384,1,1)`, dynamic shared 68612.
8. Original persistent TopK: grid `(1,1,1)`, block `(1024,1,1)`, dynamic shared 35968.

D32 counts are words, D8 counts are bytes. Length and the block table are derived
position/session metadata, not reference tensors. The scheduler generates its
own schedule, logits produces the actual TopK input in place, and TopK generates
all selected positions. The output sentinel fill is not a replacement TopK.
Every failure stops subsequent submission and leaves draining to Runtime.

Exact mangled names are retained in [plugin.cpp](src/plugin.cpp). Parameter
offset/size pairs checked during create are:

| Kernel | Observed compiled parameters `(offset,size)` |
| --- | --- |
| Scheduler | `(0,4),(4,4),(8,1),(12,4),(16,8),(24,8),(32,8)` |
| Logits | `(0,4),(4,4),(8,4),(16,8),(24,8),(32,8),(40,8),(48,8),(128,128),(256,128),(384,128),(512,128)` |
| TopK | One parameter `(0,56)` |

Scheduler arguments are `u32(1),u32(1),bool(true),u32(1),length,null,schedule`.
Logits arguments are `u32(1),u32(256),u32(2),length,logits,table,null,schedule`,
then four **by-value** 128-byte/128-aligned TMA descriptors. TopK receives one
56-byte struct: four 64-bit pointers at offsets 0/8/16/24 for
`logits/output/length/row_state`, followed at offsets 32/36/40/44/48/52 by
`u32{1,256,2048,256,1,128}`. No out-of-range parameter query is issued.

Destroy runs after Runtime's drain, establishes the owned context if necessary,
unloads modules in reverse order, restores the prior context, then releases the
context owner. A failed push/unload/pop or wrong popped context terminates rather
than reporting successful retirement with uncertain resources.

## Scope still requiring Main acceptance

The composed 4608-byte layout and true Q/weights/cache-to-selected path require
their own exact/guarded native gate. Check the complete schedule and selected
output, the four defined logit bytes independently, the complete borrowed input
footprints, row-state/derived metadata, and untouched padding. Position-0 TopK
does not read logits because `N<=K`; selected output alone cannot certify logits.

The existing two pages permit at most 128 positions, below `K=2048`; this frozen
Plugin additionally rejects every nonzero position. An N>K claim requires a
larger actual cache/logits contract, new original-policy/ABI observations and
the relevant histogram/radix/tie/order/cooperative-residency gates. Do not merely
change the length scalar and call it qualified.

The Adapter's old zero-workspace selector cannot be admitted by this Plugin.
Main must publish a new matching Plan/Package/Binding budget rather than borrow
scratch declared by an adjacent node. This implementation does not modify that
Adapter, any Plan, or an older receipt.

## Host contract verification

[plugin_contract_test.cpp](tests/plugin_contract_test.cpp) calls the actual v1
callbacks and replaces only the external Driver. It checks exact descriptors,
both module identity and every ABI field, all 40 preparation failures, null and
failed-load handles, four pre-submit map failures, eight submission failures,
complete range/alias/alignment/overflow checks, stream/context restrictions,
no C++ heap allocation in launch, cleanup failure termination, and two threads
sharing an instance for 1000 independent launches each. Fake cubin headers are
one-byte external image tags, never numerical or artifact admission fixtures.

From the repository root, compile the two sources with `-std=c++17 -Wall -Wextra
-Werror -pthread`, include `runtime/include`, this backend's `include`, and
`tests/fakes`, then execute the resulting host binary. The same test passes with
`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`. Build into a new
private temporary directory; no CUDA SDK or GPU is needed for these tests.
