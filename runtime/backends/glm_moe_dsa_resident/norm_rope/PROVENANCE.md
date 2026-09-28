# Full/shared-indexer M=1 Norm/RoPE native backend

This is a private implementation of existing `ResidentKernelPluginV1`, for
`glm_moe_dsa.fused_norm_rope_cache.v1`. It does not add Runtime model dispatch
or a public ABI revision. The current bounded target is official GLM-5.3 FP8
revision `187fb9fff6319062325ff825627ef6db084d9bc6`, GB10/SM121, M=1,
128 positions. Full and shared-indexer descriptors select separately captured
native specializations inside this same Plugin. The shared path has passed
host/Driver contract tests only; its independent native numerical gate remains
open. Existing full-indexer numerical receipts do not certify the new path.

## Native source and build inputs

- vLLM revision `487ecf187d3dfe74d2cf6119a92881dba403c219`,
  `vllm/models/deepseek_v32/common/kernels.py`, SHA-256
  `9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0`.
- Actual `_fused_norm_rope_kernel`, compiled offline by Triton 3.7.1 using
  CUDA ptxas 13.0.88. No kernel arithmetic was ported or rewritten.
- Cubin: 67,312 bytes, SHA-256
  `c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a`;
  single `sm_121a` ELF, one entry, no embedded PTX. Two independent fresh
  compiler caches produced identical bytes. Device capability `12.1` and the
  ELF's architecture-specific suffix are separate recorded facts.
- The [accepted measurement](../../../../reports/glm53-753b-plan-review/norm-rope-package-measurement.json)
  has SHA-256 `5005d338a990b98e9777ea5e3c65b38cad52c9e5eb612b5b41a7ff2b38bd204f`.
  It closes 37 ordered runtime parameters, 128 threads, 16B dynamic shared
  memory, zero global/profile scratch, constants and alignment attributes.

The accepted capture directory contains the original source and licenses.
CMake verifies their exact hashes, then reuses the existing cubin-embedding
step. It does not invoke a compiler/JIT online, distribute PTX as fallback, or
read a checkpoint during launch. Source selection is build-time, not a
ModelRuntime decision.

## Shared-indexer capture and thin launcher candidate

The shared specialization is the actual upstream `HAS_INDEXER=False` call,
not the full-indexer cubin supplied with dummy inputs. It uses the same pinned
vLLM source, compiler and licenses listed here. Two independent fresh-cache
captures restore the original position-0/1/63/64 layer-3 histories and each run
both the unhooked and observed original forward under the frozen BF16,
highest-FP32, TF32-off, TP1/PP1 eager profile, with the original
`cuda_matmul_allow_bf16_reduced_precision_reduction=true` unchanged.
Main's independent review matched 68 input/output tensor pairs, eight
cubin/PTX pairs and 80 final-state receipt rows to the unchanged sequence
reference. These captures define the shared Oracle;
they are not evidence that the Mirage native launcher already matches it.

- First capture receipt SHA-256:
  `200a8e40012fd9656c8e6d34e755cae85c52d466c4a98fb42208429e1c2c33a6`.
- Second capture receipt SHA-256:
  `458b837335ca7ae313e41e51bcec45bdfe305353446965c69bd4cf4a86c845e7`.
- Original sequence receipt/archive SHA-256:
  `52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64` /
  `67188427dea5ab4839d0ebc05573b43b545eddec4b5959605e344ca9349ce856`.
- Original Worker profile SHA-256:
  `03c6eb9fe2ff6cb508fcdc54c6f5845bc7afac3b67d14c1fadd4309a82c080cc`.
- Shared cubin: 43,720 bytes, SHA-256
  `736729c999bf4d28db8caee9379df67f1f3848f17507a28971eb8d04f599d9ad`,
  entry `_fused_norm_rope_kernel`, single `sm_121a` ELF without embedded PTX.
- Diagnostic PTX SHA-256:
  `543c548ac7c08f6440b3db3ef608919454ce9118b1d58c98763d0fceef6ed1d6`.
  PTX is offline evidence only, never an online fallback.
- Actual launch: grid `(4,1,1)`, block `(128,1,1)`, dynamic shared memory
  16 bytes, global/profile scratch both zero, no PDL. These are measured facts,
  not inherited assumptions from the full-indexer implementation.

The actual false-branch ABI has **34 parameters**, including two zero-size
implicit scratch pointers. Source strides specialized to constexpr one remove
three runtime parameters relative to the full ABI. Its bound PTX reads only
parameters `0..14`, `21`, `24..26`, `28`, and `29`. Unread pointer slots are
null and unread scalar slots retain captured values. In particular, there are
no index-K, indexer-cache or TopK pointers in the shared Plan request. Original
CTA 0 and CTA 3 return without touching those objects; the shared launcher
preserves the original four-CTA grid rather than adopting the full path's
three-CTA transformation. The MLA data, scale and RoPE views share one base as
in the capture; no source weights are joined, repacked or read online.

Full descriptors are `5 inputs / 1 output / 2 states / 5 Resident operands`;
shared descriptors are exactly `4 / 1 / 1 / 3`. Any hybrid is rejected before
CUDA preparation. One activation validates all selected nodes, preloads each
needed cubin/function once and retains their context owner. Mixed full/shared
nodes are supported within the one existing v1 binding; an unselected variant
cannot be lazily loaded at launch. Preparation failure releases every already
loaded module. Launch validates only the selected variant's actual arrays and
complete address ranges, with normalized-Q and the entire MLA allocation as
the shared write set. It does not allocate, load modules, JIT or read back a
device position.

The external-Driver host tests preserve the full 37-parameter literal Oracle
and add a separately recorded shared 34-parameter Oracle. They cover exact
short-array descriptors, all count hybrids, shape/stride/dtype/range failures,
read/write overlap, partial activation failure, mixed replay and zero-heap
launches. Release and ASan/UBSan runs passed on the host. They do not execute
CUDA arithmetic. Main must still compare complete normalized-Q/MLA outputs at
all four captured positions against the original reference, rerun full-path
native regressions and pass the native sanitizer/memcheck gates before C2
shared Plugin acceptance.

## Licenses and changes

vLLM is Apache-2.0: capture `vllm_license.txt`, SHA-256
`c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4`.
Triton is an offline build dependency: capture `triton_license.txt`, SHA-256
`92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946`.
Both license artifacts are required by this build; preserve them with any
redistributed native artifact. CUDA Driver is linked under the NVIDIA Toolkit
terms; no CUDA library source is copied.

Mirage replaces only the Torch/Triton launcher with explicit Driver arguments,
owned activation/context lifetime and Plan-provided buffers. With
`HAS_INDEXER=True`, the original fourth CTA clears TopK; the existing Plan assigns that state to the later
indexer node. A three-CTA candidate therefore omits only `pid=3`, passes no
TopK pointer, and requires independent output/cache parity against four CTA.
The unchanged DS-MLA compile branch does not read `mla_cache_scale_ptr`;
that unused pointer and the two zero-size implicit scratch pointers are null.

The Plan has separate Q/KV/KPE/index-K rows, whereas upstream projections are
slices of merged tensors. The same cubin receives their explicit separate
strides; weights are not joined or repacked online. An isolated harness
compares merged/four-CTA, separate/four-CTA and separate/three-CTA paths with
a fourth mode through the formal Resident Plugin. The previously accepted
full-indexer implementation passed all four modes at the frozen
position-0 numerical gate in Release, ASan/UBSan and isolated device memcheck;
the [fenced receipts](../../../../reports/glm53-753b-plan-review/norm-rope-plugin-fenced-release.json)
bind the actual Plugin and harness source. Input uploads are explicitly drained
before nonblocking launches, and mutable sentinels are written on that same
stream. The 452,608-byte result is identical across all three builds/runners.
This makes this bounded Plugin case eligible for the next layer integration,
not a claim that the full layer or arbitrary position has executed.

Position data is not validated by copying a device tensor back to the CPU.
The caller must supply the same bounded position in the I64 input and
`ResidentLaunchV1.position`; the latter is checked below 128. The native
bounded harness supplies zero in both positions and slot mapping. This is not
evidence of arbitrary paged-KV safety or acceptance of untrusted device indices.
All stream work must be drained before buffers or the immutable Plugin owner
are retired, including after partial launch failure.

Complete layers 0/3/6, boundary-position/native no-indexer parity, launch API
tracing and the unique-native/UMA ledger remain separate open gates.
