# Official GLM-5.3 753B Exact Mode plan

Status: retired by user on 2026-09-19; historical acceptance specification  
Updated: 2026-09-08  
Predecessors: [Direct-disk Exact EVM](direct-disk-exact-evm.md) and
[GLM-5.3-Flash full-model bring-up](full-model-exact-mode.md)  
Scope: official full-size Target weights, batch 1, exact demand loading before
performance optimization

Superseded by [DeepSeek-V4.1-Flash bring-up](deepseek-v41-flash-bringup.md).
GLM weights and generated artifacts are authorized for deletion. Unfinished gates
remain unfinished; old artifact paths must not be assumed replayable.

Current execution order, ownership and the minimal bring-up gate are in
[minimal full-Target bring-up](glm53-minimal-full-target-bringup.md), with live
[todos](runtime-performance-todos.md#最小完整模型主线). The
[native execution workplan](glm53-753b-native-execution-workplan.md) retains the
bounded-stage history and formal gates. Its older full-Build prerequisites are
superseded by the new execution order, not marked passed.

Latest 2026-09-07 evidence: real Package → ModelRuntime executes the complete
18-node prefix0 Plan at position0 in Release/ASan/UBSan/device memcheck, with
exact final-hidden/logits/greedy outputs and reset/session replay. See the
[bounded native gate](../../reports/glm53-753b-plan-review/layer0-package-native-review.json).
The follow-up [internal-state gate](../../reports/glm53-753b-layer0-state/README.md)
also passes: six layer0 states/145920B exactly match the same original Worker,
five native modes succeed, and device memcheck has zero errors/leaks. The subsequent
[N3a consecutive six-state gate](../../reports/glm53-753b-layer0-sequence/README.md)
passes positions 0..64: Release/ASan/UBSan/memcheck each execute 260 Plan steps
across two sessions/reset replays; all 9,484,800 snapshot bytes match the same
frozen reference, with zero device errors/leaks. Receipt `22e01912…` is new;
the Package and old receipts are unchanged. The subsequent
[nonzero intermediate companion gate](../../reports/glm53-753b-layer0-intermediates/README.md)
also passes all three modes: 10,150,308 bytes covering the six states plus defined
intermediates at p1/63/64, independently checked against two original-call captures.
New receipt `a31e5b7b…` binds build `5504f5d7…` (42/42 Release and sanitizer CTests);
device memcheck reports zero errors/leaks. The subsequent
[producer-negative gate](../../reports/glm53-753b-layer0-producer-negatives/README.md)
passes all 18 fixed cases: six each in Release, ASan+UBSan and device memcheck.
Receipt `69534187…` binds build `30b9f966…` and 44/44 CTests per build; Main
independently audited all raw outputs against the original artifacts. The ID128
case is a private preconsumer rejection, not a production device guard; the page
swap does not qualify nonlinear page-table support or MoE Expert routing.
This still does not close full P6, layers3/6 or generation.
The [performance todos](runtime-performance-todos.md) track those alongside the
offline causal-retention and assumed-time prefetch baselines. No M4/M5/M6 checkbox is closed.

Current scope lock (2026-09-08): finish the minimal full-Build/native-launch/
generation functionality, pass the integrity/layout/resource preflight, then
build and attempt the complete 78-layer Target and one short 16-token prompt.
Use actual failures and the same frozen numerical reference to guide repairs.
Remaining C1/P6/layers0/3/6 stress and failure matrices no longer all precede
the first full Build; their formal acceptance definitions remain unchanged.
Static all-layer coverage is neither physical Build nor numerical acceptance.

Historical 2026-09-07 authorization (new work is deferred behind minimal bring-up):
the user authorizes evidence-led experimental reprioritization and
implementation changes. Bounded cache/route/performance-feasibility analysis may
now proceed before full Build alongside the exact native path; see the updated
[native workplan](glm53-753b-native-execution-workplan.md). The Target, v1 policy,
numerical/integrity and memory gates are unchanged. Retaining a working baseline
does not freeze its implementation, and conditional bandwidth estimates are not
measured token rates.

Historical pre-N1/N2 bounded evidence: the integrated dense-FFN Plugin passed exact
Release/ASan/UBSan/device-memcheck gates; root CTests pass 38/38 in both builds.
The new Adapter Plan reserves 92,928 dense workspace bytes, but the previous
physical Package is unchanged and does not yet carry that correction.
Original LM-head capture now repeats exactly with measured GemmEx and a supplied
32 MiB workspace. The explicit-loader TopK component also passes; complete
selector/head Plugins and real Package → ModelRuntime layer 0 were then next.
The newer gates above supersede that queue, not those historical receipts.
See the [current native workplan](glm53-753b-native-execution-workplan.md).
None of these component results closes M4/M5/M6. Full Build now follows the
current bring-up preflight, not a retrospective expansion of old evidence.

Previous bounded evidence: Sparse MLA and attention-output Plugins now have
fixed-input native numerical/memory gates. The new
[attention-workspace Package](../../reports/glm53-753b-plan-review/prefix0-attention-workspaces-package.json)
has Model root `53ac677c…` and Plan `42788688…`; its only changes from the preceding
bounded Plan are Sparse MLA workspace 2,105,856 and o-proj workspace 16,896 bytes.
All 25 Resident view records and pack bytes are unchanged. A
[fresh 21-view native Oracle](../../reports/glm53-753b-plan-review/prefix0-attention-workspaces-resident-oracle.json)
passes under the same frozen Worker profile, and o-proj passes through the
new Package with the integrated native libraries. Root Release and ASan/UBSan
each pass **37/37** CTests. These are not a complete layer or ModelRuntime forward.

The narrowly scoped QKV/q_b stage-release correction has passed its final-library
repetition gates; the original failing builds remain failures, not rewritten
successes. The 65-token reference, old Package roots, and historical receipts
are unchanged. Next are actual sparse indexer selection, dense FFN and LM head,
then real Package → ModelRuntime layer 0. Layers 3/6 additionally require shared-
indexer bindings, authentic predecessor indices and nonzero-position gates.
Architecture, v1 contracts and numerical/memory thresholds remain unchanged;
unrelated infrastructure, performance work and full Build stay deferred.

## Outcome

Mirage must execute the official 753B GLM-5.3 Target even though its routed
Experts do not fit in DGX Spark memory. The Target's dense backbone, attention,
normalization, Router, shared Experts, embedding, and output head form a resident
core. Every routed Expert remains in an immutable Execution Package until the
real Target Router demands it; a miss is resolved as an Expert Fault into a
bounded Expert Arena before CUDA execution continues.

Two official checkpoints form one ordered acceptance ladder:

1. `zai-org/GLM-5.3` block-FP8 is the first complete execution Target. It has the
   full 753B graph while halving source bytes and cold-fault bytes relative to
   BF16, so it closes graph, package, and Runtime correctness first.
2. `zai-org/GLM-5.3-BF16` is the high-precision capacity Target. It must use the
   same generic Runtime and a dtype-appropriate Plugin, and must match its own
   official reference. It is not required to generate the same tokens as FP8.

GLM-5.3-Flash and EXL3 are not acceptance Targets for this plan. Existing
official-Flash evidence remains useful for regression and seam validation, but
no quantized Proxy or third-party checkpoint may establish numerical truth.

## Frozen official identities and measured byte facts

The following values were derived by Mirage from every official safetensors
header plus the exact Router ranges. The mirror was only a transport origin;
portable identity remains the official repository and immutable commit.

| Fact | Official FP8 | Official BF16 |
|---|---:|---:|
| Repository | `zai-org/GLM-5.3` | `zai-org/GLM-5.3-BF16` |
| Revision | `187fb9fff6319062325ff825627ef6db084d9bc6` | `304b8051cfb2b260b61ce0cbe330e02a98e73639` |
| Indexed tensor bytes | 755,617,140,416 | 1,506,659,919,872 |
| Main routed-Expert bytes | 724,952,678,400 | 1,449,551,462,400 |
| Main resident checkpoint bytes | 20,631,829,056 | 37,202,615,808 |
| Excluded auxiliary/MTP bytes | 10,032,632,960 | 19,905,841,664 |
| Main Expert Blocks | 19,200 | 19,200 |
| Bytes per Expert Block | 37,757,952 | 75,497,472 |
| Shards | 141 | 282 |
| Hidden / routed layers | 78 / 75 | 78 / 75 |
| Experts / selected per routed layer | 256 / 8 | 256 / 8 |
| Maximum positions | 1,048,576 | 1,048,576 |
| Router-content SHA-256 | `7e25310a60f752585d83287f136e30eddb80a5c928a4863a69838734dfb73c27` | same |

The identical Router content is evidence that the two official repositories are
precision variants of the same routing graph. It does not imply that all hidden
states, selected routes, logits, or generated tokens remain equal after upstream
layers use different weight precision.

Machine-readable evidence:

- [official FP8 inspection](../../reports/glm53-753b-fp8-inspection.json);
- [official BF16 inspection](../../reports/glm53-753b-bf16-inspection.json);
- [official FP8 snapshot receipt](../../reports/glm53-753b-fp8-snapshot.json);
- [official BF16 snapshot receipt](../../reports/glm53-753b-bf16-snapshot.json);
- [official FP8 acquisition preflight](../../reports/glm53-753b-fp8-acquisition-preflight.json);
- [official FP8 download receipt](../../reports/glm53-753b-fp8-download.json) and
  [metadata closure verification](../../reports/glm53-753b-fp8-acquisition-metadata.json);
- [official FP8 full-content verification](../../reports/glm53-753b-fp8-acquisition-all.json),
  [local inspection equality](../../reports/glm53-753b-fp8-local-inspection-verification.json),
  and [read-only source receipt](../../reports/glm53-753b-fp8-source-readonly.json);
- [Worker replica full-content verification](../../reports/glm53-753b-fp8-worker-acquisition-all.json)
  and [path-free read-only receipt](../../reports/glm53-753b-fp8-worker-readonly.json);
- [official FP8 graph receipt](../../reports/glm53-753b-fp8-graph.json) and
  [human-readable graph analysis](../research/glm53-753b-full-model-graph.md);
- [bounded vLLM reference image binding](../../reports/glm53-753b-vllm-reference-image.json).
- [representative native layer-load experiment](../experiments/glm53-753b-layer-load.md)
  and [source-to-CUDA transform inventory](../../reports/glm53-753b-load-transform-inventory.json).
- [layer-0 native DSA/MLA forward](../../reports/glm53-753b-layer0-forward.json)
  and [fresh-process repeatability](../../reports/glm53-753b-layer0-forward-repeatability.json).

## Architectural invariants

### One deep Runtime seam

Callers see `ModelRuntime` and move-only `ModelSession`, not layers, tensor names,
files, CUDA kernels, or model-family branches. `ModelRuntime` owns activation,
the immutable plan, Resident Core, Expert `PackageRuntime`, KV/session slots,
buffer liveness, streams/events, and failure rollback.

### Model semantics are Plugins

`glm_moe_dsa` interpretation belongs only to a Compiler Adapter and compatible
Resident/Expert CUDA Plugins. Generic code treats graph operations, Kernel IDs,
tensor views, dtypes, quantization, and workspaces as validated descriptors. A
source scan must find no `glm`, `deepseek`, layer count, hidden width, Expert
count, tensor name, or precision special case in generic Runtime targets.

Storage dtype, CUDA operand dtype, accumulator dtype, output dtype, and Router
scoring dtype are separate detected facts. BF16 is not a global default, and FP8
must never be inferred from a repository name.

### Build output is immutable and directly executable

Offline Build may fuse, transpose, interleave, pack scales, or otherwise compile
source tensors into a Kernel-native representation. Online Expert Faults may
only issue validated positional reads into preallocated slots and launch the
declared Plugin. They may not parse safetensors, look up tensor names, allocate,
or repack weights.

Portable package identity is content-based. Paths, device/inode, extents, and
retained descriptors belong to a machine-local Binding. A mirror URL is neither
model identity nor package identity.

### Correctness before distribution and speed

The first complete FP8 forward path is single-node and sequential. This isolates
model execution from transport. Dual-node Expert ownership and remote fault
transport may follow only after local demand loading matches the official
reference. Prediction remains an optional prefetcher and can never choose the
authoritative route.

## Resource policy

- Full-model acceptance starts at batch 1 and at most 128 positions. The separate
  sparse-indexer operator gate uses N=2047/2048/2049 to cross K=2048; it does not
  enlarge the first full-model acceptance window.
- Activation must compute every allocation with checked arithmetic before
  publication.
- The initial complete FP8 Runtime must stay at or below 96 GiB of CUDA/UMA
  allocation and preserve at least 16 GiB for the OS and build/control plane.
- Resident bytes, Expert Arena, KV/session state, activation buffers, Plugin
  workspaces, registered I/O buffers, and metadata are reported separately.
- Host RSS and CUDA/UMA allocations are not double-counted on coherent unified
  memory.
- Neither FP8 nor BF16 full-package Build may start without a fresh free-byte
  and inode preflight covering source, final output, recovery peak, retained
  Oracle/AOT artifacts, and 15% free-space reserve. The download preflight is not
  a Build budget. If necessary, place owner packages across the two disks; this
  does not authorize distributed execution before the single-node gate.
- The 1M context shape must be representable by schemas and checked formulas,
  but allocating and compacting 1M context is a later milestone.

## Acceptance gates

### M0 — Freeze the two official Targets

- [x] Resolve immutable official commits and repository byte totals.
- [x] Read every safetensors header, require exact index/header agreement, and
  classify every tensor exactly once.
- [x] Derive 78 main layers, 75 routed layers, 256 Experts, Top-8, 19,200 main
  Expert Blocks, and one excluded auxiliary/MTP layer.
- [x] Measure exact routed, resident, auxiliary, per-Expert, and shard bytes for
  FP8 and BF16.
- [x] Hash all main Router tensors and require the two official variants to have
  the same Router-content identity.
- [x] Publish compact, path-free machine-readable inspection reports.
- [x] Freeze official license files, tokenizer/config/generation files, complete
  source file lists, and acquisition receipts.
- [x] Run public-artifact path/credential/IP/sensitive-content scans.

Gate: both reports parse, contain no warnings, match the table above, and can be
regenerated from headers and Router ranges without downloading payload tensors.

### M1 — Acquire and locally re-verify official FP8

- [x] Preflight filesystem bytes, inodes, mirror reachability, and resumable
  downloader version on the selected Spark.
- [x] Download only revision
  `187fb9fff6319062325ff825627ef6db084d9bc6` through
  `https://hf-mirror.com`, retaining a durable transfer log and failure status.
- [x] Reject branch-name drift, incomplete blobs, symlink escape, unexpected
  files, and shard sizes that differ from the remote receipt.
- [x] Run strict local inspection and require exact equality with the remote
  tensor count, byte partition, topology, layout hash, and Router hash.
- [x] Mark the source tree read-only for the Build and record a content-based
  acquisition receipt; inode facts remain local Binding evidence only.

Gate: all 141 shards and required metadata are present, remote/local inspections
agree exactly, and no partial download is accepted as a model.

### M2 — Freeze the `glm_moe_dsa` reference graph

- [x] Bind the exact upstream implementation/container/source files and native
  artifacts used for reference execution.
- [x] Trace token IDs through embedding, all 78 main decoder layers, final norm,
  logits, and greedy selection; prove the auxiliary layer is unreachable.
- [x] Inventory every operation family, operand order, shape, layout, storage and
  compute dtype, accumulation policy, state mutation, workspace, and Kernel ID.
- [x] Detect load-time transformations and separate source storage from final
  CUDA operand layout.
- [x] Build a bounded layer-streamed official-FP8 reference that never substitutes
  Flash, EXL3, or another architecture.
- [x] Capture one fixed token twice from clean state and require exact route IDs,
  state receipts, logits digest, and greedy token agreement.
- [x] Freeze eight public prompt token-ID fixtures for later 16-token acceptance.

The public prompt fixture is
[`glm53-753b-public-prompt-tokens.json`](../../reports/glm53-753b-public-prompt-tokens.json).
It binds the official tokenizer and chat-template file hashes, explicitly uses
`reasoning_effort=max` plus the assistant generation prefix, and closes all eight
rendered prompts by exact re-encoding.

The 22-family reference operation inventory is
[`glm53-753b-operation-inventory.json`](../../reports/glm53-753b-operation-inventory.json).
It derives all shapes/counts from the frozen graph, binds 27 callable receipts
across 19 installed-image source files, records the observed CUDA math policy
and explicit workspace owners, and deliberately marks every future Mirage
Plugin as `declared-not-implemented`.

Current bounded evidence loads and finalizes dense/full-indexer, MoE/shared-
indexer, and MoE/full-indexer layers twice from clean state. Their complete
source, loaded, and final CUDA inventory projections are byte-identical and
remain far below the 96 GiB ceiling. The transform inventory closes every
source tensor and final operand, including axis packing, FP8 indexer-wk
dequantization, DeepGEMM E8M0 scale repacking, and derived MLA factors. Two
independent layer-streamed executions also agree across all 78 layers, 75 MoE
routes, final hidden state, logits, and greedy token. Their runner source hashes
differ, so the repeatability receipt cannot be satisfied by re-reading the first
run. This closes M2's reference and load-layout gates; it does not claim that a
Mirage CUDA Plugin implements those operands yet.

Gate: every main node and native operation is implementation-bound, repeated
reference evidence is deterministic, and no plausible text is used as proof.

2026-09-05 qualification correction: this historical M2 completion does not
establish the current Worker numerical profile. New scoped `vllm_c` Norm
execution already changes Layer-0 hidden/residual bytes. Preserve historical
receipts, but require the coherent-profile/attention-patch gate in P6 before
using a new complete-layer Oracle; repeatability alone is not provider parity.

### M3 — Keep all public contracts at v1

- [x] Review the existing Model Plan, Resident Package, Expert Package, Local
  Binding, Activation, Runtime ABI, and Plugin ABI against the 753B graph.
- [x] Extend v1 before first release where required; do not create v2/v3 names for
  development iterations.
- [x] Add `glm_moe_dsa` Adapter output and a different synthetic Plugin fixture to
  the same strict validators.
- [x] Reject unknown/missing fields, duplicate IDs, graph cycles, invalid liveness,
  arithmetic overflow, overlapping views, wrong model/revision/SM/Kernel ABI,
  and local facts in portable identity.
- [x] Demonstrate that FP8 and BF16 descriptors select different compatible
  Plugins without a Runtime branch on model or dtype names.

Gate: round-trip and negative contract tests pass, and generic Runtime source
passes the family-constant scan.

M3 closed on 2026-09-04 as a contract-only milestone. The reproducible
[`glm53-753b-model-plan-contracts.json`](../../reports/glm53-753b-model-plan-contracts.json)
binds the common 1,150-node graph, all 19,200 Expert Blocks, final Resident
operand bytes, and distinct opaque FP8/BF16 Expert Kernel IDs. Its generator
rejects duplicate byte-accounting categories and a regression test regenerates
the checked-in report exactly.

The 2026-09-05 whole-plan review corrected execution metadata within v1: shared
FP8 workspace is 16,896 bytes; the selected native KV formats use full 64-position
tiles (MLA 41,984 bytes, indexer 8,448 bytes per tile), not the graph's historical
BF16 capacity estimate. The further per-token residual-initializer and fused
indexer K-norm bindings are now joined by strict offline numeric-profile
selection and one explicit shared BF16 RoPE operand. The current candidate FP8
Plan SHA-256 is `ecd7a89b84ef72e8ee0360a42cfe502268540e1b8c70a056a519af31053e40d4`.
It is derived from the separate semantic-complete
[`native graph`](../../reports/glm53-753b-fp8-native-graph.json); Resident bytes
increase by 16,384 for the 128-position RoPE table. Historical Oracle receipts keep their original
Plan identity; the executed FFN Bridge retains source Plan `ae4b38308a0dd935...`.
No old run is relabelled. M3 remains a contract gate, not a claim
that unimplemented attention workspaces or per-token state semantics are ready.
The [native workplan](glm53-753b-native-execution-workplan.md) now explicitly
requires separate shared math, formal-Plan bridge extraction, layers 0/3/6 and
cache-boundary/reset evidence before the complete Build, plus GPU memory safety
and a deduplicated native allocation budget before full execution. M4/M5/M6
remain open.

The final local gates passed 128 core unit tests, 49 `glm_moe_dsa` experiment
tests, 27 historical `glm5_next` regression tests, Ruff, formatting, v1-name
scan, and a zero-result model-family/size-constant scan over generic sources. A
fresh DGX Spark GB10/SM121 Release build passed all four generic CTests. Separate
hardware probes completed 32 direct-I/O Expert faults through a CUDA-mapped Arena
with zero post-warmup RSS growth and passed `io_uring` fixed-file,
fixed-buffer, `READ_FIXED`, and CUDA device-pointer checks. This evidence does
not claim that a 753B package or numerical CUDA Plugin exists; those remain M4
and M5.

### M4 — Compile the complete official FP8 package

- [ ] Compile the Resident Core once into final CUDA-consumable layout.
- [ ] Compile all 19,200 routed Expert Blocks, including quantization metadata,
  into owner packages with deterministic offsets and per-block hashes.
- [ ] Make Build resumable after SIGINT/SIGKILL using durable prefix receipts;
  truncate orphaned bytes and never publish partial indexes.
- [ ] Publish child data/indexes before the atomic root manifest and fsync the
  containing directories.
- [ ] Verify every resident view, Expert Block, package digest, graph reference,
  Kernel descriptor, alignment, and byte total independently.
- [ ] Bind final files once, retain descriptors for Runtime lifetime, and prove a
  rename cannot redirect active reads while mutation fails on reactivation.

Gate: complete package reconstruction is unnecessary online; source and output
bytes reconcile exactly, recovery injection passes, and every Expert Key resolves
to one validated execution block.

Current bounded M4 evidence (2026-09-05): package v1 now carries explicit element
strides; the model-generic Offline Build has durable prefix receipts, orphan-tail
truncation, data-before-index publication, independent verification, and recovery
tests. The official FP8 Adapter derives dimensions and source roles from
configuration/inventory, emits the final DeepGEMM operand order, and its first
real `layer=3, expert=0` Block matched a fresh native CUDA finalization
byte-for-byte (38,043,648 bytes, SHA-256
`641c23a56ed5218ff4cc7aa5bf1a584ec6cf7ce4e7c924c1de1f038787dad9a0`).
The official layer-0 `q_b` and final-partial fused `qkv_a` Resident recipes also
match the pinned native finalizer for both their FP8 weights and packed UE8M0
scale views. The latter proves the required 576-row trailing partition can be
zero-padded, requantized, cropped, and published atomically without changing
the native bytes. The layer-0 indexer recipe independently dequantizes its
FP8/FP32-scale `wk`, rounds to BF16, stacks the BF16 projection, and matches all
1,966,080 native bytes (SHA-256
`2f1e6275d0af2116e3ed86cea928949a7993144a277f42c03856dce98598899b`).
The two layer-0 MLA factors are independently byte-exact as well:
`W_UK_T [64,192,512]` is 12,582,912 bytes with SHA-256
`598b6100a066b526a95a048d936fb60f03ff1ba1e7e5c11ff80e36795f6882b0`,
and `W_UV [64,512,256]` is 16,777,216 bytes with SHA-256
`c51fc018bc1ae865f64f1f3947364595ed53b759914e6bfc04057b33ed250497`.
These close the currently declared Resident transform families on bounded
official operands, not the complete Resident Build.

This is bounded evidence; no M4 checkbox is closed until Resident compilation
and the complete 19,200-Block package satisfy the gate.

### M5 — Close `glm_moe_dsa` CUDA Plugins

- [ ] Implement every resident and routed operation declared by the frozen graph
  behind Plugin v1, using CUDA/cuBLASLt/CUTLASS or another explicitly bound native
  implementation.
- [ ] Preallocate declared workspaces; forbid `cudaMalloc`, CPU fallback, Python,
  PyTorch, vLLM, and checkpoint parsing after activation.
- [ ] Compare each operation with its official fixture. Router Expert IDs must be
  100% exact; floating gates must be fixed before running comparisons.
- [ ] Require finite outputs, cosine similarity at least 0.9999, and normalized
  RMSE at most 0.01 unless a stricter dtype-specific reference envelope is frozen.
- [ ] Run the unrelated synthetic Plugin through the same registry and launch
  records.

Gate: 100% operation coverage, no fallback, and all numerical/route checks pass on
DGX Spark.

Current bounded M5 evidence (2026-09-05): the scalar CUDA backend first proved
direct consumption of eight distinct official layer-3 Expert Blocks against a
pinned vLLM Oracle. The production bounded path now freezes and runs both
DeepGEMM projections plus glue through pure C++ CUDA Driver API:
`w13` → SwiGLU/requantization → `w2` → Top-8 weighting/reduction. The root bundle
authenticates every Block, child bundle, Oracle, upstream source and license.
Two independent root freezes are byte-identical; the glue cubin has exactly one
`sm_120` ELF, no PTX, and only the three expected CUDA entries. The complete
TMA scale footprints are enforced as 192 bytes for `w13` and 64 bytes for `w2`;
the earlier 52-byte logical-span-only `w2` receipt is unsafe and superseded.

For one token and eight fixed distinct Experts, every captured quantization,
projection, activation, per-route and reduction intermediate is bit-exact to
the pinned Oracle. The final 6,144 BF16 elements are all exact (cosine `1.0`,
normalized RMSE `0.0`, maximum absolute error `0`). Integrated root Release and
ASan/UBSan builds pass 12/12 CTests, and the sanitized Driver Harness repeats
the exact numerical result without launch-time allocation. This closes the
bounded fixed-manual-route production Expert gate. The 26-launch shape remains
the correctness baseline; it is not yet a performance claim. Those fixed-route
receipts alone do not establish official Router/shared integration. Attention
and the remaining operation families are still open, so no M5 checkbox is closed.

The whole-plan review additionally closes a **standalone shared-only subgate**
on the actual official layer-3 FFN input. Two fresh official captures bind the
corrected Plan, and all six Router/shared Resident views match the native
finalizer. An independently loaded real shared module supplies eight captured
intermediates; the pure Driver candidate matches every stage bit-exact, including
6,144 shared BF16 values and their sum with the frozen routed output. Shared's
BF16 SiLU rounding is preserved separately from routed's math. The 192/64-byte
scale footprints and isolated allocations pass Compute Sanitizer; this does not
prove registered-Arena safety. Evidence and scope are recorded in
[`reports/glm53-753b-plan-review/`](../../reports/glm53-753b-plan-review/README.md).
The subsequent integrated native FFN Bridge now passes real Router →
PackageRuntime → routed + shared execution through the extracted Plan. Its
ordered IDs `[250,82,183,102,248,160,140,211]`, weights and all three 6,144-element
BF16 outputs are exact on cold, warm and post-reset runs. Both Release and
host-ASan/UBSan binaries independently match all 15 raw artifacts to the pinned
fixture; that recorded root CTest is 24/24 for each build. Cold reads eight complete
Blocks and later runs add no reads. This is one upstream-frozen FFN input, not
an attention/full-layer or general Router proof. Offline semantic-profile
selection and shared RoPE binding now pass host tests. The subsequent isolated
Norm subgate passes eight actual-`vllm_c` cases, with all outputs/residuals
bit-exact in Release, Debug ASan/UBSan and zero-error isolated memcheck.
Two fresh CUDA RoPE captures are byte-identical; the actual official inventory
closes to 1,096 Resident recipes / 1,507 views and consumes that one source-free
table recipe without starting a full Build. See the
[bounded P6 evidence](../../reports/glm53-753b-plan-review/README.md#p6-isolated-native-norm-and-offline-rope).
Next is fused norm/RoPE/cache, attention/indexer numerical execution and official
layers 0/3/6, including nonzero positions,
cache-tile boundaries and per-token residual initialization—not full Build or
performance work. The new norm Oracle explicitly binds the actual `vllm_c`
provider and a scope-limited reviewed installation patch; the old layer-streamed reference may dispatch to PyTorch `native`
because it did not install Worker IR priorities. Before full-layer acceptance,
resolve that profile difference without relabelling old receipts. M4/M5/M6 remain open.

### M6 — Execute the complete FP8 Target

- [ ] Activate `ModelRuntime` from packages and Bindings only; retain the Resident
  Core and allocate bounded session/KV/activation/workspace/Arena resources.
- [ ] Execute all 78 main layers and all 75 authoritative Routers in plan order.
- [ ] On every routed node, acquire exactly the real Router Demand Set, resolve
  cold Expert Faults, publish generation-safe Page Table entries, execute, and
  release move-only Leases.
- [ ] Compare one full forward with the official reference at every layer, locate
  first divergence, and satisfy the frozen hidden/logits/token gates.
- [ ] Prove cold, warm, and process-restarted runs choose identical routes and
  outputs.
- [ ] Report faults, hits, bytes, I/O latency, exposed stall, kernel latency,
  allocation peaks, and source/runtime syscall counts without making speed a gate.

Gate: a complete 753B official FP8 forward succeeds within 96 GiB and matches its
reference without accessing source checkpoints online.

### M7 — Sequential prefill and 16-token generation

- [ ] Implement token-at-a-time batch-1 prefill and decode through the same bounded
  KV path, rejecting position overflow before state mutation.
- [ ] For eight frozen public prompts, greedily generate at least 16 tokens each.
- [ ] Require 128/128 token IDs and every routed-layer Expert-ID set to match the
  official FP8 reference.
- [ ] Repeat cold and warm, restart the process, reactivate only compiled packages,
  and require identical results.
- [ ] Publish complete generation, memory, cache, I/O, and timing receipts with no
  private prompt content.

Gate: all eight sequences pass exactly; no EXL3-produced candidate is evidence.

### M8 — Execute the official BF16 capacity Target

- [ ] Acquire BF16 only after the checked disk-placement plan passes with 15%
  reserve; use its immutable official revision and the mirror only for transport.
- [ ] Require local inspection to reproduce all 282 shards, 59,585 tensors,
  1,506,659,919,872 bytes, and the frozen Router hash.
- [ ] Compile/activate BF16 through the same v1 packages, Runtime, Page Table,
  Expert Fault state machine, and model graph; only Adapter/Plugin descriptors may
  differ.
- [ ] Build an independent official-BF16 reference and match its routes, numerical
  gates, logits, and generated tokens. Do not compare BF16 outputs to FP8 as an
  acceptance oracle.
- [ ] Run at least one complete cold/warm/restarted 16-token prompt before expanding
  to the full eight-prompt matrix.
- [ ] Publish source, build, allocation, fault, and end-to-end receipts proving that
  the 1.5TB model executed while its routed Experts exceeded physical memory.

Gate: official BF16 completes end to end through the generic Runtime and matches
its own frozen reference. A representative subset or metadata-only run is progress,
not completion.

### M9 — Reliability and review

- [ ] Run Python unit tests, Ruff, sdist/wheel build, generic C++ Release tests,
  CUDA tests, ASan/UBSan/LeakSanitizer, and DGX Spark hardware tests.
- [ ] Inject stale Binding, missing/corrupt/short packages, wrong descriptor,
  unavailable Expert, no Arena victim, I/O/CUDA failure, overflow, and cancellation.
- [ ] Run at least 1,000 session lifecycle cycles and 10,000 forced fault/eviction
  cycles with zero monotonic resource growth.
- [ ] Trace a real run with Nsight Systems and syscall tracing; after activation,
  source-checkpoint opens, JSON parsing, hot-path allocation, and unplanned weight
  copies must be zero.
- [ ] Scan JSON/JSONL, Markdown links, v1 naming, genericity, artifact size,
  credentials, absolute paths, hostnames, IPs, and private content.
- [ ] Review the whole diff from `ModelRuntime` inward and publish a final validation
  matrix mapping every claim to commands and immutable artifacts.

Gate: every required row is pass or explicitly out of scope; no unknown/skipped
row can be presented as milestone completion.

## Execution order

The 2026-09-08 user decision changes order, not numerical/integrity/memory gates:

1. Reuse the completed acquisition, graph/contracts, builders and bounded native
   evidence. Do not restart those investigations or redownload the Target.
2. Complete F1/F2/F3a: full-Build coordination, a full-Plan native entry and actual
   autoregressive token feedback. Develop F3b, the minimal native text frontend,
   in parallel; it must be delivered by F6 but does not block the token-ID pilot.
3. Pass F4 preflight against the real source/Plan/Plugin descriptors, fresh
   per-machine disk/inode budgets with 15% reserve, bounded execution memory
   within 96 GiB, and focused regressions. Build all Resident views and 19,200
   Expert Blocks with a new immutable Model root/Binding/Activation.
4. F5: execute all 78 layers for one token, then one fixed public short prompt
   with 16 genuinely generated tokens. Preserve actual failures; supplied-token
   prefix runs are not generation.
5. F6: fix the first real execution/numerical mismatch, compare with the same
   frozen official profile, and repeat cold/reset/restarted. Capture any missing
   full-graph reference offline with an explicit recoverable time/storage budget;
   do not regenerate unaffected 65-token evidence or relax thresholds.
6. F7: finish the remaining formal C1/P6/layers0/3/6, N>K, allocation/failure and
   M4–M7 acceptance rows, including eight prompts. A minimal bring-up pass does
   not automatically check those milestones. Run M9 reliability and full review.
7. Only then expand capacity/context/performance experiments; freeze BF16
   placement from measured FP8 amplification before acquiring and closing M8.

## Stop conditions

- Do not use Flash or EXL3 output as official full-model truth.
- Do not download a floating branch or call a mirror URL model identity.
- Do not start full FP8/BF16 Build (or BF16 acquisition) without the relevant
  fresh disk/inode budget and reserve.
- Do not hardcode GLM topology or precision in generic Runtime code.
- Do not call safetensors-aligned bytes CUDA-ready unless the selected kernel ABI
  consumes that exact layout and the package validator proves it.
- Do not add prediction, remote transport, batching, 1M allocation, or performance
  tuning to fix a correctness failure.
- Do not claim complete-model success from a single layer, tensor subset,
  metadata-only audit, or readable generated text.
