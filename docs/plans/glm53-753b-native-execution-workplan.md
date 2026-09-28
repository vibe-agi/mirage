# GLM-5.3 753B native execution workplan

Status: bounded integration history and retained formal acceptance gates  
Updated: 2026-09-08  
Authority: [official 753B Exact Mode plan](glm53-753b-exact-mode.md)

Current execution queue: [minimal full-Target bring-up](glm53-minimal-full-target-bringup.md) /
[todos](runtime-performance-todos.md#最小完整模型主线). Finish missing full-model
functionality, pass necessary preflight, attempt the whole Target, then repair
actual failures. Older statements below requiring all P6/C1/layers0/3/6 gates
before full Build describe the previous order; they no longer block the pilot.
The gates and historical evidence remain intact, not retrospectively passed.
The [dual-track plan](runtime-performance-execution.md) is retained for subsequent
qualification/optimization, not another prerequisite to the first full run.

Latest executed integration (2026-09-07): the real bounded Package
`7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5`, Plan
`16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6`, now
executes all 18 prefix0 nodes through the existing ModelRuntime and 13 native
factories. Only token42/position0 are uploaded. Release, ASan/UBSan and device
memcheck each pass four whole-Plan steps across two sessions and reset replays;
all 322,056 public output bytes are exact, and memcheck reports zero errors/leaks.
The [native gate](../../reports/glm53-753b-plan-review/layer0-package-native-review.json)
binds the actual binaries and unchanged references. This is position0 complete
Plan execution, not full P6. N2b is additionally closed by the
[internal-state gate](../../reports/glm53-753b-layer0-state/README.md), receipt
`02bb0ad2…`: six states/145920B exactly match the same Worker; five native modes
pass, Release/san each41/41 CTests, zero device errors/leaks.

The subsequent [N3a consecutive six-state gate](../../reports/glm53-753b-layer0-sequence/README.md)
now passes positions 0..64 in all three native modes, under the same frozen
Worker profile and unchanged Package: 260 Plan steps per process, two sessions,
two reset replays, all 9,484,800 bytes exact, zero device errors/leaks. Receipt
`22e01912…` binds the fresh build (41/41 CTests per profile) and five-process
position0 regression. This is supplied-token execution, not generated tokens.
Direct nonzero operator-intermediate captures and producer-negative cases remain
separate pending gates; the six-state reference does not contain all of them.
Position127, shared-indexer layers3/6, N>K, full memory/purity ledgers and78-layer
generation remain open. Full Build remains gated.

The new [Package publication](../../reports/glm53-753b-plan-review/prefix0-layer0-workspaces-package.json)
preserves all 25 view records and the original pack bytes, changes only the three
measured workspace nodes, and passes a fresh
[21-view native Oracle](../../reports/glm53-753b-plan-review/prefix0-layer0-workspaces-resident-oracle.json).
Old roots, Bindings and receipts are untouched. The prior component root CTests
pass 40/40 in each profile; no old zero-workspace Package is relabelled executable.

R1a also now has a [causal retention baseline](../../reports/runtime-causal-retention/README.md):
17 interface tests and 702 actual-ExpertArena CPU cases / 4,996 compared events.
The fixed four-layer trace sensitivity does not show decayed frequency generally
beating LRU. It neither selects a new native policy nor establishes whole-model
locality or speed. [R1b timed replay](../../reports/runtime-timed-prefetch/README.md)
now passes20 independent tests/800 command-prefix comparisons; its entire clock
is assumed, not measured. Complete-fault timing, prediction qualification and
native scheduling remain subsequent work.

This document decomposes M4–M7 without changing their acceptance gates. It is
an execution and ownership plan, not evidence that any open milestone passed.
The only formal Target is official `zai-org/GLM-5.3` FP8 at immutable revision
`187fb9fff6319062325ff825627ef6db084d9bc6`, on `sm_121` / NVIDIA GB10.

Previous scope lock (2026-09-05; ordering superseded on 2026-09-08): keep the architecture and
acceptance thresholds. First unify the numerical reference, then complete real
Package/Binding/Activation → ModelRuntime layers 0/3/6. Only after those gates
pass proceed to full Build, 78-layer execution and continuous generation.
Infrastructure expansion or performance work that does not directly serve this
chain is deferred; no new public interface or alternate runtime is implied.

Historical 2026-09-07 experimental-review update: the user explicitly permits evidence-led
changes of experimental direction and implementation, including rewrites. Adopt
the [Runtime/I/O review disposition](../research/runtime-io-optimality-review-verification.md#9-main-源码复核与采纳决定):
move bounded performance-feasibility analysis **before full Build**, in parallel
with the correct native path. This is analysis/measurement authorization, not a
new throughput promise or permission to weaken Exact Mode. Retain the synchronous
path as the A/B control; implementations and necessary v1 interfaces may evolve.

The bounded analysis deliverables are: (1) per-node memory/owner budget and
compulsory/reuse-byte bounds; (2) causal route/cache replay with pin/loading and
initial-state accounting; (3) full fault timing, including queue/lock waits,
integrity verification and publication, not only `io.elapsed`; and (4) separate
retention-only, prefetch-only and combined measurements. Existing short-prefix
or historical Flash traces may test the tooling, never establish full 753B
locality. A new official trace requires an explicit time/storage budget and the
same frozen numerical profile. Use public fixtures for published evidence;
private development traces, if separately authorized, remain private.

Native scheduling changes still require a representative correct baseline and
paired numerical/failure gates. First assess same-stream device submission and
shared-compute/I/O overlap; preserve host-visible Router completion, launch
metadata lifetime, route-order reduction and final I/O/GPU drain. Prefetch must
reserve demand contexts as well as Arena/in-flight capacity. SPDK/GDS, complex
predictors or partial-ready execution are candidates only where measured costs
justify their additional contracts. Full Build remains behind P6; 50 token/s is
not an acceptance criterion inferred from a hypothetical cache-hit percentage.

Prediction selection follows the
[dynamic-prediction review](../research/dynamic-expert-prediction-algorithms-verification.md#8-采纳到-mirage-的最小实验顺序):
start with previous-token routes, decay/heat and prior-count retention baselines;
then compare bounded embedding/context and earlier-hidden linear/small-MLP
features, with DBN/HMM conditional on demonstrated useful dependencies. Record
feature availability and reveal/update order; current prompt-only capture and
whole-window coverage are not causal decode replay. Request-ID separation does
not establish content/conversation-family independence. Report total predictor
weights/state/transfers, per-layer lead time, whole-Top-K readiness and actual
read/wait costs. Keep the Target Router authoritative; do not reuse old Flash
calibration as official 753B performance evidence or equate prediction readiness
with avoided storage bytes. This adds no trained predictor or online path yet.

Historical pre-N1/N2 progress (2026-09-06): the actual integrated dense-FFN Plugin
now passes Release, ASan/UBSan and device memcheck, with all 105,216 output,
intermediate and padding bytes exact. Root builds pass 38/38 CTests in each
profile. The [new consumer gate](../../reports/glm53-753b-plan-review/dense-ffn-integrated-native-review.json)
uses explicit checks even under `python -O`, verifies complete module records
and closes the retained Package FD checks before GPU execution or final
publication. It binds the current attester; the earlier formal receipt is not
relabelled. CUDA SDK/whole-compiler dependency closure remains unproven.

The Adapter now reserves 92,928 bytes for the three dense nodes in the new
[structural Plan](../../reports/glm53-753b-dense-workspace-model-plan-contracts.json),
FP8 `e5be1462…`. The immutable `53ac677c…` physical Package still declares zero
for dense; the component gate reads its weight views, not an executable whole
Plan. Selector/head budgets must also close before publishing the next Package.

Two fresh [original LM-head captures](../../reports/glm53-753b-plan-review/lm-head-measurement.json)
have identical five raw artifacts, including all 154,880 BF16 logits. Actual
cuBLAS logs select GemmEx T/N, m=154880/n=1/k=6144, BF16 A/B/C, compute32F,
algorithm99/default math and a supplied 32 MiB workspace. This is not an
algorithm-minimum measurement, head Plugin pass or full-model logits.
The [explicit original-TopK Driver gate](../../reports/glm53-753b-plan-review/topk-explicit-driver-review.json)
passes all three native modes with a verified function-to-explicit-module
relationship. The original CUPTI resource association remains rejected; do not
expand that diagnostic or weaken its join to claim it passed. At that checkpoint,
composed selector/head Plugins and real Package → ModelRuntime layer 0 remained
next; the newer gates above supersede that queue, not its preserved evidence.
Layers 3/6, outstanding nonzero gates, N>K, all-layer numerics and full Build stay gated.

Previous integration gate (2026-09-06): attention-output now passes Release,
ASan/UBSan and device memcheck using the new bounded Package and integrated
native libraries. All 29,184 retained FP8/complete-scale/BF16 bytes are exact;
each process uses two instances and 100 total calls over guarded/exact allocations.
Root Release and ASan/UBSan each pass **37/37** CTests. The
[new Package admission](../../reports/glm53-753b-plan-review/prefix0-attention-workspaces-admission.json)
binds Model root `53ac677ca1087e0d546ae1a762f6f49c244e6214ef6bcccef4630012e2f9d442`
and Plan `42788688360a8ee4b6c2c0ec103ce2a3847f83e8afbaed6b15ba690369c5af4f`.
Only the two measured workspace fields changed; the 25-view Resident pack is
byte-identical. A fresh 21-view Oracle is exact with unchanged Worker profile.
See [the measured o-proj and Package gate](../../reports/glm53-753b-plan-review/README.md#measured-attention-output-and-new-bounded-package).
This is still not complete layer 0 or an unhooked ModelRuntime forward.

Current critical path: real sparse indexer logits/selection, dense FFN and LM
head, then the complete layer-0 Plan through the existing ModelRuntime. Also
resolve the gaps in the reviewed [complete 78-layer compatibility matrix](../research/glm53-all-layer-compatibility.md)
from config/inventory/Plan and actual Plugin validators before expanding the bounded execution. There are
three structural families: 3 dense/full-indexer, 18 MoE/full-indexer and 57
MoE/shared-indexer layers. Layers 0/3/6 cover these families but cannot replace
per-layer or continuous full-model numerical acceptance. In particular, current
Norm/RoPE and Query/RoPE validators still reject the shared-indexer binding
counts, and Query/RoPE/Sparse MLA remain position-0-only. These require real
implementations and their existing P6 gates, not a permissive fallback or another
Runtime. No full Build or M4/M5/M6 checkbox is closed.

The [original scheduler/logits Driver gate](../../reports/glm53-753b-plan-review/indexer-logits-native-review.json)
now passes 6/6 cases: original single-page and actual two-page Plan cache,
each in Release/ASan/UBSan/device memcheck. It computes and checks all 392
schedule bytes and the 4-byte valid logit, with a full 1,024-byte logits backing.
TopK's code-image association, complete selector Plugin and the N>K boundary
remain open; its observed ABI/launch is recorded below. A short-sequence selected
vector cannot substitute for logits evidence.

Follow-up: two fresh original dense MLP captures now match all 21 raw artifacts
and the independently retained sequence's layer-0 hidden output. Both GEMMs
measure F1; complete scale footprints are 192/384 bytes. Their generated source
is repeatable but three of eight cubins differ, so AOT binary reproducibility,
activation/quant launch attribution and the dense Plugin remain open.
[Dense evidence](../../reports/glm53-753b-plan-review/README.md#dense-ffn-reference-closure).
The original TopK launch/56-byte ABI is now observed, but its publisher's
disk-ELF association is not closed. A CUPTI resource comparison finds exactly
one header-byte difference (120→121) and identical contents in all 172 sections;
do not infer a different numerical kernel or silently ignore architecture.
[Scope and pending association](../../reports/glm53-753b-plan-review/README.md#topk-loaded-image-identity-diagnostic).
Query/RoPE's explicit current-consumer binding now passes with the new Package
in Release/ASan/UBSan/memcheck without changing its cubin or numerical reference.
The expanded experiment suite passes 263/263; complete layer 0 still does not run.

Previous integration gate (2026-09-06): the new
[Sparse MLA Resident Plugin](../../runtime/backends/glm_moe_dsa_resident/sparse_mla/PROVENANCE.md)
now passes its fixed position-0 native gate in Release, ASan/UBSan and device
memcheck. Each run performs 200 calls across two instances and guarded/exact
allocations; all 139,524 defined output/intermediate/length bytes are exact.
Its two original CUDA kernels have matching `.text` in the pinned FlashInfer
library and compile into one selected SASS-only module; the second module is
Mirage's scalar-length store. Two fresh builds are byte-identical. Integrated
root Release and ASan/UBSan each pass 36/36 CTests. This is still not a complete
layer or unhooked ModelRuntime chain.

The actual native tactic is observed as chunks-per-block=3, with decode
dynamic shared memory 98,608 bytes and merge 128 bytes. The Adapter reserves
the complete 2,105,856-byte Plugin workspace, including output LSE, GPU length
and alignment. Its source changed after the old `dc82…/5c14…` Package was built;
that Package remains immutable and still declares zero for this node. The new
bounded Package above now carries this correction plus o-proj workspace; neither
publication nor operand parity is a real-layer pass. The 65-token reference and
prior receipts are unchanged.

The [wiring audit](../research/layer0-modelruntime-wiring.md)
and [remaining projection sources](../research/layer0-final-projections.md)
identify reusable code without adding another runtime. Their original
measurement/implementation status is historical; the latest gate above takes
precedence. Full layer 0/3/6, full Build, 78-layer execution and all M4/M5/M6 gates
remain open.

Previous operator gate (2026-09-06): the narrowly scoped stage-release correction is now
integrated into the two Resident GEMM offline builds. Two fresh root builds
produce five byte-identical cubins; Release and ASan/UBSan each pass 35/35 CTests.
The [new real-Package native gate](../../reports/glm53-753b-plan-review/stage-release-formal-native-review.json)
passes QKV, q_b and indexer-q_b in Release/ASan/UBSan/device-memcheck (9/9),
including all retained intermediate bytes. A [second extended gate on the final
Plugin libraries](../../reports/glm53-753b-plan-review/stage-release-formal-long-checks.json)
passes another 40,000 memcheck calls and 400 synccheck calls with old and GA
tools. These qualify only the corrected fixed operator builds; original failing
receipts remain failures. Reader/Plan/ABI/reference are unchanged. Complete
layer 0, layers 3/6, full Build and M4/M5/M6 remain open. Next is the remaining
layer-0 indexer/attention/dense/head path through real Package → ModelRuntime,
not further synchronization variants, framework expansion or performance work.
The historical q_b CLI's source-history binding is not silently waived: the
new Main gate explicitly records its current reader/new Package and unchanged
reference bytes, rather than relabelling a legacy CLI receipt.

2026-09-06 reader correction: Package payloads, JSON and complete-file hashes
now share nonblocking open and actual-FD regular-file admission. Complete-file
reads also check the same FD's identity after reading; the already-validated
Plan hash is reused without reopening its path. Caller view mutations cannot
change the reader's private offset/length/hash. The [new 21-view Oracle](../../reports/glm53-753b-plan-review/prefix0-resident-native-oracle-reader-closed.json)
passes with unchanged numerical policy; the 65-token reference is not rerun or
rewritten. QKV binds the corrected reader and all three shared I/O sources.
Its [fresh measurement](../../reports/glm53-753b-plan-review/qkv-measurement-reader-closed.json)
still observes split-K=2, 20,992-byte FP32 partials and a complete 192-byte scale.
All nine raw artifacts and actual launch/profile fields equal the frozen reference.

A [new bounded Package](../../reports/glm53-753b-plan-review/prefix0-package-reader-closed.json)
was built, verified and rebound without touching the old root: Model SHA
`dc82c2af0f675e64ea5f56628b16f1dee47de05ac863e93b217c0396d5c0c704`,
Plan SHA `5c1418707d364257c51a04a0ed0e8efef24d35096ce2e40d9118ab9154374227`.
Its 25-view pack is byte-identical to the old pack, but its actual Plan now
declares QKV workspace 32,768 bytes and session maximum 33,554,944 bytes.
The [21-view Oracle on this new root](../../reports/glm53-753b-plan-review/prefix0-reader-closed-new-package-oracle.json)
also passes. These are operand/Build gates, not complete layer 0 or ModelRuntime
execution; all missing layer-0 operations remain. A subsequent actual-new-Package
QKV native rerun passes Release/ASan/UBSan byte-for-byte but **fails repeated
execution under device memcheck** despite zero tool errors/leaks. The
[retained failure pair](../../reports/glm53-753b-plan-review/qkv-repetition-failure-pair-audit.json)
localizes 13 changed FP32 values in split plane 2, rows 2608–2622, propagating to
7 BF16 outputs; FP8 input, all 192 scale bytes and alignment gaps remain exact.
QKV and q_b repetition gates were both reopened for that original kernel. Earlier successful QKV memcheck
receipts do not override this failure; identify the numerical cause before
complete-layer acceptance, without changing the frozen reference or thresholds.
The subsequent original-upstream nondefault-stream diagnostic reproduces the
same class of wrong FP32/BF16 values without a Mirage Plugin, this time in the
first split. GEMM-loader A/B fails 2/6 in each arm; old-versus-GA sanitizer A/B
fails 2/12 in each arm. Neither candidate is adopted. See the [raw evidence and
controls](../../reports/glm53-753b-plan-review/README.md#upstream-reproduction-and-bounded-negative-controls).
Disabling the entire perNTileX4 fast branch also fails the extended 1,000-call
test (6/6 original, 2/6 fallback), so it is not adopted. A smaller uniform-data
scaled/unscaled MMA probe is clean with no TMA/shared-memory pipeline; that
does not qualify GEMM. Next correctness task: retain per-K32 intermediate values
from the real failing GEMM to identify the first divergent operation, then make
only the supported fix. Do not replace the frozen reference, hide failures behind
successful retries, or start full Build while these gates are open.

Latest bounded lead: full per-K32 trace suppresses reproduction and is not a
production fix. A separate unaligned 256-math-thread stage-release barrier
candidate now passes 6×1,000 exact QKV calls and 6×1,000 exact q_b calls while
paired original controls fail 3/6 and 5/6 respectively. The candidate remains
isolated in those receipts. The [extended check](../../reports/glm53-753b-plan-review/math-group-barrier-extended-checks.json)
subsequently passes 10,000 calls per operator with each of the old and GA
memcheck tools (40,000 total), plus 1,000 per operator/tool under synccheck
(4,000 total). All QKV FP32 split partials/BF16 outputs and q_b BF16 outputs
are byte-exact; both tools report zero errors and memcheck zero leaks.
This supported the narrowly scoped synchronization correction, not a proven
driver/tool root cause or a complete layer. The fresh source-admitted builds,
native numerical checks and Release/ASan/UBSan have since passed as recorded in
the latest gate above, with explicit original/modified header and license provenance.
The original quant/reduce sources, measurement receipts, Plugin ABI and Plan
workspace remain unchanged. [Evidence and limits](../../reports/glm53-753b-plan-review/README.md#k32-trace-and-math-group-synchronization-candidate).

Historical integration sequence (the reopened QKV/q_b gates above take precedence):
the previously published prefix-1 Package's
21 layer-0 Resident operands all match the pinned native finalizer under the
unified Worker profile. The [fresh receipt](../../reports/glm53-753b-plan-review/prefix0-resident-native-oracle.json)
is `ed875d91ca6370042ba99b6aa9b798a6ac3a2ebbb7d7526fcc5af12a241d2d4b`.
This closes an operand subgate only, not a ModelRuntime forward. The subsequent
[QKV-A native operator gate](../../reports/glm53-753b-plan-review/README.md#p6-measured-qkv-a-native-projection)
now matches all quantized inputs, the full 192-byte scale, both FP32 split-K
planes and all 2,624 BF16 outputs; isolated device memcheck is clean and root
Release/ASan/UBSan each pass 30/30 tests with identical native results. The
subsequent [KW Plugin gate](../../reports/glm53-753b-plan-review/README.md#p6-kw-native-plugin-and-reference-refresh)
matches the 160-value combined row and both split outputs in 100 launches per
native harness. Updated root Release and ASan/UBSan each pass 31/31 tests;
isolated device memcheck reports zero errors/leaks. The API trace confirms
correct nondefault-stream placement and no online CUDA allocation/code loading
in this fixed case, not real-device overlap or a complete UMA ledger. Two fresh
[Norm/RoPE captures](../../reports/glm53-753b-plan-review/README.md#p6-normrope-measured-native-abi)
now produce identical cubin and all 28 named artifacts; the exact 37-parameter
ABI and 16B dynamic shared-memory requirement are measured, not inferred.
Merged/separate layout and four/three-CTA pure Driver parity now pass in
Release/ASan/UBSan/device memcheck, with every output/cache byte identical.
The formal Resident Plugin now also passes the position-0 full-indexer gate:
three raw Driver modes plus the actual v1 Plugin produce identical complete
Q/cache artifacts. Updated Release and ASan/UBSan each pass 32/32 root tests.
The [current correction gate](../../reports/glm53-753b-plan-review/README.md#p6-upload-ordering-and-native-tma-alignment)
supersedes earlier QKV safety claims: fixture uploads now explicitly complete
before nonblocking compute, and native `CUtensorMap` alignment follows the SDK's
128-byte type instead of an erroneous 64-byte declaration. QKV/KW/Norm-RoPE
reruns pass numerical and isolated device-memory gates; this is not a full layer.
Next are real `q_b` and the remaining layer-0
attention/indexer/dense/head operations, then complete Package → ModelRuntime
layers 0/3/6. The [actual BMM reference](../../reports/glm53-753b-plan-review/README.md#p6-actual-latent-bmm-reference)
selects strided-batched cuBLAS. The [direct-Package BMM gate](../../reports/glm53-753b-plan-review/README.md#p6-direct-package-latent-bmm-numerical-gate)
now passes bit-exact Release/ASan/UBSan and clean device memcheck for both
layouts. Its [formal two-ID Resident Plugin gate](../../reports/glm53-753b-plan-review/README.md#p6-formal-latent-bmm-plugin-gate)
now also passes bit-exact Release/ASan/UBSan and clean device memcheck. Main
independently checks all 98,304 output bytes in each run. An all-CUDA-API trace
records eight correctly placed nonblocking-stream launches without online CUDA
allocation or code loading. This did not activate a complete Model Package
or execute a complete layer; the corrected Plan/root has since been separately
built and bound as recorded above.
Two fresh q_b captures now match all nine retained numerical artifacts.
The [compiler audit](../../reports/glm53-753b-plan-review/q-b-measurement-repeat-check.json)
distinguishes numerical repeatability from file reproducibility: the original
cubins differ only in internal `.strtab` names. The earlier two successful
long-seed pairs did not establish general reproducibility: six subsequent real
CMake builds differed, even with a fixed working directory. The
[formal build review](../../reports/glm53-753b-plan-review/q-b-plugin-build-review.json)
now records three fresh builds with short seed `0xea281c6`, the same resolved
source path and pinned compiler/includes: both cubins match byte-for-byte and
GEMM allocated ELF sections equal the reference. This measured workaround does
not establish the compiler's root cause or path-independent reproducibility.
The q_b Plugin [Release](../../reports/glm53-753b-plan-review/q-b-plugin-native-release.json)
and [host-sanitized](../../reports/glm53-753b-plan-review/q-b-plugin-native-sanitized.json)
device executions match all 34,880 retained output/intermediate bytes. However,
memcheck intermittently changes Q between identical invocations while reporting
zero errors/leaks. The [rejected sample](../../reports/glm53-753b-plan-review/q-b-memcheck-repeatability-failure.json)
has unchanged FP8 input and full 64-byte scales but 26 changed BF16 outputs.
Adding warp synchronization in an isolated upstream-header copy did not fix it:
the [alternating diagnostic](../../reports/glm53-753b-plan-review/q-b-stage-sync-negative-diagnostic.json)
failed 2/6 control and 4/6 candidate runs. That edit is not adopted, successful
retries do not erase failures, and the formal q_b device gate remains open.
The subsequent [failure-only static readback](../../reports/glm53-753b-plan-review/q-b-failure-readback-diagnostic.json)
finds stable failing Q and no changes in all 33,820,672 readonly bytes. Its Q
passes the existing mathematical tolerances, but repeatability remains broken;
the check neither identifies the transient cause nor changes an acceptance gate.
Changing only the GEMM launch API also fails in both arms of the
[six-pair diagnostic](../../reports/glm53-753b-plan-review/q-b-launch-api-negative-diagnostic.json)
(5/6 traditional, 3/6 extended); it is not adopted and does not qualify q_b.
Two fresh [Query/RoPE captures](../../reports/glm53-753b-plan-review/query-rope-independent-audit.json)
now match all 34 artifacts and close the actual q_b/indexer/BMM inputs plus the
real Package RoPE view. Its [pure Driver and formal Plugin gates](../../reports/glm53-753b-plan-review/README.md#queryrope-formal-plugin-numerical-and-memory-gate)
now both pass: each Release/ASan/UBSan/memcheck run returns the same 311,808
bytes, with all query, index-FP8 and adjusted-weight outputs compared to the
original full-layer capture. The formal Plugin uses two owned instances,
guarded/exact-size allocations and the existing v1 contract; no new Runtime
interface or numerical reference was introduced. The latest
[integrated root gate](../../reports/glm53-753b-plan-review/integrated-query-rope-root-ctest.json)
passes 35/35 CTests in both Release and host ASan/UBSan, with complete logs.
Next is real indexer logits → TopK → sparse MLA; position-0 TopK alone is not
a valid logits oracle because the native shortcut does not read those logits.
The q_b repeatability gate, nonzero/shared-indexer variants and complete layers
0/3/6 remain open. No operator-only result qualifies complete-layer execution.
Full Build remains gated behind complete-layer
correctness. The old w13/w2 receipts are not QKV-A configurations.
The current Adapter reserves 32,768 QKV, 2,112 q_b/indexer-q_b, 33,554,944 KW and 33,554,432
latent BMM workspace bytes. Sequential nodes reuse the session's maximum workspace.
The older archived candidate Plan/prefix0 Package below recorded zero and cannot
activate these Plugins. The new separately published root above carries the
measured workspace corrections; use its own Binding/Activation rather than
relabelling old operand receipts. Remaining kernels may still require measured
workspace updates before complete-layer activation. Full Build stays gated.

## Verified baseline

The integration starts from these rechecked facts:

- the frozen plan describes 78 layers, 75 routed layers, 256 Experts per routed
  layer, Top-8, and 19,200 routed Expert Blocks;
- Model Plan, Resident Package, Expert Package, Plugin, Binding, and Activation
  contracts remain schema/ABI v1;
- the earlier combined Python core, official `glm_moe_dsa`, Resident, and AOT suites
  pass 346 tests with 9 platform/native-binary-dependent skips; the 27 historical
  structural `glm5_next` tests pass. GB10 root Release and ASan/UBSan each pass
  24/24 CTests; all five native Bridge CLI tests also pass with real inputs;
- one official `layer=3, expert=0` package is 38,043,648 bytes and matches the
  pinned native CUDA finalizer byte-for-byte, with Block SHA-256
  `641c23a56ed5218ff4cc7aa5bf1a584ec6cf7ce4e7c924c1de1f038787dad9a0`;
- the official layer-0 `q_b` and final-partial fused `qkv_a` two-view
  FP8/UE8M0 recipes and indexer `wk` BF16-stack recipe match the pinned native
  finalizer byte-for-byte; both MLA factors now also match byte-for-byte, while
  the complete Resident Build remains open;
- the generic crash-safe Resident Build fixture, native-kernel decision matrix,
  formal routed Plugin ABI/host tests, and synthetic ModelRuntime lifecycle are
  implemented and reviewed;
- an eight-distinct-Expert SM121 CUDA correctness backend directly consumed the
  final Blocks and passed the pinned vLLM numerical Oracle. This closes the
  fixed-route P4 correctness subgate;
- the rooted production DeepGEMM AOT path directly consumes the existing `w13`
  and `w2` FP8/UE8M0 Block views through pure CUDA Driver API. Its 26-launch,
  eight-distinct-Expert M=1 harness is bit-exact at every captured intermediate
  and at all 6,144 final BF16 elements. Two fresh root freezes are byte-identical;
  Release and ASan/UBSan root builds both pass 12/12 CTests. This closes the
  fixed-manual-route production Expert gate, not official Router closure,
  shared-Expert execution, a complete layer, or model execution. The authenticated
  TMA scale footprints are 192 bytes for `w13` and 64 bytes for `w2`; the earlier
  52-byte logical-span-only `w2` evidence is superseded.
- the extracted official FFN Bridge now passes through the actual native Router,
  PackageRuntime fault/acquire/release, routed AOT, and shared-native Plugin.
  Cold, warm, and one run after 1,000 resets have identical ordered Top-8,
  weights, routed/shared/combined outputs. All 6,144 BF16 values in each output
  are bit-exact. Cold reads eight Blocks (304,349,184 bytes); later runs add no
  reads. Release and host-sanitized runs each have 15 independently checked raw
  artifacts. This does not execute attention or constitute a complete layer.

## Whole-plan review: corrections, not a new architecture

The 2026-09-05 review keeps Adapter → CUDA-ready Package → Generic ModelRuntime
→ v1 Plugin → native backend. The work order changes only where evidence did
not yet support the next claim:

1. **Shared is not routed math.** Identical physical weight layouts do not make
   their activation pipelines interchangeable. Pinned `DeepseekV2MLP` rounds
   SiLU to BF16 before multiplying by `up`, then rounds again; the routed fused
   path has a different rounding/quantization sequence. Shared therefore gets
   its own thin native glue and an independent real-module Oracle. The passed
   26-launch routed baseline is retained unchanged as the numerical baseline.
2. **Plan metadata must describe the selected native ABI.** The current FP8
   Plan reserves 16,896 bytes for each shared-Expert workspace and full
   64-position cache tiles. MLA uses 41,984 bytes/tile (512 FP8 latent values,
   four FP32 scales and 64 BF16 RoPE values per position); indexer uses 8,448
   bytes/tile (a 64×128 key plane, then 64 FP32 scales). Its `[tiles,64,132]`
   U8 descriptor is a physical storage envelope, not an AoS interpretation.
   Correction bias remains rank one `[256]`. Unsupported native cache dimensions
   fail at the Adapter. Weight precision does not by itself select KV precision.
3. **No handwritten official test Plan.** Extract the four-node bridge from the
   actual complete Adapter Plan, preserving operation order, resident views,
   strides and workspace. Bind its source digest; provide required external
   state explicitly or fail closed. Manual plans remain synthetic tests only.
4. **Router accuracy is a separate gate.** A custom reduction is a candidate,
   not an exact substitute for the pinned native GEMM merely because both use
   FP32. First compare real logits, weights and Top-8. Keep the pinned native
   math policy as baseline before considering a faster reduction.
5. **Keep lifecycle changes small and evidence-led.** Prove the shared native
   owner/activation/launch/destruction privately first. Then Main can integrate
   the minimum required resident lifecycle into v1; do not add parallel optional
   APIs or load one identical module per Plan node. Complete function loading and
   workspace allocation belong to activation, not first launch. This minimal
   lifecycle is now integrated and exercised by the real FFN Bridge; the complete
   Resident Package activation path remains open.
6. **GPU safety and UMA budget need their own evidence.** Host ASan/UBSan cannot
   prove TMA access safety. Run Compute Sanitizer on isolated exact-size device
   allocations and negative capacity/overflow/alias cases. Sanitizer padding
   does not cover the registered/VMM Expert Arena. The 96 GiB gate needs a
   unique-owner allocation ledger plus native overhead and system headroom;
   neither `max(RSS, CUDA reserved)` nor adding potentially overlapping UMA
   counters proves it. Require at least 16 GiB independent system headroom and
   record memory pressure/swap alongside, not as a replacement for, the ledger.
7. **Separate storage validity from model semantics.** The Package parser now
   admits existing v1 I32/I64 types, including packed scales, without model
   dispatch. The Adapter gives layer 0 a distinct residual-initialization Kernel
   ID on every token and binds full-indexer FP32 K-norm parameters to the fused
   norm/RoPE/cache node, not the preceding BF16 projection. These structural
   corrections pass regression tests, not a native full-layer Oracle.
8. **Make failure evidence trustworthy.** Completed captures survive later
   recoverable failures without implying success. Raw data and receipt file are
   synced before the output directory and its parent. Injected directory
   fsync/close failures retract only this invocation's receipt and exit nonzero;
   invalid UTF-8 error input cannot abort JSON diagnostics. Fatal CUDA cleanup
   termination and SIGKILL are not covered by that diagnostic guarantee.

The P6 semantic-complete **candidate** graph is
[`glm53-753b-fp8-native-graph.json`](../../reports/glm53-753b-fp8-native-graph.json),
SHA-256 `9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404`.
The historical graph and its numerical receipts remain unchanged. The archived
pre-QKV-workspace **candidate** FP8 Plan has SHA-256
`ecd7a89b84ef72e8ee0360a42cfe502268540e1b8c70a056a519af31053e40d4`.
The [current development candidate](../../reports/glm53-753b-attention-workspaces-model-plan-contracts.json)
is FP8 `8828761242b11cff3f8a2d005eca735a0862db94161ec542a31bbcd2aa3e618c`,
with the two measured attention workspace corrections across the whole Plan.
It remains `contract-validated-not-executable`. The preceding
[development candidate](../../reports/glm53-753b-current-model-plan-contracts.json)
was `0260f7f58aad18841ca6ada9adb66f994f790bcd2b88531f104167df8fcdd66b`.
Its 21 FP8 indexer-q_b nodes now reserve the same 2,112-byte scratch as q_b;
restoring just those fields to zero reproduces the preceding candidate
`2b760738c32de46bf95d5f9d3d48ffb38dab9127ad911b9f7b42fe51a702c34c`.
Each of the 78 FP8 q_b nodes reserves 2,112 bytes: 2,048 FP8 activation bytes
plus the full 64-byte TMA scale footprint, not its 52-byte logical strided span.
From that preceding candidate, restoring only q_b workspace fields to zero reproduces
`fff9c2fc4d0f15c029d13755c94255fed280e494f78efcb5c672ea90af055ded`.
Then restoring the 156 latent BMM workspace fields to zero reproduces the prior
`f2420ddc4a340c41db11f56f8ed109c2bcf39bfd03b95a5d6eb6885c632bee5a`;
restoring its 78 QKV and 21 KW fields also reproduces the earlier archive.
This metadata-only refresh does not build weights or make
the remaining placeholder operations executable; the historical report is intact.
The current BF16 **structural-only** Plan hash is
`63b810138467e37b147d0d0efd87da0d4e6f9d7702fbfde4ee7d62200894450c`.
The preceding BF16 structural Plan hash was
`944da315e792dcac2813433f5db546aaed33954fb6ae6940961fa76bca4f0453`;
its 156 BMM workspace fields changed from
`441635de1567a847e06b51f31edfc7d8fa4bbd270d50b2529fbae1d35cbd8de3`,
which previously changed only 21 BF16 KW fields from the archived BF16 Plan.
BF16 is not the formal execution Target. Each Plan now explicitly includes one
16,384-byte BF16 RoPE table for 128 positions, shared by all fused RoPE nodes.
The executed official Bridge was extracted from Plan
`ae4b38308a0dd9359e44e17e11ec8d8511176bd02984b8b6d53e170669fc26ce`.
Numerical receipts retain that exact source Plan and bounded scope; they are
**not** relabelled as runs of the new candidate Plan.
The graph's earlier BF16 KV capacity estimate remains historical, not the current
native cache ABI. Strict config-derived RMSNorm/RoPE selection now has host
tests. The isolated native Norm and offline RoPE subgates below supplement that
contract; complete attention/indexer execution remains P6. Contract validation
does not make other placeholders executable.

### P6 bounded Norm/RoPE evidence (2026-09-05)

- A pure C++/CUDA Norm Plugin implements the four v1 Norm IDs. Eight isolated
  official-weight cases match observed `vllm_c` execution: all eight outputs
  and six state residuals are 6,144/6,144 BF16 exact. Main independently binds
  five uploaded inputs, all 18 downloaded artifacts and both final readonly
  inputs. First-init token43 reuses token42's residual allocation without an
  upload and still overwrites it correctly. These are not full token forwards.
- Release and Debug ASan/UBSan results are identical. Isolated four-buffer
  Compute Sanitizer with 128-byte padding reports zero errors and the same
  receipt. One sm_121 ELF/no embedded PTX; no Python/Torch/vLLM library links.
  Launch-allocation tracing and full UMA accounting remain unproven.
- Two fresh CUDA RoPE constructors produce identical 16,384-byte prefixes,
  identical receipts, and identical full 1M-position table hashes. Actual
  official inventory/Plan closure now derives 1,096 recipes for 1,507 Resident
  views; only the single RoPE recipe was executed. The complete Build did not
  start. The existing generic source-free Build/recovery seam is reused.
- A newly discovered image-local `cuda.py` patch is separately authenticated
  only for the isolated TP=1 Norm profile. The historical image binding and
  layer-streamed numerical receipts are not rewritten; full-layer reference
  profile reconciliation remains mandatory.

Receipts, source/binary identities, independent checks and exact limits are in
[the P6 review](../../reports/glm53-753b-plan-review/README.md#p6-isolated-native-norm-and-offline-rope).
The three confirmed recovery/budget/alias defects below are now fixed and
retested; the scoped Worker profile and Layer-0 repeat/resume diagnostics pass.
At this historical checkpoint, attention-patch qualification and the fused
norm/RoPE/cache path were still pending. The opening status records their newer
bounded evidence; remaining query/quant paths and complete Package → ModelRuntime
layers 0/3/6 are still required. No full Build or M4/M5/M6 completion follows.

### Astra whole-plan review follow-up (2026-09-05)

The architecture and v1 seams remain unchanged. These are prerequisite fixes and
acceptance-order corrections, not new performance work:

1. `io_uring_enter(to_submit=0)` may successfully return zero. Failure recovery
   must drain every uniquely identified consumed request before returning to
   Arena rollback; poisoning the ring does not stop pending writes. If completion
   ownership cannot be proved, terminate rather than free/reuse the destination.
   Test partial submission, interrupted waits, invalid/duplicate completions and
   unrecoverable waits through the actual IoEngine with syscall fault injection.
2. Complete ModelRuntime uses Routed Expert Plugins and one workspace per
   session. Do not additionally charge the absent legacy per-demand/per-slot
   workspace. The v1 ledger field stays present and zero; native alignment,
   metadata and context overhead still require independent accounting.
3. Routed output/workspace must not overlap immutable Blocks or live inputs.
   Validate complete overflow-safe ranges before the first CUDA launch. The host
   reproducer exposed a Plugin boundary defect, not a claim that normally
   disjoint ModelRuntime allocations had actually corrupted weights.
4. The historical full reference and isolated Norm Oracle do not yet share a
   numerical provider/profile. Freeze Worker IR priority, observed providers and
   installed source identities together. The isolated Norm approval for the
   image-local `cuda.py` patch does not approve attention behavior.
   Also bind effective FP32 matmul/TF32 settings: pinned GPU Worker explicitly
   sets `VLLM_FLOAT32_MATMUL_PRECISION`; matching default values alone are not a
   recorded runtime contract. This is part of reference qualification, not an
   additional infrastructure track.
5. Before P7, exercise actual Model Package/Binding/Activation → ModelRuntime,
   including session-state and ownership. The four-node FFN Bridge loader remains
   a bounded experiment; do not turn its fixed fixture shape into a generic loader.
6. A 128-position test cannot prove sparse selection with K=2048: pinned Top-K
   returns every position when N<=K. Add an independent operator-only gate at
   N=2047/2048/2049, including scores, padding and native tie/order behavior.
7. Before complete Build, recheck FP8 as well as BF16 disk/inode capacity. Before
   generation, prepare one genuine continuous 78-layer, KV-retaining, recoverable
   official Oracle and its time/storage budget. The old position-zero reference
   and seven-layer supplied-token prefix do not establish that capability.

Host suites passing before these cases were added did not cover these defects.
New test results must be recorded separately; historical receipts keep their
original source hashes and scope.

The [follow-up audit](../../reports/glm53-753b-plan-review/astra-review-fixes.json)
records new GB10 Release/Debug ASan/UBSan 26/26 tests and both Bridge builds'
15-artifact regression. Two independently executed Layer-0 Worker-profile
diagnostics and a resume agree; their hidden/residual outputs differ from the
historical reference starting at Layer 0. This confirms that the profiles cannot
be mixed. Full-layer attention qualification, native activation and P6 remain
open. After an independently reviewed loop-shadow correction, the actual
official prefix 0..6 completed 65 supplied tokens and same-address reset replay
under this profile. Main verified both 68,231,832-byte captures and all 3,185
tensor snapshots per pass. This is reference-only diagnostics, not Mirage
complete-layer acceptance or N>2048 sparse selection.

The native package gate now has a real **Resident-only** vertical slice:
compiled Package + local Binding + Activation → native Plan projection →
existing ModelRuntime/Session. Main independently passed all four host CTests
in Release/Debug ASan+UBSan and all 28 integrated GB10 CTests in both profiles.
The nine real-package subprocess cases execute with a synthetic int32 Plugin;
they prove metadata/data binding, physical offsets, state/reset, failure and
last-Session ownership, not official CUDA math. Routed Model Package admission
still fails closed. The [new audit](../../reports/glm53-753b-plan-review/model-package-activation-review.json)
records the source/binary hashes and failed attempts separately.

The [fresh Worker/PDL audit](../../reports/glm53-753b-plan-review/worker-pdl-qualification.json)
now binds effective FP32 `highest` / TF32-off and actual Worker providers.
Four fresh prefix runs (PDL off/on × Router observation on/off) and same-address
replay agree: 3,185 captured snapshots, or 2,925 common snapshots without the
Router hook, are byte-exact. Compiled fused-kernel metadata/PTX/cubin identities
confirm that PDL really changed. A subsequent [BF16-bound recapture](../../reports/glm53-753b-plan-review/worker-bf16-qualification.json)
also freezes `allow_bf16_reduced_precision_reduction=true`, matches all prior
PDL-off raw bytes, and passes reset replay and Main's independent raw audit.
Use receipt `52c23f08dc5d8b8cd3abb5f62e305eb709a33297c6080b694ed65e4074c38b64`
for subsequent native layer work; old receipts are not relabelled. This closes
the bounded profile comparison, not
general attention qualification: other observers remain, and position 127 and
N=2047/2048/2049 still require their gates.

Real diagnostic prefixes now close against the **unchanged official inventory**:
layer endpoints 0/3/6 require 25/85/144 Resident views and 0/256/1024 complete
Expert Blocks. The first prefix's 4,225,957,888-byte Resident Package is built,
verified and locally bound after a new disk/inode/reserve preflight; the other
prefixes are metadata-only. See the [source/Build evidence](../../reports/glm53-753b-plan-review/README.md#real-bounded-prefix-packages-before-complete-layer-execution).
Prefix final norm/head outputs are explicitly diagnostic, not full-model logits.
The 21 layer-0 operand comparison has since passed (see the opening status).
Next: fill the missing layer-0 native operations, then execute the **whole prefix
Plan** through real Package → ModelRuntime. Package publication alone closes no
P6, M4/M5/M6 or whole-model workspace/UMA gate.

## Frozen seams

The Main Agent owns changes to public schema/ABI, `src/mirage/compiler.py`,
`src/mirage/model_package.py`, `src/mirage/package.py`, public headers under
`runtime/include/mirage/`, and shared `runtime/CMakeLists.txt`.

Subtasks may rely on these v1 facts:

1. Model Adapters emit Plans and CUDA-ready Resident/Expert packages.
2. Every physical operand declares shape, element strides, dtype, byte range,
   content identity, and opaque Kernel ID.
3. `KernelPluginV1` launches routed Expert/Router work; `ResidentKernelPluginV1`
   launches all other Plan nodes. Runtime owns buffers, workspaces, streams,
   events, descriptors, and pointer lifetime.
4. `PackageRuntime` is the sole online routed-Expert fault/acquire/launch/release
   module. ModelRuntime may compose it but may not parse source tensors.
5. Model-family names, tensor names, dimensions, Expert counts, and dtype-based
   dispatch are forbidden in generic Runtime implementation.
6. A requested contract change is returned to Main as a written proposal and
   failing fixture; a subtask does not edit a public seam directly.

## Parallel ownership

| Track | Exclusive write area | Must remain read-only |
|---|---|---|
| q_b Resident Plugin (reference capture frozen) | `runtime/backends/glm_moe_dsa_resident/q_b/src`, `cuda/gemm_m1.cu`, `tests`, `tools`, `PROVENANCE.md` | frozen capture/profile, shared quantization/AOT helpers, public ABI/headers, Plan, all CMake |
| Latent BMM Resident Plugin (isolated numerical gate passed) | `runtime/backends/glm_moe_dsa_resident/latent_bmm/src`, `tests`, `tools`, `PROVENANCE.md` | frozen measurement/harness, public ABI/headers, Plan workspace, all CMake |
| Independent Main-fix review | read-only review of latent BMM Plugin parameters and owned native lifecycle | all source/doc writes and all GPU execution |
| Main integration | public seams, Adapter/Plan fixes, private DeepGEMM operand seam, shared build files, plan/docs, cross-module tests and reports | user work unrelated to Mirage |

No parallel track runs on a DGX Spark without Main scheduling it. Temporary
standalone build files may live inside the track's exclusive directory; only
Main integrates targets into shared CMake.
These are the current layer-0 critical-path tracks. Earlier recovery, alias and
profile review work is retained as completed bounded evidence, not a reason to
expand infrastructure while the complete-layer gate is still open.

## Ordered implementation plan

### P0 — Baseline and interface freeze

- Review current M4 recovery, publication, stride, and provenance code.
- Run core/experiment tests and validate checked-in evidence identities.
- Freeze the ownership table and acceptance matrix in this document.

Exit: no known baseline failure; all three tracks can work without overlapping
files.

### P1 — Native-kernel decision matrix

- Trace each Mirage operation through pinned vLLM to its actual native backend.
- Record source revision/hash, input layout, workspace, JIT/allocation behavior,
  pure-C++ viability, GB10 support, license, and adoption strategy.
- Prefer linking/building an independent upstream native library. If source must
  be moved, record provenance, preserve its license/NOTICE, and isolate changes.

Exit: every M5 operation has one selected path or an explicit unresolved blocker;
the Expert path is detailed enough to implement without importing vLLM Runtime.

### P2 — Crash-safe Resident Build fixture

- Build every Plan Resident view through one model-generic deep module.
- Use deterministic Plan order, durable prefix receipts, orphan-tail truncation,
  data-before-index publication, independent verification, and idempotent resume.
- Prove a durable prefix is not recompiled and a finalized pack can publish its
  index without reopening source shards.

Exit: synthetic identity/transform fixtures pass success, corruption, stale
contract, SIGINT/SIGKILL-equivalent, and post-publication recovery tests.

### P3 — Official bounded operand Oracles

- The Adapter derives source recipes from config and complete tensor inventory.
- Close identity, stack, dtype-cast, E8M0 repack, indexer dequantize/stack, and
  MLA factor derivation transforms on representative official operands.
- Compare emitted physical bytes or fixed numerical projections with a fresh
  pinned native finalizer.

Exit: each transform family has independent official evidence; no complete
20+ GiB Resident Build starts yet.

### P4 — Routed Expert native Plugin

- Consume the existing four-view CUDA-ready Block directly.
- Preallocate all workspace before launch and call the selected native CUDA
  backend through C++ only.
- Compare output against a pinned upstream oracle for fixed input and Expert.

Exit: exact descriptor/layout validation, no online repack/JIT/allocation, finite
output, cosine similarity at least 0.9999, normalized RMSE at most 0.01.

P4 is intentionally split into two evidence levels. The first is a slow scalar
CUDA correctness backend proving direct-Block layout, Plugin ABI, and numerical
semantics. The second replaces its GEMMs with the selected AOT DeepGEMM/CUTLASS
data plane under the same descriptors and numerical gate. Only the second is a
production Kernel claim.

The bounded second level now passes for one token and eight fixed distinct
Experts. It deliberately retains the 26-launch correctness baseline until the
official single-layer bridge passes; grouped projections and fusion are later
performance work, not prerequisites for the next correctness gate.

### P5 — Synthetic ModelRuntime lifecycle

- Activate a two-layer synthetic package and run Plan order through synthetic
  Resident/Router/Expert Plugins.
- Exercise cold fault, warm hit, acquire, launch, event completion, release,
  cancellation, restart, and bounded session/KV/workspace ownership.

Exit: all declared failures are fail-closed and repeated sessions show no
monotonic resource growth; generic source passes the family-constant scan.

### Bridge gate — Official routed-MLP sublayer

- Freeze one official layer-3 `ffn_input` from the upstream reference instead
  of pretending the unfinished attention stack produced it.
- Compile and bind that layer's Router, correction bias, shared Expert, and the
  eight Experts selected by the real Router.
- Execute Router GEMM + exact sigmoid/no-aux Top-K, PackageRuntime fault/acquire,
  routed Expert, shared Expert, and final addition through ModelRuntime.
- Require Expert IDs to be bit-exact and compare route weights, routed output,
  shared output, and combined output with the pinned reference.
- Capture shared output directly; do not reconstruct it by subtracting rounded
  routed output from combined output. Independently compare compiled resident
  operands against native-finalized storage, not against a second Adapter call.

Exit: the real Target Router drives real Expert Faults and the complete official
routed-MLP sublayer passes. This is a bridge to P6, not a full-layer claim: the
attention input is an immutable upstream fixture.

### P6 — Official one-layer closure

- First bind a model-owned semantic profile from actual offline config into the
  existing graph/Adapter contract; never add config parsing or dtype dispatch to
  Generic Runtime. Reject unsupported profiles rather than hardcoding checkpoint
  identity or accepting epsilon/RoPE changes by shape alone.
- For this pin, prove RMSNorm epsilon `1e-5`, full-indexer population LayerNorm
  epsilon `1e-6` with FP32 gamma/bias, and default RoPE theta `8,000,000` with
  effective rotary dimension 64 and adjacent-pair interleaving. The config's
  attention `head_dim=192` is not the rotary dimension. There must be no BF16
  rounding between indexer K LayerNorm and RoPE/cache quantization. Offline
  graph derivation and strict Plan selection are implemented and host-tested;
  this is not a native numerical pass.
- Bind `resident.rope.cos_sin_cache` as BF16 `[max_positions,64]`, strides
  `[64,1]`, to both fused nodes in every layer. Build it with the pinned native
  CUDA generator and retain config/toolchain/source/payload hashes. Source-free
  derived Resident recipes reuse the existing v1 Build contract and canonical
  empty tensor-source set; recovery must not reopen an empty source inventory.
- Preserve two distinct cache scale rules: MLA uses ordinary FP32 per-128
  amax scales, while indexer uses FP32-stored power-of-two scales. Index-query
  output is the adjusted score weight, not bare query quantization scale.
- Freeze the actual norm provider. The old layer-streamed reference did not
  install the Worker IR priority and can dispatch to the `native` PyTorch path;
  the new isolated native-kernel Oracle explicitly requires `vllm_c` and
  `batch_invariant=false`. Do not equate the profiles or relabel old receipts.
  Before full-layer/token acceptance, obtain a coherent reference profile or
  prove equivalence at the first affected intermediate.
- After the bridge passes, cover the three graph variants with official layers
  0 (dense/full indexer), 3 (MoE/shared indexer) and 6 (MoE/full indexer).
- Close the native binary/launch/workspace inventory for every projection shape
  used by these layers. The current w13/w2 AOT admission covers only two M=1
  shapes; other dense/attention shapes require their own compilation and Oracle.
- Run input norm, attention/indexer, Router, exact fault, routed/shared Experts,
  and residual path in Plan order.
- Locate the first numerical divergence against frozen official evidence.

- Include positions 1/63/64/127, the 63→64 cache-tile boundary, session reset and
  first-layer residual initialization on two actual consecutive tokens, not only
  session creation. Layer 3's reused indexer Top-K must come from the authentic
  prefix, not zero or independently fabricated external state.
- Separately compare sparse-indexer selection at N=2047/2048/2049 with K=2048.
  Use authentic single-layer query/cache inputs, native score/tie/order behavior
  and padding checks. This operator gate does not enlarge the initial full-model
  128-position window or require a full-model 2049-token prefill.
- Activate a bounded actual Package/Binding/Activation into the existing generic
  ModelRuntime, including persistent session-state, context/Resident ownership,
  new-process restart and rejection of bad ranges/hashes before launch. Do not
  postpone this integration until after complete Build.
- Replace placeholder operation/workspace budgets with the selected native
  allocations. Preflight the unique-owner memory ledger before the expensive
  complete Build; verify the real <=96 GiB peak and >=16 GiB headroom at P8.

Exit: all three variants close their external-state prerequisites, routes are
100% exact and fixed floating gates pass; bounded native Package activation and
the separate N>K sparse-selection gate also pass. A layer-3 FFN bridge alone
cannot authorize the complete package Build.

### P7 — Complete package Build

- Only after P2–P6 pass, compile the complete Resident Core and all 19,200 Expert
  Blocks with injected recovery.
- Immediately before starting, check free bytes/inodes against source + final
  packages + recovery peak + retained Oracle/AOT artifacts + 15% free-space
  reserve. The old download preflight is not a Build capacity receipt.
- Publish child data/indexes, Plan, Resident index, then root last; independently
  verify every range/hash/reference and create local Bindings.

Exit: all M4 gates pass. Until then every M4 checkbox remains open.

### P8 — Complete one-token forward

- Activate packages only, preflight the 96 GiB allocation gate, and execute all
  78 layers/75 authoritative Routers.
- Compare every layer, final hidden, logits, greedy token, cold/warm/restart
  behavior, and fault telemetry.

Exit: M6 passes without any source-checkpoint access or online forbidden action.

### P9 — One prompt, then eight prompts

- Before native generation acceptance, prepare a coherent independent official
  78-layer Oracle retaining KV across prefill/decode with durable progress and a
  measured time/storage plan. Neither position-zero layer streaming nor the
  seven-layer supplied-token fixture qualifies; start with one prompt, not eight.
- First close one public prompt through sequential prefill and 16-token decode.
- Only then run all eight prompts and require 128/128 token IDs and every route
  set to match the official reference.

Exit: M7 passes cold, warm, and after process restart.

### P10 — Reliability and final review

- Run Release/CUDA/sanitizer tests, lifecycle/fault stress, Nsight/syscall traces,
  artifact-sensitive scans, license audit, and whole-diff architecture review.

Exit: the final validation matrix maps every claim to a reproducible command and
immutable artifact; unknown or skipped rows are not reported as passed.

## Acceptance matrix

| Gate | Evidence required | Owner | Current state |
|---|---|---|---|
| Baseline identity | official model/revision/layout/graph hashes | Main | pass |
| Expert physical transform | complete Block and four operand byte equality | Main/Adapter | eight official layer-3 Blocks pass; Expert 0 SHA remains `641c23a5...` |
| Expert Build recovery | durable resume, no recompile, publication crashes | Main | bounded fixture pass |
| Resident Build recovery | same guarantees for variable-size Plan views | Resident | bounded fixture pass; complete Build open |
| Resident transform families | official native byte/numerical Oracles | Resident/Main | `q_b`, final-partial fused `qkv_a`, indexer `wk`, `W_UK_T`, and `W_UV` byte Oracles pass; native RoPE table byte-repeat and single-recipe ingestion pass; complete Build open |
| Native decision matrix | backend, revision, layout, allocation, JIT, license | CUDA | 23 Kernel IDs covered by 22 decision-matrix rows; implementation gates remain open |
| Expert CUDA Plugin | pure C++ launch and fixed numerical gate | CUDA/Main | fixed-route production AOT gate and real-Router bounded FFN Bridge pass; 26-launch math unchanged |
| Synthetic ModelRuntime | two-layer cold/warm/failure/lifecycle closure | Runtime/Main | new GB10 root Release and Debug ASan/UBSan 28/28 pass; complete routed Model Package activation and layers remain open |
| Recovery and boundary corrections | syscall-injected quiescence, zero-launch alias rejection, routed allocation ledger | Main/parallel review tracks | bounded regressions pass; 12 injected I/O scenarios, 62 rejected/48 accepted public Plugin alias cases, routed budget exact-fit boundaries |
| Coherent native reference profile | pinned Worker settings, observed providers, installed source/patch qualification | Main/Oracle | scoped profile plus actual Layer-0 repeat/resume diagnostics pass; outputs differ from historical profile; attention qualification remains open |
| Bounded native Model activation | real Package/Binding/Activation, session-state, owner lifetime, restart and malformed artifacts | Main | Resident-only native slice passes nine real-package cases; routed catalog and official CUDA layer activation remain open |
| Sparse selection N>K | N=2047/2048/2049, score-driven IDs, padding and native tie/order | Main/CUDA | open; short-context tests cannot close this row |
| Official routed-MLP bridge | frozen official `ffn_input` → real Router → faulted Experts + shared Expert | all/Main | bounded pass: real eight-Expert cold reads, warm/post-reset hits, 8/8 IDs/weights and 6,144/6,144 BF16 outputs exact in Release and sanitized runs; not attention/full layer |
| Official layer closure | layers 0/3/6; strict config semantics, native cache tile/position/reset and residual | all/Main | open; semantic-profile rejection and explicit shared RoPE binding are host-tested; native norm/attention and coherent reference provider remain required |
| Device memory safety | Compute Sanitizer + exact capacities and descriptor negatives; Arena limitations explicit | Main | isolated exact-size w13/w2 operand allocations and standalone shared path pass memcheck; each projection rejects 11 malformed descriptors; registered/VMM Arena and full-model safety remain open |
| Native UMA budget | unique-owner ledger + native overhead <=96 GiB, system headroom >=16 GiB | Main | open; reference RSS/CUDA statistics are not the whole-model proof |
| Complete M4 Build | Resident + 19,200 Blocks + root + Binding | Main | open |
| Complete forward | 78 layers, <=96 GiB, exact routes/reference | Main | open |
| Generation | one prompt, then 8×16 tokens, exact token/routes | Main | open |
| Online purity | no Python/vLLM/JIT/repack/allocation/source reads | Main | open |
| License/provenance | NOTICE + exact upstream revisions/modifications | CUDA/Main | initial pinned source/license set pass; production extracted sources and modification ledger open |

## Bounded evidence log

The current states above are deliberately narrower than M4/M5/M6 completion:

- `reports/glm53-753b-resident-layer0-qb-oracle.json` records the official
  `layer 0 / q_b` Resident Oracle. The emitted 33,554,432-byte weight view has
  shape `[16384, 2048]`, strides `[2048, 1]`, and SHA-256
  `9a8dd99233621cf016d54ecb339ea6d71607aff60549062358df4c55ec471552`.
  Its 262,144-byte packed inverse-scale view has shape `[16384, 4]`, strides
  `[1, 16384]`, and SHA-256
  `a5fc2623087496918d822820b0a75e4db3b82b1fe9c60581aec4c065c09b7954`.
  The pinned native comparison passed in 9.73 seconds with approximately
  2.39 GB peak allocated CUDA memory, 4.02 GB peak reserved CUDA memory, and
  1.78 GB process RSS, below the 96 GiB gate.
- `reports/glm53-753b-resident-layer0-qkv-a-oracle.json` records the official
  final-partial fused-QKV Oracle. The 16,121,856-byte FP8 weight view and
  125,952-byte packed inverse-scale view are both byte-exact to the pinned
  finalizer, with SHA-256 `4d8cdf283cf93848783dd602f94579766534a789a450162b5af3cc46364a6678`
  and `2122cc281e2f28386a885f5b90ec8f193c3dab185f58a721b3c791b96a2cd733`.
- `reports/glm53-753b-resident-layer0-indexer-wk-oracle.json` records the
  official FP8-WK dequantize/BF16-stack Oracle. Its contiguous BF16
  `[160, 6144]` output is byte-exact to the pinned finalizer for all 1,966,080
  bytes, with SHA-256
  `2f1e6275d0af2116e3ed86cea928949a7993144a277f42c03856dce98598899b`.
  The strict receipt binds SM121, the exact image ID and vLLM revision, all
  Target/Plan hashes, and the three source tensors; peak reserved CUDA memory
  was 4,018,143,232 bytes, below 96 GiB.
- `reports/glm53-753b-resident-layer0-w-uk-t-oracle.json` and
  `reports/glm53-753b-resident-layer0-w-uv-oracle.json` record both official
  MLA-factor Oracles. The Plan-contiguous BF16 outputs are respectively
  `[64,192,512]` / 12,582,912 bytes / SHA-256 `598b6100...` and
  `[64,512,256]` / 16,777,216 bytes / SHA-256 `c51fc018...`; both are
  byte-exact. The receipts also freeze the pinned native non-contiguous strides
  and storage offsets, exact image/revision/Plan identities, and a peak CUDA
  reservation of 4,018,143,232 bytes.
- `reports/glm53-753b-p4-routed-expert/` contains the complete CUDA harness,
  pinned-upstream, raw-output, and comparison chain for layer 3 Experts 0–7.
  Every 38,043,648-byte Block was byte-exact to the upstream finalizer. Mirage
  produced finite BF16 output with cosine `0.9999999961731154` and normalized
  RMSE `0.00008749573101992066`; bitwise equality is recorded but is not the
  floating acceptance rule. Its native-binary inspection records one real
  `sm_121` cubin, no embedded PTX fallback, no Python/Torch/vLLM/NVRTC dynamic
  dependency, and the exact binary/source/archive hashes.
- `reports/glm53-753b-deepgemm-aot-w2-m1/` records the first production native
  data-plane primitive. The offline bundle pins vLLM `487ecf187`, DeepGEMM
  `8b1392b97`, CUTLASS `f3fde5837`, CUDA 13.0.88, the official Expert Block,
  launch recipe and all three licenses. Publication inspected exactly one
  `sm_120` ELF and no PTX. The pure Driver API Harness consumed the Block's
  existing `w2` and packed UE8M0 views with no online repack/JIT/allocation and
  produced 6,144/6,144 exact BF16 elements (`cosine=1.0`, `max_abs=0`). Its
  input scale artifact is the complete 64-byte four-row TMA footprint. The old
  52-byte logical-span receipt is explicitly superseded; the current receipt is
  `5a0aa41d15b13b38b6f5c16e26544457b976566e4ee3a74d7fa10506910523eb`.
- `reports/glm53-753b-deepgemm-aot-routed-m1/` records the rooted production
  AOT Expert gate. Two independent freezes are byte-identical and bind eight
  official Blocks, pinned Oracle and child bundles, all upstream revisions and
  licenses, complete 192-byte `w13` and 64-byte `w2` TMA scale footprints, and
  one deterministic glue cubin (`a865cba4...`) with a single `sm_120` ELF, no
  PTX, and exactly three expected entries. The pure Driver Harness executes the
  26-launch baseline and matches input quantization, `w13`, activation
  requantization, all eight `w2` route outputs, and final weighted reduction
  bit-for-bit. The 6,144-element final BF16 output has cosine `1.0`, normalized
  RMSE `0.0`, and maximum absolute error `0.0`. Both root Release and ASan/UBSan
  builds pass 12/12 CTests; the sanitized numerical harness independently passes.
- On the GB10 Head, CUDA 13.0.88 compiled the integrated root Runtime and the
  deliberate scalar CUDA correctness backend for real `sm_121`. The integrated
  Release and ASan/UBSan builds pass 8/8 CTests when the container explicitly
  permits `io_uring`; the default Docker seccomp profile blocks
  `io_uring_setup` and is not a valid Direct-I/O test environment. The exact
  source hashes, container identity, build flags, test names, and immutable log
  hashes are recorded in
  `reports/glm53-753b-runtime-integration/receipt.json`.
- The P4 fixed-route numerical subgate and its production rooted AOT Expert path
  are closed. Their historical route IDs/weights remain fixed Oracle inputs;
  the separate real-Router Bridge evidence below must be used for fault/acquire
  integration, not a broader interpretation of the old P4 receipts.
- `reports/glm53-753b-plan-review/` records the current-Plan Bridge and independent
  shared subgate. Its official capture runs token 42 through the pinned native
  prefix and layer 3 twice; all six Resident views are byte-exact to the finalizer.
  The canonical Bridge receipt is `87684a57...` and binds Plan `ae4b3830...`.
  The private shared Driver consumes four final Resident views directly, with
  no synthetic Expert Block. The independent reference loads the actual shared
  module twice and observes all eight intermediate stages. Every byte matches
  the Mirage candidate, including 6,144/6,144 shared and combined BF16 elements.
  Combined here adds the **frozen reference routed output**; it is not integrated
  real-Router/routed/shared execution. Shared-only glue `38650962...` is identical
  across two fresh compiles, has one `sm_120` ELF, no PTX and exactly three entries.
  Full-footprint projection negatives and padded isolated-allocation memcheck
  pass; these results do not establish safety of the registered Expert Arena.
  The old 26-launch routed math remains unchanged and is regression-tested after
  the private projection operand seam change. No M4/M5/M6 checkbox is closed.
- The same review directory's `native-bridge-result.json` and
  `native-bridge-review.json` now record the actual integrated FFN Bridge.
  Native Router demand is `[250,82,183,102,248,160,140,211]`, not fixed 0–7.
  Source-checkpoint files are not mounted into the native test container and no
  reference output is uploaded. Each of the two binaries independently matches
  all 15 raw observations to the pinned fixture. Session reset is 1,000 resets
  plus one execution, not 1,000 decode tokens or a process restart. Public v1
  Resident lifecycle, Package integer dtype admission, and recoverable-failure
  publication tests pass; complete activation, registered-Arena safety and the
  native memory/purity ledgers remain open.

## Adapter expansion policy

Generalization proceeds by architecture/serialization family, not by repository
or checkpoint. A new model first runs detection and complete inventory validation.
If its topology and operand transforms satisfy an existing Adapter contract, it
reuses that Adapter; only new operator/layout semantics justify another Adapter
or Kernel Plugin. Each newly claimed family still requires bounded real-weight
Oracles before the compatibility declaration expands. There is no permissive
universal fallback.
