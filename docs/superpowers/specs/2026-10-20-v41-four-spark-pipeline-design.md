# DeepSeek 1017 four-Spark pipeline design

The user chose **four machines executing one model**, and authorized proceeding while the machines are unused. The agreed topology is TP2 × PP2, with a pipeline boundary before layer 20. This document specifies the implementation; it does not claim that the present runtime already supports it.

## Outcome and constraints

Serve the existing official DeepSeek-V4.1-Flash-1017 plus its selected dedicated drowzeys patch through the existing API, with all four hosts participating in each inference. Preserve native MXFP4 weights, FP8 computation, 1017 attention Q/DQ, default thinking, sampling semantics, and **four logical histories of 1,048,576 positions each**.

| Global rank | Host | Pipeline stage | TP rank | Layers | Boundary peer |
| --- | --- | --- | --- | --- | --- |
| 0 | spark-2a59 (A) | 0 | 0 | `[0,20)` | D |
| 1 | spark-33bb (B) | 0 | 1 | `[0,20)` | C |
| 2 | spark-c4e4 (D) | 1 | 0 | `[20,40)` | A |
| 3 | spark-bc70 (C) | 1 | 1 | `[20,40)` | B |

The controller reported direct p0 links A–B/C–D and p1 links A–D/B–C. Concrete addresses, ports, device identities and paths belong in verified operator configuration. They are not source-code defaults.

`tensor_parallel_world` and `MIRAGE_V41_TP_WORLD` remain **2** inside each stage. `kAdmittedTpWorld=2` remains correct. Global rank, pipeline stage and TP rank are separate fields, joined by the admitted topology; changing the existing world gate to 4 is not part of this design.

No fundamental model dependency preventing this split was found. KV sources are layers 2, 8, 14 and 20; the second stage starts a new KV/index source and candidate state at 20; both Engram layers, 1 and 14, remain in stage 0. The boundary carries only hidden state and pre-mix, not earlier attention histories. Current blockers are missing stage plans, pipeline transport/control, stage-aware prefill/state binding and admission. These are substantial implementation work. [Source contract](../../../src/mirage/adapters/deepseek_v41_plan.py#L253), [state dependencies](../../../src/mirage/adapters/deepseek_v41_plan.py#L490).

An isolated autoregressive token still executes the two stages sequentially. Each host's expert payload becomes `20 × 192 × 18,800,640 = 72,194,457,600 B` (67.236 GiB), creating an opportunity to remove expert cache misses. Full residency and any speedup require measurement. This design makes no twofold decode claim and does not substitute two replicas.

## Architecture

Keep the generic `ModelRuntime` / `ModelSession`, the existing TP2 NCCL implementation, resident-bank storage and sampler. Add a model-private pipeline bridge around them:

```text
API / existing frontend on A
         |
 A/B SessionReplica<PipelineStates> — one logical four-bank service
         |
 A: stage 0 TP0 ===== TP2 ===== B: stage 0 TP1
         |                              |
 bounded authenticated A↔D       bounded authenticated B↔C
         |                              |
 D: stage 1 TP0 ===== TP2 ===== C: stage 1 TP1
```

A/B keep the existing session command stream. Each lane mirrors state operations to its stage-1 peer and forwards stage-0 outputs. D/C execute worker loops; they retain final logits and use the existing sampler. A/B wait for explicit command completion from both lanes before publishing progress or output.

The first implementation serializes pipeline stages and chunks. Joint decode and speculation remain disabled, matching the admitted native policy. Existing resident-device-copy, shared-split, lookahead K=3 and adaptive prefill policy remain explicit. Lookahead is limited to the stage's layers; it never references absent layers. Cross-chunk pipelining and remote expert execution are outside this delivery.

## Stage contract and graph identity

Create `src/mirage/adapters/deepseek_v41_pipeline.py` as the pure authority:

```python
@dataclass(frozen=True)
class StageSpec:
    stage: int
    tp_rank: int
    layer_begin: int
    layer_end: int

def stage_spec(stage: int, tp_rank: int) -> StageSpec: ...
def stage_provider_contract(spec: StageSpec) -> dict: ...
def derive_stage_plan(full_plan: dict, *, spec: StageSpec) -> dict: ...
def validate_stage_plan(plan: dict, *, spec: StageSpec,
                        parent_plan: dict) -> None: ...
```

Only the four rows in the topology table are admitted. Source architecture remains `deepseek-v41-flash-1017-mxfp4-sm121a-v1`; the distinct execution profile is `deepseek-v41-flash-1017-tp2pp2-v1`. Preserve the selected composition's model ID, revision, tokenizer and source-layout identity. Use graph variant `deepseek-v41-flash-1017-text-decode-tp2-pp2-stage{stage}-rank{tp_rank}` and a new graph digest over the actual subset graph plus its stage provider contract. Do not label a subset with a full-model graph digest.

`stage_provider_contract` retains the current native TP2 provider fields, replaces `execution_topology` with `spmd-tp2-ep2-pp2-v1`, and adds exactly `execution_profile` and `pipeline`. The latter has keys `schema_version=1`, `stage`, `stages=2`, `layer_begin`, `layer_end`, and `boundary_format="hc4x5120-bf16-pre4-fp32-v1"`. TP head/group/vocabulary/ownership geometry stays unchanged. Global rank is derived as `2*stage+tp_rank`, never substituted for `tp_rank`.

Derivation consumes an already validated full TP2 plan of the same logical TP rank:

- Stage 0 retains embedding, Engram hash, layers 0–19 and their operand/state closure. It has one token input and no final norm/head/greedy nodes.
- Stage 1 retains layers 20–39 and final norm/head/greedy. Its inputs are the existing `activation.layer.19.output` and `activation.layer.19.ffn_pre` IDs, now caller-initialized input storage.
- Generic input ordinals follow the retained buffer table: stage 1 input 0 is `activation.layer.19.ffn_pre` and input 1 is `activation.layer.19.output`. This differs from stage 0's explicit output order below; the boundary wire format does not redefine input ordinals.
- Stage 0 exposes those same two buffers as output storage. Their descriptors are BF16 `[1,4,5120]` and FP32 `[1,4]`.
- Remove only the known cross-boundary dependency from stage 1's first retained node. Reject any other missing producer, cross-stage mutable-state dependency or resident operand.
- Retain global layer IDs. Prune unreferenced buffers/views; recompute dependency ordinals and exact liveness with a shared pure helper. Keep each retained node's kernel, operands, arithmetic and workspace contract.
- Each stage has 20 routed domains, 384 logical experts/domain, and owned IDs `[192*tp_rank,192*(tp_rank+1))`. The six-view MXFP4 block ABI, `layer_blocks=192`, registered kernel-layout bytes and digest are unchanged.

## Generic output schema

Add schema version 2 of `mirage-model-execution-plan`. All existing fields and validation rules remain; only `outputs` changes to an ordered list:

```json
{
  "outputs": [
    {"name": "hidden", "buffer_id": "activation.layer.19.output"},
    {"name": "pre_mix", "buffer_id": "activation.layer.19.ffn_pre"}
  ]
}
```

Stage 1 uses names `final_hidden`, `logits`, `greedy_token` in that order, referring to its real terminal buffers. Names and buffer IDs must be nonempty, unique and bounded by the existing identifier rules; every entry must reference produced `storage="output"` data. An empty list or duplicate output buffer fails. Version 1 retains its exact three-key output object and serialization.

`validate_model_plan` dispatches by schema. Add `project_model_plan(...) -> PlanSpec` in `model_package_plan.hpp`; retain `project_model_plan_v1(...)` as a strict version-1 wrapper. The new entry projects ordered outputs into existing `PlanSpec::output_buffers`. `ModelSession::input/output/run` and kernel ABI do not change. Pipeline admission validates the stage-specific names, order, shape and dtype before activation. No dummy logits, greedy token or extra CUDA output buffers exist on stage 0. [Current schema restriction](../../../runtime/modules/model_runtime/model_package_plan.cpp#L315), [generic session ports](../../../runtime/modules/model_runtime/model_runtime.hpp#L159).

Stage 0 always runs its complete stage graph, including the last FFN, when producing a boundary. Do not use `run_state_only()` to infer a prefix from its exported boundary; that optimization can omit required output work.

## Subset packages and provenance

Create `runtime/experiments/deepseek_v41/pipeline/package.py`:

```python
def plan_stage_subset(parent: Path, *, spec: StageSpec,
                      acceptance: Path) -> dict: ...
def materialize_stage_subset(parent: Path, *, spec: StageSpec,
                             acceptance: Path, output: Path,
                             binding_output: Path | None = None) -> dict: ...
def verify_stage_subset(stage: Path, *, acceptance: Path,
                        binding_output: Path | None = None) -> dict: ...
```

The parent supplies previously accepted **already patched** native TP2 payload/package evidence; its current runtime binding need not be represented as valid if it has drifted. Preserve its authenticated source lock, selected composition, full overlay manifest, parent root/plan/receipt pins and existing byte-validation evidence as explicitly historical parent evidence. Copy only the selected resident views and 3,840 whole expert blocks into new immutable packs. Keep original global expert IDs, source view hashes and parent extent coordinates. Rank-0 Engram artifacts are present only on stage-0 TP0. Shared RoPE literals may be copied unchanged where referenced.

The new `subset-receipt.json` kind is `mirage.v41.pipeline-subset-receipt`, schema 1. It contains execution profile, `StageSpec`, parent acceptance/root/plan pins, selected composition/source/overlay pins, destination root/plan/pack pins, and an ordered mapping of each destination view/block to its parent extent/hash. Verify exact coverage, no duplicate experts, no foreign layer, all views referenced, and no missing selected patch tensor.

Patch layers 10–19 reside in stage 0; layers 20–35 in stage 1. Their existing TP2 column-half bytes and scales are copied unchanged. The complete selected patch remains the model's composition; a stage only contains its affected subset. Do not reapply or rewrite the patch, silently create a base-only stage, or invent new patch provenance.

Read each selected parent extent once during construction, compare its inherited hash while copying, then verify each newly materialized destination's bytes once. Destination transfer verification is also required once per new destination. Reuse these receipts and unchanged-file evidence for later runtime builds/releases. Do not reread/hash complete old parent packs to republish the runtime. If original acceptance lacks continuity for a selected extent, its construction-time comparison to the inherited authenticated expected hash supplies current evidence for that selected extent; it does not certify unrelated parent bytes. Treat a subset derived from a parent with the known binding/profile discrepancy as a new subset adoption, not a valid current parent runtime approval. If authenticated expected extent/metadata authority is unavailable, publication fails; a runtime change cannot repair missing model authority.

When `binding_output` is supplied, produce the existing machine-local
`ModelLocalBindingReceipt` outside the immutable portable package. Its payload
identities must come from that same successful byte-verification pass, with
retained FD/identity continuity through publication and binding. Join the complete
generic package-file closure and verify its small metadata contracts. A fresh
stat after losing verification continuity is insufficient to mark content
verified. Do not call a second full-payload verifier or introduce an unchecked
generic `already_verified` switch. A transfer needs its own local binding from
its one-time destination verification. Binding publication failures must not
produce an accepted local deployment record or overwrite an unrelated record.
The activation and target pin the actual binding; later startup retains/checks
those identities without rereading unchanged payloads.

## Stage profile and memory

Create the pure `deepseek_v41_pipeline_profile.py`:

```python
def derive_pipeline_stage_profile(*, plan: dict, spec: StageSpec,
        subset_receipt: dict, resident_pack_bytes: int, activation: dict,
        deployment: dict, mem_total_bytes: int, transport_bytes: int,
        scheduling: dict) -> dict: ...
def validate_pipeline_stage_profile(profile: dict) -> dict: ...
```

Use kind `deepseek-v41-native-pipeline-stage-profile`, schema 1, with the existing source architecture profile plus the execution profile. Join actual plan/package/subset identities, 20 domains, 3,840 expert blocks, 192 blocks per streaming layer, four banks and one active compute lane. Derive resident bytes and state/checkpoint terms from selected descriptors rather than the full-model 6,473,715,712-byte constant.

Retain four positions of 1,048,576, the existing 8-GiB OS floor and 8-GiB additional host reserve. Sum the actual resident-device-copy, stage prefill arrays/scratch, bank payloads, checkpoint bytes, local NCCL buffers, pipeline staging and registered transport buffers. Stage 0 and stage 1 have different histories and nonmodel allocations; they need separate budgets. Keep the existing declared per-node scratch contracts. C++ admission independently recomputes the same ledger.

For complete expert residency, require an admitted cache of 3,840 blocks plus the declared stream ring and reserves on every host. If that does not fit, retain the correct bounded cache and measure misses; do not shrink context or reserves to advertise residency.

The physical slot cap therefore permits `3,840 + 192` cache/stream slots while
the logical expert count remains 3,840. Do not change the logical inventory to
make an old physical-slot cap pass. Disk-backed Engram artifact lengths are
distinct from their actual bounded lookup/cache allocations; account for the
latter using the existing runtime policy.

## Pipeline transport and transaction protocol

Create CPU-only `pipeline_protocol.hpp/.cpp`, transport adapter `pipeline_link.hpp/.cpp`, and model-private `pipeline_session.hpp/.cpp` under `runtime/experiments/deepseek_v41/serve/`.

```cpp
struct PipelineKey {
  std::uint64_t transaction, generation, position;
  std::uint32_t slot, tp_rank;
};
struct BoundaryPart {
  PipelineKey key;
  std::uint32_t total_rows, row_offset, rows;
  std::span<const std::byte> hidden, pre_mix;
};
struct PipelineCompletion {
  PipelineKey key;
  std::uint64_t final_position;
  std::int64_t token;  // -1 for state-only work
  std::array<std::byte, 32> bank_digest;
};
```

Reuse `expert_transport` framing, authenticated deployment/connection identities, deadlines and fail-stop semantics. The admitted pipeline target digest domain-separates the new connection. Pipeline messages are model-private bodies of existing `execute/result` frames, with a pipeline schema/version and operation tag; they are not session commands masquerading as expert routes. Do not send pointers, arbitrary file paths or CUDA handles.

The fixed body descriptor carries `PipelineKey`, total rows, row offset, rows, operation and checkpoint count. Codec constants define exact field widths/order in big endian; tensor payloads are unchanged little-endian BF16/FP32. CPU codec fixtures freeze the bytes. Each transaction has monotonically increasing transport sequences; no reconnect/retry continues a partially executed transaction.

Operations are `SELECT`, `RESET`, `FORK`, `RESTORE`, `CHECKPOINT`, `DECODE`, `DRAW`, `PREFILL_BEGIN`, `BOUNDARY`, `PREFILL_END`, `HEALTH`, `CLOSE`. `DECODE` carries one boundary row and input token identity. `DRAW` carries the existing three `SamplingWords` plus the exact completed position and is legal only for the last successful decode. D/C call the unchanged `TokenSampler`; both A/B lanes receive and compare the resulting token through completion. Sampling failure aborts the transaction.

`PipelineLink` admits one outstanding transaction per lane and provides:

```cpp
void begin_prefill(PipelineKey, std::uint32_t rows,
                  std::span<const CheckpointTarget> checkpoints);
void send_boundary(const BoundaryPart&);
PipelineCompletion end_prefill(PipelineKey);
PipelineCompletion decode(const BoundaryPart&, std::int64_t token, bool want);
std::int64_t draw(PipelineKey, const tp2::SamplingWords&);
PipelineCompletion mutate(const PipelineMutation&);
MemoryGuard::Snapshot health();
const PipelineCompletion& last_completion() const;
void abort() noexcept;
```

`PipelineMutation` is a tagged struct for the first five operations, containing only target/source slot, exact checkpoint position/kind, full-reset flag and `PipelineKey`; irrelevant fields must be zero. Stage workers validate topology, bank generation, current position, capacity, opcode shape and exact payload extent before any state mutation.

Both D/C workers compare a bounded command descriptor with their TP peer before entering stage collectives. Operation, transaction, slot/generation, position, row counts and checkpoint digest must agree; local TP ranks must be complementary 0/1, not equal. Mismatch, timeout, authentication failure or peer loss poisons both stage groups and stops serving. The watchdog covers local TP and cross-stage links. Readiness requires all four package/profile/transport identities and bank inventories to agree.

## Bounded prefill boundary

The uncompressed boundary is **40,976 bytes/row**: hidden `4×5120×2`, followed separately by pre-mix `4×4`. Preserve byte order and shape; no wire quantization.

For one prefill transaction:

1. A/B receive the same existing request, bank, absolute position and checkpoint targets. Each begins the corresponding D/C transaction.
2. Stage 0 runs the original layer-major computation for layers 0–19, including all rows. Its prefill arrays retain the resulting hidden/pre-mix.
3. Each lane sends contiguous frames of **at most 256 rows**. The maximum tensor payload is 10,489,856 bytes/frame. Reuse one bounded pinned staging buffer and the transport's declared buffers; allocate them before readiness.
4. D/C fill their existing chunk arrays at exact offsets. Reject holes, overlaps, duplicate parts, changed totals, out-of-order offsets and early `PREFILL_END`.
5. After all parts arrive, D/C execute layers 20–39 with the original CED configuration and global layer numbers, capture identical requested checkpoint positions, advance to the same end position and acknowledge.
6. A/B exchange command completion; only then publish `prefilled/progress`.

A full 32,768-row boundary is 1,342,701,568 bytes per lane but is never allocated as an additional monolithic wire buffer. GPU copies must complete before reuse of a staging frame; all GPU/host/registered-memory bytes enter the budget. TCP is a correct fallback; the qualified deployment may select the existing RDMA peer transport through authenticated host/device closure. No GPUDirect claim is made.

Extend `PrefillConfig` with explicit execution range and boundary role while retaining `layers=40`, `first_decoder_layer=20` and global IDs. Normal full-model execution remains `[0,40)`. Add `begin_boundary_chunk`, `read_boundary_rows` and `write_boundary_rows` to the stage binding API; do not make a fake embedding for stage 1. The planner emits embedding only for stage 0/full-model, iterates only admitted stage layers and invokes boundary export/import at chunk edges. Stop stage-0 lookahead at layer 19.

The consumer also needs an execution entry driven by the admitted absolute
position, row count and checkpoint list. It receives no prompt-token span.
Preserve the full-model/producer token-count checks, but do not fabricate tokens
or add a token-history wire payload solely to satisfy the old driver signature.
Suppress request-start Engram prefetch as well as layer Engram/embedding work,
and do not construct the old rank-0 Engram service on the stage-1 consumer.

`make_prefill_state_binding(..., StageSpec)` validates exactly the stage's state inventory. `layout_v41` already classifies individual views; reuse it. Keep checkpoint indexing by global layer number, capture only present layers, and verify that every checkpoint-held region is captured before close. Preserve native resident bind-without-copy behavior. [Current whole-model binding](../../../runtime/experiments/deepseek_v41/serve/prefill_state_binding.hpp#L49), [checkpoint adapter](../../../runtime/experiments/deepseek_v41/serve/prefill_checkpoints.hpp#L19).

Stage activation consumes a read-only admitted projection containing its validated
activation path, original source identity and stage profile, backed by retained
admission snapshots. Keep the admission owner and the ordinary loader's bound
file owners through activation and runtime teardown; check retained identities
before registration and after loading. The original audited source layout and
the composed native plan layout remain distinct.

The four-bank runtime configuration uses the stage profile's actual
`runtime_state_bank` budget and only present lane scratch: top-k layers 2/8/14 in
stage 0, and top-k layers 20/24/28/32/36 plus candidate20 in stage 1. The generic
runtime must continue rejecting absent state IDs. Pipeline activation follows
its admitted scheduling policy rather than inheriting incompatible environment
defaults.

## Four logical banks and completion

Create `PipelineStates`, a decorator over local `v4st::SessionStates`, with the same method signatures used by `SessionReplica` and its service adapter. It forwards queries/hints to the local store and mirrors `select/reset/fork/restore/checkpoint` to the lane's stage-1 store. A mirrored mutator first validates/applies remotely, applies locally, then compares the resulting inventory; any intervening failure poisons the pipeline. Prefill's internal open/capture/close stays local to each stage and uses the identical transmitted checkpoint list.

`PipelineLink::last_completion()` retains the last authenticated completion for work or a mutation. Its bank digest canonically binds active slot, all four generation/position/capacity tuples, lost flags, and ordered checkpoint positions/kinds; it excludes physical buffer addresses and checkpoint payload bytes, which differ by stage. `PipelineStates` compares its local logical inventory to that digest before serving `best()`, `lost()` and snapshot decisions. There is one shared link state per lane, so a prefill/decode completion and a mirrored mutation cannot update different cached inventories. Readiness seeds the initial digest; failure invalidates it.

Use `SessionReplica<PipelineStates>` on A/B. Add opt-in `ReplicaHooks::require_command_completion{false}` and a fixed `session_command_complete` reply to the generic pair protocol. With it enabled, each transmitted mutating command waits for B's completion after both B and C finish; A already waits for D. Replies bind the command sequence, active slot, all four logical bank generation/position/capacity tuples, and drawn token. Passive `complete_bank()` calls with no outstanding command do not read an acknowledgment. Legacy TP2 behavior and wire shapes remain unchanged when the option is false.

Stage-local `ModelSession` may advance during an in-flight operation. The frontend-visible committed position advances only after both lane completions. A failure after any partial advance makes the whole pipeline unavailable; it does not claim successful rollback or preserve an unverified prefix. Graceful cancellation stops at a complete chunk/token boundary and preserves the jointly committed prefix. A hard failure discards in-memory histories on restart.

Health admission aggregates all four hosts: minimum available memory, OR of refuse/cancel flags. Extend the pair health hook with an optional aggregate sampler so B's reply includes C and A's local check includes D. The normal memory-guard thresholds and defaults remain unchanged.

## Release, frontend and recovery

Use new pipeline target/release kinds, not four entries passed to pair-only schemas:

- Target: schema 1, kind `mirage.v41.pipeline-target`; selected source/composition/layout and execution profile; ordered four-rank package/activation/profile/subset/local-binding pins; topology and performance/transport policy digests.
- Release: schema 1, kind `mirage.v41.native.pipeline-release`; four actual local runtime build receipts and stage-package identities; immutable ordered topology; target digest. A release without completed GPU evidence remains a candidate.
- Generation: schema 1, kind `mirage.v41.native.pipeline-generation`; four host launch/ownership records, two TP links, two pipeline links, fresh generation/connection nonces and one frontend endpoint.

Add an explicit pipeline provenance variant to C++ backend readiness and Rust parsing. Preserve every old two-rank schema. Do not duplicate two package hashes to fill four entries or truncate four to two. The frontend still owns four histories and the same API/model alias; its backend is one pipeline.

Pipeline readiness also carries its admitted performance policy. Before constructing the resident engine, validate the actual frontend scheduling and capacity settings against that policy; conflicting environment values or defaults must fail startup. The native stage and Rust scheduler keep their existing responsibilities. The retained target digest and the actual runtime release identity remain distinct, without a circular hash dependency.

New pipeline build/deploy/operator modules reuse existing guarded launch, PID/boot identity, RDMA closure and cleanup primitives. Each host has a closed `transport_links` map with exactly `tp` and `pipeline` records, each pinning its local/peer addresses, port, transport and HCA/GID when RDMA is selected. Shared library/device/memlock closure is verified once for the union of devices. NCCL's HCA selection comes only from `tp`; the pipeline peer verifies its own admitted link, not a second interpretation of NCCL environment variables. They do not copy the old operator script or disable target validation. Stop/recovery is all-four: release ownership only after verified process/container shutdown; a partial launch is torn down before retry with fresh nonces.

Keep the exact usable two-host binary/config/package recipe as rollback. Do not overwrite parent model artifacts, approvals or existing operator state. Before final switch, record actual four-host candidate identities, network choices, new-artifact verification, runtime tests and executable rollback. The user's current authorization covers the controlled transition; do not invent a new approval gate.

## Validation and deliverables

Deliver incrementally:

1. CPU: schema-2 projection, pure stage plans and subset inventory, with tiny generic payload fixtures and metadata-only native graph fixtures.
2. CPU: bounded codec, four-worker fake lifecycle, mirrored bank operations, failure injection and stage-aware prefill event traces.
3. GPU: same binary/flags and accepted source composition; compare layer-19 hidden/pre-mix bytes, final FP32 logits, greedy IDs and fixed-seed sampling against the retained full TP2 path. Cover decode positions around 127/128, compressor odd/even boundaries, layer-20 source behavior and a context exceeding sparse-index thresholds.
4. Four hosts: short, 16K and 64K prefill, cold/warm cache reuse, four interleaved histories, prefix fork/truncate/tool continuation and cancellation; process/transport failure, controlled restart and rollback.
5. Release: actual ready service with all four ranks contributing to each request, unchanged thinking/context, measured TTFT/decode/cache/memory and a supervised recovery record.

The first GPU gate requires byte equality for transported boundary and matched-mode logits/tokens; any mismatch stops promotion and is localized by layer. Do not replace this with answer-only smoke tests or relax tolerances silently. Cross-mode differences already present in the baseline must be reported separately.

Runtime tests and model-byte verification are separate. Once new subset/destination payloads pass their one-time verification, later code/config iterations run only affected runtime/admission checks. The final runtime regression may be broad because generic plan projection, session control and backend provenance all change; that does not authorize rescanning unchanged model weights.
