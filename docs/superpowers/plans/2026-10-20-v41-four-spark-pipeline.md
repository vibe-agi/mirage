# DeepSeek 1017 Four-Spark Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. The controller owns machine operations; this document does not authorize independent sub-agent deployment.

**Goal:** Serve one unchanged 1017+dedicated-patch model across four Sparks, with four logical 1M histories and measured prefill/decode/cache behavior.

**Architecture:** A/B execute layers 0–19 as TP2; D/C execute layers 20–39 as TP2. Reuse generic `ModelSession`, TP2 kernels/collectives, resident banks and sampler; add explicit stage plans, bounded activation transport, mirrored state operations and four-host admission. Keep one frontend on A.

**Tech Stack:** Python package tooling, C++20 runtime, CUDA sm_121a kernels, NCCL within each pair, authenticated `expert_transport` TCP/RDMA across stages, existing Rust API service, pytest and CMake/CTest.

**Spec:** [Four-Spark pipeline design](../specs/2026-10-20-v41-four-spark-pipeline-design.md). Read both files before implementation.

## Global constraints

- One model, not two replicas; global rank order A, B, D, C maps to `(stage,tp_rank)=(0,0),(0,1),(1,0),(1,1)`.
- `tensor_parallel_world=2` inside each stage; retain `kAdmittedTpWorld=2`.
- Cut only before layer 20; retain global layer IDs and all original within-layer operations.
- Preserve selected composition/source/patch identities, native MXFP4/FP8, attention Q/DQ and default thinking.
- Four logical histories, each 1,048,576 positions; one active compute lane; no speculation or joint decode in this delivery.
- Retain 8-GiB OS floor and 8-GiB additional host reserve. No context/reserve reduction to make a budget pass.
- New expert subset: 20 layers × 192 experts = 3,840 unchanged 18,800,640-byte blocks/rank.
- Stage 0 boundary: BF16 `[1,4,5120]` hidden plus FP32 `[1,4]` pre-mix; 40,976 bytes/row.
- Prefill boundary frames contain at most 256 rows. No additional full-32K wire allocation.
- Strict, separate pipeline graph/profile/target/release identity; no fake outputs, fake hashes or admission bypass.
- Verify newly materialized/transferred subset artifacts once; retain evidence for later builds. No complete old-model payload rescan.
- Root/controller handles host operations and preserves an executable two-host rollback. The user authorized proceeding while machines are unused.
- No commits are required during this planning handoff. During implementation, keep each task reviewable; the controller decides commit/integration boundaries.

No fundamental cross-cut model dependency was found. The first deliverable is correct new plumbing; a twofold speedup is not an acceptance criterion or promise.

## File ownership and seams

| Unit | Files | Responsibility |
| --- | --- | --- |
| Generic named outputs | `src/mirage/model_package.py`; `runtime/modules/model_runtime/model_package_plan.{hpp,cpp}`; `model_package_loader.cpp` | Strict schema-2 output projection into unchanged generic runtime |
| Pure stage graph | new `src/mirage/adapters/deepseek_v41_pipeline.py`; new `serve/pipeline_stage.hpp`; narrow liveness extraction in `deepseek_v41_plan.py` | Four permitted stage/rank contracts and exact subset graphs |
| Payload derivation | new `runtime/experiments/deepseek_v41/pipeline/package.py` | Verified parent-extent selection, immutable subset files and receipts |
| Budget/admission | new `deepseek_v41_pipeline_profile.py`; new `serve/pipeline_target.{hpp,cpp}` | Independent Python/C++ graph, byte, memory and composition joins |
| Wire/lifecycle | new `serve/pipeline_protocol.{hpp,cpp}`, `pipeline_link.{hpp,cpp}` | Bounded codec, transport, worker transaction states and failure handling |
| Stage prefill | `serve/prefill_{plan,driver,bindings,state_binding,checkpoints}.*`; `v41_session_state.hpp` | Global layer ranges, boundary arrays and exact subset state/checkpoints |
| Stage execution | new `serve/pipeline_session.{hpp,cpp}`, `pipeline_serving.{hpp,cpp}`; narrow `v41_serve.cpp` integration | Existing ModelSession and sampler wrapped as stage executor/bridge |
| Bank coordination | new `serve/pipeline_states.hpp`; `tp2_serving/session_replica.hpp`, `tp2_link.{hpp,cpp}` | Mirrored histories and opt-in all-four completion |
| Backend identity | `model_runtime/session_backend_service.*`; Rust `engine.rs`, `session_backend.rs`, `model_card.rs` | Explicit four-rank provenance with old schemas retained |
| Release/operations | new `pipeline/{build,deploy,operator}.py`; targeted shared helper extraction from `nvfp4/{build,deploy}.py` | Actual four-host runtime/transport closure, startup, teardown and rollback |

`serve/` means `runtime/experiments/deepseek_v41/serve/`; `model_runtime/` means `runtime/modules/model_runtime/`; `tp2_serving/` means `runtime/modules/tp2_serving/`; adapter filenames are under `src/mirage/adapters/`. All new public signatures below are contractual; private helpers may vary without changing them.

Use the existing Linux CPU build entry; it does not discover CUDA:

```bash
export MIRAGE_CPU_BUILD="${MIRAGE_CPU_BUILD:-build/four-spark-host}"
cmake -S runtime/host -B "$MIRAGE_CPU_BUILD" -DCMAKE_BUILD_TYPE=Release
```

Python commands run with the project's pytest-capable interpreter and `PYTHONPATH=src`. Do not modify the environment or source to hide a missing dependency. Add new CPU targets in `serve/CMakeLists.txt` or the owning module CMake file; those files are included by `runtime/host`.

## Task 1: Generic ordered named outputs

**Files:** modify generic named-output files in the table; add `tests/test_model_plan_v2.py`; extend `runtime/modules/model_runtime/tests/model_package_plan_test.cpp`.

**Consumes:** unchanged schema-1 plans and `PlanSpec::output_buffers`.

**Produces:** Python `validate_model_plan` accepts strict schema 1/2; C++ `project_model_plan(...) -> PlanSpec` dispatches 1/2; `project_model_plan_v1(...)` rejects schema 2. No `ModelSession` API change.

- [ ] Add Python tests using `_plan` from `test_model_package.py`. Convert only its output declaration:

```python
from test_model_package import _plan
from mirage.model_package import validate_model_plan

def test_v2_named_outputs_preserve_graph_accounting():
    old = _plan()
    new = {**old, "schema_version": 2, "outputs": [
        {"name": name, "buffer_id": value}
        for name, value in old["outputs"].items()
    ]}
    assert validate_model_plan(new) == validate_model_plan(old)
```

- [ ] Add rejection cases for duplicate names, duplicate buffers, empty outputs, extra row fields, input/scratch-as-output and a schema-2 list supplied as schema 1. Add C++ projection tests for the same cases and list-order preservation.
- [ ] Run the new Python test and `mirage_model_package_plan_test`; record the expected schema rejection before implementation.
- [ ] Implement a shared private output parser per language. Preserve strict schema-1 behavior; version 2 validates ordered `{name,buffer_id}` rows. Change only the loader's dispatch call:

```cpp
plan = project_model_plan(plan_json, resident, pool_keys,
                          static_cast<std::size_t>(sessions), positions);
```

- [ ] Run `PYTHONPATH=src python -m pytest tests/test_model_plan_v2.py tests/test_model_package.py -q`, build target `mirage_model_package_plan_test`, then run `ctest --test-dir "$MIRAGE_CPU_BUILD" --output-on-failure -R '^mirage_model_package_plan_test$'`.
- [ ] Review that no generic code interprets pipeline stage numbers or DeepSeek tensor names.

## Task 2: Pure stage contracts and exact graph extraction

**Files:** create `src/mirage/adapters/deepseek_v41_pipeline.py`, `serve/pipeline_stage.hpp`, `tests/test_deepseek_v41_pipeline_plan.py`; narrowly expose the existing liveness computation from `deepseek_v41_plan.py`.

**Consumes:** Task 1 schema 2; existing native TP2 plans, provider contract and graph-digest helper.

**Produces:**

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

C++ `StageSpec` has the same four `uint32_t` fields and `validate_stage_spec(StageSpec)`; it admits only stage 0 `[0,20)` or stage 1 `[20,40)`, TP rank 0/1.

- [ ] Import the existing metadata-only `native_plans` fixture from `test_deepseek_v41_native_promotion.py`, together with its `native_metadata` and `september_metadata` fixtures. These fixtures never pass public payload admission.

```python
from test_deepseek_v41_native_promotion import (
    native_plans, native_metadata, september_metadata,
)
from mirage.adapters.deepseek_v41_pipeline import derive_stage_plan, stage_spec

def test_cut_has_no_cross_stage_state(native_plans):
    first = derive_stage_plan(native_plans[0], spec=stage_spec(0, 0))
    last = derive_stage_plan(native_plans[0], spec=stage_spec(1, 0))
    assert [d["layer_id"] for d in first["routed_domains"]] == list(range(20))
    assert [d["layer_id"] for d in last["routed_domains"]] == list(range(20, 40))
    assert [o["name"] for o in first["outputs"]] == ["hidden", "pre_mix"]
    ids = {b["buffer_id"] for b in last["buffers"]}
    assert "state.layer.20.compressed_kv" in ids
    assert "state.layer.14.compressed_kv" not in ids
    assert "state.engram.token_cache" not in ids
```

- [ ] Run the new test and record missing module/API failure.
- [ ] Implement exact node/operand/state closure selection from the admitted native parent. Change the two cut buffers' storage/initialization, drop only the known first-node cross-cut dependency, rebuild liveness, and emit the new graph variant/digest. Provider contract retains the native TP2 fields, changes topology to `spmd-tp2-ep2-pp2-v1`, and adds only the execution profile plus the exact `pipeline` keys defined in the spec.
- [ ] Add tests asserting parent immutability; retained node kernels/operand descriptors unchanged; precise output shapes; 20 domains; rank0/rank1 ownership complementary; no stage-0 head; no stage-1 embedding/Engram; mutation of a cross-stage state dependency rejects. Preserve the full selected model identity rather than rewriting it to the base model.
- [ ] Test the four allowed C++ `StageSpec` rows and reject boolean/integer substitutions in Python, swapped ranges, stage 2 and TP rank 2.
- [ ] Run `PYTHONPATH=src python -m pytest tests/test_deepseek_v41_pipeline_plan.py tests/test_deepseek_v41_native_stage.py -q`. Stage plans are metadata deliverables, not deployable packages.

## Task 3: Verified immutable subset materialization

**Files:** create `runtime/experiments/deepseek_v41/pipeline/__init__.py`, `pipeline/package.py`, `tests/test_deepseek_v41_pipeline_package.py`.

**Consumes:** Task 2 `StageSpec` and stage plans; existing accepted patched parent indices and receipts.

**Produces:** the three package APIs in the spec and schema-1 `mirage.v41.pipeline-subset-receipt`. Add internal `copy_verified_extent(source_fd, destination_fd, *, source_offset, length, expected_sha256) -> str`, which copies bounded chunks and compares the inherited extent hash.

- [ ] Write the tiny extent-copy test before production orchestration:

```python
import hashlib
from runtime.experiments.deepseek_v41.pipeline.package import copy_verified_extent

def test_subset_copies_only_selected_parent_bytes(tmp_path):
    payload = bytes(range(64))
    source, target = tmp_path / "parent.bin", tmp_path / "subset.bin"
    source.write_bytes(b"prefix" + payload + b"suffix")
    with source.open("rb") as src, target.open("wb") as dst:
        got = copy_verified_extent(src.fileno(), dst.fileno(),
            source_offset=6, length=64,
            expected_sha256=hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload
    assert got == hashlib.sha256(payload).hexdigest()
```

- [ ] Run this test and record its missing implementation failure.
- [ ] Implement the bounded copier, FD identity checks, exact-write loop and expected-hash comparison. The public operation writes to a unique temporary directory, fsyncs files/directories, validates the changed destination once, and atomically publishes without overwrite. Failure removes only artifacts it created.
- [ ] Implement `plan_stage_subset` as metadata-only: verify parent authority/receipt joins, select referenced resident views and exact global expert coordinates, and describe output extents without reading model payloads. Distinguish authenticated historical payload authority from the known discrepant current runtime binding. Missing authenticated expected extent hashes block publication; new subset verification cannot legitimize self-authored parent metadata.
- [ ] Implement materialization from the accepted already-patched parent bytes. Copy inherited source/overlay evidence under clearly named parent-evidence records; produce fresh destination root/plan/receipt identities. Do not invoke the original model compiler or patch application.
- [ ] Add tiny real-file tests for wrong expected bytes, source replacement during copy, truncated source, foreign destination collision, missing/duplicate extent and cleanup after failed publication. Production inventory tests are metadata-only and assert exactly 3,840 expert coordinates, correct patch-layer subsets and unchanged layout digest.
- [ ] Instrument source reads in tests: only selected extents may be read, once during copying; release planning must not read payloads. Never give a tiny fixture a production acceptance receipt.
- [ ] Run `PYTHONPATH=src python -m pytest tests/test_deepseek_v41_pipeline_package.py tests/test_deepseek_v41_native_overlay.py -q`.

## Task 4: Stage budget and C++ admission

**Files:** create `deepseek_v41_pipeline_profile.py`, `serve/pipeline_target.{hpp,cpp}`, `tests/test_deepseek_v41_pipeline_profile.py`, `serve/tests/pipeline_target_test.cpp`; update owning CMake files and narrow shared budget/attention-selection helpers. Add the same-pass local-binding handoff to `pipeline/package.py` and its covering tests.

**Consumes:** Tasks 2–3; existing Rule H derivation, composition/source validation and native attention selector.

**Produces:** pure profile functions from the spec; C++ `PipelineTarget`, `AdmittedPipelineRank`, `read_pipeline_target(path)` and `admit_pipeline_rank(target, global_rank, activation_path) -> AdmittedPipelineRank`. A successful result owns retained identities/FD checks needed through activation.

- [ ] Build arithmetic fixtures from Task 2 stage plans. Derive resident bytes from selected views/pack extents; use actual stage-state descriptors. Assert four 1M banks, 20 domains, 3,840 blocks, 192 stream slots and both 8-GiB reserves.
- [ ] Add optional external `binding_output` to materialization/transfer verification without changing the portable receipt. Build the existing local-binding schema from the same payload verification pass and complete metadata closure; retain verified FD identities through publication. Cover no additional payload reads, legitimate publication identity continuity, and intervening replacement/modification rejection with tiny generic packages. Do not fabricate native payload acceptance.
- [ ] Pin that local binding in the target/activation and consume it in C++ admission. Physical `maximum_slots` may include 3,840 cache slots plus 192 stream slots; logical expert count remains 3,840. Reuse source-architecture attention selection after strict target validation without constructing a fake pair-shaped manifest.
- [ ] Add mutation tests that recompute document digests after changing stage, TP rank, parent composition, patch subset, resident bytes, bank capacity, transport reserve or one expert coordinate; admission must still reject.
- [ ] Run the Python suite and new `mirage_deepseek_v41_pipeline_target_test` before implementation; expected failures are missing profile/admission APIs.
- [ ] Implement the new profile kind and independent C++ ledger. Reuse block geometry and existing 1017 arithmetic selector. Validate actual retained subset/parent joins and current file identities before plugin registration.

```cpp
auto admitted = admit_pipeline_rank(target, global_rank, activation_path);
require(admitted.spec.tp_rank < 2 &&
        admitted.spec.layer_end - admitted.spec.layer_begin == 20,
        "pipeline stage geometry differs");
activation.tensor_parallel_world = 2;
activation.tensor_parallel_rank = admitted.spec.tp_rank;
activation.attention_profile = V41AttentionProfile::flash_1017_v1;
```

- [ ] Add a budget boundary case: exact minimum memory passes, one byte less rejects without changing capacities/reserves. Test unequal host MemTotal observations and no hardcoded full-model resident byte count.
- [ ] Run `PYTHONPATH=src python -m pytest tests/test_deepseek_v41_pipeline_profile.py tests/test_deepseek_v41_native_promotion.py -q`; build/run only `mirage_deepseek_v41_pipeline_target_test` and existing target-manifest tests.

## Task 5: Bounded pipeline codec, transport and worker state machine

**Files:** create `serve/pipeline_protocol.{hpp,cpp}`, `pipeline_link.{hpp,cpp}`, `serve/tests/pipeline_protocol_test.cpp`, `pipeline_link_test.cpp`; update `serve/CMakeLists.txt`.

**Consumes:** Task 4 target/topology/identity; existing `expert_transport` frame codec, `PeerConnection` and `RdmaPeer`.

**Produces:** `PipelineKey`, `BoundaryPart`, `PipelineCompletion`, `PipelineMutation` and `PipelineLink` APIs specified in the design. Add CPU pure `WorkerTransaction` with states `idle`, `receiving_prefill`, `executing`, `failed`, `closed`.

- [ ] Freeze a 96-byte descriptor encoding: u32 version/op/tp_rank/slot; u64 transaction/generation/position; u32 total_rows/row_offset/rows/checkpoint_count; 32-byte contract digest; zero u64 reserved. Integers are big endian. Tensor bytes are untouched little-endian. `DECODE` body additionally carries i64 token plus u32 want and zero u32 padding before its tensors.
- [ ] Write codec tests that round-trip arbitrary BF16/FP32 bit patterns, including signed zero, without numerical conversion. Assert exact encoded lengths and reject unknown op, nonzero reserved fields, oversized counts, overflow and malformed body extent.
- [ ] Write the pure transaction tests before transport:

```cpp
WorkerTransaction tx;
const PipelineKey key{1, 7, 128, 2, 0};
tx.begin_prefill(key, 257, {});
tx.accept_boundary(key, 0, 256);
expect_rejection([&] { tx.accept_boundary(key, 0, 1); });
expect_rejection([&] { tx.end_prefill(key); });
```

`expect_rejection` in this test is a local helper that catches `std::exception` and fails if no exception occurs. A rejected mutating frame transitions the transaction to `failed`; use fresh transaction objects for independent success/failure cases.

- [ ] Run new targets to confirm missing implementation failures.
- [ ] Implement fixed buffers and exact bounds: descriptor 96 bytes; frame tensor capacity `256*40976`; one pinned caller body buffer; for RDMA, include `registered_bytes()` for both transport buffers. Test no per-frame allocation after construction.
- [ ] Implement socketpair/fake-peer tests for partial reads, wrong target/nonce/sequence, stale bank generation, wrong position, 257-row transfer as 256+1, cancellation and disconnect. No partial retry/reconnect. `HEALTH` and `DRAW` are invalid during an incomplete prefill.
- [ ] Add `PipelineLink::health`, `last_completion() const -> const PipelineCompletion&`, and shutdown/abort deadlines. Verify all success replies match operation/key and payload bounds before consuming any tensor/result. Retain one shared last-completion state per lane and invalidate it on any failure.
- [ ] Build/run `mirage_deepseek_v41_pipeline_protocol_test` and `mirage_deepseek_v41_pipeline_link_test`. Hardware RDMA qualification is deferred to Task 11; CPU tests use the same codec.

## Task 6: Stage-aware prefill planner and state binding

**Files:** modify `serve/prefill_plan.{hpp,cpp}`, `prefill_driver.{hpp,cpp}`, `prefill_state_binding.hpp`, `prefill_checkpoints.hpp`; extend existing prefill/state tests and the joint-driver fake ports; add `serve/tests/pipeline_prefill_test.cpp` and its owning CMake target. In `prefill_bindings.cpp`, add only explicit rejection overrides for the new boundary methods on the existing full-model adapter; stage-aware adapter construction remains Task 7.

**Consumes:** Task 2 `StageSpec`; existing `ModelPort`, `SessionCheckpoints` and `layout_v41`.

**Produces:** `PrefillConfig::layer_begin{0}`, `layer_end{40}`, and boundary role `full_model`, `producer`, `consumer`; stage-aware overload `make_prefill_state_binding(views, max_positions, StageSpec)`. Keep `layers=40` and global IDs.

- [ ] Add event-trace fixtures for `[0,20)` and `[20,40)`. Assert stage 0 embeds and has Engram1/14; stage 1 never embeds/Engrams, begins at 20, keeps CED's first decoder at 20 and ends at 39.

```cpp
PrefillConfig first;
first.layer_begin = 0; first.layer_end = 20;
first.boundary_role = BoundaryRole::producer;
PrefillConfig last = first;
last.layer_begin = 20; last.layer_end = 40;
last.boundary_role = BoundaryRole::consumer;
```

- [ ] Run the new fixture before adding these fields; record failure.
- [ ] Add an explicit consumer execution path from admitted absolute position/row count/checkpoints. It must accept no fabricated token span and preserve existing full-model/producer token-count validation.
- [ ] Extend the planner to emit `boundary_import`/`boundary_export` at chunk edges, omit embedding on consumer, iterate only selected layers, and stop prefetch/lookahead at `layer_end`. Preserve global CED cone calculations against layer 39.
- [ ] Assert consumer traces omit request-start `engram_prefetch` too. Carry the stage-1 construction constraint into Task 7: it must omit the old rank-0 Engram service.
- [ ] Add model-port operations with explicit row ranges:

```cpp
virtual void begin_boundary_chunk(RowInterval rows) = 0;
virtual void read_boundary_rows(RowInterval rows,
    std::span<std::byte> hidden, std::span<std::byte> pre_mix) = 0;
virtual void write_boundary_rows(RowInterval rows,
    std::span<const std::byte> hidden, std::span<const std::byte> pre_mix) = 0;
```

Full-model adapters reject boundary operations; pipeline adapters implement them in Task 7. Existing fake ports implement explicit reject methods so missing boundary work cannot pass silently.

- [ ] Change subset state binding to require exactly each stage's window/source/tail/top-k/candidate/token-cache inventory. The stage-1 Engram token cache is absent, not fabricated. Keep `layout_v41` classification and global layer indexing. `SessionCheckpoints` accepts present-layer coverage and rejects missing capture before close.
- [ ] Test odd/even compressor boundaries, 127/128 windows, checkpoint positions inside a chunk, four bank binds, missing source20/candidate state, foreign source14 in stage1 and bind-without-history-copy.
- [ ] Build/run new `mirage_deepseek_v41_pipeline_prefill_test`, existing prefill plan/driver tests, resident binding and session-state tests. Old full-model event traces must remain unchanged.

## Task 7: Native stage executor and boundary copies

**Files:** create `serve/pipeline_session.{hpp,cpp}`, `pipeline_serving.{hpp,cpp}`, and `serve/pipeline_gate.cpp` with the initial stage-ports mode; update `prefill_bindings.{hpp,cpp}`, narrow activation glue in `v41_serve.cpp`, and stage-bounded lookahead in `runtime/backends/deepseek_v41_ffn/src/plugin.cpp`; add CUDA pipeline gate and focused CPU execution test targets. Extend `pipeline_target.{hpp,cpp}` and its covering tests only for the retained, admitted activation/source/profile projection described below.

**Consumes:** Tasks 1–6; existing native plugins, `ModelSession`, `TokenSampler`, `OwnerStore` and `PrefillSession`.

**Produces:** `PipelineStageSession`, `PipelineBridge`, and an activation resource seam:

```cpp
struct PipelineRankResources {
  StageSpec spec;
  model::ModelRuntime& runtime;
  PackageRuntime& expert_pool;
  native::ActivationInput& activation;
  std::filesystem::path activation_manifest;
  CollectiveHooks collectives;
  std::shared_ptr<void> owner;  // keeps activated rank/context alive
};
PipelineRankResources activate_pipeline_rank(
    const AdmittedPipelineRank&, const CollectiveHooks&);
```

The two-argument activation entry obtains its canonical activation path, original
source identity and validated stage profile through a read-only projection backed
by the admitted rank's retained snapshot. These inputs must originate in
`admit_pipeline_rank`; a second unrelated caller path or mutable unverified facts
must not redirect activation. Preserve retained checks before registration and
after the ordinary loader, and retain that owner through runtime teardown. The
original source layout is the source-lock audit layout, distinct from the
composed native plan layout.

Build the stage's `ConversationStateConfig` from its admitted profile: four banks,
the actual `runtime_state_bank` budget, and only selected lane-state IDs. Stage 0
uses top-k sources 2/8/14; stage 1 uses 20/24/28/32/36 plus candidate20. Do not call
the old full-model `resident_config` unchanged, fabricate a sibling budget file,
or relax the generic runtime's missing-state rejection. Apply the admitted
scheduling policy explicitly; environment defaults must not enable unadmitted
lookahead or adaptive prefill.

`PipelineStageSession` owns one ordinary ModelSession, local SessionStates, prefill binding and stage-1 sampler. `PipelineBridge` exposes:

```cpp
std::int64_t step(std::int64_t token, bool want);
std::int64_t draw(const tp2::SamplingWords&, std::uint64_t position);
PrefillResult prefill(std::span<const std::int64_t> tokens,
                     std::span<const CheckpointTarget> checkpoints);
tp2::ReplicaStateSnapshot snapshot(std::size_t slot) const;
MemoryGuard::Snapshot remote_health();
void abort() noexcept;
```

The producer bridge owns/references a `PipelineLink` and the producer `PipelineStageSession`; the consumer worker owns the other stage session. Bridge return values are published only after authenticated remote completion.

- [ ] Add a GPU gate mode `--case stage-ports` that activates a stage, verifies named inputs/outputs, and rejects wrong stage descriptors before allocation. Tests are newly built candidates, not modifications of accepted model bytes.
- [ ] Factor only the required activation seam from `v41_serve.cpp`: plugin registration follows `AdmittedPipelineRank`; `OwnerStore` remains local EP2 with 192 experts/layer. Its supplied domains may contain exactly the selected 20 layers. No alternate unvalidated activation path is added.
- [ ] Implement scalar boundary flow using existing `ModelSession`:

```cpp
// Producer: token upload -> full local stage run -> exact boundary copy.
local_session.run(1);
// Consumer: copy both named boundary inputs, synchronize, then run.
remote_session.run(1);
```

The bridge obtains buffers by validated ordinal contract; stage 0 does not call `run_state_only()` and does not fabricate head outputs. Consumer greedy comes from its real output 2. `DRAW` invokes the unchanged sampler over output 1 with original SamplingWords/absolute position.

- [ ] Implement stage-aware `V41Model` construction: bind only present layers, create embedding/token map only for producer and span head only for consumer. Boundary row copies use existing HC/pre-mix arrays, preallocated pinned frames and explicit stream completion before reuse.
- [ ] Implement full prefill BEGIN → stage0 layers → 256-row copies → stage1 layers → END. Do not route 32K prefill through the historical 16-token expert RPC or scalar fallback.
- [ ] Bound lookahead registration/prediction to actual routed domains and present router views. Preserve each retained layer's arithmetic, shared split and attention profile.
- [ ] Build the new stage-ports GPU gate. CPU fake execution must prove both stage ModelSession calls occur in order and no token/position is returned before the consumer completes. Actual GPU activation is scheduled in Task 11 after production subset materialization; metadata fixtures cannot substitute for it.

## Task 8: Mirrored bank operations and all-four completion

**Files:** create `serve/pipeline_states.hpp`, `serve/tests/pipeline_states_test.cpp`; modify `tp2_serving/session_replica.hpp`, `tp2_link.{hpp,cpp}`, their tests, and `pipeline_serving.cpp`.

**Consumes:** local `SessionStates`; Task 5 transport; Task 7 bridge.

**Produces:** `PipelineStates` with the same public signatures required by `SessionReplica`/service; optional `ReplicaHooks::require_command_completion{false}` and aggregate `memory_snapshot` callback; fixed `session_command_complete` reply.

- [ ] Write a CPU fake four-worker test: two local and two remote banks, four slots each, same generation/position/capacity. Drive select, reset, checkpoint, restore and fork through the decorator, then compare all snapshots and checkpoint inventories.
- [ ] Add tests for a remote operation failing after a local advance: no success/progress event, all four poisoned, no next operation accepted. Add cancellation at a complete chunk boundary preserving the last committed prefix.
- [ ] Run the new test before implementation.
- [ ] Implement mirrored mutators: remote validation/application, local application, then inventory comparison; any failure poisons all four. `best`, `lost`, `capacity`, `wanted`, `next_boundary`, checkpoint limits and hints preserve existing policy. Compare local logical inventory to `PipelineLink::last_completion().bank_digest`; the digest includes active slot, all four bank tuples/lost flags and ordered checkpoint positions/kinds, excluding stage-specific physical bytes. Prefill/decode and state operations share this link state.
- [ ] Add opt-in pair completion: leader remembers only actually transmitted commands; follower replies after its local+remote work. Bind reply to command sequence, active slot, four bank tuples and drawn token. Passive `complete_bank()` calls consume no reply. Retain old behavior with the flag false.

```cpp
tp2::ReplicaHooks hooks = pipeline_hooks(bridge);
hooks.require_command_completion = true;
hooks.memory_snapshot = [&] {
  return merge_memory(local_guard.sample(), bridge.remote_health());
};
tp2::SessionReplica<PipelineStates> replica(states, pair_link, std::move(hooks));
```

`pipeline_hooks(PipelineBridge&) -> ReplicaHooks` and `merge_memory(Snapshot,Snapshot)->Snapshot` are implemented here; merge uses minimum availability and OR of refuse/cancel flags. `PipelineBridge::remote_health()` delegates to its link.

- [ ] Exercise follower missing ACK, stale ACK, DRAW disagreement, duplicate ACK, close with outstanding work and passive health/negotiation calls. Test B's aggregate includes C; A's includes D.
- [ ] Build/run new `mirage_deepseek_v41_pipeline_states_test` and existing `mirage_tp2_serving_test`, memory/joint protocol tests. Protocol changes must not alter legacy byte fixtures.

## Task 9: Four-rank provenance and one frontend backend

**Files:** modify `model_runtime/session_backend_service.{hpp,cpp}`, `model_runtime/cursor_backend_service.cpp`, `runtime/services/deepseek_v41_agent/src/{engine,session_backend,model_card,main,serving_config}.rs`; integrate `pipeline_serving.cpp` and the native CLI in `v41_serve.cpp`; narrowly extend `tp2_link.{hpp,cpp}` and its tests for consumer agreement, plus `spmd_collective.hpp`, `rdma_peer.{hpp,cpp}`, `pipeline_link.{hpp,cpp}` and native CMake for transport selection, observed identity and idle waiting; add C++/Rust provenance and frontend-policy fixtures. Narrow call-site updates required by the typed provenance variant, including `v4_service.rs`, belong to this task.

**Consumes:** Task 4 pipeline target; Task 8 four-bank backend.

**Produces:** explicit `mirage.v41.pipeline-target` readiness provenance carrying all four package/activation/profile/subset identities and topology/execution-profile digest. Existing pair variants remain exact.

- [ ] Add round-trip tests for the new four-rank variant and rejection of two/three/five entries, duplicate ranks, A/B/C/D ordering substituted for A/B/D/C, wrong execution profile and mixed composition.
- [ ] Run C++ session-backend and Rust focused provenance tests; record expected rejection before implementation.
- [ ] Add an explicit enum/tagged variant rather than weakening fixed arrays into an unchecked vector. The existing API still reports four 1M logical histories, same served alias and thinking/sampling capabilities.

```rust
enum TargetProvenance {
    Pair(PairTargetProvenance),
    Pipeline(PipelineTargetProvenance),
}
```

`PairTargetProvenance` retains the existing fields/validation. `PipelineTargetProvenance` has the new strict kind/schema, selected composition/source/layout/execution profile, four ordered rank records and topology/release digest; custom serialization preserves old JSON exactly and emits the new kind for the new variant. Mirror this distinction in C++ backend readiness.
- [ ] Wire `ACTIVATION --serve-session --pipeline-target <path> --global-rank <0..3> --pipeline-release-build-id <sha256> --pipeline-auth <key-file> <operator-nonce-hex>` in the existing native entry. The closed target contains artifact pins, not paths; `admit_pipeline_rank` must bind the explicit activation path. Read the key through the existing private-key file mechanism; never put secret bytes in arguments or logs. Task 10 supplies the actual runtime release identity and a fresh operator nonce, and binds the executed bytes through its guard. Derive distinct connection identities from an explicit domain, target digest, release identity, link role and ordered global endpoint pair. Stage0 TP0 owns stdio/API; other ranks run authenticated workers. Reject pipeline environment/config disagreement and any joint/speculation enablement.
- [ ] Use the existing stage-1 TP `SessionLink` for an authenticated, bounded descriptor agreement request/reply. Use `worker_commands_agree` so complementary TP-rank fields remain valid; do not compare the 128-byte descriptors with raw equality. Preserve the generic command-completion reader and legacy frame layouts. Its existing control port is the TP base port plus one, which Task 10 must reserve and validate. Pure authenticated HEALTH is lane-local: A may query D before asking B for B+C, so HEALTH cannot wait for the other consumer. State/model operations, prefill BEGIN/frames/END and CLOSE still require real agreement before work. Test unilateral health and paired operation ordering.
- [ ] Select declared TCP/RDMA links independently using the existing peer adapters and `SpmdCollective`; an RDMA-disabled build rejects RDMA. Compare actual transport-owned registered bytes with the admitted total. For RDMA, query established QP attributes read-only and check actual HCA/GID; verify physical QP and CM ports agree without inventing a physical-port field in the closed target. NCCL data selection follows the TP policy. Keep RDMA operations, completion polling and close on their owning thread; other threads may signal cancellation. Task 10 supervises all four processes, including idle producer RDMA peer loss that is observed at the next command rather than by an unsupported asynchronous query.
- [ ] Wait for a new top-level command separately from its active operation deadline. TCP starts the bounded frame receive after first readability; RDMA waits on its existing receive completion with idle-only backoff, then uses bounded authentication/copy. Do not add a frame buffer or registration, allow permanent idle spin, or make active prefill frames unbounded. Test healthy idle longer than the operation bound, a partial frame timeout and bounded prefill continuation. Complete stage-0 command CLOSE, then pipeline shutdown, then TP collective finish in an order that cannot deadlock across stages.
- [ ] Reuse the existing frontend/backend protocol and scheduler. `pipeline_serving.cpp` routes step/draw/prefill/state requests to the single pipeline backend; it does not instantiate a second frontend service.
- [ ] Carry the admitted performance policy with the pipeline readiness identity and enforce it before creating the resident engine. The initial policy is fixed prefill, quantum 16,384, duty 75%, one active compute lane, four 1,048,576-position histories, and no joint/speculative decoding. `CursorModeConfig::validate_backend` already runs before engine creation; compare the actual parsed frontend settings there, rejecting conflicting defaults/environment rather than silently running a different policy. Preserve legacy pair behavior and the existing request `max_active` semantics: one serialized compute lane does not reduce the four negotiated resident slots to one request slot. Native overlap/lookahead policy remains enforced by Task 7; do not add a second native scheduler.
- [ ] Share typed provenance serialization between session and cursor readiness so both protocols report the same four-rank identity. Keep the retained pipeline target digest distinct from the runtime release identity supplied by Task 10's actual release; do not fabricate a release hash or introduce a cyclic digest into Task 4's closed target.
- [ ] Task 10 writes the exact frontend expected-provenance projection from the closed target plus actual release and points `MIRAGE_TARGET_MANIFEST` at it; native `--pipeline-target` still names the closed target. A matching inherited projection is accepted after strict equality checks, while a conflicting projection is rejected. Do not trust a backend advertisement to manufacture the expected identity.
- [ ] Run focused Rust tests with `cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml provenance` and C++ session/cursor backend service tests. Add a CPU fake backend API test for cache continuation and tool-message continuation with four logical slots.

## Task 10: Receipt-bound build, release and guarded four-host operator

**Files:** create `pipeline/{build,deploy,operator}.py`; add `tests/test_deepseek_v41_pipeline_{release,deploy,operator}.py`; narrowly share guard/host-closure utilities with existing native tooling.

**Consumes:** four subset acceptances, actual local runtime build receipts, pipeline target, explicit host/NIC/address configuration.

**Produces:**

```python
def build_pipeline_release(config: dict, output: Path) -> dict: ...
def validate_pipeline_transport(value: dict) -> dict: ...
def finalize_pipeline_generation(draft: dict, output: Path) -> dict: ...
def start_pipeline_generation(generation: dict) -> dict: ...
def stop_pipeline_generation(ownership: dict) -> dict: ...
```

The first function lives in `pipeline/build.py`; the remaining functions live in `pipeline/deploy.py`. `pipeline/operator.py:main()` supplies recovery around these public functions, with existing lease/guard primitives.

- [ ] Write tiny real-file closure fixtures and fake host executors. Test four ordered distinct hosts, two TP pairs, two cross-stage links, all required receipts and the strict new target/release/generation kinds.
- [ ] Add read-count assertions: runtime release and generation finalization may read small accepted metadata/runtime artifacts; they must not open expert or resident model packs when unchanged-artifact evidence is valid.
- [ ] Run the new tests before implementation.
- [ ] Implement immutable four-rank release assembly and local path/memory finalization, preserving fresh current-generation identities and historical parent evidence. `validate_pipeline_transport` requires exactly `tp` and `pipeline` link records with endpoint/transport/HCA/GID pins, plus the shared library/device/memlock closure. Verify the device union once; select NCCL from the `tp` link and the boundary peer from `pipeline`. Reject an unlisted NIC, swapped link role or runtime-observed mismatch.
- [ ] Implement guarded startup in dependency order: stage1 workers ready for boundary connections, stage0 ranks, then frontend readiness after all-four identity/bank/memory agreement. Any failure tears down all newly owned processes/containers and records stop evidence.
- [ ] Test device drift before create intent, one host refusing admission, process exit during startup, cleanup failure, stale boot/PID identity and supervisor restart. Recovered generation uses new nonces and same model/source/performance pins.
- [ ] Test rollback descriptor execution against the preserved two-host recipe. Tests must assert the old parent files and approvals are never mutated.
- [ ] Run `PYTHONPATH=src python -m pytest tests/test_deepseek_v41_pipeline_release.py tests/test_deepseek_v41_pipeline_deploy.py tests/test_deepseek_v41_pipeline_operator.py -q`.

## Task 11: Numerical and memory qualification before four-host serving

**Files:** extend Task 7's `serve/pipeline_gate.cpp` with numerical capture cases; create `runtime/experiments/deepseek_v41/pipeline/compare_gate.py` and `tests/test_deepseek_v41_pipeline_compare.py`; extend build manifests to include the real gate binary.

**Consumes:** Tasks 1–10 candidates; retained full TP2 baseline and new subset receipts. Controller supplies host paths/config through runtime configuration, not tracked constants.

**Produces:** component gate evidence bound to source/build/runtime flags, selected composition, all four package identities, test case inputs and observed GPU memory.

- [ ] Implement comparator unit tests with small byte fixtures. Require exact boundary bytes, matched-mode FP32 logits, greedy and fixed-seed sampled tokens. It must reject missing outputs, mismatched model/build/case pins and a one-bit payload difference.

```python
def require_equal_bytes(expected: bytes, actual: bytes, label: str) -> None:
    if expected != actual:
        raise ValueError(f"{label} differs")
```

The production comparator also checks metadata identities before using this primitive; it never treats answer text alone as numerical equivalence.

- [ ] Controller runs `plan_stage_subset` for all four stage/rank coordinates using retained authenticated parent payload authority. Review exact source/destination extents, new bytes and available disk before any materialization. A parent runtime-binding discrepancy is recorded, never relabeled as current acceptance.
- [ ] Materialize the four production subset packages through Task 3's public API, verify each new artifact once, and transfer/verify needed new destinations once. Derive real host budgets/profiles and candidate target through Task 4/10. Preserve these immutable artifacts and receipts for every later runtime iteration.
- [ ] Build the actual CUDA candidate once from the reviewed source closure and execute `--case stage-ports` against the admitted real subsets. Keep accepted payloads and subset receipts unchanged across runtime rebuilds.
- [ ] Controller runs baseline and split graph with matched flags: decode positions around 127/128, odd/even compressor groups, a context above sparse-index thresholds, stage-19 boundary, layer-20 outputs and final logits. Capture the boundary through a diagnostic-only output/export path, not changed model math.
- [ ] Controller runs prefill sizes spanning 1, 2, 255, 256, 257, 4096 and the selected quantum; include checkpoint cuts. Compare full TP2 and pipeline in the same mode. Any mismatch blocks promotion and is localized to the first divergent stage/layer; do not silently loosen tolerance.
- [ ] Observe activation/ready/long-context memory on each host and compare every declared term, transport registration and resident copy. Admit 3,840 cached experts only if it fits the unchanged reserves. Record actual expert slots/misses.
- [ ] Because this implementation changes generic plan loading, session control and backend identity, run one complete Linux CPU runtime regression before release, plus the focused Python pipeline suites and Rust backend/protocol suite. This broad runtime check is justified by those three changed boundaries; it does not entail an old-weight hash scan.

```bash
cmake --build "$MIRAGE_CPU_BUILD" -j
ctest --test-dir "$MIRAGE_CPU_BUILD" --output-on-failure
PYTHONPATH=src python -m pytest tests/test_deepseek_v41_pipeline_*.py tests/test_model_plan_v2.py -q
```

- [ ] Preserve full passing/failing evidence and exact candidate identities. Do not publish a ready production label from component tests alone.

## Task 12: Four-host qualification, supervised service and closeout

**Files:** operational configuration generated outside tracked secrets; create `docs/reports/2026-10-20-v41-four-spark-pipeline-status.md` after real results exist. Controller owns every machine action.

**Consumes:** passing Task 11 candidate, verified physical topology, runtime/transport closure, and exact two-host rollback.

**Produces:** actual one-model four-host service, recoverable operator configuration, numerical/performance evidence and honest status.

- [ ] Record actual preserved rollback commands/config and ensure old processes released ownership before starting the four-host candidate. User authorization already covers the controlled transition.
- [ ] Reuse Task 11's destination subset transfer receipts and check unchanged-file evidence. If it fails, verify only the affected artifact/destination and record why; do not restart the entire parent model audit or repeat already valid destination scans.
- [ ] Start through the new formal operator. Check all four target/package/profile identities, TP ranks, stage ranges, native arithmetic profile, four 1M banks and unchanged default thinking. Log per-stage counters proving every completed request traversed both stages.
- [ ] Run fixed short/16K/64K cold/warm workloads and interleaved four-history continuation; report TTFT, first visible text, prefill time, sustained decode, expert faults/bytes, prefix reuse and peak memory separately. Use identical inputs, sampling and output budgets versus the retained baseline.
- [ ] Run real API/tool continuation and an isolated Claude Code request with existing credentials supplied through the established secret mechanism. Never put credential values in logs or tracked files.
- [ ] Perform controlled cancellation, one worker failure, full recovery and graceful restart. Confirm no partial committed prefix is advertised; confirm fresh connection nonces and released ownership on all four hosts. Restore rollback immediately on readiness or numerical failure.
- [ ] Write the status report with actual release/commit IDs, machine mapping, completed gates, remaining limitations and measurements. Distinguish deployment success from performance gains; if decode is slower, report it and retain that evidence.
- [ ] Complete only when the endpoint serves the correct model using all four hosts and recovery is demonstrated. A CPU-only port, decode-only bridge, prepared release or two replicas is not the final deliverable.

## Self-review before execution

- Named schema-2 outputs remove the fake-head temptation while preserving generic runtime reuse.
- Layer-20 cut, exact patch halves and per-layer TP2 sums are represented in Tasks 2–4 and GPU gates.
- Prefill, four resident histories, sampling, health, cancellation and completion all have explicit owning tasks.
- Runtime/release provenance reports four actual ranks and keeps old pair schemas strict.
- Every new artifact is validated under its real identity; unchanged parent payload evidence is reused.
- No stage-overlap optimization, TP4 port, precision change, replica router or context reduction is hidden in this plan.
