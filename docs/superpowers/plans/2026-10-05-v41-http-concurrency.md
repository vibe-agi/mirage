# V4.1 HTTP Cursor Concurrency Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make independent HTTP requests alternate prefill and decode on the verified V4.1 resident state bank, with equal per-session capacity, fair dispatch and isolated cancellation/backpressure.

**Architecture:** Rust owns one scheduler actor. A negotiated schema3 stdio service exposes the existing C++ SessionEngine cursors, returning a bounded batch for each explicit operation. One physical lane and one control operation are in flight; each request retains its own state and leases. Schema2 remains the explicit serial rollback path.

**Tech Stack:** C++20, bounded JSON-lines stdio, Rust/Tokio/Axum, existing Claude Code/SSE adapters and TP2 resident runtime; no dependency changes.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, especially sections 1, 4, 5, 8 and 9. Delivery order follows `docs/superpowers/plans/2026-10-04-v41-delivery.md` and the user's instruction to deliver functional 1M/concurrency before extending S0. Prerequisite completed at main `e743d4d`: native resident integration, both ARM builds, frozen numerics and real 2/4-state interleave gates.

## Global Constraints

- Every main, child and independent session has the actual Plan capacity, target **1,048,576**, explicit minimum **524,288**. Never aggregate capacities or silently shorten a child. Physical `max_sessions=1`, one ordered TP2 lane, eager execution, speculation off.
- Rust is the only scheduler. C++ runs explicit begin/advance/cancel operations on its model thread. At most one control operation total is in flight; no second FIFO generation worker.
- Bound admission count, retained prompt bytes, wire allocations and output. The backend reader never waits on an HTTP receiver. Reserve terminal/control storage independently of token data.
- Destination writer and fork source leases span yield, cancellation and backpressure until authoritative completion or lane teardown. Active/cancelling states cannot be evicted. Publish successful cache state only after position/digest/sampling validation.
- Group by server-controlled namespace and main affinity; agent IDs are parent-scoped. Missing affinity means request-unique identity. Affinity is a reuse hint, not authentication.
- Preserve frozen arithmetic, schema2 behavior, seed plus absolute-position sampling, and the distinction between emitted and committed tokens. The last emitted token can remain pending and must never be emitted/fed twice.
- No unrelated S0 work, dependency upgrades, push or production promotion. Only the controller runs SSH/load windows. Maintain at least **8 GiB** headroom on each host. CPU interop and short native histories do not qualify filled 1M histories, HTTP performance or stability.

## Review Focus

1. Duplicate live IDs, stale sequences and cross-request responses must fail closed without masquerading as another request's terminal (Tasks 1/2).
2. One stopped SSE reader must have bounded memory and cancellation while another request continues, including when the stopped request's data queue is full (Tasks 2/3/4).
3. Active/cancelling fork sources and destinations must never be reused from stale mirrors or evicted (Task 3).
4. A main with many children must not starve an unrelated admitted group; idle-slot admission must also rotate waiting groups (Task 3).
5. Fragmented oversized JSON, partial EOF, model exceptions and corrupt completion snapshots must not grow buffers without bound or publish successful cache state (Tasks 1/2/3/4).

---

## File Responsibilities

- `runtime/modules/model_runtime/cursor_backend_service.{hpp,cpp}`: bounded schema3 framing, negotiation and explicit operation loop. Reuse `SessionEngine`, `runtime/src/strict_json.hpp` and extracted field primitives.
- `runtime/modules/model_runtime/session_wire_fields.hpp`: shared internal field/digest/sampling helpers extracted from schema2 only as needed; retain schema2 limits and semantics.
- `runtime/modules/model_runtime/tests/cursor_backend_service_test.cpp`, `cursor_backend_harness.cpp`: real SessionEngine CPU tests and an actual stdio child for later Rust interop.
- `runtime/modules/tp2_serving/session_replica.hpp`, `runtime/experiments/deepseek_v41/serve/v41_serve.cpp`: explicit native mode selection; existing replica ordering stays authoritative.
- `runtime/services/deepseek_v41_agent/src/cursor_protocol.rs`: closed schema3 types and batch validation; `cursor_backend.rs`: bounded child transport/liveness, no fairness.
- `runtime/services/deepseek_v41_agent/src/resident_scheduler.rs`: sole scheduling authority, structured owners, leases, fair admission/dispatch and mirrors; `resident_mailbox.rs`: bounded data/reserved terminal and disconnect notification.
- Existing Rust `engine.rs`, `main.rs`, `lib.rs`, `v4_service.rs`: explicit mode/config integration and event receiver adaptation. A narrow shared history helper may be extracted from `engine.rs`; do not duplicate the whole legacy cache algorithm.
- `runtime/services/deepseek_v41_agent/tests/cursor_stdio_interop.rs`, `resident_http.rs`: actual C++ CPU child and HTTP/SSE integration. `docs/operations/v41-cursor-serving.md`: configuration, bounds and evidence limits.

## Shared Wire Contract

This is the cross-language contract for Tasks 1 and 2 and the input contract for Tasks 3 and 4. All objects are closed: unknown/duplicate fields, invalid UTF-8/types, nonfinite sampling, nesting beyond the existing strict JSON bound, wrong event order or sequence are fatal protocol errors. No error recovery by guessing a request ID.

| Item | Contract |
| --- | --- |
| Explicit native/frontend switches | `MIRAGE_V41_CURSOR_STDIO=1` requires resident native serving; `MIRAGE_CURSOR_BACKEND=1` requires schema3 negotiation. Defaults preserve schema2. A state count alone never enables multiplexing. |
| Identity/limits | Schema 3, cursor protocol 1; homogeneous actual slots, count 1/2/4; `max_active=slot_count`; model ID 1..256 UTF-8 bytes, request ID 1..128 UTF-8 bytes. |
| Framing | One LF-terminated JSON object; command maximum 16 MiB, event maximum 64 KiB, excluding LF. Enforce wire allocation bounds before appending/serializing, including fragmented input. An empty EOF is orderly; a partial frame at EOF is fatal. No unbounded reader queue. |
| Aggregate batch | At most 8 events including exactly one operation boundary; transport holds one such batch. A boundary is independent of HTTP data capacity. |
| Arrays | `append` at most 2^21 tokens (existing generic parser maximum), EOS at most 256 IDs, rollback points at most 16. Actual slot capacity and vocabulary remain semantic begin checks; oversize structural arrays are protocol errors. |
| Advance | `max_advance_tokens=32768`, command budget 1..32768. Rust initially selects 256, configurable up to advertised maximum independently of model/workspace chunk size. |
| Numbers/digests | Nonnegative integer fields with checked conversion/overflow, token IDs uint32; nonzero uint64 operation sequences. Digests are exactly 16 lowercase hex digits, same FNV history algorithm. Sampling retains existing temperature [0,1000], top_p (0,1], top_k uint32, seed uint64 and float32 normalization. |

Capability object `C` has exactly: `model`, `vocab_size`, `slots:[{max_positions}]`, `rollback` (`exact` or `recompute`), `prefill_chunk`, `sampling`, `rollback_points`, `fork`, `cursor_protocol`, `max_active`, `max_advance_tokens`, `command_bytes`, `event_bytes`, `event_count`. Boolean capability fields remain booleans. Capacities/prefill_chunk are positive with capacities at least 2; production capacity acceptance is separate from CPU fixtures.

Handshake: backend writes `{schema_version:3,event:"backend_ready",capabilities:C}`; frontend writes `{schema_version:3,op:"hello",sequence:1,capabilities:C}` with exact capability echo; backend writes `{schema_version:3,event:"hello_ack",sequence:1}`. No cursor operation before acknowledgment. Subsequent sequences are exactly previous+1; exhaustion fails closed. No unbounded retired-ID set: an ID may be reused after retirement, distinguished by sequence.

All cursor commands contain `schema_version`, `op`, `sequence`, `request_id`. `begin` adds existing required GenerateCommand fields `slot`, `keep`, `keep_digest`, `append`, `eos_ids`, `max_new_tokens`, and optional `sampling`, `rollback_points`, `fork_from` with existing defaults. `advance` adds only `max_input_tokens`; `cancel` adds nothing. Begin validates and leases without model work. Duplicate live ID, unknown advance/cancel ID, or active count overflow is fatal. Unique semantic begin refusal is request-local and leaves all state unchanged.

All cursor events contain `schema_version`, `event`, `sequence`, `request_id`, `slot`; extra fields are:

| Event | Extra fields and meaning |
| --- | --- |
| `accepted` | None; sole begin boundary. |
| `prefilled` | `reused`, `position`; at most once per request. |
| `progress` | `position`; at most once per operation, before prefilled/token when present. |
| `token` | `token`; at most once per operation, after prefilled for that request. |
| `yield` | `position`, `digest`; sole nonterminal advance boundary. |
| `done` | `stop`, `position`, `reused`, `digest`, `sampling`, `forward_steps`, `completion_tokens`; sole terminal boundary. Sampling is the fully normalized object even for default greedy. No per-request resident expert stats. |
| `rejected` | `terminal:false`, `message` for begin; `terminal:true`, `message`, `position`, `digest` for nonmutating sampling-admission refusal after begin. Message at most 4096 UTF-8 bytes. No observations precede rejection. |

Cancel marks the engine cursor then performs a cancellation-only advance to authoritative `done(cancelled)` without model work. A sampling setter's nonmutating `RequestRejected` can occur on advance; distinguish this from a model/observer throwing the same exception after mutation using the engine's recovery-required state. All model, mutation, guard/protocol faults fail the lane and paired runtime. During advance the guard watches only its live atomic cancel flag, and is cleared before flag destruction on success/exception/EOF. EOF cancels bookkeeping at safe boundaries and lets the caller close the pair.

## Shared Rust Interfaces and Resource Policy

- `cursor_protocol::CursorCommand` variants: `Begin(BackendRequest)`, `Advance { request_id:String, max_input_tokens:usize }`, `Cancel { request_id:String }`. Transport assigns wire sequences. `CursorCapabilities` owns immutable `BackendInfo` plus the negotiated limits above. `pub fn parse_ready(bytes: &[u8]) -> Result<CursorCapabilities, String>` is its validated public constructor; its exact capability echo stays private. `CursorCompletion.sampling` is a nonoptional normalized `Sampling`.
- `CursorObservation`: `Prefilled { reused, position }`, `Progress { position }`, `Token(u32)`. `CursorCompletion` owns the typed done fields above. `CursorBoundary`: `Accepted`, `Yield { position, digest }`, `Done(CursorCompletion)`, `Rejected { terminal:bool, message:String, snapshot:Option<(usize,u64)> }`. `CursorBatch { request_id:String, slot:usize, observations:Vec<CursorObservation>, boundary:CursorBoundary }`. Constructor/parser validates legal combinations before returning a batch.
- `cursor_backend::CursorBackend: Send + Sync`: `capabilities(&self)->&CursorCapabilities`, `operation_timeout(&self)->Duration`, `exchange(&self, command:CursorCommand)->Pin<Box<dyn Future<Output=Result<CursorBatch,String>>+Send+'_>>`, `fail(&self, message:String)` (unhealthy, wake shutdown/other waiters). Existing `SessionBackend` gains default `cursor_backend(&self)->Option<&dyn CursorBackend> { None }`.
- `CursorTransportConfig { ready_timeout:Duration, operation_timeout:Duration, shutdown_timeout:Duration }` defaults to 300s/120s/5s, positive validated values. `CursorStdioBackend::spawn(program:&Path,args:&[String],config:CursorTransportConfig)->Result<Self,String>` is async; implements SessionBackend with serial `start` refused. `shutdown(&self)->Result<(),String>` is async, idempotent and bounded. Preserve child-exit detection even with inherited stdout held open by a grandchild. The operation timeout has one owner: transport.
- One exchange at a time; reject concurrent calls before writing, without another FIFO. The actor owns the parent Arc throughout a pinned exchange and may receive submission/disconnect notifications while it waits, but never drops an unfinished exchange to dispatch a different command. Stage observations until the matching boundary validates.
- `ResidentConfig { namespace:String, quantum:usize, max_prompt_bytes:usize, queue_timeout:Duration, request_timeout:Duration, cancel_timeout:Duration }` defaults: namespace `default`, quantum 256, prompt bytes 64 MiB, 900s/7200s/150s. Validate namespace 1..128 UTF-8 bytes, positive bounds, quantum <= advertised maximum, request >= queue, cancel > transport operation timeout. Total request deadline starts at submission, queue deadline only while waiting for a state; deadlines are not performance promises.
- `Engine::new_resident(Arc<dyn SessionBackend>,EngineConfig,ResidentConfig)->Result<Arc<Engine>,String>` explicitly requires negotiated cursor capability. Existing `Engine::new` stays serial. `EngineConfig` does not gain mandatory fields in existing literals. Expose `Engine::resident_status()->Option<ResidentStatus>` for equal capacity, active/queued/cancelling counts and configured bounds.
- `engine::JobEvents` wraps legacy UnboundedReceiver or the resident mailbox and exposes async `recv()->Option<JobEvent>`; add only compatibility methods used by current callers. `submit`/`submit_reserved` return this abstraction; no unbounded bridge. Preserve event semantics and legacy tests.
- Resident admission allows active slot count + `EngineConfig.max_queue` (default 16) reservations before body/tokenization. Retained pending+active prompts total at most 64 MiB; fixed bounded slot token/digest mirrors are accounted separately. Use existing QueueFull/HTTP429 semantics for count or retained-byte overload. Avoid duplicate full prompts where ownership can move.
- Each public mailbox has at most 256 data events and 64 KiB data payload, plus one reserved terminal (maximum 64 KiB). Nonblocking delivery only; overflow/drop cancels that request, others continue. Charge variable payload bytes, not just event count. Exactly one shared admission permit lives until BOTH native terminal/lane teardown AND output receiver drain/drop; a completed slow reader cannot recycle admission indefinitely. Slot/source leases can release at native terminal.
- Group=(configured namespace, affinity) or request-unique identity; Owner=(group, optional agent). One writer per Owner, including auxiliary requests. Group round-robin then request round-robin among runnable admitted cursors; waiting groups rotate admission when an idle slot opens. No active/cancelling LRU eviction. Fork only from an idle authoritative version held under a source lease; otherwise fresh prefill or bounded queue.
- Authoritative snapshots may shrink during rollback/replay. Validate against the actual permitted prompt/generated prefix, with the old snapshot retained until preparation is known to have occurred; cancellation before preparation and sampling rejection preserve it. Account pending last output separately. A wrong position/digest/sampling echo fails the lane before Finished/cache publication; do not count desync and continue.
- Resident main/child/independent admission has identical actual capacity and requested/default output reservation policy. Preserve schema2 child compaction policy only in serial mode. Readiness/configuration alone must never be reported as measured capacity qualification.

## Local Verification Environment

Use controller-prepared `/home/developer/.cache/mirage-ops/v41-http-concurrency-20261005/cpu-project` and `cpu-build`; CMake/CTest are `/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/{cmake,ctest}`. Reconfigure after adding targets. Existing JSON headers and dependencies are already installed; do not fetch replacements.

Rust uses `/home/developer/.cache/mirage-m9/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin` on PATH, `CARGO_HOME=/home/developer/.cache/mirage-m9/cargo`, `CARGO_TARGET_DIR=/home/developer/.cache/mirage-ops/codebase-review-20261003/rust-target`. Cargo commands use `--locked --offline --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml`. Local compiler is Rust 1.98.1; retain compatibility with the actual Head Rust 1.94.0. The isolated matching formatter is `/home/developer/.cache/mirage-ops/v41-http-concurrency-20261005/tools/rustfmt-1.98.1/bin/rustfmt --edition 2024`. Save command/output evidence in this plan's SDD workspace. Focused tests during iteration; full relevant Rust suite once at Task 4, and again only for changed/failing scope.

### Task 1: Bounded Native Cursor Service

**Files:** create the two cursor service files, shared field header and two CPU test/harness files listed above; modify `runtime/modules/model_runtime/{CMakeLists.txt,session_backend_service.hpp,session_backend_service.cpp}`, `runtime/modules/tp2_serving/session_replica.hpp`, `runtime/experiments/deepseek_v41/serve/v41_serve.cpp` and directly needed target linkage.

**Interfaces:** consumes existing `SessionEngine::begin/advance/cancel/history/digest`, GenerateCommand/Observer/Result and SessionBackendInfo. Produces `void serve_cursor_stdio(SessionEngine&,const SessionBackendInfo&,std::istream&,std::ostream&)` in model_service and `enum class SessionStdioMode { serial_v2, cursor_v3 };` in tp2_serving; append `SessionStdioMode mode=SessionStdioMode::serial_v2` to `serve_leader`. Add read-only `bool SessionEngine::needs_recovery(std::size_t slot) const` so wire code can distinguish safe rejection from mutation failure. Produces executable targets `mirage_cursor_backend_service_test` and `mirage_cursor_backend_harness`. Harness uses actual SessionEngine and deterministic independent CPU SlotModels (2 slots, capacity 1048576, vocab 1024, chunk 256, sampling/fork supported), advertises model `cursor-cpu-fixture`; it is not a GPU/numerical oracle.

- [x] **Step 1: Write meaningful failing service tests.** Add named cases asserting: `negotiated_interleave_matches_isolated` (both cursors progress before either completes; exact token/history/digest equality), `cancel_and_fork_leases` (cancel performs no run; active destination/source refused; retry works after release), `framing_and_identity_fail_closed` (fragmented 16MiB+1, partial EOF, duplicate keys/ID, unknown fields/ID, bad sequence/capability), `admission_and_mutation_failures_differ` (safe setter refusal preserves snapshot, model-thrown RequestRejected fails lane), `watch_target_cleared` (normal/exception/EOF); assert the allocated frame buffer never exceeds its bound plus a terminator. Keep legacy schema2 tests intact.
- [x] **Step 2: Run the focused target and capture RED.** Configure/build `mirage_cursor_backend_service_test`; expected missing production cursor service/API or failing behavioral assertions. Do not substitute an assertion-free source scan.
- [x] **Step 3: Implement the shared wire contract and explicit native opt-in.** Synchronous bounded framing on model thread, bounded live cursor map, exact hello/sequence/event fields, shared strict parsing/field helpers, recovery-state distinction and scoped guard watch. Store only bounded cursor metadata beyond SessionEngine ownership; stop after a fatal fault, never recover the resident lane locally. Add deterministic harness and CMake registration/linkage. Refuse cursor opt-in without resident state or with speculation enabled.
- [x] **Step 4: Verify GREEN and compatibility.** Build the cursor service test/harness, legacy session backend test and TP2 serving test; CTest `-R '^(mirage_cursor_backend_service_test|mirage_session_backend_service_test|mirage_tp2_serving_test)$' --output-on-failure` must pass. Exercise the harness through real pipes in the service test where useful; ARM/GPU compilation belongs to the controller.
- [x] **Step 5: Self-review and commit.** Commit only Task 1 code/tests/linkage with subject `feat: expose bounded V4.1 cursor stdio protocol`; report RED/GREEN evidence, files and any concerns to the task report.

### Task 2: Bounded Rust Cursor Transport

**Files:** create `runtime/services/deepseek_v41_agent/src/{cursor_protocol,cursor_backend}.rs`; modify `lib.rs`, the default optional trait method in `engine.rs`, and narrowly shared child-liveness code in `session_backend.rs` if extraction is necessary. Tests live beside the new modules, with small actual-child fixtures under `runtime/services/deepseek_v41_agent/tests/fixtures/`.

**Interfaces:** consumes Task 1's Shared Wire Contract. Produces CursorCommand/Capabilities/Observation/Completion/Boundary/Batch, CursorBackend, CursorTransportConfig, CursorStdioBackend and SessionBackend::cursor_backend with signatures above; `info()` reflects the negotiated BackendInfo. Does not implement scheduling or change schema2 spawning.

- [x] **Step 1: Write failing protocol/actual-child tests.** Assert `capability_echo_and_two_cursors` completes two logical IDs through begin/alternating advance/cancel; `fragmented_limits_before_growth` bounds fragmented input and command serialization; `invalid_batch_is_fatal` rejects wrong ID/slot/sequence, duplicate/unknown fields, 9 events, token-before-prefilled and duplicate terminal; `child_liveness_and_shutdown` detects EOF, child exit while a grandchild retains stdout, readiness/operation timeout and idempotent shutdown; `concurrent_exchange_refused` writes only one operation. Verify no partially validated observations escape.
- [x] **Step 2: Capture RED.** Run `cargo test ... --lib cursor_protocol` and `cargo test ... --lib cursor_backend`; expected unresolved new APIs/behavior before implementation. Use the actual environment and full flags specified above.
- [x] **Step 3: Implement typed transport.** Use bounded readers/writers (no unbounded lines/read_to_end/to_vec), one exchange slot and bounded observation batch, strict capability and event-state validation, finite shutdown/child liveness. Reuse digest/sampling primitives without silently widening legacy wire behavior. If extraction alters schema2 lifecycle, retain its covering tests.
- [x] **Step 4: Verify GREEN.** Run the two new filters plus `cargo test ... --lib session_backend`; all pass, including real pipe fragmentation/exit fixtures. No HTTP queue is awaited by the transport.
- [x] **Step 5: Self-review and commit.** Subject `feat: add bounded Rust cursor backend transport`; include exact test evidence and public interfaces in the report.

### Task 3: Fair Resident Scheduler and Bounded Response Mailboxes

**Files:** create `runtime/services/deepseek_v41_agent/src/{resident_scheduler,resident_mailbox}.rs`; modify `engine.rs`, `lib.rs`, and only receiver/error-mapping integration in `v4_service.rs`; narrowly extract shared history helpers if needed. Tests reside beside these modules and Engine.

**Interfaces:** consumes Task 2 CursorBackend/typed batches. Produces ResidentConfig, ResidentStatus, Engine::new_resident/resident_status, JobEvents and the resource/admission behavior specified above. Existing Engine public queries return coherent immutable actor snapshots; the actor is sole owner of scheduling/cache mutation. `Engine::new` and schema2 remain compatible.

- [ ] **Step 1: Write failing controlled-backend tests.** `round_robin_groups_and_children` uses dispatch barriers to prove a finite turn bound for unrelated groups and within-group children; `mixed_prefill_decode` proves both advance before completion. `same_owner_and_fork_leases` prevents active eviction, source rewrite and stale-generation reuse; missing-affinity jobs remain unrelated. `slow_receiver_and_cancel` fills 256-event/64KiB limits and proves another group advances, terminal remains available and leases release only after cancellation acknowledgment. `admission_lifetime_and_bytes` bounds slot_count+max_queue reservations, 64MiB retained prompts and completed unread mailboxes. `deadlines_are_separate` tests queued/total/operation/cancel paths with controlled time. `authoritative_prefix_validation` covers replay shrink, pre-preparation cancel, setter refusal, pending last token, wrong digest/position/sampling and failure before Finished.
- [ ] **Step 2: Capture RED.** Run new resident module tests and focused Engine tests; expected missing resident constructor/mailbox behavior, with deterministic barriers instead of timing sleeps.
- [ ] **Step 3: Implement the actor and integrate Engine.** Group-first fair selection, bounded pending groups, state/version/source leases, reusable mirrors, one pinned operation at a time, separately accounted request/response lifetimes and nonblocking mailbox. Poll submissions/cancellations without abandoning an in-flight operation. Fail all active/queued jobs and invalidate mirrors on lane failure; never replay partially emitted responses. Adapt v4_service's receiver type without changing public events; preserve existing overload mapping.
- [ ] **Step 4: Verify GREEN and serial compatibility.** `cargo test ... --lib resident_`, `cargo test ... --lib engine`, `cargo test ... --lib v4_service` all pass. Inspect bounded payload/accounting assertions and no-success-on-desync tests, not only token values.
- [ ] **Step 5: Self-review and commit.** Subject `feat: fairly schedule resident sessions with bounded output`; report dispatch-bound evidence, admission lifetime tests, changed APIs and concerns.

### Task 4: HTTP/SSE, Equal Capacity and Actual C++ Child Interop

**Files:** modify `runtime/services/deepseek_v41_agent/src/{main,v4_service}.rs` and necessary config exports; create `runtime/services/deepseek_v41_agent/tests/{cursor_stdio_interop,resident_http}.rs`, `docs/operations/v41-cursor-serving.md`. No kernel/model changes in this task.

**Interfaces:** consumes the completed Engine/transport interfaces. `MIRAGE_CURSOR_BACKEND=1` selects explicit cursor spawn/new_resident and refuses incompatible backend. Additional positive validated environment settings: `MIRAGE_CURSOR_NAMESPACE`, `MIRAGE_CURSOR_QUANTUM`, `MIRAGE_CURSOR_PROMPT_BYTES`, `MIRAGE_CURSOR_READY_S`, `MIRAGE_CURSOR_OPERATION_S`, `MIRAGE_CURSOR_SHUTDOWN_S`, `MIRAGE_CURSOR_QUEUE_S`, `MIRAGE_CURSOR_REQUEST_S`, `MIRAGE_CURSOR_CANCEL_S`; defaults match the shared configs. Existing schema2 stall watcher runs only in serial mode. Interop binary path is `MIRAGE_CURSOR_CPU_BACKEND`; controller supplies the built Task 1 executable.

- [ ] **Step 1: Write failing actual-path tests.** `cpp_child_interleave_and_cancel` drives Task 1 executable through Rust transport/Engine and verifies isolated versus concurrent output/history. `http_sse_concurrent_progress` observes both requests progressing before completion through real HTTP/SSE handlers. `equal_role_capacity` checks main/child/independent each accept capacity-16 input + 16 output and reject one-token overflow with identical explicit/default output policy; tests must identify CPU fixtures. `public_events_once` asserts one public start/prefilled/terminal, tool flow and no yield usage duplication. `slow_drop_and_overload` covers slow reader, disconnect, same-owner queue, count/byte overload and continued unrelated progress. Config tests reject serial/cursor mismatch, invalid bounds and incompatible deadline settings.
- [ ] **Step 2: Capture RED.** Run the two new integration targets with the actual C++ harness path and focused v4_service/main config tests; expected missing explicit mode/equal-role behavior. No ignored or silently skipped interop gate counts as success.
- [ ] **Step 3: Implement HTTP/config integration and operations notes.** Apply equal capacity/output policy in resident mode; publish resident counts/limits accurately in health. Keep protocol/tool/SSE semantics, pre-tokenization admission and detached body/tokenizer permits. Document wire/parser/slot-mirror/frontend memory maxima, defaults, CPU test scope and rollback to the original serial client setting. Remove the legacy subagent-only cutoff only for resident mode.
- [ ] **Step 4: Verify GREEN and complete Rust regression.** Run both integration targets with the compiled child, then `cargo test ...` once for all relevant Rust tests; record existing intentionally ignored tests separately. Run format checks on changed Rust files and `git diff --check`. Do not reformat unrelated files. Controller subsequently performs both ARM builds and actual GPU HTTP gates.
- [ ] **Step 5: Self-review and commit.** Subject `feat: serve concurrent V4.1 HTTP sessions at equal capacity`; report actual-path evidence and distinguish CPU fixtures from still-pending hardware acceptance.

## Controller Acceptance and Handoff

- [ ] Task reviews complete, then one independent whole-branch review; fixes receive scoped re-review. Preserve ledger and all rulings before own workspace cleanup.
- [ ] Fresh production inventory, both ARM builds and required frozen numeric/TP2 regression at the final candidate identity, under the authorized stop/restore window. Do not reuse stale PID pins from earlier windows.
- [ ] Actual GPU two-SSE interleave: mixed long prefill/short decode, main/child/unrelated owners, cancellation, slow reader and same-owner queueing. Compare isolated/concurrent output with matched model/precision/prompts/sampling. Record per-request/aggregate timing, maximum dispatch pause, both-host memory/temperature/clocks/throttle counters and boot continuity. Extend to four only with measured headroom.
- [ ] Fill two real independent 512K/1M histories and verify exact boundary refusal and continued unrelated history; CPU advertised capacities do not satisfy this. The long-history, six real Claude Code, matched speed repetitions, 2-hour and 24-hour gates remain required delivery-plan work after the first concurrent HTTP gate.
- [ ] Local merge and cleanup of this branch only after code review and relevant hardware gates pass. Keep candidate out of production until qualification; restore int12 on failure and state its 131072 client limit. Update the performance/stability/availability report with evidence and explicit unfinished gates. No Hugging Face replacement-model download before qualification.

## Plan Self-Review

Completed against the accepted spec: Tasks 1/2 cover negotiated bounded framing and safe cursor control; Task 3 covers ownership, fairness, backpressure and lifetime; Task 4 covers equal role capacity and actual public protocol. Native state/layout/TP2 numerics are completed prerequisites. Filled long histories, actual GPU HTTP throughput, six real clients and sustained stability remain explicit controller gates, not claims from CPU tests. Batch decode remains the separate S5 project. Resolved parser-versus-capacity limits, normalized sampling echo, RequestRejected ambiguity, pre-preparation cancellation snapshots, response permit lifetime and legacy-only watchdog/side-capacity policy before dispatch. Each shared interface has one producer, and each Review Focus case has an owning test.
