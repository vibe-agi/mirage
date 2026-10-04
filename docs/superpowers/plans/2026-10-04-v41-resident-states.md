# Resident Conversation States on One Execution Lane Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let one real ModelRuntime execution lane alternate between preallocated independent conversation states without copying their history, as the runtime foundation for per-session 1M concurrency.

**Architecture:** Add an opt-in native activation configuration that separates persistent state arenas from the existing lane arenas. A single ModelSession owns the lane and binds generation-checked conversation handles at completed work boundaries; inputs, outputs, workspace, streams and expert-store slot stay shared. Legacy activation and ModelSession behavior remain the default. This implements the generic runtime boundary of design section 4; V4.1 checkpoint/prefill binding and Rust scheduling follow using this tested interface.

**Tech Stack:** C++20, existing ModelRuntime/ExecutionPlatform/KernelRegistry and host fake-platform tests; no new dependencies or kernel ABI change.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections 3–6 and 8; `docs/superpowers/plans/2026-10-04-v41-delivery.md`, step 2.

## Global Constraints

- Target per conversation is 1,048,576 total positions; minimum eventual deployment is 524,288. This task uses the already validated Plan capacity and never enlarges a descriptor or changes a position to simulate processed history.
- Opt-in bank mode admits exactly one physical lane (`PlanSpec::max_sessions == 1`). The existing multi-session runtime path is unchanged when bank mode is disabled.
- All `BufferStorage::session_state` buffers are persistent by default. Only explicit validated buffer IDs in the activation option may remain lane-owned derived state. Input/scratch/output buffers and workspace remain lane-owned. No inference from names inside generic ModelRuntime.
- Allocate all state arenas, pointer tables and metadata during activation. No allocation, copy, zero, or extra device work during a successful ordinary `bind_state`; completed run boundaries already retire asynchronous work. External prefill/copy work must complete before binding, as the existing API requires.
- First bank implementation is eager. Reject device graph preparation for bank mode before capture/allocation; legacy graph behavior is preserved. The later V4.1 integration must not advertise performance from this correctness baseline.
- Use existing checked extent arithmetic and a mandatory explicit runtime payload budget for bank mode. Report lane and state bytes separately. This budget excludes resident weights, CUDA/plugin internals and physical driver overhead; full service admission still must account for those and leave 8 GiB per host.
- No schema-wide refactor, kernel arithmetic, plugin changes, S0 work, production deployment or Rust scheduler work in this task. No online COW/paging or dynamic capacity.

## Review Focus

1. State also appears as node input/output, side-fork operand arrays, or exposed state view: every reference must follow the bound state (tests in Task 1).
2. A handle captured before reset/close must not select a reused generation; rejected binds must leave the active state and history intact (Task 1).
3. Deferred platform work retains pointers until completion; a switch cannot recycle metadata while work uses it (Task 1).
4. Activation failure halfway through allocating multiple arenas must release all owned resources exactly once, and size overflow must fail before allocation (Task 1).
5. Resetting one state must not erase another; ordinary run/position commits and plugin logical identity must follow the bound state, not merely the physical lane (Task 1).

## Files and responsibilities

- Modify `runtime/modules/model_runtime/model_runtime.hpp`: activation option, conversation handles/snapshots, allocation report and binding API contracts.
- Modify `runtime/modules/model_runtime/model_runtime.cpp`: checked split layout, preallocation/cleanup, validated binding, state position/identity lifecycle and reset isolation.
- Modify `runtime/modules/model_runtime/tests/model_runtime_test.cpp`: behavioral integration tests using real runtime execution and the existing synthetic platform/plugins, including allocation prohibition and deferred completion.
- No new production file is required. Keep internal helpers focused inside the current runtime; do not split unrelated runtime code.

## Task 1: Preallocate and execute independent resident states on one lane

**Interfaces (all in `mirage::model_runtime_candidate`):**

```cpp
struct ConversationStateConfig {
  std::size_t count{0}; // 0 disables bank mode; other fields must then be empty/zero
  std::vector<std::string> lane_state_buffers;
  std::size_t max_reserved_bytes{0}; // mandatory nonzero payload ceiling in bank mode
};
struct ConversationStateHandle {
  std::uint64_t id{0};
  std::uint64_t generation{0};
  bool operator==(const ConversationStateHandle&) const = default;
};
struct ConversationStateSnapshot {
  ConversationStateHandle handle;
  std::uint64_t position{0};
  std::uint64_t max_positions{0};
};
struct StateBankMemory {
  std::size_t state_count{0};
  std::size_t bytes_per_state{0};
  std::size_t lane_bytes{0};
  std::size_t total_bytes{0};
};
// Add trailing by-value default argument to existing activate:
// ConversationStateConfig states = {}
StateBankMemory ModelRuntime::state_bank_memory() const noexcept;
std::size_t ModelSession::conversation_state_count() const noexcept;
ConversationStateSnapshot ModelSession::conversation_state(std::size_t ordinal) const;
ConversationStateHandle ModelSession::active_state() const;
void ModelSession::bind_state(ConversationStateHandle state);
```

Existing `state()`, `input()`, `output()`, `snapshot()`, `run*()`, `set_position()` and `reset()` operate on the bound state and shared lane. `conversation_state_count()` and `state_bank_memory()` return zeroed bank information for the legacy mode; other new state operations reject disabled or closed sessions. New handles are scoped to their originating open ModelSession and are invalid after close; reopening produces fresh IDs. Reset preserves the active logical ID and increments its generation after checking exhaustion; callers fetch the new handle with `conversation_state(ordinal)`. The next plugin launch must use a collision-free native session identity for this state generation, distinct from other states, so lookahead cannot reuse another history. ExpertStorePort continues receiving the single physical slot index.

`state_bank_memory().total_bytes` equals the runtime's reserved-session payload accounting in bank mode and is at most `max_reserved_bytes`. Include arena alignment and bank metadata in checked arithmetic; document that allocator/driver overhead is outside this existing accounting convention. `bytes_per_state` is the persistent arena payload and `lane_bytes` includes the one lane's payload and fixed bank metadata, so `total_bytes == lane_bytes + count * bytes_per_state`. Do not retain a redundant original persistent arena.

- [ ] **Step 1: Add failing allocation and interleave tests.** Extend the real host fixture with a one-lane Plan having persistent buffers consumed through node input, output and mutable-state references, plus an explicitly shared derived-state buffer. Admit 2 and 4 states and compare nontrivial distinct token histories interleaved in different orders against isolated executions: exact outputs, persistent bytes and committed positions. Assert shared input/output/workspace addresses stay fixed, persistent addresses differ and remain stable, every state reports exactly the Plan capacity, and the allocation report's identity holds. Exercise capacities 524288 and 1048576 with a tiny state fixture; these capacity assertions are interface checks, not a claimed long-context model run.
- [ ] **Step 2: Run the new tests before implementation.** Build `mirage_model_runtime_test` in a dedicated CPU project based on the existing qualification project. Record the missing-API or behavioral RED; do not count an old executable as a pass.
- [ ] **Step 3: Implement checked activation and binding.** Validate bank count, nonzero ceiling, single lane, duplicate/unknown lane-state IDs and IDs with storage other than session_state before allocations. Split persistent and lane layout while keeping old layout exact when disabled. Allocate states during activation; initialize every bank state before publishing open_session. Binding validates handle and generation before publishing pointers/position, updates all launch pointer uses (including side-fork launch views), preserves the inactive state's committed position, and emits no state copies, zeros, platform operations or heap allocations. Successful `run*` and `set_position` update only the bound state's position. The runtime retains its existing mutex/completion discipline; bind rejects a poisoned/cancelled lane until reset and cannot be used to conceal a physical execution failure.
- [ ] **Step 4: Add lifecycle and failure regressions.** Under the existing heap-allocation prohibition, alternate ready states and execute real nodes; compare addresses/payloads and platform operation counts before/after each bind. Reset one active state and prove another state's bytes/position are unchanged; reject the previous generation and a fabricated ID without side effects. Close/reopen and reject old handles. Use deferred platform callbacks to verify successor binding follows completed use of the prior state's pointers. Test bank graph preparation rejects before allocation/capture and legacy graph tests still pass. With side forks enabled, verify the shared lane's fork uses the bound state and has completed before switching. Test invalid classification, multiplication/addition overflow and insufficient payload budget before allocation; inject each relevant allocation failure and assert no region/stream/event leaks or double releases. Preserve every existing legacy test.
- [ ] **Step 5: Verify focused tests and self-review.** Run `cmake --build <bank-cpu-build> --target mirage_model_runtime_test mirage_session_backend_service_test mirage_token_backend_service_test -j2` and `ctest --test-dir <bank-cpu-build> -R '^mirage_(model_runtime|session_backend_service|token_backend_service)_test$' --output-on-failure`. Expect all 3 targets PASS. Run `git diff --check`. Report exact commands, allocation math, completion boundary evidence, and limitations; no real GPU or HTTP concurrency claim.
- [ ] **Step 6: Commit.** Commit `feat: bind independent conversation states to one execution lane`. Independent task and whole-branch review follow. The next plan consumes this API to replace V4.1 swap slots, refresh prefill/checkpoint bindings and carry state generation through the ordered TP2 protocol, before Rust multiplexed scheduling and real 1M acceptance.

## Plan self-review

This plan covers the generic resident-state/lane boundary, including full pointer binding, capacity/identity, memory accounting, completion and cleanup. V4.1-specific classifications, checkpoint fork/rollback, prefill cached pointers, wire ordering, service budget and actual long-context/concurrency hardware results are deliberately the next dependent integration plan; this foundation is not marked as user delivery complete. Existing cursor API stays compatible. No new permission or S0 prerequisite is introduced.
