# V4.1 Resumable Request Execution Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make the existing model session engine advance a request in bounded committed steps, enabling fair multi-session scheduling without changing generated tokens or the existing protocol-v2 service.

**Architecture:** The C++ engine owns a cursor per admitted request, including replay/prefill progress, sampling parameters and the generated token not yet fed into the model. Each `advance` performs at most one model `run`, then yields at a committed boundary. Existing `generate` becomes a wrapper over the same path; resident state banks and the Rust scheduler follow in separate plans on these tested interfaces.

**Tech Stack:** C++20, existing CMake host tests, existing `SlotModel` abstraction; no additional dependencies.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, especially sections 4–5 and 9. Delivery order and acceptance: `docs/superpowers/plans/2026-10-04-v41-delivery.md`.

## Global Constraints

- 每个主会话、子代理会话、独立请求的目标总上下文为 **1,048,576 tokens**；可接受的最低总上下文为 **524,288 tokens**。本阶段不把 CPU cursor 测试声明为达到该容量的 GPU 验收。
- Python tooling remains compatible with 3.9; C++ remains C++20. No new library dependencies.
- One physical model execution lane; no concurrent `SlotModel` calls. All cursor mutation remains on the engine's existing calling thread.
- Yield only after a completed model operation and committed history update. Never yield inside layers or NCCL collectives.
- A sampled token is a function of the unchanged sampling parameters and absolute position; do not mix cursor or slot IDs into the RNG.
- Preserve protocol-v2 fields, public event order, keep/digest validation, output accounting and partial-output cancellation semantics.
- Do not change frozen expected outputs or arithmetic kernels.
- This phase changes no production settings and does not expand parked S0. The controller may independently prepare and conduct authorized, bounded model qualification.

## Review Focus

1. Cancellation after output but before feeding it must not emit/feed that token again or fabricate committed history (Task 1).
2. Fork source mutation while a cursor waits must be prevented; a same-slot second writer must be rejected without state changes (Task 1).
3. Replay after snapshot rollback or lost state must yield just as prompt prefill does, preserving valid committed history and digest (Task 1).
4. Interleaved sampled requests must restore each request's sampling parameters before work and retain isolated-run results (Task 1).
5. An exception, stale cursor ID or repeated terminal operation must not leak a slot lease or accidentally mutate another request (Task 1).

## File Structure

- `runtime/modules/model_runtime/session_backend_service.hpp`: public cursor types/API and engine ownership.
- `runtime/modules/model_runtime/session_backend_service.cpp`: admission, resumable stages, compatibility wrapper; existing stdio remains protocol v2.
- `runtime/modules/model_runtime/tests/session_backend_service_test.cpp`: behavioral cursor and existing transcript regression tests using the real engine with deterministic `SlotModel` fakes.
- If cursor implementation would make the existing source unwieldy, a focused `.cpp` may be added to `mirage_session_backend_service` in `runtime/modules/model_runtime/CMakeLists.txt`; keep the public interface in the existing header.

## Task 1: Bounded resumable engine with compatible generation

**Files:**
- Modify: `runtime/modules/model_runtime/session_backend_service.hpp`
- Modify: `runtime/modules/model_runtime/session_backend_service.cpp`
- Test: `runtime/modules/model_runtime/tests/session_backend_service_test.cpp`
- Modify if needed: `runtime/modules/model_runtime/CMakeLists.txt`

**Interfaces:**
- Consumes existing `GenerateCommand`, `GenerateObserver`, `GenerateResult`, `SlotModel` and history digests without wire changes.
- Add namespace-level `using RequestCursorId = std::uint64_t;` and `struct AdvanceBudget final { std::size_t max_input_tokens{256}; };`.
- Add `RequestCursorId SessionEngine::begin(const GenerateCommand& command);`.
- Add `std::optional<GenerateResult> SessionEngine::advance(RequestCursorId id, AdvanceBudget budget, const GenerateObserver& observer, const std::atomic_bool& cancel);`.
- Add `void SessionEngine::cancel(RequestCursorId id);`.
- `begin` validates/copies the request and reserves its slot before returning a unique nonzero ID; it does not call model mutation or observers. At most one active cursor owns a slot. Invalid requests, busy slots and busy fork sources throw `RequestRejected` without changing history/model/cursors.
- `advance` validates the ID and positive budget before work. It returns no result while yielded and one final `GenerateResult` at terminal completion. Terminal completion retires the cursor and its leases. Advancing a retired/unknown ID throws `RequestRejected` without side effects. `cancel` on an unknown/retired ID is idempotent.
- Every `advance` performs at most one `SlotModel::run`, with input length at most `min(budget.max_input_tokens, model.max_run_tokens())`, and emits at most one output token. Reset/truncate/fork preparation is performed once as needed; history replay is chunked by this same limit.
- A cursor pins its destination until terminal completion. Fork admission also pins an idle source against writers until the fork's source data/state are captured; taking a source lease rejects while it is owned by an active writer. Releasing the source after capture must not invalidate replay data owned by the cursor.
- `cancel(id)` only marks the cursor; its next `advance` returns cancelled at a committed boundary without new model work. External cancellation is checked before and after each model operation. A completed operation is committed before reporting cancellation.
- A validated request cancelled before its first model operation still invokes `observer.admitted` exactly once before returning cancelled, without calling `set_sampling` or any model operation. It emits no `prefilled`; this preserves balanced `request_begin`/`request_stats` accounting.
- `recover(slot)` invalidates that slot's active cursor/leases and preserves its existing reset/recovery contract. Model exceptions release affected cursor leases, propagate to the caller, and keep the requirement to recover unknown device state before reuse.
- Existing `generate(command, observer, cancel)` loops the same cursor path, using the model's existing `max_run_tokens()` so this phase does not silently shrink legacy prefill chunks. No duplicate legacy generation algorithm remains.

- [ ] **Step 1: Add failing behavioral tests.** Add named cases for `cursor_budget_yields`, `cursor_interleaved_matches_isolated`, `cursor_sampled_interleaving`, `cursor_cancel_pending_output`, `cursor_rollback_and_lost_state_replay`, `cursor_fork_source_lease`, `cursor_busy_slot_rejected`, `cursor_exception_recovery`, and `cursor_terminal_id_rejected` to the existing test binary. Use existing deterministic fake models or a small shared-sampler fake where needed. Assert tokens, committed history, digest, result counts, per-advance run-count delta <= 1, input extent <= budget, one admitted callback and one prefilled callback. Compare against hard-coded existing cases and uninterrupted runs, not only two invocations of a new helper.

- [ ] **Step 2: Build and run the tests to observe the missing-API failure.** The controller supplies a CPU build directory configured against this worktree. Run `cmake --build <build> --target mirage_session_backend_service_test -j2`, then `ctest --test-dir <build> -R '^mirage_session_backend_service_test$' --output-on-failure`. Record the actual RED result.

- [ ] **Step 3: Implement the cursor API and compatibility wrapper.** Move validation/preparation/replay/prefill/decode progression into engine-owned state. Remember the last emitted token until its next feed, and remember the next sampled token until its single emission. Reapply each cursor's sampling parameters before its model work. Preserve rollback hints, final prompt token sampling, source prefix ownership, EOS, token-sink rejection and result accounting. Retire on terminal/error; use exception-safe lease handling. Do not change the stdio protocol or claim scheduler concurrency in this task.

- [ ] **Step 4: Cover boundary cases and run GREEN.** Include budgets 1, 2 and 256; odd compressed-history analogues in fake snapshots; output limits 1 and >1; EOS before first output; cancellation during final prompt run; cancellation between emission and feed; throwing model operations; invalid vocab/digest/capacity/budget; recovery and reuse of a freed slot. Existing protocol-v2 transcript and asynchronous cancellation tests must pass unchanged. Run the target in Step 2 plus `mirage_token_backend_service_test`; run `git diff --check`. Run additional tests only for a changed dependency or unresolved concern.

- [ ] **Step 5: Self-review and commit.** Record exact commands/results, API semantics and limitations in the task report. Commit the code/tests with `feat: make session generation resumable at committed boundaries`. Return the commit and report path for independent task review. CPU success is not GPU, 1M or real-concurrency qualification.

## Qualification work alongside Task 1

The controller inventories exact source/build/model identities on both hosts, reuses the corrected performance harness and existing telemetry, and prepares the new-main build plus three frozen references. A small production inference can check that the current baseline still executes. None of this requires finishing the parked S0 recovery framework. Do not invoke historical window scripts containing broad process cleanup or hardware configuration changes wholesale; reuse their build/test commands after inspection.

Any load experiment records source/binary identity, input size, output count, elapsed/TTFT, per-host temperature/clocks/memory and failure outcome. For a new binary, stop the exact old pair before starting another GPU pair; preserve the known int12 bundle and a concrete restart command.

## Completion and next plan

After task review and whole-branch review, merge locally under the user's standing authorization. Report this phase as resumable backend execution only. Immediately continue with the resident-state/execution-lane implementation plan from the approved design; then the scheduler and real 512K/1M concurrency matrix. The active user goal remains incomplete until the delivery route's acceptance and conditional model-source work are handled.

## Plan self-review

Spec coverage: this phase implements the explicitly CPU-testable C++ cursor foundation from section 5. It does not pretend to implement the separately specified state banks, fair Rust actor or real GPU qualification. Interfaces are owned here and consumed by the following plans. All five review focus cases are owned by Task 1; no product thresholds or dependency floors are changed. The user's latest instruction removes full S0 completion as a blanket prerequisite; the retained experiment stops remain binding.
