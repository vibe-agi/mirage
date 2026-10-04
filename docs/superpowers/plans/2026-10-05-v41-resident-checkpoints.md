# V4.1 Resident Checkpoint State Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Execute V4.1 checkpoint, rollback and prefix fork against independently resident conversation states, removing the old history-swap semantics from that path.

**Architecture:** Extend the existing SessionStates store with an optional resident-state binding port. It prevalidates each state's identical geometry and caches its region addresses at construction; ordinary selection delegates a completed-boundary bind and publishes the matching region table without copying history. Checkpoints stay per conversation and share the existing bounded pool. Legacy callers continue using the old constructor behavior. The following native binding plan supplies the port with ModelSession handles and coordinated prefill bindings; it does not need a second checkpoint implementation.

**Tech Stack:** C++20, existing V4/V4.1 SessionStates and SessionCheckpoints, host behavioral tests. No new dependency or kernel arithmetic.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections 4–6 and 8; `docs/superpowers/plans/2026-10-04-v41-delivery.md`, step 2.

## Global Constraints

- Target per conversation is 1,048,576 total positions; minimum eventual deployment is 524,288. The resident port must report the real, identical allocated capacity for every state; this task never changes descriptors or manufactures processed positions.
- Ordinary state selection must not allocate, zero or copy history, or issue DeviceOps work. All region tables and checkpoint device buffers are allocated before serving. External work completion and atomic native/prefill binding are the supplied port's contract.
- Each state owns its history, generation and checkpoints. Reset or fork replaces only the target. No main/side prefix truncation or old backup/lost-state assumptions apply in resident mode.
- Prefix fork is explicit: copy only valid append-only rows below floor(position / ratio), restore the checkpoint's required rings/tails, and copy the fork checkpoint. Never copy scratch or unused future capacity. Preserve the source even when a third state is active.
- Resident mode is opt-in; legacy V4 and V4.1 swap-slot behavior and tests remain compatible. No CUDA, TP2 protocol, Rust scheduler, kernel, S0, deployment or performance-promotion change in this checkpoint task.
- Later physical admission must include checkpoint allocations and leave 8 GiB per host. The store reports its exact device allocation payload, separately from the runtime's state bank; CPU tests are not real 1M acceptance.

## Review Focus

1. Selection or reset while a layer-major checkpoint is open must fail before changing active state or publishing partial checkpoint ownership (Task 1 lifecycle tests).
2. Forking an odd ratio-2 boundary must restore open tails and copy only complete append-only rows; an even boundary must preserve the skip rule (Task 1 fork tests).
3. State geometries that differ only in region order, role, shape or scratch ownership must be rejected before any device allocation (Task 1 admission tests).
4. A failed bind must preserve active state and checkpoint ownership; a failed copy must not publish a successful fork, and allocation failure must clean all constructor-owned buffers (Task 1 failure tests).
5. Full reset of one resident state must never erase another state; poisoned-lane recovery must not silently bind another history to conceal the failure (Task 1 reset tests).

## Files and responsibilities

- Modify `runtime/experiments/deepseek_v4/v4_session_state.hpp`: optional resident port, prevalidated region tables, selection/reset/fork branches, bounded checkpoint ownership and exception cleanup needed by the new path.
- Modify `runtime/experiments/deepseek_v41/serve/v41_session_state_test.cpp`: V4.1 host state-bank integration coverage, exact byte-copy assertions and failures.
- Modify `runtime/experiments/deepseek_v41/serve/tests/prefill_driver_test.cpp` only if needed for a regression proving existing SessionCheckpoints indices follow active region addresses; prefer exercising that existing adapter in the V4.1 state test.
- Preserve `runtime/backends/deepseek_v4_ffn/tests/session_state_test.cpp` as a legacy compatibility gate. No unrelated store refactor.

## Task 1: Bind checkpoints and explicit forks to resident histories

**Interfaces** (namespace `mirage::experiments::deepseek_v4_state`):

```cpp
struct ResidentStateSnapshot final {
  std::uint64_t generation{};
  std::uint64_t position{};
  std::uint64_t max_positions{};
};
class ResidentStatePort {
 public:
  virtual ~ResidentStatePort() = default;
  [[nodiscard]] virtual std::size_t count() const noexcept = 0;
  [[nodiscard]] virtual std::size_t active() const noexcept = 0;
  [[nodiscard]] virtual ResidentStateSnapshot snapshot(std::size_t slot) const = 0;
  // Called only during store construction; native implementation may use prebuilt views.
  [[nodiscard]] virtual std::vector<StateView> states(std::size_t slot) const = 0;
  // Validate generation and retire external work before atomic native/prefill publication.
  // Failure must leave the previously active binding unchanged.
  virtual void bind(std::size_t slot, std::uint64_t expected_generation) = 0;
};
// Trailing optional parameter; caller owns the port through store lifetime:
SessionStates(SessionPort&, DeviceOps, Config, ResidentStatePort* resident = nullptr);
[[nodiscard]] bool SessionStates::resident() const noexcept;
[[nodiscard]] std::uint64_t SessionStates::generation(std::size_t slot) const;
```

`SessionPort` remains the active execution-lane interface; its reset updates the native resident generation. The resident port's snapshot exposes that new generation, while its region addresses and capacities stay immutable. The next V4.1 adapter maps deterministic slot ordinals to process-local native handles; native IDs are not TP2 wire IDs. `generation()` is available only in resident mode, validates the slot and returns the store's current checked generation; legacy calls reject rather than invent an identity.

For resident construction, require nonzero count, active ordinal 0, all positions 0 and generations nonzero, and `Config::aux_positions == 0`, `Config::side_slots == 0` to avoid mixing the two ownership modes. Slot count comes from the port. Main and other checkpoint limits retain `checkpoints` / `aux_checkpoints` (zero `checkpoints` disables all). All capacities equal SessionPort::max_positions. The supplied model layout must classify every region. Resident mode supports window, tail, append_only and scratch; reject unknown roles because their valid-prefix fork semantics are not specified. Require identical IDs/order/bytes/row widths/roles/ratios/layers/checkpoint extents across states. Persistent regions must be nonoverlapping between states; scratch addresses must be shared and never checkpointed/copied. Validate pointer extent overflow and region overlap using checked arithmetic. No backup or swap scratch is allocated; resident `aux_bytes()` and `scratch_bytes()` are zero, `swaps()` stays zero.

Ordinary select validates the port's active ordinal and cached generation, checks its active snapshot position equals SessionPort::position(), and checks the inactive target snapshot position equals its stored committed position before delegation, rejects poisoned sessions and open checkpoints, calls bind with the cached target generation, and only then changes active region selection. Same-state selection remains a no-op after consistency validation. Region vectors are preallocated and returned by reference; no strings/vectors are constructed on a successful select. On every method that consumes an active region table, fail closed if the port's active ordinal/generation no longer matches (an out-of-band reset/bind cannot use stale checkpoints). Position advances through the lane are expected; persist/check the outgoing position when selecting. The service is single-threaded at this layer; the later scheduler owns writer/source leases.

Resident reset first validates the operation and requires no open checkpoint. A healthy inactive target is selected then reset through SessionPort; update its cached generation only after successful reset, drop only that target's checkpoints/hints and set position zero. A poisoned lane may reset only its already-active state; reject an inactive target before mutation. `full` never erases another resident state. Physical CUDA/NCCL errors remain service-fatal in the following integration. If reset fails, mark the target lost and invalidate its checkpoints rather than claim its previous history remains reusable.

Resident fork validates source/target, generation, checkpoint, target capacity, nonzero checkpoint limit and no open checkpoint before writes. At position 0, perform target reset. Otherwise retain the source checkpoint identity, bind/reset only target (new generation), copy each append-only region's `floor(position / ratio) * row_bytes`, restore non-skipped checkpoint regions, and copy one checkpoint into the target's preallocated pool. Fence those explicit copies before publishing target position/checkpoint. On a copy/fence failure, attempt to drain outstanding explicit copy work before reclaiming any unpublished checkpoint buffer, discard unpublished checkpoint ownership, mark target lost with no reusable checkpoint, and preserve source state/checkpoints; the caller treats device failure as fatal. Inactive third-state bytes/position/checkpoints are untouched. No source-to-target history swap occurs.

- [ ] **Step 1: Add failing selection/reset tests.** Create a host resident port over 2 and 4 actual V4.1 layouts at small allocated capacities (e.g. 4096) with distinct rings, tails, append-only histories and one shared scratch set. Test `resident_selection_preserves_histories`, `resident_reset_isolated`, `resident_open_checkpoint_blocks_switch`, and `resident_bad_binding_is_atomic`: interleave states and run existing SessionCheckpoints captures/restore; assert exact bytes, independent positions/generations and unchanged inactive histories. Count DeviceOps allocate/copy/zero/fence and assert ordinary select changes none. Check valid addresses/region table follow selection. These are layout/ownership tests, not 512K/1M model tests.
- [ ] **Step 2: Record RED.** In a dedicated CPU project, build target `mirage_deepseek_v41_session_state_test`; record the missing resident API failure. Reuse CMake 4.3 and existing include paths rather than configuring CUDA on this host.
- [ ] **Step 3: Implement the resident port and selection/reset path.** Add the interfaces and strict initialization above, cache per-state layouts, preserve legacy default construction, and route every region consumer through the active table. Preallocate checkpoint buffers with checked totals and cleanup partial construction on any allocation failure; no serving-time device-allocation fallback is permitted for the new path. Return exact reserved checkpoint payload. Keep the existing eviction prioritization when alternatives exist; in resident mode replace the sole checkpoint so an admitted limit of one permits repeated ordinary/layer-major captures and continued checkpointing after fork. Legacy eviction behavior remains unchanged.
- [ ] **Step 4: Implement exact resident prefix fork and failures.** Add `resident_fork_copies_valid_rows` for positions 301 and 302, source/target/third-active combinations, distinct tails and poison bytes in unused rows. Compare target against an isolated restored source checkpoint and assert copy ranges stop at valid append-only rows; scratch is never checkpointed or copied (target reset may clear shared scratch), and source persistent bytes remain unchanged. Add invalid shape/order/address alias/overflow, stale generation, failed bind/reset, checkpoint allocation failure at every allocation, and copy/fence failure checks. A failure must leave no leaked device allocation or published successful target checkpoint. Existing layer-major adapter must select correct region addresses without being reconstructed.
- [ ] **Step 5: Validate and self-review.** Build and run `mirage_deepseek_v41_session_state_test`, the legacy `mirage_deepseek_v4_session_state_test`, and existing `mirage_tp2_serving_test` using the dedicated CPU project. Run `mirage_deepseek_v41_prefill_driver_test_remaining` only if its implementation or existing adapter tests change; the new focused adapter regression covers this state-store change without rerunning unrelated numerical groups. Expect every selected test PASS and `git diff --check` clean. Report exact state/checkpoint allocations, ordinary switch operations, explicit fork copy ranges and failure semantics.
- [ ] **Step 6: Commit.** Commit `feat: bind V4.1 checkpoints to resident conversation states`. Independent task review and whole-branch review follow; then locally merge per standing authorization and immediately continue native ModelSession/prefill/TP2 integration. No production concurrency claim from this checkpoint task.

## Plan self-review

This plan covers the checkpoint half of design section 4 using the already reviewed generic resident state bank boundary. All five review risks have owning tests. Native package admission, cached prefill pointers, TP2 state generation and real GPU interleave are the next dependent integration plan; Rust protocol/scheduling and full long-context/performance/24-hour acceptance follow the delivery route. No new S0 dependency or permission round is introduced. The resident port deliberately exposes slot ordinal plus generation instead of native IDs, keeping the later two-rank mapping deterministic. The test-only small capacity is stated explicitly and cannot be counted as long-context processing.
