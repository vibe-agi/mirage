# V4.1 ARM Release Build Qualification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Restore a strict full ARM Release build without changing the model arithmetic or weakening the allocation-growth test, then continue hardware qualification.

**Architecture:** Repair the existing host-test allocation instrumentation at its allocation/deallocation boundary so GCC can compile the test at Release optimization with the existing warnings-as-errors policy. Serving/runtime behavior and frozen references remain unchanged.

**Tech Stack:** C++20, GCC 13 on aarch64, existing CMake and Docker build image.

**Spec:** `docs/superpowers/plans/2026-10-04-v41-delivery.md`; this is a directly observed build blocker in qualification, not a new operations project.

## Global Constraints

- Keep `-Wall -Wextra -Wpedantic -Werror` and Release optimization for the test.
- Preserve the existing memory-growth assertions and allocation-accounting meaning; do not disable the target or discard errors.
- No kernel arithmetic, model config, frozen values, dependencies, production configuration or S0 changes.
- Tests must execute the real `PromptLookup` and `ReplicaSlotModel`; no test that merely repeats the instrumentation implementation.
- Controller owns SSH/model execution. Implementer may request targeted native build/test via the controller; never stop or start remote GPU workloads independently.

## Review Focus

1. Optimized allocation/deallocation must use the same accounting contract for sized/unsized and array forms (Task 1).
2. Tracked allocations must be released exactly once even when their lifetime ends outside the measurement window (Task 1).
3. Test instrumentation must not introduce size-addition overflow or alter alignment guarantees (Task 1).
4. Allocation exceptions must remain `std::bad_alloc` and leave counters sound (Task 1).
5. The repair must compile in both local host builds and the exact ARM Release environment that failed (Task 1).

## Task 1: Repair and verify optimized allocation instrumentation

**Files:**
- Modify: `runtime/modules/tp2_serving/tests/lookup_memory_test.cpp`
- Modify if a separate allocation translation unit is the necessary fix: `runtime/modules/tp2_serving/CMakeLists.txt`, a focused helper in the same `tests/` directory.

**Interfaces:** Keep the existing test executable `mirage_tp2_lookup_memory_test` and all existing lookup/slot regression functions. Replace only the test's allocation instrumentation boundaries as needed. Prefer a narrow no-inline allocation boundary if it removes the false optimization assumptions without hiding a real defect; do not suppress diagnostics globally or per-target to obtain green.

- [ ] **Step 1: Inspect the reproduced RED.** Both native source-pinned full builds failed in `lookup_memory_test.cpp:35-36` with `-Werror=array-bounds` and `-Werror=mismatched-new-delete`. Evidence: `/home/developer/.cache/mirage-ops/v41-delivery-20261004/main-full-build-failure.json` and `main-build-rank{0,1}.log`. Explain the causal path before choosing the smallest repair; add a focused behavioral test only if a genuine uncovered allocation edge is found.
- [ ] **Step 2: Implement the boundary repair.** Keep lifetime accounting meaningful and existing thresholds unchanged. Do not touch production headers to accommodate a test-only optimizer issue.
- [ ] **Step 3: Verify the actual failing configuration.** Controller supplies updated source to both host build trees and runs `cmake --build /build --target mirage_tp2_lookup_memory_test -j 2` followed by `ctest --test-dir /build -R '^mirage_tp2_lookup_memory_test$' --output-on-failure` within the pinned image. Both hosts must compile and pass under original Release/Werror settings. Also run the local focused target and `git diff --check`.
- [ ] **Step 4: Self-review and commit.** Report exact commands/results, root cause and unchanged production/frozen behavior. Commit `test: preserve allocation tracking in optimized ARM builds`. Independent task review follows; the controller then resumes full builds and records remaining failures if any.

## Plan self-review

One affected test boundary and one existing executable; no scheduler/state-bank scope is pulled in. Actual both-host failure is the RED. The full build remains failed until the resumed full command succeeds; targeted success alone is not substituted for it.
