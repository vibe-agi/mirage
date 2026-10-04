# Task 1 report: resumable SessionEngine

Status: DONE. Implemented and self-reviewed on `codex/v41-1m-concurrency-20261004`, based on `4296501`. No production, SSH, kernel, frozen-output, dependency, state-bank, scheduler, or S0 changes.

## Changed files

- `runtime/modules/model_runtime/session_backend_service.hpp`: cursor ID and budget interfaces, cursor-owned state, destination/source leases, recovery tracking, API documentation.
- `runtime/modules/model_runtime/session_backend_service.cpp`: admission, bounded advancement, cancellation, replay, sampling restoration, retirement/recovery, and `generate` compatibility wrapper. Removed the old independent prefill/generation implementation.
- `runtime/modules/model_runtime/tests/session_backend_service_test.cpp`: deterministic cursor tests and fake-model instrumentation/fault injection; existing test cases and expected protocol transcripts retained.
- This report. No CMake changes needed.

## Semantics

`begin` validates and copies the command, then acquires a destination writer lease and, for forks, a source reader lease. It makes no model mutation or observer call. IDs are engine-local, monotonically increasing, nonzero, and never reused; exhaustion is rejected. Busy writers/readers and invalid requests are rejected before mutation or cursor insertion.

`advance` validates its ID and positive budget before work, runs at most one `SlotModel::run`, accepts at most `min(budget.max_input_tokens, model.max_run_tokens())` inputs, and emits at most one output. It yields only with committed history/digest matching completed model state. Preparation is tracked once; replay from rollback, fork, or lost state uses the same bounded run path. A cursor owns its replay tokens before releasing a fork source lease, so subsequent source rewriting cannot alter a waiting replay. Loss of device state while a cursor is already yielded also rebuilds its committed prefix before continuing the pending replay, prompt, or decode feed.

Sampled-but-unemitted tokens and emitted-but-unfed tokens have distinct cursor fields. Cancellation before a pending feed preserves its output count without feeding/emitting it twice. Cancellation observed during a completed prompt, replay, or decode operation commits that operation before returning. EOS is never emitted/fed; sink rejection preserves the old completion accounting. The last output at `max_new_tokens` remains uncommitted, as before.

Each switch of executing cursor restores that request's sampling parameters before model work, including when models share a sampler. Uninterrupted advances retain the parameters and preserve existing legacy sampling-call behavior. Exceptions invalidate the sampling-owner cache even when a partially mutating setter threw before switching ownership.

`cancel(id)` only marks known cursors, and is idempotent for unknown/retired IDs. The next advance returns cancelled with no new model work. The admitted callback still fires once for a validated request cancelled before its first advance; it does not invoke `set_sampling`, `prefilled`, or any other model operation. This explicit exception to the ordinary set-sampling-before-admitted ordering preserves balanced `request_begin`/`request_stats`; the controller approved it during self-review, and both direct-cursor and stdio regressions cover it.

A terminal/error path retires its cursor and releases both leases. Unknown/retired advance IDs and zero budgets have no side effects. Model/observer failures conservatively require successful `recover` before destination reuse. `recover(slot)` invalidates that slot's cursor and any fork still holding a source lease on it, clears history, and resets; a failing reset leaves recovery required. Already captured forks retain independent replay state.

`generate` loops `begin`/`advance` with the model's original maximum chunk size; a 512-token-chunk regression confirms no implicit shrink to the new 256-token default. All calls remain on the existing calling thread, with the atomic argument providing external cancellation. No parallel model execution or scheduler is introduced.

## RED evidence

Commands below ran from `/home/developer/.cache/mirage-ops/worktrees/v41-1m-concurrency-20261004` against the controller's already configured CPU build.

After adding the nine required named behavioral tests, before implementing the interfaces:

```sh
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/cmake --build /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build --target mirage_session_backend_service_test -j2
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/ctest --test-dir /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build -R '^mirage_session_backend_service_test$' --output-on-failure
```

Actual build output (RED; make Error 2):

```text
error: ‘service::RequestCursorId’ has not been declared
error: ‘class mirage::model_service::SessionEngine’ has no member named ‘advance’
error: ‘class mirage::model_service::SessionEngine’ has no member named ‘begin’
error: ‘class mirage::model_service::SessionEngine’ has no member named ‘cancel’
gmake: *** [Makefile:251: mirage_session_backend_service_test] Error 2
```

The required CTest command then reported `1/1 ... Passed`, because the failed build left the previously built baseline executable in place. That is a stale-baseline result, not a pass of the new tests. The actual RED is the missing-API compilation failure. The local build diagnostic log is `/tmp/v41-task1-red-build.log`.

After initial implementation, the same build/test commands succeeded (`1/1`, 0.08 seconds). Additional fault-injection tests were added during self-review and run before their fixes. The shared-sampler setter failure produced a meaningful behavioral RED (CTest exit 8):

```text
session backend test failed: failed sampling switch contaminated another cursor
0% tests passed, 1 tests failed out of 1
```

The fix invalidated sampling ownership on all exceptional exits; the focused target then passed (`1/1`, 0.08 seconds).

The pre-start cancellation accounting test next produced another behavioral RED (CTest exit 8):

```text
session backend test failed: pre-start cancellation skipped admission or performed model work
0% tests passed, 1 tests failed out of 1
```

The controller-approved admission exception above fixed this without new model work. A stdio request-statistics regression was added as well.

## Final GREEN evidence

Final required target set, after all code and test changes:

```sh
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/cmake --build /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build --target mirage_session_backend_service_test mirage_token_backend_service_test -j2
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/ctest --test-dir /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build -R '^mirage_(session|token)_backend_service_test$' --output-on-failure
git diff --check
```

Actual output:

```text
[ 50%] Built target mirage_session_backend_service
[100%] Built target mirage_session_backend_service_test
[ 50%] Built target mirage_token_backend_service
[100%] Built target mirage_token_backend_service_test
1/2 Test #4: mirage_token_backend_service_test ..... Passed 0.02 sec
2/2 Test #5: mirage_session_backend_service_test ... Passed 0.08 sec
100% tests passed, 0 tests failed out of 2
Total Test time (real) = 0.12 sec
```

`git diff --check`: exit 0, no output. Final build/test logs: `/tmp/v41-task1-green-build.log` and `/tmp/v41-task1-green-test.log`.

## Coverage and self-review

Required named cases: `cursor_budget_yields`, `cursor_interleaved_matches_isolated`, `cursor_sampled_interleaving`, `cursor_cancel_pending_output`, `cursor_rollback_and_lost_state_replay`, `cursor_fork_source_lease`, `cursor_busy_slot_rejected`, `cursor_exception_recovery`, `cursor_terminal_id_rejected`.

Additional cases: `cursor_lost_state_while_yielded`, `cursor_preparation_exceptions`, `cancelled_request_statistics_are_balanced`.

Checked each yielded boundary for at most one run/output, bounded input extent, model/history equality and correct digest. Normal completion checks a single admitted/prefilled callback, result history/digest/completion accounting, literal deterministic tokens `[53, 84, 9]` for prompt `[0, 5, 6]`, and comparison with uninterrupted runs. Budgets 1, 2, 256 and legacy chunk 512 are covered; output limits 1 and greater, EOS before first output, final-prompt cancellation, between-output/feed cancellation, decode-run cancellation, cancellation during replay, odd snapshot position 3, invalid vocab/digest/capacity/budget, source mutation after capture, busy source/destination, stale/repeated IDs, recovery/reuse, and exceptions from run/reset/truncate/fork/hint/sampling are covered. Existing protocol-v2 transcript, asynchronous cancellation, request statistics and rollback/fork tests all pass unchanged.

Self-review traced terminal and error retirement, multi-reader lease counts, source capture ownership, operation-to-history commitment, sampler failures, and recovery invalidation. It found and fixed the two behavioral REDs above. The wrapper also retires its cursor if querying the legacy maximum chunk size itself throws.

No unresolved functional concern identified within Task 1 scope. The engine still relies on `SlotModel` retaining valid per-slot state or truthfully reporting `state_lost`; it does not provide resident state banks. CPU success is not GPU, 524,288-token, 1,048,576-token, or real-concurrency qualification. Those acceptance goals remain outstanding for subsequent work.

## Final review fix wave (base a5b3370)

Both Important findings in `final-review.md` are addressed together; no finding is deferred.

**I1 — transient admission refusal:** `advance` now distinguishes `RequestRejected` thrown specifically by `SlotModel::set_sampling` from other execution failures. The setter contract explicitly permits this exception only before sampling/model mutation. That path preserves committed history/digest, invalidates cached sampling ownership, retires the cursor and frees destination/source leases, then propagates the original refusal. Fresh admission succeeds once pressure clears without recovery. All ordinary setter failures and model/observer errors remain recovery-gated, including an observer that throws `RequestRejected` after work. This narrows the original report's general statement that all model/observer failures require recovery; non-mutating sampling admission is the explicit exception.

Added `cursor_sampling_refusal_preserves_history` (established source/destination history, fork leases, stale refused ID, source-writer reuse, retry without recovery, plus observer-error gating) and `sampling_refusal_retries_over_stdio` (error then successful retry with identical keep/digest, one admitted/statistics pair, no reset). Added `memory_admission_retry` in the real TP2 serving test: both local and peer H4 pressure are exercised through `ReplicaSlotModel`, `SessionEngine`, the control link, follower and stdio, with established history and unchanged rank state across refusal. The existing `pending_verify_memory` and `stdio_pending_refusal` coverage also passes.

The TP2 target exposed an existing fixture race under the approved pre-start cancellation semantics: its watchdog always reported 5 GiB, so it could cancel either request before `set_sampling`, bypassing the refusal that the test intended to assert. Its pressure fixture is now gated by request admission and disabled at request statistics completion. This retains its expected r1 cancellation / r2 refusal assertions while deterministically exercising those paths; no product threshold or expected output was weakened.

**I2 — stability acceptance:** amended `docs/superpowers/plans/2026-10-04-v41-delivery.md` to explicitly require final 24-hour observation after two hours of mixed load. Two-hour results are interim evidence; stability and overall acceptance remain incomplete until the observation is completed. This overall delivery gate does not block merging the cursor foundation. No remote experiment or observation was performed in this fix wave.

Additional changed file: `runtime/modules/tp2_serving/tests/session_replica_test.cpp`. Existing implementation/header/session tests and delivery plan were amended; this report records the single final fix wave.

### Actual RED and GREEN

Added regressions first, before the implementation fix. Build succeeded:

```sh
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/cmake --build /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build --target mirage_session_backend_service_test mirage_tp2_serving_test -j2
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/ctest --test-dir /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build -R '^mirage_(session_backend_service|tp2_serving)_test$' --output-on-failure
```

Actual RED (CTest exit 8, 0/2 passed, 0.51 seconds):

```text
mirage_session_backend_service_test ... Failed
session backend test failed: slot requires recovery
mirage_tp2_serving_test ... Subprocess aborted
terminate called after throwing an instance of 'mirage::model_service::RequestRejected'
  what(): slot requires recovery
0% tests passed, 2 tests failed out of 2
```

After the narrow exception distinction, focused CTest passed the session test but failed the TP2 fixture described above (`FAILED: H4 refuses r2 through the service`; both wire requests had zero-step cancelled results). The fixture adjustment corrected that race without changing the intended assertions.

Final GREEN after all changes:

```sh
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/cmake --build /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build --target mirage_session_backend_service_test mirage_token_backend_service_test mirage_tp2_serving_test -j2
/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/ctest --test-dir /home/developer/.cache/mirage-ops/v41-delivery-20261004/cpu-build -R '^mirage_((session|token)_backend_service|tp2_serving)_test$' --output-on-failure
git diff --check
```

```text
All three build targets succeeded.
1/3 Test #4: mirage_token_backend_service_test ..... Passed 0.02 sec
2/3 Test #5: mirage_session_backend_service_test ... Passed 0.07 sec
3/3 Test #13: mirage_tp2_serving_test ............... Passed 0.51 sec
100% tests passed, 0 tests failed out of 3
Total Test time (real) = 0.62 sec
```

`git diff --check`: exit 0, no output. Self-review traced the narrow catch scope, history/lease retention and retirement, cached-sampler invalidation, actual local/peer admission ordering, unchanged ordinary-error recovery behavior, and 24-hour plan wording. No unresolved concern remains in either finding. CPU results still do not qualify GPU capacity/concurrency or the final observation gate.
