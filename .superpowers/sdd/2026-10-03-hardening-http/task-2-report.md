# HTTP Task 2 implementation report

Status: DONE. Base: `83d987a6149829e4a18261d3fee94f6a7b05d6c8`.
Worktree: `/home/developer/.cache/mirage-ops/worktrees/codebase-hardening-20261003`.
Branch: `codex/codebase-hardening-20261003`.

## Implementation

- Preserved the asynchronous public `serve_router<F>(Router, SocketAddr, F)` API and its result type. The private `serve_until<F,S>` owns the injected signal and cleanup futures without adding `Send`/`'static` constraints to them.
- One signal starts both Axum graceful drain and backend cleanup. A 130-second timeout surrounds the whole post-signal wait. The deadline does not run during normal serving. Server and backend failures are combined; a completed backend error is retained if HTTP subsequently times out. Incomplete cleanup/drain never returns success.
- Bind failure also runs bounded backend cleanup and retains both errors. Axum 0.8.7's TCP listener retries accept errors and its serve future currently returns `Ok`; the early-serve-completion branch nevertheless starts cleanup and merges the serve result.
- A private Axum listener/I/O wrapper wakes and fails connection I/O when the owning server returns. This closes timed-out accepted sockets and drops their pending SSE bodies in a caller-owned runtime. It delegates normal TCP reads/writes, including vectored writes, directly; there is no proxy loop, dependency, or public API.
- Backend graceful wait remains 120 seconds. After requesting kill, shutdown waits at most another 5 seconds for the existing child watcher. Timeout/watcher failures remain errors, and kill-result diagnostics retain the observed exit detail rather than claiming an unobserved successful reap.
- The real-process regression exposed a second ownership bug: an active `BackendRun.cancel` closure retained an mpsc sender, so dropping only `self.commands` did not close backend stdin. Shutdown now sets `liveness.closing` first, removes admission to the writer, then notifies the writer to close its receiver and drain already-queued commands in order. Active cancellation handles cannot keep stdin open. A stalled write still reaches the same kill/reap fallback. Generation reservation lifetimes and F1 code were not changed.
- Per controller clarification, the binary explicitly owns its Tokio runtime. After asynchronous serving/cleanup returns, `shutdown_timeout(Duration::ZERO)` prevents default runtime destruction from adding an unbounded wait for `spawn_blocking`. The original success/error result reaches `main` unchanged. Unfinished blocking tasks are **not forcibly cancelled**: their threads may continue until the process exits.

## Behavioral TDD evidence

All Cargo commands used this environment, the same lockfile, and the task worktree:

```sh
export PATH=/home/developer/.cache/mirage-m9/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin:$PATH
export CARGO_HOME=/home/developer/.cache/mirage-m9/cargo
export CARGO_TARGET_DIR=/home/developer/.cache/mirage-ops/codebase-review-20261003/rust-target
```

Logs below are in `/home/developer/.cache/mirage-ops/codebase-review-20261003/`.

### RED: server lifecycle before fixes

Extracted the required private helper while preserving the old sequential server-then-cleanup behavior. Its test deadline argument was initially unused. No missing API or compile failure was used as RED.

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml shutdown
```

`task-2-red.log`:

```text
test server::tests::shutdown_preserves_backend_outcome ... ok
test server::tests::shutdown_runs_after_bind_failure ... FAILED
  bind error bypassed backend cleanup
test server::tests::shutdown_starts_with_live_sse_and_bounds_drain ... FAILED
  backend cleanup did not start while SSE remained open
test server::tests::shutdown_bounds_backend_cleanup ... FAILED
  backend cleanup exceeded total deadline
test result: FAILED. 1 passed; 3 failed; ... finished in 1.09s
```

The SSE used a real TCP listener, emitted an event, and then stayed pending. The outer watchdog aborted the server on failure. The endless cleanup future likewise had an outer timeout.

### RED: unbounded runtime destruction

First replaced `tokio::main` with an equivalent private owned-runtime helper that still used default runtime drop, then ran:

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --bin mirage-model-server shutdown
```

`task-2-runtime-red.log`:

```text
test tests::shutdown_runtime_does_not_wait_for_blocking_work ... FAILED
runtime drop waited for live blocking work; child killed/reaped
test result: FAILED. 0 passed; 1 failed; 1 ignored; ... finished in 2.03s
```

The child waits for an acknowledgement sent *from inside* its blocking task before returning its async result. That task then parks forever. The independent parent polls process exit, kills and reaps it on the two-second watchdog, and fails. This is a behavioral default-runtime-drop failure, not an unstarted blocking task or a compile failure.

### RED: reap after kill was unbounded

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --lib shutdown_bounds_reap
```

`task-2-reap-red.log`:

```text
test session_backend::tests::shutdown_bounds_reap_after_kill ... FAILED
Err(Elapsed(()))
test result: FAILED. 0 passed; 1 failed; ... finished in 0.03s
```

A live test watch channel never publishes exit status. Paused Tokio time advances the real 120-second graceful policy and the outer 126-second watchdog. The old implementation did not return after kill; the fixed implementation reports reap timeout at exactly 125 simulated seconds and issues a kill notification.

### Additional RED: active cancellation sender prevented stdin EOF

After parallel HTTP/backend shutdown was implemented:

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test shutdown
```

`task-2-input-close-red.log` (preserved from the initial `task-2-process-green.log`):

```text
test shutdown_sigterm_starts_cleanup_with_open_sse_and_preserves_exit_status ... FAILED
SIGTERM shutdown timed out: [mirage] deepseek-v4.1 frontend ... backend=test/shutdown ...
```

The service's real protocol-v2 child waits for stdin EOF before exiting. An open SSE owns an active engine run and its cancellation sender. Starting `shutdown()` alone was insufficient until the writer explicitly closed its receiver. The watchdog cleanup killed the owned backend while the service could still reap it, then killed/reaped the service. The initial sibling mock test also encountered a test-client `Interrupted system call`; the client now retries `ErrorKind::Interrupted` under its wall-clock watchdog. That incidental failure was not used as implementation RED.

One intermediate GREEN compilation needed the private drain oneshot's `::<()>` annotation. That was corrected and was not treated as TDD evidence.

## GREEN and final validation

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml shutdown
```

`task-2-shutdown.log`: **10 passed, 0 failed, 1 ignored helper**. Includes:

- Four server tests: real never-ending SSE for both backend success and failure; cleanup timeout; backend result preservation; bind-error cleanup/error combination. The SSE server remains alive beyond its 200ms budget before signal, starts cleanup with the stream still open, returns an error within one second after signal, and closes the socket/listener/body while the caller runtime continues running.
- Three backend tests: exact 120+5 policy with a nonreporting watcher; an actual unresponsive shell/exec-sleep child killed and reaped (only the grace timer is advanced); an actual EOF-driven child whose `BackendRun.cancel` is kept alive until after successful shutdown and exit-status assertions.
- One parent process test executing both success and error runtime-child outcomes. Confirmed blocking-task entry, bounded child exit, and result preservation. The helper itself is intentionally ignored by the ordinary harness and invoked twice with `--exact ... --ignored` by the passing parent.
- Two Linux real-service integration tests: SIGTERM with an SSE client retained until process exit, EOF-driven backend exit codes 0 and 7, and the existing `mirage-mock-backend` binary. Tests verify service success/failure, watcher exit evidence, and absence of the recorded backend PID in `/proc` after service exit. No production deadline/test knob is exposed. Logs are captured and printed only on failure.

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --test backend_death --test http --test stdio
```

`task-2-related.log`: **38 passed, 0 failed** (7 backend death, 30 HTTP, 1 stdio), no compiler warnings.

```sh
cargo test --locked --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml
```

`task-2-full.log`: **118 passed, 0 failed, 9 ignored**, no compiler warnings. Full suite run once after focused work. Breakdown: library 66; binary runtime parent 1 (1 helper ignored); admission 9; backend death 7; fixture tests 2 (1 ignored); HTTP 30; shutdown integration 2; stdio 1; C++ interop 1 ignored; real-tokenizer 6 ignored. The eight pre-existing ignores are unchanged; the ninth is the explicitly watchdog-driven helper above.

```sh
git diff --check
git diff --exit-code -- runtime/services/deepseek_v41_agent/Cargo.lock
```

Both clean. No dependency/lockfile changes. The pinned toolchain does not contain `rustfmt`; formatting was inspected/adjusted manually, and no formatter pass is claimed.

## Files changed

- `runtime/services/deepseek_v41_agent/src/server.rs`
- `runtime/services/deepseek_v41_agent/src/session_backend.rs`
- `runtime/services/deepseek_v41_agent/src/main.rs`
- `runtime/services/deepseek_v41_agent/tests/shutdown.rs`
- This report.

## Self-review and limits

Reviewed the complete source diff, timeout result paths, signal ownership, receiver closure ordering, accepted-socket ownership, process cleanup watchdogs, and the binary's result propagation. Corrected kill diagnostics so they do not claim a reap when the watcher fails. Kept the active cancellation closure alive explicitly in its regression. Forwarded vectored writes in the I/O wrapper. No remaining implementation concern found.

The task's 130-second total policy is tested through the same private serving function with a 200ms injected deadline; backend 120/5 policy is exercised with paused time plus a real child kill/reap. We did not spend 130 wall-clock seconds or use a production/GPU backend. Timers assume the async runtime can run; this does not claim to interrupt arbitrary synchronous code or forcibly cancel blocking preprocessing. A backend that cannot be reaped in five seconds yields an explicit error, not a claim that it was reaped.

New process tests are Linux-specific (`/proc` ownership/reap checks); all operated only on children they started. No SSH, production operation, original-checkout access, push, merge, subagent, or independent reviewer. No native/C++/Python or separate text_frontend C FFI rerun was needed; those prior results remain as supplied by the controller.

The pre-existing deferred Minor remains: five mock-backend diagnostic lines from the unchanged stdio suite appear at `task-2-full.log:192` (prior pointer `task-1-full.log:175`). New shutdown integration output is captured on success. Final review should triage the existing stdio noise; it was not swept into this task.
