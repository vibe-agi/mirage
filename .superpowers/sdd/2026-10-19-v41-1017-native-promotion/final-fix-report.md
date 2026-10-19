# Native 1017 final recovery fix wave

The two P1 findings in `final-review.md` are addressed in implementation commit **`d0d260a35d6885fc2e10a9b6d8871de2089fa878`**, on approved authority baseline `5ea6a35`. This is one focused recovery fix wave; the seven completed implementation tasks were not redone. This report is committed separately after the tested implementation.

## Approval preservation

Native same-path finalization now requires `finalization.approved_acceptance`, a descriptor with exactly `path`, `bytes`, and `sha256` for the original destination completion. The native byte-snapshot reader authenticates the retained original and the owning destination's actual `destination-completion.json` before acceptance-first observation. Recovery uses the existing profile, binding/stat, release metadata, source-identity and exclusion checks. It never invokes the full `_package_observation` path, rebinds a payload, publishes a destination, or manufactures a replacement approval.

Operator admission and preparation join approval rank, package, MemTotal and target model/activation byte hashes to the pinned recipe/release. Exact canonical JSON comparison distinguishes booleans, integers and floats. Preparation retains the approved host acceptance; generation validation and owning-host observation check it again. Current-generation validation also retains the original target and finalization facts. Native initial non-reuse finalization is separate, rejects the recovery descriptor, and performs the full portable payload audit before copying; its source-operation bound remains 7200 seconds.

Real small native package regressions reject changed/resealed binding/profile/receipt bytes and byte-identical payload inode replacement followed by rebinding. Integrated preparation rejects those changes before controller start/publication. The unchanged destination is reused twice after disposable incoming trees are removed, with retained metadata; that positive test forbids `_package_observation` and opening non-JSON model payload files during recovery.

### Recipe usage

After separate initial finalization, copy each original `destination-completion.json` **verbatim** into retained metadata; do not reserialize it. Put its descriptor in that host's `finalization.approved_acceptance` and its parsed original value in `host.acceptance`. Retain the descriptor path controller-readable and at the same path on its owning host, alongside existing retained source-verification and package-inventory descriptors. Set `reuse_same_path=true`, and set `source_stage` to the finalized destination. Target package/activation hashes must already be the approved destination byte hashes. This adds no supervisor config fields and does not change the eight-field native supervisor pin object.

## Bounded ownership lifecycle

The small native-only `native_lifecycle.py` helper owns the preparation process boundary and durable attempt barrier. Existing SSH command construction, guards, controller startup and stop authority remain in their existing owners. Legacy `subprocess.run(...timeout=900)`, argv and environment remain unchanged.

- Native recovery preparation and observation have a **300-second metadata child bound** and **15-second transport allowance**. Initial non-reuse copying is excluded from this shorter path.
- Preparation, including both validations before durable controller notification, is bounded at **2205 seconds**: six serial host operations plus one local metadata allowance, each budgeted at 315 seconds.
- On the durable controller callback, the operator switches its timer to the admitted **`ready_seconds + request_seconds`**. The parent start bound is **`2205 + ready_seconds + request_seconds`**. Bounds are finite integer facts checked at operator admission.
- Parent expiry sends TERM to its owned, unreaped operator group and allows **150 seconds** for cleanup, then KILL/reap where still owned. Child helpers use a 5-second TERM allowance; forced reaping and group-absence checks are separately bounded at 5 seconds each. A reaped numeric group is never blindly signaled: uncertain group survival becomes a durable closure barrier.
- Remote watchdogs independently bound input receipt and the operation, ignore SSH-session SIGHUP, and write closure only after child reaping and process-group absence. Parent/SSH loss therefore cannot silently authorize another attempt. No real SSH command was exercised by these tests.
- Before spawn, the supervisor durably writes `base/native-start-attempt.json` with attempt nonce and intended controller state path. Direct operator starts use the same barrier. The operator holds the separate `.owner.lock` through preparation and cleanup, so another supervisor cannot reconcile a live attempt.
- Pending host operations are recorded before dispatch. The owning host writes `host.state_root/native-preparation/<operation-id>.json`. Only an explicit closure acknowledgement removes a pending operation. A surviving local process group is retained as an unconfirmed group; reconciliation only observes it, never kills a potentially reused numeric group.
- If durable `ownership.json` exists, failure/reconciliation invokes existing `stop_generation`, including cases where controller notification never reached the parent. Unconfirmed host operation, local process group or generation stop keeps the attempt open and blocks another start. Supervisor ticks can reconcile later acknowledgements after the live operator releases its lock.

A missing remote record stays unconfirmed: absence is not proof that a lost dispatch cannot run. Operators must investigate retained records and owned generation state, not delete the barrier to force a retry. The chosen bounds are admission limits, not measured recovery performance. Root must measure actual cold/warm recovery before cutover.

## Verification

RED: the prior implementation accepted resealed local metadata, a missing approval, changed completion bytes and a boolean-rank approval (four expected rejection failures); initial-copy descriptor rejection also failed before implementation. The new lifecycle tests failed because that authority did not yet exist. The inode/rebinding regression initially exposed a missing required test-helper argument; that setup error was corrected, and the final regression passes. Test setup errors are not counted as bypass evidence.

Final portable gate (macOS): **258 passed, zero failed/skipped**, 55.60 seconds:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_release.py tests/test_deepseek_v41_native_deploy.py tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_native_lifecycle.py tests/test_deepseek_v41_nvfp4_supervisor.py -q
```

Final affected lifecycle gate after the last process-group ownership refinement: **151 passed, zero failed/skipped**, 13.20 seconds:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_lifecycle.py tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_nvfp4_supervisor.py -q
```

Coverage includes fake-clock preparation exceeding 900 seconds within the native bound, successful controller transition, real short preparation-alarm cancellation before launch, real inert-process timeout/reaping, independently bounded stalled watchdog input, durable remote acknowledgement reconciliation, no retry before confirmed controller/child closure, unreaped-group blocking, and the exact legacy timeout/argv/environment contract.

The attempted complete affected chain, including the existing Linux-dependent deployment suite, returned **425 passed / 47 failed / zero skipped**, 62.80 seconds on macOS:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_release.py tests/test_deepseek_v41_native_deploy.py tests/test_deepseek_v41_nvfp4_deploy.py tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_native_lifecycle.py tests/test_deepseek_v41_nvfp4_supervisor.py -q
```

All 47 failures were in unchanged `tests/test_deepseek_v41_nvfp4_deploy.py`, reaching unavailable Linux `renameat2` / `CLOCK_BOOTTIME` paths. No Linux API was stubbed to claim this gate passed. Root must rerun this full command on Linux at the committed head, including the new lifecycle test file. Counts for this attempted chain precede the final added lifecycle regressions.

`git diff --check`, staged diff checks, Python syntax compilation without bytecode publication, and changed-source literal home-path checks passed. No tracked content contains an implementation-host home path introduced by this wave.

## Remaining gates and scope

Scoped independent re-review, root's actual Linux gates, source freeze, native runtime builds, and exclusive physical qualification/recovery remain outstanding. CPU tests do not establish CUDA correctness, reserve safety under the full model, cutover readiness, or real recovery latency. Existing Linux guard/stop behavior is used by this fix and still needs the real Linux gate.

No subagents, SSH/network operations, GPU/model jobs, native builds, services, installs, pushes or original-checkout edits were performed. The root-owned untracked research report was left untouched. The worktree contains the committed fix/report plus that pre-existing untracked report only.
