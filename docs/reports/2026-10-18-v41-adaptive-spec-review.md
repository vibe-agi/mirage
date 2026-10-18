# AdaptiveSpec C′ review and fixes — 2026-10-18

Reviewed the in-progress working-tree implementation. Unrelated NVFP4 kernel,
collective and multi-Spark changes were preserved. No deployment or commit was made.

## Stable-slice status

**Host-stable and default-off in the current working tree.** The re-audit found
no blocking defect in the allowed AdaptiveSpec implementation. SPECULATE and
SPEC_ADAPT still default to zero. The existing controller/wiring fixes below
were retained; this stabilization pass strengthens their host regression tests
and records the remaining shipping boundary and GPU gates.

The plan's file list is **not a self-contained export onto HEAD**: two existing
Phase B prerequisites are outside the permitted edit scope. They were inspected
and left untouched, as requested. Do not mark a file-list-only export shippable
without those prerequisites.

## Remaining findings, severity ordered

1. **P1 — Resident startup prerequisite outside the slice.** The dirty hunk in
   `runtime/experiments/deepseek_v41/serve/resident_session.hpp`, in
   `resident_config`, removes the old rejection of SPECULATE=1. `activate_rank`
   calls that function before policy setup. Omitting this prerequisite makes
   the resident adaptive arm fail startup. Present in this working tree; not
   modified or silently included in this slice.
2. **P1 — Resident pending-verify health prerequisite outside the slice.** The
   dirty hunk in `runtime/modules/tp2_serving/resident_protocol.hpp`, in
   `transition`, permits `session_health` while verification is provisional.
   Production's `ReplicaSlotModel::run` calls `observe_memory` → `peer_memory`
   before commit. Omitting the exception rejects that request. The strengthened
   two-rank test now uses real memory guards and fails when this prerequisite
   is removed in a temporary test copy. Present in this tree; left untouched.
3. **P2 — Spark qualification remains open.** Neither hostname, `spark-2a59`
   nor `spark-33bb`, resolved from this environment on 2026-10-18. Native
   CUDA/NCCL compilation, real GPU token identity and timed adaptive A/B were
   not run. Four-hit/three-verify thresholds remain unmeasured on GPU.

The P1 items are export/landing dependencies, not current-tree runtime failures.
Whole-file diffs of `v41_serve.cpp` and `prefill_bindings.hpp/.cpp` also contain
pre-existing world-size, side-gather/stream and trace work. Preserve that work
separately; select only policy includes, parsing, wrapping, fault setter/cap
handling and policy logs for the AdaptiveSpec slice. No kernel, ring, driver,
resident configuration or resident protocol file was edited in this pass.

## Findings fixed in the implementation under review

1. **P1 — Rank divergence:** only the leader observed verification results. The
   follower could retain row0 while the leader selected all. Both paths now call
   one acceptance/statistics routine exactly once per successful verification.
   Feedback uses the accepted bound before request stopping, actual verification
   width and the first-draft match. GPU usable rows and full logits already come
   from the same all-gather; rank-local cache misses and wall time are excluded.
2. **P1 — Unreachable recovery:** cold row0 kept acceptance at one, and k=1 could
   never reach the old 2.5 promotion threshold even with perfect drafts. Four
   consecutive first-draft hits now earn a three-verification all-row probe at
   k>=3. The EMA remains measured; a successful probe needs EMA>=2. Failed or
   persistently clipped probes expire and must earn a new streak. The k=1
   promotion threshold is reachable at 1.5.
3. **P2 — Fault gate violated:** all could remain enabled after k fell below
   three. Demotion now enforces the minimum k, and the serving wrapper also
   checks actual draft width after lookup/checkpoint/capacity truncation.
4. **P2 — Legacy sessions never adapted:** controller feedback/fault wrapping
   was resident-only. A shared host-testable policy now configures both paths.
5. **P2 — Adaptive miss cap was unusable:** FAULT_MAX required explicit
   FAULT=all, which locked fault selection. An unset FAULT now accepts a cap
   when both SPECULATE and SPEC_ADAPT are enabled. The existing setter preserves
   that cap across row0/all transitions, including zero. Explicit row0 plus a
   cap remains invalid. Logs show the cap even while the effective mode is row0.

The extraction's native include dependency was also added to the bindings CMake
target. Startup and closing logs report effective fault mode and lock status;
both ranks emit final counters/controller state.

No new double-failure or data race was found. The wrapper retains the original
verify failure handler; failed/invalid verification produces no feedback.
Existing outer fail-stop calls are idempotent. Controllers belong to each rank's
serial session thread; policy changes reach the driver before the next verify,
after pending verification has been committed.

## Slice inventory re-audited

- `runtime/modules/tp2_serving/adaptive_spec.hpp`
- `runtime/modules/tp2_serving/session_replica.hpp`
- `runtime/modules/tp2_serving/tests/speculation_test.cpp`
- `runtime/experiments/deepseek_v41/serve/speculation_policy.hpp` (new)
- `runtime/experiments/deepseek_v41/serve/tests/speculation_policy_test.cpp` (new)
- `runtime/experiments/deepseek_v41/serve/v41_serve.cpp`
- `runtime/experiments/deepseek_v41/serve/prefill_bindings.hpp` and `.cpp`
- `runtime/experiments/deepseek_v41/serve/CMakeLists.txt` and `prefill_bindings.cmake`
- This report.

This stabilization pass changes only the two test files, this review, the C′
status paragraph in `2026-10-17-v41-nvfp4-t2-t31-measurement.md`, and the C′
inventory row in `2026-10-17-v41-nvfp4-speculation-research.md`. No production
behavior change was needed after the re-audit. The written plan was not edited.

## Validation

- `mirage_tp2_speculation_test`: **PASS, 0 failures**; 81,280 lookup checks
  (52,648 with drafts), acceptance cases and adaptive cases. Coverage includes
  k=1 recovery, cold four-hit discovery, exact three-verify probe duration,
  successful promotion, failed/clipped probe expiration and fresh-streak retry,
  collapse, short mismatches and low k ceilings.
- `speculation_policy_test` (CMake target
  `mirage_deepseek_v41_speculation_policy_test`): **PASS, 0 failures**. Twelve
  two-rank cases cover resident/legacy, greedy/seeded sampling and
  automatic/locked row0/locked all, now with real `MemoryGuard`s on both ranks.
  Assertions cover sequential tokens and committed histories, close proofs,
  all five rank counters, identical observations/decisions/sampling, adaptive
  lookup truncation, and partial request commits without re-observation or
  replacing the accepted bound with served length.
- Six explicit width cases exercise a nondefault `fault_k_min=4`, short lookup
  input, hook width, checkpoint and capacity clipping, and a single-row fallback
  with no feedback. Environment tests include automatic zero/finite FAULT_MAX,
  explicit locks, invalid/sentinel/overflow caps, defaults and invalid switches.
  Failed/empty/oversized verify results still produce no feedback.
- Regression sensitivity was checked in isolated `/tmp` copies: dropping the
  follower kept counter, hardcoding the width threshold, removing provisional
  health admission, and shortening the probe to two verifies all compile and
  fail the expected tests. The checkout's production headers were not mutated.

Reproducible direct commands from the repository root (Clang/GCC C++20).
Resolve OpenSSL via the environment or the host package manager — do not
hardcode machine home or Homebrew prefixes in the tree:

```sh
OPENSSL_ROOT="${OPENSSL_ROOT_DIR:-${OPENSSL_ROOT:-$(brew --prefix openssl@3 2>/dev/null)}}"
OUT="${TMPDIR:-/tmp}/mirage-adapt-host"
mkdir -p "$OUT"

c++ -std=c++20 -Wall -Wextra -Wpedantic -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer \
  -I runtime/modules/tp2_serving \
  runtime/modules/tp2_serving/tests/speculation_test.cpp \
  -o "$OUT/mirage_tp2_speculation_test"
"$OUT/mirage_tp2_speculation_test"

c++ -std=c++20 -Wall -Wextra -Wpedantic -Werror \
  -fsanitize=address,undefined -fno-omit-frame-pointer -pthread -DPOLLRDHUP=0 \
  -I runtime/modules/tp2_serving -I runtime/modules/model_runtime \
  -I runtime/modules/expert_transport -I runtime/src -I runtime/include \
  ${OPENSSL_ROOT:+-I"$OPENSSL_ROOT/include" -L"$OPENSSL_ROOT/lib"} \
  runtime/experiments/deepseek_v41/serve/tests/speculation_policy_test.cpp \
  runtime/modules/tp2_serving/tp2_link.cpp \
  runtime/modules/expert_transport/transport.cpp \
  runtime/modules/expert_transport/peer_connection.cpp runtime/src/sha256.cpp \
  -lcrypto -o "$OUT/speculation_policy_test"
"$OUT/speculation_policy_test"
```

Both compile with zero warnings and run without ASan/UBSan diagnostics.
`-DPOLLRDHUP=0` accommodates the existing Linux-specific transport source for
macOS loopback; TCP is not exercised. On Linux omit that define when the
platform provides `POLLRDHUP`.

Attempted host CMake (also path-portable):

```sh
cmake -S runtime/host -B "${TMPDIR:-/tmp}/mirage-adapt-host-build" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer -DPOLLRDHUP=0' \
  ${OPENSSL_ROOT:+-DOPENSSL_ROOT_DIR="$OPENSSL_ROOT"}
```

It stopped fetching pinned nlohmann/json 3.12.0 because `github.com` did not
resolve. The direct builds above are the host gate evidence; they do not
compile the CUDA bindings. Cap preservation in `PrefillSession` and the shared
resident/legacy `run_session` call site were source-audited, not GPU-executed.

## Spark timed A/B

Rebuild both side trees (`m1-span-20261017-rank{0,1}`) from the same source
snapshot, including the two Phase B prerequisites above. Pin source/binary
hashes and the same per-rank activation, NVFP4/overlay, target manifest and admitted
resident-bank settings for all arms. Use **`--serve-session` protocol v2**;
`--generate` does not exercise this serving policy. Do not touch the live
deployment to obtain a side-tree measurement.

Common policy environment, applied to the actual server process on **both**
ranks for every arm (rank/address/activation arguments remain rank-specific):

```sh
unset MIRAGE_V41_SPEC_FAULT MIRAGE_V41_SPEC_FAULT_MAX
export MIRAGE_V41_SPEC_K=5
export MIRAGE_V41_SPEC_NMIN=2
export MIRAGE_V41_CURSOR_STDIO=0
export MIRAGE_V41_JOINT_ROWS=0

# Arm 0: sequential baseline
export MIRAGE_V41_SPECULATE=0 MIRAGE_V41_SPEC_ADAPT=0

# Arm 1: fixed-depth control (fresh process)
export MIRAGE_V41_SPECULATE=1 MIRAGE_V41_SPEC_ADAPT=0
export MIRAGE_V41_SPEC_FAULT=all

# Arm 2: AdaptiveSpec C′ (fresh process)
unset MIRAGE_V41_SPEC_FAULT MIRAGE_V41_SPEC_FAULT_MAX
export MIRAGE_V41_SPECULATE=1 MIRAGE_V41_SPEC_ADAPT=1
```

The prior timed side-tree harness also pins this common performance environment;
retain it across arms rather than letting inherited variables change the run:

```sh
# PROF = serve-session side-tree prof dir (set per host; do not commit absolute homes)
: "${PROF:?set PROF to the side-tree prof directory}"
export MIRAGE_V41_NVFP4_BATCHED_OWNER=1 MIRAGE_V41_SHARED_SPLIT=1
export NCCL_PROTO='^LL128' NCCL_MAX_NCHANNELS=2 NCCL_RUNTIME_CONNECT=0
export MIRAGE_TARGET_MANIFEST="$PROF/colsplit-target.json"
```

If the launcher merges a saved `native_env`, a shell `unset` alone is
insufficient: remove FAULT/_MAX there or supply explicit empty overrides
(`--env MIRAGE_V41_SPEC_FAULT= --env MIRAGE_V41_SPEC_FAULT_MAX=`) for OFF/ADAPT.
An empty value has the same unlocked/default semantics as an unset value.

A capped automatic arm is a separate experiment: add
`MIRAGE_V41_SPEC_FAULT_MAX=17` (or 0) on both ranks with FAULT unset. Explicit
FAULT=row0 or FAULT=all locks that mode while k can still adapt; row0 plus a
cap remains invalid. Neither cap experiment replaces the uncapped three-arm gate.

Use the same pinned tokenizer and these separate workloads: `rep` =
`("The quick brown fox jumps over the lazy dog. " * 40).strip()`, and `chat` =
`"Say hello in one short sentence."`. Pin 64 maximum new tokens, greedy
sampling, EOS IDs `[1]`, empty initial history and identical warm-up/cache
conditions. Record actual completion count when EOS stops early. Add an
identically seeded sampled correctness run before claiming sampled GPU identity.

For **each** workload run at least two repetitions of every arm: repetition 1
OFF → FIXED → ADAPT, repetition 2 ADAPT → FIXED → OFF. Restart the pair for
each arm so controller history cannot leak across arms. Match token ID arrays
and final histories/digests to OFF **within the same workload and seed**, before
considering timing. Require matching leader/follower close proofs within each
run; forward-step proofs and speculation counters can differ across arms.
Missing tokens/digests or nonzero exits fail the gate.

Close each session and capture both ranks' `verifies/rows/kept/usable/draft_hits`,
`spec_fault` and `spec_fault_locked` when verification ran (plus `spec_fault_max`
for capped runs). Require `adapt_k`, `adapt_ema_accept` and `adapt_probe` only
for ADAPT; FIXED has no controller and correctly omits these fields. Any arm
with zero verifies omits the speculation summary; record that as zero activity,
not an adaptive success. Require positive verifies in FIXED and ADAPT on `rep`
and evidence of adaptive all-row discovery there. For active verification,
missing required fields fail the gate; counters and controller state must agree
between ranks. Exclude activation/startup; report prefill/TTFT and decode
throughput separately.

## Spark SAPA evidence (2026-10-18)

Side-tree rebuild + one-pass adapt A/B harness on `spark-2a59`/`spark-33bb`
(serve sha256 `5dba00eb…`). Within-class digests match; rc0=rc1=0 for all six
arms. Rep ADAPT started row0/k=2 and closed `adapt_k=5` /
`adapt_ema_accept≈5.64` / `spec_fault=all`. Throughput: rep OFF 115.27 →
FIXED 86.3 (1.34×) → ADAPT 95.07 (1.21×); chat ~15.8 flat. See measurement.md
C′ table and side-tree `prof/runSAPA_*`. Harness still needs per-workload
digest checks and a second reverse-order repetition before it is a full gate
script; results above are recorded evidence, not a claim that the draft
harness is complete.

## Residual risks

The discovery/probe thresholds remain tuning choices. ADAPT trails FIXED on
rep by probe/verify overhead (~15 vs 11 verifies). Chat short-EOS runs may
omit speculation summaries. Controller settings are not negotiated over the
wire; matching environment settings remain required. Prod defaults stay off.
