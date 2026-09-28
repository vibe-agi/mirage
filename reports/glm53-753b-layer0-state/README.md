# Real Package → ModelRuntime: complete layer0 state at position0

Date: 2026-09-07. Official `zai-org/GLM-5.3` FP8 revision
`187fb9fff6319062325ff825627ef6db084d9bc6`, GB10/SM121. Architecture, public
v1 contracts, actual kernels, Package and numerical reference are unchanged.
This closes N2b, not full P6/M4/M5/M6 or full-model execution.

[Final gate](review.json) SHA-256:
`02bb0ad22343a64a31f936bc51994cf8b597769b4f768e0c44b74e07d724311e`.
[Build](build.json) SHA-256:
`129e0a7167bee8312ce8908aca43831438a961b1ff1b12fd4e45b3f71eb404b3`.

Actual root `7a46f36f…`, Plan `16105dc9…`: 25 Resident views and 18 nodes.
Only token42 and position0 are uploaded. Four existing Plugins are decorated
in the experiment entry, not modified: read-only copies follow the real launch
on the same stream and precede ModelRuntime's existing completion event.
Pinned host storage is allocated before activation and outlives Runtime/drain
and all callback owners. [Frozen probe sources](frozen-probe/native_main.cpp)
preserve this tested implementation independently of later sequence work.

Six internal states, totaling **145,920 bytes**, exactly match the original
Worker capture: input_hidden, layer hidden, residual, complete 83,968-byte MLA
cache, complete 16,896-byte indexer cache and 8,192-byte selected positions.
[Reference extraction](reference.json), SHA `fa857550…`, binds each actual
SafeTensors range/shape/dtype/digest to Worker receipt `52c23f08…` and full raw
archive `67188427…`. No Worker rerun or expected-tensor injection.

The original 322,056 public output bytes (final norm, diagnostic prefix logits,
greedy) remain exact. All three observed modes return the same **467,976 bytes**,
SHA `4e6b99e6ebaf06fef7e7fe92d7934504486e18ea746fae2c2c46ab2ab3061e1e`.
Both plain modes retain `d6e2734f…` from the earlier public-output gate.
Complete profiles are compared; the sole recorded difference is offline AOT
helper identity `614829…→e15f2f…`, not precision/provider/math.

Five processes pass: plain Release and ASan/UBSan, observed Release and
ASan/UBSan, and observed device memcheck. Each executes four complete steps,
two sessions and two reset replays: 20 total steps, 12 observed steps and 72
state copies. [Device log](memcheck.log): zero errors, zero leaked bytes.
[Release CTests](release-ctest.log) and [sanitized CTests](sanitized-ctest.log)
each pass 41/41, including observer host failure/lifetime tests.

Main independently passed nine extraction tests and two final-publication tests
under `python -O`. Final acceptance is only `native-gate/accepted/review.json`,
published with the existing crash-safe directory publisher; parent fsync failure
retracts it. Progress remains `completed:false`. The
[missing-tests failure](missing-tests-failure.log) and
[summary-parser rejection](summary-parser-rejection.log) are retained: the first
snapshot lacked `tests/`; the second actually passed 41/41 but the runner expected
an older CTest summary format. Neither was counted as acceptance.

Limits: this observer supports a **single sequential caller**, not thread-safe
concurrent admission. `finish()` relies on the caller's already-completed stream
event. Host tests cover missing/duplicate states, invalid shape/stride/position,
wrong session/stream, delegate/copy errors, partial cache-copy failure and drain;
these are not injected GPU faults. Platform-owned resources retire, but full
UMA/vendor-allocation and online-purity ledgers remain open. Repeated position0
is not continuous decode.

Next: [nonzero/shared contract](../../docs/research/layer0-nonzero-position-contract-review.md),
actual 0..64 supplied-token state progression/reset on the same 128-capacity
Package, then real full→shared→full layers0/3/6 and independent N>K gates.
No full Resident/19,200-Expert Build, generated-token or speed claim is made.

Raw results and immutable source/build snapshot remain on Head under
`/tmp/mirage-layer0-state.Kh6cAB`; Main's downloaded copy is under
`/private/tmp/mirage-layer0-state-tests.POZYZ9/native-evidence`. These are artifact
locations, not required permanent installation paths.
