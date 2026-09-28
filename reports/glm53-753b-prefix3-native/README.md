# Prefix0–3 native integration — not yet accepted

The bounded official FP8 Package is unchanged: root `a59b9e6a…`, Plan
`256540f4…`; see [C3 evidence](../glm53-753b-prefix3-package/README.md).
**C4 has not passed; corrected p0 and the normal 65-position numerical gate now have.** Original w13 repeated execution
exposed intermittent Expert numerical drift. The stage-release candidate passed
512 repeated p0 steps and the subsequent normal three-mode p0 gate. The subsequent
[actual 65-position gate](sequence-65-status.md) initially exposed a routed-output
repeat drift at the second Session's p37. That failure and the later p13
diagnostic remain retained. After the fixed w2 experiment, the new normal
Release/ASan+UBSan+LSan/memcheck schedule passes all 2,275 external roles and
260 steps per mode; [Main audit](w2-normal-three-modes-audit.json) SHA
`26404c205a00e90f793cfae67ab3ab607427ad800691c6cca1693138fb47a091`.
The old 600-second sanitizer timeout is rejected, not relabelled as success.
The [nine-process predecessor negatives](s5-nine-process-audit.json) now pass,
audit `48f9f34976ce4293ea69cc92ac172fb345296dfc78ca15d022c7a1026c163e14`.
All control frames and both deliberately rejected histories match the unchanged
external reference; three device logs contain zero errors and leaks.
The [p0/reset resource slice](p0-reset-resources.md) now passes all three modes:
actual eight cold reads followed by zero warm reads, real Lease/event/release
closure, 35 external exact roles and retirement of seven observed direct resources.
Its Main audit is `34f19a5c…`. The [260-step resource extension](sequence-resources.md)
has now also passed all three modes, Main audit `2f2dbb67…`: each records 1,067
actual full reads, 1,051 evictions, exact external numerics and real event/Lease
retirement. This is not complete C1/96-GiB resource accounting or partial-construction
failure coverage; those remain the next bounded work.
C4 remains unqualified; the historical failures below are not
current instructions to redo completed experiments or a claim of zero future risk.

## Unified p0 reference supplement

Two independent offline upstream captures now agree, including all 27 compiled
binaries. New receipt SHA:
`b614d6ce6bfefdecd029d42181500c52391a0698b5264ebf7837eba3851f7718`.
The first failed pair remains retained and was not promoted to a successful receipt.

Main independently rehashed all 496 retained files and authenticated the new
reference with the expected-only comparator. Each capture contains 15 observed
outputs and 9 unhooked outputs; original states and inherited indices still close
the original 65-position reference. That original reference was not rerun or changed.
The reviewed helper metadata transition retains profile `c5aac589…`; mathematical
precision, provider selection, rounding, and numerical gates were not changed.

The narrow **offline-only** compiler wrappers use one content-addressed source
path/cwd and a short source seed for NVCC, plus an exact file-prefix mapping only
for the pinned Triton host helper. They do not share compiled outputs. A separate
compile-only check performed 16 real compiler invocations: seven CUDA sources and
one host source, independently compiled twice, with all eight complete binary
pairs identical. It is not numerical execution evidence.

Source SHA of the reviewed capture producer:
`4798b78730987dda81a5996d48941d302929e3d3780e4442acf8da5779d3a821`.
Main independently ran 65 capture/reference host tests and 15 comparator tests.
The initially successful Release/sanitized/memcheck frames all match this new
reference in all 35 roles, but later repeat failures below prevent acceptance.

## Actual repeat failures retained

- Fixed p0 audit: reset/new-Session frame mismatch; no success receipt published.
- Independent 32-lifecycle diagnostic: lifecycle18/replay0 mismatch. Two complete
  974920-byte frames retained: correct `f28e5fc359521218ad10ff23d8422f054ebbcde31ea38cb5fa992e336f74911e`,
  differing `9e65436400c364e68f4c8760a380e2e309c736a899ba35d0349fb30a89b3693d`.
  Earliest captured calculation difference: routed Expert output, 357/6144 BF16.
  Router input, IDs, weights and shared output match. Downstream hidden/norm/logits differ.
- Added read-only, after-routed workspace observation: lifecycle4/replay0 mismatch.
  Failure raw is 2179728 bytes, SHA
  `e667b6cf4694aa7fe776d69609811ce72270c31a127772e4a8010e4062252679`.
  Both complete defined routed workspace snapshots match, including all eight
  w2 outputs. This time shared pre-add output is earliest: 701/6144 BF16 differ;
  its change accounts for downstream hidden/norm/logits. This does not erase the
  earlier routed failure. Both device checks report zero errors and zero leaks.

The two branches share the same frozen w13/w2 Driver projection binaries.
Actual receipts keep PDL=false and full 192/64-byte input-scale footprints.
No Driver/TMA-by-value or route-reduction defect has yet been established.
The already accepted QKV/q_b stage-release correction is a relevant candidate,
**not yet an established explanation or accepted fix for these projections**.

The expanded after-shared observer has now localized one first projection
difference. It copies only the defined 16640-byte shared workspace, after the
complete shared operation, into preallocated diagnostic storage. Host Release
and ASan/UBSan each passed 11 test groups; the normal target is unchanged.

- Expanded observer trial1 failed at lifecycle9/replay0: routed route2 w2 output
  differs, while shared and the retained route7 intermediates match. Raw SHA
  `87fd316ea5f566fe6bf98e0304651809b05389d99815dd67c000300b03e54a5e`.
- Trial2 completed all 64 steps. Trial3 failed at lifecycle19/replay0, with only
  route3 (Expert102) w2 workspace output changing, 5124/6144 BF16. Raw SHA
  `4b693483e03d124ed698ff95c952efb229152233a1e0f9736503f7adb2a626e8`.
  Neither failure alone distinguishes those routes' w13 from w2: the temporary
  projection/activation regions retain only route7 at the end of routed execution.
- Trial4 failed at lifecycle9/replay0. Raw SHA
  `28f00d52719e566331826943cab606ab880f20329e3239c49a7a52f24eea5a7e`.
  **Shared input FP8 and the complete 192-byte scale match, but shared w13
  output differs in 12/4096 BF16 elements**, max absolute difference
  `0.0066986083984375`. Eleven subsequent activation FP8 bytes differ; the
  complete 64-byte scale matches. Shared pre-add output differs in 2202/6144
  BF16; all routed workspace and eight w2 outputs match. Device memcheck is
  still zero errors/leaks. GPU weight readback was not captured, so this is not
  evidence ruling out every possible weight-side issue.
- Trial6 independently caught routed route7 w13 changing in 13 BF16 elements
  within `[3904,3920)`, with unchanged FP8 input and complete 192/64-byte scales;
  activation and that route's w2 then differ, while the other seven routes and
  all shared workspace match. Raw SHA
  `abc98b70d9362202bae70d13231c183e7cb5c6a404f4c8ebbd04e0039feebef8`.

The fixed follow-on diagnostic series is complete: trials1–9 contain **seven
failures and two 64-step successes** (trials2 and8), all with exactly one zero-error
and one zero-leak device summary. Trials5/7/9 also remain retained; none were
discarded when a successful round occurred. Trial4's 16-row output locality
maps to effective GEMM M rows (swap-AB `[4096,1,6144]`), not a 16-column N tile;
output locality alone does not identify the faulty K block or prove a barrier bug.
Main's [nine-trial raw re-audit](expert-repeat-diagnostic.json) records every raw
and log digest, authenticates every first frame against the frozen upstream
35-role reference, and confirms each failure frame differs from that reference.

All expanded failure raws are exactly 2213008 bytes: two 974920-byte frames
followed by two 131584-byte workspace snapshots. These are diagnostics, not
accepted native results. The full nine-trial raw/log copy is also retained at
`/private/tmp/mirage-expert-repeat-evidence.RBWgp4`; a successful round does not
supersede a failure.

The [w13 stage-release A/B](w13-stage-release-ab.md) now has independently frozen
child/root artifacts and six exact single-projection Oracle executions. Its
fixed full-Runtime matrix passed for the candidate: 8/8 processes, 512 exact p0
steps, versus six control repeat failures. Corrected original w2 is retained.
Reference arithmetic is unchanged, and no blanket scratch clearing was added.
Normal p0 now also passes Release/sanitizer/memcheck with all 35 reference roles
exact; both full CTest suites pass 47/47. Next is the actual 65-position matrix,
not more p0 replay and not full-model generation.

Raw artifacts remain on Head under `/tmp/mirage-prefix3-native.hU2S3A` and Main's
local `/private/tmp/mirage-routed-integration.7jiiSq`. Weights are not included here.
Public schemas/ABI remain v1; no full Build, M4–M6, 78-layer execution or generation
claim is made. No commit or push was performed.
