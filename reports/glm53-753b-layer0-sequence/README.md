# N3a: real Package → ModelRuntime, consecutive layer0 positions

Status: **N3a consecutive six-state gate passed** in Release, ASan/UBSan and
device memcheck. The separate direct-intermediate and producer-negative gates
remain open; this does not qualify all nonzero operator cases or full P6.

Target: official `zai-org/GLM-5.3` FP8 at
`187fb9fff6319062325ff825627ef6db084d9bc6`, GB10/sm_121.
Architecture, public v1 contracts, numerical profile and thresholds are unchanged.

The immutable Model Package remains `7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5`,
with Plan `16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6`.
The [fresh build](build.json), SHA
`c9bfb1312a3e626dadeefa2384e8fc94dd68fd80388c595b1fd75b1d2b09c9e8`,
passed [41 Release tests](release-ctest.log) and
[41 ASan/UBSan tests](sanitized-ctest.log). These are not numerical acceptance.

The fresh [five-process position0 regression](position0-regression.json), SHA
`23972f00582da353f0a9997622ed4bbec602ea2dcf9152c181a99282236fbfb0`,
passed all original public/internal byte comparisons and lifecycle checks.
Its [memcheck](position0-memcheck.log) reports zero errors and zero leaked bytes.
The [new sequence gate](review.json), SHA
`22e01912c99c7db35112ffa448b0721eef8768f640b92daf511f2679f56a3808`,
passed all three modes. Each process completed all 260 steps. Main independently
retrieved and compared **each** 9,484,800-byte raw sequence with the frozen
expected file, including complete snapshots at positions 63 and 64. All three
have SHA `23410a0132b52e2103dc72b1aad4ba74d967717e6015cc02526ca894a1251d9e`.
Lifecycle output: [Release](release-sequence.log),
[ASan/UBSan](sanitized-sequence.log), [device memcheck](memcheck-sequence.log).
The [device summary](memcheck.log), SHA
`be43266a7d902f3876c503fc344bb7ca8b0dc750da7ca06ce64389b6b8a019db`,
reports zero errors and zero bytes leaked in zero allocations.

## Bounded contract

- Same actual 18-node layer0 Plan and 13 native Plugin factories; only token and
  position values enter the native child. No reference tensor is uploaded.
- Each process executes positions 0..64 with supplied tokens 42..106, resets and
  replays, then repeats in a new session: 260 Plan steps, two sessions, two resets.
- Observe input hidden, output hidden, residual, complete MLA cache, complete
  indexer cache and selected attention positions. One sequence has 390 states,
  9,484,800 bytes; comparison is byte-exact against the same frozen Worker.
- Verify position0 regression, sequence Release, ASan/UBSan and memcheck. Any
  differing byte, incomplete output, failed lifecycle or device error rejects.
- The private observer remains single-caller and same-stream. Existing Runtime
  completion events drain its copies; it adds no public getter or model branch.

The [unchanged reference extraction](reference.json), SHA
`6ed16cf8cd991f92469ce4062f8b188d4499637b0ba0345a5016ec58576602d7`,
expects raw SHA `23410a0132b52e2103dc72b1aad4ba74d967717e6015cc02526ca894a1251d9e`.
It selects existing Worker `52c23f08…` / archive `67188427…`; no reference rerun
or numerical-provider change. Position63→64 must preserve the completed first
physical page and write the second. The native sequence output is not an input.

Main reviewed the full Plugin and integration diffs and independently ran the
three Plugin host Release/sanitizer suites, 12 extraction tests, 11 sequence gate
tests and the 255-test core suite (245 pass, ten environment-dependent skips).
The [frozen experiment source](frozen-probe/native_main.cpp) records this candidate;
old [N2b evidence](../glm53-753b-layer0-state/README.md) is not overwritten.

## Remaining companion gates

The original Worker snapshots contain six layer states, **not** every fused
operator intermediate. This receipt does not directly compare nonzero normalized
Q, the complete 73,728-byte BF16 query, index Q/adjusted weights, valid selector
logits or defined Sparse MLA intermediate outputs. These retain their independent
[contract gates](../../docs/research/layer0-nonzero-position-contract-review.md#5-最小依赖顺序与验收边界).
Acquire only bounded new native-call captures under the same frozen numerical
profile, anchored to the existing Worker outputs; do not relabel missing tensors
as observed, rerun the old reference, or alter its thresholds. Invalid length,
future/out-of-range selected IDs and unsupported page mapping remain explicit
producer/consumer negative cases. Host admission tests alone do not prove that
device ID values are validated.

The first mismatch reported by this gate is position/state/byte order, **not**
the earliest divergent CUDA operation. A six-state equality is not permission to
skip direct intermediates, shared-indexer integration or the original P6 gates.

This is **not** generated-token inference, full-model execution, layers3/6,
position127, arbitrary paging, `N>K` selection, concurrent probe qualification,
a complete online-purity trace, or the ≤96 GiB memory ledger. At N≤65, the pinned
selector emits the causal positions followed by padding; this cannot qualify
its logits-ranking branch. M4/M5/M6 and full Build remain gated.
