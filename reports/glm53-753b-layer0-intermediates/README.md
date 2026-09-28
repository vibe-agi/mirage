# Layer0 nonzero intermediate companion gate

Status: **positive companion gate accepted in Release, ASan+UBSan and device
memcheck**. Two independent original-call captures and all three Mirage runs
agree byte-for-byte. Producer-negative gates remain open.
This supplements, and does not replace, the
[accepted 65-position six-state gate](../glm53-753b-layer0-sequence/README.md).

Official GLM-5.3 FP8 revision `187fb9fff6319062325ff825627ef6db084d9bc6`,
Model root `7a46f36fa0e301e01cdd040be5172e744e469474040abc5c0e5f8422419fb2c5`,
Plan `16105dc933667b84cc36a1ff348f2f99f79f0a4e6187db4f9c1ddcc159aac6e6`.
Architecture, v1 ABI, source weights and frozen numerical profile remain unchanged.

## Source-bound build

[Build receipt](build.json):
`5504f5d7027f247ea7f8511d6346cb57938281753e00687ed35850ebb0b017f4`.
Both Release and ASan+UBSan passed **42/42 CTests**, with `--no-tests=error`.
Main independently checked all 497 recorded source hashes against the local tree.
The resumed build records its preserved seed receipt `f091e275…`; it is not
described as two independent from-scratch compilations. Kernel arithmetic is unchanged.

The failed GCC `std::span` parsing attempt and the later missing-runner import
attempt are retained separately on Head. The test now uses unambiguous C++
initialization and a valid empty-span negative instead of constructing a span
over an invalid address range; raw launch-pointer overflow negatives remain.
Build now checks the actual offline gate's `--help` entry before compiling,
so a source snapshot missing its existing helper cannot reach this stage unnoticed.
Neither failed attempt produced a numerical acceptance receipt.

## Actual reference evidence

- [First capture](capture-first.json):
  `a2c9fc838ebc83fc26347da37cf88df7904d94239ab06c0476b03c55b34e3c2e`.
- [Independent capture](capture-second.json):
  `bd6846268a4606eb1a47391a6e0a0a51949e1d17ca0ac014fea4330779569076`.
- Each isolated process restores only the **previous** complete layer0 cache
  from original Worker `52c23f08…` / archive `67188427…`, at positions 1/63/64.
  It runs the original layer unhooked and then observed. All six post-states in
  all twelve runs match that unchanged Worker byte-for-byte.
- All 21 actual finalized layer operands and the Package RoPE prefix are checked.
  Ten original logical views per position are captured: normalized Q, complete
  73,728-byte query, index Q, adjusted weights, valid logits, Top-K, active
  mid-out, mid-LSE, Sparse output and output-LSE. Main separately compared all
  **30 raw artifacts**, plus both processes' source/profile/library identities.
- Norm cubin: `c0c8b7294ca5e4c2e1028f6a054cc0c1e434a607975e4ef1d1baf54105bef48a`.
  Query cubin: `674f22379bf1f4117331f5aa705faddcabe7f81c18db70f04d08e0f7dbc7ddb0`.
  Both cubin and PTX hashes match between independent processes and positions.

These are **offline restored-history original-call fixtures**, not another
continuous reference, generated-token run, or Mirage input. Current post-state
bytes are comparison-only. The original 65-token reference was not rerun or edited.
The retained raw artifacts/compiler caches remain in the two immutable Head capture
directories; these JSON files retain their original relative artifact names.

## Review corrections, without changing model math

The new observer must not assume the old isolated operand probe's allocations:

- Original RoPE tables have 1,048,576 rows; the Package has a bounded 128-row
  prefix. Only metadata for the full tables is observed, never a 134 MB copy.
- Original Norm receives the full 128×2048 Top-K buffer; the selector receives
  its first row. Their backing allocation must be the same.
- Original normalized Q preserves row stride 2624 via `empty_like(q_c)`, with
  only 4096 defined bytes. The isolated Package probe used row stride 2048.
  Only this known runtime-scalar admission difference is recorded in the new
  observer; actual arguments, historical helpers and numerical kernels are unchanged.
- Adjusted weights similarly preserve row stride 160 with 128 defined bytes.
- Updated shared reader/QKV binding hashes are admitted explicitly in the new
  source checker; historical producer receipts remain immutable.
- Actual six-state dtype and shape are verified before comparing raw hashes.

Failed attempts are retained separately; no failed capture published an accepted root.

## Accepted native comparison

[Joint gate receipt](review.json):
`a31e5b7bb9dc29c2cc8f10ae64427867026773bb970ed6bb1d506a26f4af9f27`.
All three modes produce exactly **10,150,308 bytes**, SHA-256
`c4c3763a353a947d58db93773af3c7759fbc6c8e9fc9fffb716de049db3c29c7`.
Main independently reconstructed the expected stream from the unchanged original
six-state archive and the raw companion captures, without calling the gate's
comparison module, and compared all three complete downloaded native outputs.

The new private C++ observer composes the old six-state observer, delegates to
each real Plugin once, and copies on the same stream before the existing event
is drained. Native inputs remain only token IDs 42..106 and positions 0..64.
Each process executes the actual full 18-node Plan for 260 steps over two sessions
and two reset replays, starting from empty native KV, **not** restored reference
caches. Each session executes positions 0..64, resets, then repeats those positions.

The output contains all 390 original states and 33 selected intermediate roles:
10,150,308 bytes. It copies only defined logits and per-head active Sparse split
0; the unused logits capacity is diagnostic zero padding. Undefined Sparse
planes are not copied. Device-generated selector/Sparse lengths must equal p+1.

Main reviewed the complete new C++/comparison diffs, independently ran host tests,
checked all source-bound build hashes, and verified the native evidence. The joint
gate rejects mismatching bytes, lifecycle failures, sanitizer diagnostics and
device errors; first divergence is packed-output order, not CUDA causal order.

- [Release CTests](release-ctest.log) and [ASan+UBSan CTests](sanitized-ctest.log):
  **42/42 each**, not a no-tests-success result.
- [Release native](release-native.log), [ASan+UBSan native](sanitized-native.log)
  and [memcheck native](memcheck-native.log): 260 full Plan steps, two sessions,
  two reset replays, caller events drained and platform resources retired.
- [Device memcheck](memcheck.log): **0 errors, 0 bytes leaked in 0 allocations**.
  No ASan/UBSan diagnostic was reported.

Raw outputs are retained on Head under
`/tmp/mirage-nonzero-intermediates.EVuM02/intermediate-gate/` and in Main's downloaded
`/tmp/mirage-nonzero-final.FGs58w/intermediate-gate/`. Raw binary files are not copied
into Git. Their hashes and per-position/role comparisons are in the joint receipt.

## Remaining gates

Invalid length/future/out-of-range device IDs, nonlinear page mapping, position
127/128, shared layers3/6, N>K and original P6 remain separate open gates.
The receipt explicitly leaves producer-negative, position127, N>K, layers3/6,
full memory/purity ledgers, complete Target execution and generation unqualified.
No full Build, M4/M5/M6 completion or performance claim follows from this gate.
