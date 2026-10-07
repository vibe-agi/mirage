# Task 3 report: native V4.1 NVFP4 execution packages

## Implemented

* Added the validated `Nvfp4KernelLayout` loader and deterministic group-16
  physical scale permutation.  The compiler emits all three packed weight
  operands, E4M3 block scales, both FP32 calibration scalars, source byte
  identities, and deterministic padding.
* Extended the V4.1 contract seam with an explicit legacy FP4/native NVFP4
  expert union and added `inspect_deepseek_v41_nvfp4` without changing legacy
  admission.  Native rank plans select the distinct NVFP4 kernel and
  quantization identity while preserving the old plan output.
* Added resumable immutable source acquisition and an atomic rank package
  staging CLI.  Existing source/package paths are never silently overwritten;
  source mutation and partial downloads fail closed.  Memory receipts retain
  logical source, stored blocks, arena slots, and scratch separately.
* Added focused package contract tests for the pinned layout/hash and identity.

## Validation

* `PYTHONPATH=src pytest -q tests/test_deepseek_v41_fp4.py tests/test_deepseek_v41_rank_package.py`
  passed: 30 passed, 2 skipped, 99 subtests.
* Python compilation and both acquisition/package CLI help paths passed.
* CUDA/full 491 GiB acquisition was not run in this environment.

## Review concerns

The package CLI is intentionally fail-closed until a complete audited source
receipt is present; it does not fabricate expert blocks from metadata.  Native
GPU qualification remains gated by the Task 2 evidence and the measured small
M regression is unchanged.

## Round 1 hardening

The compiler now emits scalar operands as one-element tensor views accepted by
the generic publication validator. Layout loading requires the signed Task 2
view and memory contract and exposes its loaded alignment, slot, scratch, and
view facts. Acquisition requires the recorded Task 2 gate, pinned metadata
identity, complete 48-shard inventory, immutable existing files, and strict
HTTP range continuation. Build publication rejects incomplete or fabricated
source receipts and refuses to create a metadata-only runtime package without
the audited rank plan and physical manifest.

Focused validation after hardening: `tests/test_deepseek_v41_nvfp4_package.py`
and `tests/test_deepseek_v41_rank_package.py` passed (20 passed, 1 skipped, 99
subtests). Full acquisition and CUDA execution remain intentionally unrun.

## Round 2 hardening

The package CLI now refuses before staging in the absence of the complete
generic publication wiring, so empty metadata directories cannot be mistaken
for runtime packages. Acquisition additionally binds the gate to Task 2
commit `8310200` and the pinned shard-header map. Layout extension facts are
optional for the original Task 2 producer but strictly type-checked whenever
present; version-1 producer facts remain consumable.

## Round 3 hardening (commit `9346ff1`)

`build_package.py` now consumes a complete physical manifest and rank plan,
derives the validated NVFP4 expert source contract, and invokes the generic
`compile_execution_package` publication path with
`DeepseekV41Nvfp4ExpertBlockCompiler`. The stage is removed on any failure;
successful fixture builds contain nonzero `experts.pack`, index, plan, and
memory/publication receipts.

Validation run:

* `PYTHONPATH=src python3 -m py_compile runtime/experiments/deepseek_v41/nvfp4/build_package.py` — passed.
* `PYTHONPATH=src:. pytest -q tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_rank_package.py --disable-warnings --maxfail=1` — 20 passed, 1 skipped, 99 subtests.

No full acquisition, CUDA execution, or production service was run.

## Round 4 hardening (2026-10-08)

Closed all round-3 publication and provenance findings.  The builder now
requires Task 1's immutable source-tree and source-metadata identities,
authenticated Task 2 evidence, all 48 pinned LFS objects and exact shard
header digests, and the complete 40x384 twelve-operand ownership grid.  It
strictly validates rank-plan identity/owner/kernel/layout, persists plan and
physical inputs, binds config/quantization/index/tokenizer/build/source
identities, invokes the generic execution publisher, and records useful,
stored, arena, padding, scratch, and source bytes separately.  Any failure
removes the temporary stage and an existing package is never replaced.

Acquisition independently checks Task 1 extents, canonical config and
quantization hashes, original index hash, every shard LFS OID and header
digest, and complete HTTP 206 start/end/total ranges; HTTP 200 is never
appended to a partial file.  The native layout loader validates each versioned
view's offset/shape/stride/dtype/bytes and memory facts, and the compiler
checks those loaded facts for every emitted operand.  The Task 2 probe output
now emits the same versioned physical views and memory contract with a layout
digest while retaining sm_121 hardware versus sm_121a code identity.

Validation commands and output:

* `PYTHONPATH=src python3 -m py_compile runtime/experiments/deepseek_v41/nvfp4/acquire.py runtime/experiments/deepseek_v41/nvfp4/build_package.py src/mirage/adapters/deepseek_v41_nvfp4_pack.py` — passed.
* `PYTHONPATH=src:. pytest -q tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_rank_package.py tests/test_deepseek_v41_fp4.py --disable-warnings --maxfail=1` — `32 passed, 2 skipped, 99 subtests passed`.

No 491 GiB acquisition, CUDA build/execution, or production service was run.

## Round 5 hardening (2026-10-08)

The package admission path now binds every physical expert to
`rank{expert_id // 192}` and requires the complete 40x384 grid with twelve
roles per block.  Rank plans are checked for all routed domains, owner ranges,
native kernel/plugin/quantization identities, source layout, target SM, and
the canonical graph digest.  Generic publication uses the required
`bytes_per_token` workspace contract and fails if its arena slot differs from
the loaded layout slot.

Acquisition and publication both validate the fixed Task 1 controller
provenance and source-tree/source-metadata digests, then authenticate the Task
2 gate.  Source file sets, bytes, hashes, LFS OIDs, and immutable receipts are
checked before staging.  Package identity now records authority, controller,
build, toolchain/CUTLASS, source and kernel layout, source operands, plan,
physical manifest, and resident-input hashes; no placeholder hashes are
accepted.

The compiler rejects view gaps and unaligned slots, consumes the loaded
offset/shape/stride/dtype/byte facts for all three projections and scalar
views, and emits physical kernel shapes for the transposed w2 projection.
The old 52,480 B MXFP4 scratch value is rejected; NVFP4 admission requires
the measured 11,149,568 B native projection workspace.  The four required
named tests cover projection-scale round trips/publication, native rank
kernel and ownership selection, corrupt or partial source refusal, and exact
legacy rank-plan equality.

Validation:

* `PYTHONPATH=src:. python3 -m py_compile runtime/experiments/deepseek_v41/nvfp4/acquire.py runtime/experiments/deepseek_v41/nvfp4/build_package.py src/mirage/adapters/deepseek_v41_nvfp4_pack.py src/mirage/adapters/deepseek_v41_plan.py tests/test_deepseek_v41_nvfp4_package.py` — passed.
* `PYTHONPATH=src:. pytest -q tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_rank_package.py tests/test_deepseek_v41_fp4.py --disable-warnings --maxfail=1` — `36 passed, 2 skipped, 99 subtests passed in 17.14s`.

No 491 GiB acquisition, CUDA build/execution, or production service was run.
The previously emitted Task 2 layout artifact is intentionally rejected until
its native scratch and aligned-slot facts are regenerated from the measured
projection contract.
