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
