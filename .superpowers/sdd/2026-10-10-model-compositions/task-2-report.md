# Task 2 — configurable NVFP4 replacement and base-only publication

Status: implemented; affected suites pass. Controller-only work, no GPU/model-quality claim.

## Changes

- Public `make_nvfp4_overlay_manifest(..., composition: CompositionLock | None = None)` and `inspect_nvfp4_native_overlay(..., composition: CompositionLock | None = None)` retain their no-composition behavior. Selected calls derive layers, changed-byte count, filename, repository/revision and exact expected file/header/tensor inventory from the lock. Registered resident/graph/operand/kernel geometry remains fixed; the subset must contain paired supported weight/scale tensors. Actual patch payload hashing, header validation, independent per-rank row/column-half hashing and unchanged-complement verification remain mandatory.
- Selected filename flows through the manifest, `TensorRecord`, inspection shard inventory, resident source provenance and temporary source links. A safe selected filename equal to the historic internal `base-resident.pack` alias gets a distinct internal base alias, preserving the selected patch filename itself.
- `_SourceContract` carries the whole composition. Selected NVFP4 provenance verifies the actual raw config, quantization and index files against the source lock, checks semantic profiles, matches on-disk `source-lock.json`, package provenance/source authority/authority digest, normalized layout, tokenizer, rank and kernel/slot/scratch/ABI facts. A different compatible base repository/revision works without changing production identity constants. Existing legacy NVIDIA pins remain in effect when composition is omitted.
- `publish_nvfp4_profiles(stage, patch: Path | None, *, ..., composition: CompositionLock | None = None)` publishes both ranks atomically to an absent output directory. A null overlay requires `patch=None`; a selected overlay requires the actual matching patch. `--composition-lock` selects the whole lock, and `--patch` is optional only for base-only recipes.
- Base-only publication verifies the original package payloads/binding, checks mounts against the exact package mount inventory, independently copies the stage, regenerates local binding and profiles, and preserves native model identity and all resident/expert payload bytes. It emits no overlay manifest, provenance or verification document. Copies are independent, not hard links; original inode/ctime bindings remain usable. Rule-H geometry, 1M positions, 1..8 histories, memory observations and accounting formulas are unchanged.
- Profile preparation and validation accept optional `composition=`. Their deployment hashes include source/composition lock files when present. `_stage_documents` uses the explicit selection instead of assuming an overlay repository name. Patches can also use the base repository/revision as their repository identity; derived native revision/layout still identify the transformed package.
- `stage.bind_nvfp4_stage(..., composition=None)` writes the full rank lock and puts its digest in completion; rollback includes the newly generated lock. `stage.validate_nvfp4_stage_pair(..., composition=None)` checks both rank lock documents and completion joins. The bind and check-pair CLIs accept `--composition-lock`; plan/assemble continue consuming only `.source`. Pair admission rejects missing explicit selection when rank composition locks exist.

## Published documents and exact receipt schema

New paired publication writes:

- `<output>/composition-lock.json`: the selected portable lock, via the existing immutable writer.
- `<output>/rank0/composition-lock.json` and `rank1/composition-lock.json`: the same lock.
- `<output>/rank0/composition-receipt.json` and `rank1/composition-receipt.json`: exact schema below.
- `<output>/publication.json`: existing paired publication schema plus `composition_sha256` and `composition_receipts: {"0": SHA256_OF_RANK0_RECEIPT_FILE_BYTES, "1": SHA256_OF_RANK1_RECEIPT_FILE_BYTES}`. Existing `deployment_sha256` canonically hashes the whole publication excluding itself, so it includes these joins.

Each rank composition receipt is exactly:

```json
{
  "schema_version": 1,
  "kind": "mirage.nvfp4-composition-receipt",
  "composition_sha256": "CANONICAL_FULL_LOCK_DIGEST",
  "source_lock_sha256": "CANONICAL_SOURCE_LOCK_DIGEST",
  "tp_rank": 0,
  "model_index_sha256": "SHA256_OF_model/model.index.json_FILE_BYTES",
  "files": {
    "activation.json": "FILE_BYTES_SHA256",
    "binding.json": "FILE_BYTES_SHA256",
    "config.json": "FILE_BYTES_SHA256",
    "hf_quant_config.json": "FILE_BYTES_SHA256",
    "kernel-layout.json": "FILE_BYTES_SHA256",
    "memory-budget.json": "FILE_BYTES_SHA256",
    "model.safetensors.index.json": "FILE_BYTES_SHA256",
    "model/model.index.json": "FILE_BYTES_SHA256",
    "mounts.json": "FILE_BYTES_SHA256",
    "nvfp4-profile.json": "FILE_BYTES_SHA256",
    "package-identity.json": "FILE_BYTES_SHA256",
    "source-lock.json": "FILE_BYTES_SHA256"
  },
  "replacement": null
}
```

These twelve file entries are required for base-only. Base-only rejects any `overlay-manifest.json`, `overlay-provenance.json` or `overlay-verification.json`. Other historical source/assembly documents may be retained by the base stage copy; they are not substitute authorities or required receipt entries.

For patched output, `files` additionally requires the exact byte hashes of all three `overlay-manifest.json`, `overlay-provenance.json`, and `overlay-verification.json`; `replacement` is required and exactly:

```json
{
  "sha256": "SELECTED_PATCH_FULL_FILE_SHA256",
  "transform": "tp2-rowwise-column-halves-v1",
  "manifest_sha256": "CANONICAL_OVERLAY_MANIFEST_DIGEST"
}
```

The existing overlay manifest carries actual selected repository/revision/filename, full extent/hash, header hash, exact tensor extent/type/shape inventory, full tensor hashes and independently derived rank-half hashes, plus rank base content hashes and the transform. The receipt has no independent self-digest: the common publication hashes its exact file bytes. Rank receipt verification rederives and compares the complete expected object, so missing/extra fields and absent-vs-null replacement fail. JSON duplicate keys fail in the shared reader.

## Public consumer APIs for Task 3

```python
from mirage.adapters.deepseek_v41_native_overlay import (
    verify_nvfp4_composition_receipt,
)
# Installable src-only entry point; if omitted, composition is loaded strictly
# from this rank's composition-lock.json.
rank_receipt = verify_nvfp4_composition_receipt(
    rank_stage, rank=0, composition=selected_lock,
)

from runtime.experiments.deepseek_v41.nvfp4.prepare import (
    verify_nvfp4_composition_publication,
    validate_nvfp4_profile,
)
# Build/paired handoff admission: reopens both ranks and common lock/publication.
publication = verify_nvfp4_composition_publication(
    paired_output, composition=selected_lock,
)
# Single-rank startup can combine receipt verification with stage-aware profile
# admission, using the actual normalized kernel layout.
validate_nvfp4_profile(rank_stage, profile, layout=layout, composition=selected_lock)
```

Rank receipt verification checks the actual model package (full payload hashes), resident/expert descriptors and hashes, current local binding, exact source lock/raw source metadata/package identity, mount inventory, activation/budget model-root joins, and optional replacement identity/inventory/transform/provenance/rank-slice/source/layout joins. It hashes all required rank documents. It does **not** replace profile policy validation; callers needing startup policy checks use `validate_nvfp4_profile` or the paired verifier.

The paired verifier also requires identical portable rank/common locks, matching common model identity across ranks (excluding rank graph fields), identical patched manifests, each common receipt file hash, and all publication/profile/rank-memory/state-count joins. It rederives each profile from the actual stage, including binding, exact consumed activation/budget, normalized kernel layout and memory accounting. This is the consumer API for *published composition outputs*. The existing `stage.validate_nvfp4_stage_pair` remains the input assembled-and-bound stage handoff checker, not the checker for the new publication layout.

Publication proves the transform against the actual selected patch before emitting receipts, with independent slice and unchanged-complement verification. Reopening an output rehashes actual package bytes and the recorded transform joins; it does not require retaining or reopening the original patch/base payload paths. These local reproducibility receipts do not make a publisher-authentication claim.

CLI boundaries:

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage bind --stage /base/rank0 --rank 0 --resident-states 4 --mem-total-bytes OBSERVED --composition-lock /locks/selected.json
# Repeat bind for rank1 with that rank's observed total.
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage check-pair --stage /base --composition-lock /locks/selected.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.prepare --stage /base --rank 0 --resident-states 4 --rank0-mem-total-bytes OBSERVED0 --rank1-mem-total-bytes OBSERVED1 --composition-lock /locks/selected.json --output /published
# For a patched recipe, additionally pass --patch /patches/SELECTED_FILENAME.
```

## TDD and verification evidence

All pytest commands use:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q ...
```

1. Initial new public-API tests: `tests/test_deepseek_v41_nvfp4_overlay.py -k selected_public` — **7 failed** because the public manifest helper rejected `composition=`. After lock-driven inventory/source/filename implementation: **7 passed, 13 deselected (14.72 s)**.
2. Initial base-only/two-patch public publication tests: `tests/test_deepseek_v41_nvfp4_overlay.py -k selected_publication` — **3 failed** because `publish_nvfp4_profiles` rejected `composition=`. After implementation: **3 passed, 20 deselected (21.41 s)**.
3. Whole-lock stage binding/pair regression: `tests/test_deepseek_v41_nvfp4_stage.py -k thread_whole` — initially **1 failed**, missing `composition=` on binding. The next iteration found the private synthetic geometry substitution was missing at the newly exercised public admission boundary; only the fixture geometry was corrected. Result: **1 passed, 109 deselected (6.20 s)**.
4. Expanded public publication/custom-base/corruption and legacy checks: `tests/test_deepseek_v41_nvfp4_overlay.py -k 'selected_publication or composition_receipt' tests/test_deepseek_v41_native_overlay.py -k 'selected_publication or composition_receipt or legacy_public_api'` — all **13 publication/corruption cases passed**, one newly added legacy test had an incorrect fixture tuple unpack. After correcting that tuple, its attempt to exercise real legacy capacity with a tiny fixture correctly failed capacity admission; the test now compares the public manifest directly with the already validated legacy fixture manifest, without weakening production policy.
5. Self-review same-repository regression: `tests/test_deepseek_v41_nvfp4_overlay.py -k base_repository_identity` — **1 failed** because the old model-name-only base layout check mistook a derived package for its base. Fixed by comparing both base model and revision for selected compositions. Targeted next run passed the new same-repository case, both supported-layer lock loader cases and CLI lock-loading case; only the legacy fixture issue above remained and was then corrected.
6. Self-review base-only mount regression: `tests/test_deepseek_v41_nvfp4_overlay.py -k unrelated_mounts` — **1 failed (DID NOT RAISE)** before shared exact mount-inventory validation. Focused follow-up `tests/test_deepseek_v41_nvfp4_overlay.py -k unrelated_mounts tests/test_deepseek_v41_native_overlay.py -k 'unrelated_mounts or legacy_public_api'` — **2 passed, 65 deselected (2.45 s)**.
7. Full affected suite, once after the focused fixes:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_native_overlay.py tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_nvfp4_stage.py tests/test_model_composition.py tests/test_deepseek_v41_nvfp4_budget.py tests/test_deepseek_v41_nvfp4_deploy.py
```

**458 passed in 273.54 s.** This includes legacy native/NVIDIA paths, Rule-H 1..8 bank geometry and deployment/profile regressions. No implementation change to Rust/C++/release/deploy was made.

8. Final safe-filename self-review regression: `tests/test_deepseek_v41_nvfp4_overlay.py -k 'selected_public_overlay_inventory and base-resident'` — **1 failed with FileExistsError** before the collision-free internal alias. Focused follow-up `tests/test_deepseek_v41_nvfp4_overlay.py -k selected_public_overlay_inventory tests/test_deepseek_v41_native_overlay.py -k 'selected_public_overlay_inventory or rank_halves_reassembly'` — **4 passed, 64 deselected (6.32 s)** after the fix. The full affected suite was not repeated because this final change only selects the internal temporary base-source alias; the focused run covers all three selected filenames and the legacy independent rank-half path.
9. `python3 -m compileall -q src/mirage/adapters/deepseek_v41_native_overlay.py runtime/experiments/deepseek_v41/nvfp4/prepare.py runtime/experiments/deepseek_v41/nvfp4/stage.py` and `git -c safe.directory=/workspace/v41-nvfp4-work diff --check` pass.

The public package fixtures use real local payload files, hashing, bindings, conversion, immutable publication and receipt verification. Only fixed tensor dimensions/resident extent and an explicitly marked tiny-pool policy are substituted at private test boundaries. Production graph/profile/kernel/memory admission is unchanged. Real-profile geometry and 1..8 bank policy remain covered in the affected suites. Lock-loading tests additionally exercise supported layers0/1/39 with real production dtype/shape metadata.

## Concerns and scope

No unresolved design blocker. Task 3 must explicitly select the same lock and use the paired publication verifier for build admission, then validate the rank profile where startup policy is required. Schema3 serving/target/native/Rust work is deliberately left to Task 3. Source download generalization remains out of scope. No SSH, live-service changes, model downloads, CUDA rebuilds or GPU testing occurred. The unrelated dirty `.superpowers/sdd/2026-10-07-v41-nvfp4/task-7d1-report.md` was preserved and will not be committed with this task.

## Independent review fix round 1 — T2-1

The Important finding was valid: `_composition_closure` narrowed tensor selection to the patch subset (or empty for base-only), and `_base_metadata` reused it as the entire native descriptor geometry authority. Thus rehashing an unaffected layer11 weight's shape/strides from `[2,3]`/`[3,1]` to `[3,2]`/`[2,1]`, or changing its dtype to uint8, could pass base-only publication or a layer10 replacement manifest after refreshing ordinary joins and local binding.

The fix is confined to `_base_metadata`: native geometry is now independently derived from fixed profile shapes/dtypes for all wo_b layers0..39 when a composition is selected. Every present native wo_b descriptor is checked, including unaffected layers. The historical fixed profile's required tensor closure is retained in addition to selected replacement tensor presence. Selected tensors alone still determine the affected set and changed-byte accounting. No profile, transform, payload, binding or receipt check is relaxed; legacy no-composition descriptor checks remain unchanged. This shared admission covers manifest creation, inspection, profile preparation, binding and rank receipt/paired publication reopening.

New public regressions mutate plan and resident descriptors together, refresh plan/resident/root hashes, activation/budget/mount joins and real local bindings, and leave payload bytes unchanged. They cover shape/stride and dtype faults for base-only and a layer10 patch while corrupting unaffected layer11. Further regressions publish valid base-only/patched packages, mutate the unaffected descriptor, then require both rank receipt and paired verifier to reject specifically at semantic native geometry admission, rather than merely rejecting a stale receipt hash.

Exact red/green commands (same environment prefix as above):

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_overlay.py -k unaffected_native_geometry
```

Before implementation: **4 failed, 36 deselected in 18.27 s**, each `DID NOT RAISE`. An earlier attempt produced three equivalent failures and one setup error from exhausted `/tmp` disk; only this task's old pytest192/193/195 temporary trees were removed before the clean red run. Repository files and other test trees were preserved.

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_overlay.py -k 'unaffected_native_geometry or rechecks_unaffected_geometry'
```

After implementation: **6 passed, 36 deselected in 14.63 s**.

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_native_overlay.py tests/test_deepseek_v41_nvfp4_stage.py -k 'unaffected_native_geometry or rechecks_unaffected_geometry or selected_public_overlay_inventory or selected_publication_base_and_patch or nvfp4_overlay_preserves or rank_halves_reassembly or production_header_closure or legacy_public_api or thread_whole'
```

**17 passed, 167 deselected in 32.76 s**. `compileall` and `git diff --check` passed. The prior full 458-test suite was not repeated for this localized admission fix. Receipt schema and Task 3 consumer APIs are unchanged. Self-review confirms affected-byte accounting still uses only the selected tensors while geometry/presence no longer narrows with selection. The unrelated Task 7d1 dirty report remains untouched.
