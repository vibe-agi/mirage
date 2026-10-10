# Task 1 — composition locks and configurable source preparation

Status: implemented, self-reviewed, and focused tests passing.

Initial failure: `PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_model_composition.py` failed collection with `ModuleNotFoundError: mirage.model_composition` before implementation. Initial stage/package run exposed test doubles that did not accept the new optional source_lock argument; those doubles now match the public API. No production admission was relaxed to accommodate fixtures.

## Public nested interfaces

`mirage.model_composition` provides frozen dataclasses:

- `CompositionRecipe(architecture_profile, served_model, base, overlay)`; `.base` is `BaseIdentity(model_id, revision)`; `.overlay` is null or `OverlayRecipe(kind, model_id, revision, filename, sha256)`.
- `CompositionLock(recipe, source, replacement)`; `.composition_sha256` computes the canonical full portable payload digest; `.to_dict()` includes it.
- `Nvfp4SourceLock(model_id, revision, audit, files, config_sha256, quantization_metadata_sha256, tokenizer_sha256)`; `.files` is a tuple of `FileLock(path, bytes, sha256)`; `.source_sha256` canonically hashes the source lock; `.normalized_layout_sha256` uses raw source layout for correct index totals, otherwise the existing corrected-index digest domain.
- `.audit` is `SourceAudit(model_id, revision, original_index_sha256, normalized_index_sha256, source_layout_sha256, declared_bytes, observed_bytes, shard_headers_sha256, inspection_inventory_sha256)`. Its header mapping is immutable; use `.to_dict()` rather than `dataclasses.asdict()` on SourceAudit because it contains a MappingProxyType.
- `ReplacementLock(file, header_sha256, tensors, transform)`; `.file` is FileLock; `.tensors` is a sorted tuple of `ReplacementTensor(name, dtype, shape, offset, length)`. Shape is a tuple and offset is absolute within the patch file. Transform is `tp2-rowwise-column-halves-v1`. Derive selected layers from names. Patch content/header/inventory and base-view compatibility are checked at creation.

Public loaders: `load_composition_recipe(path)`, `load_composition_lock(path)`; creation: `create_composition_lock(recipe, *, source: Path, tokenizer: Path, patch: Path | None = None)`; immutable atomic writer: `write_composition_lock(path, lock)`.

No path, inode, mtime or ctime enters lock identity. Source-verification output remains local and includes observed file identities, as before. Source receipt for explicitly selected lock is synthesized from that lock, not an output acquisition receipt. It declares `source_tree: composition-lock-adopted-local`, and `source_lock_sha256`; it makes no publisher-authentication claim. Expert package identity carries `source_authority: adopted-local-bytes`, `source_lock_sha256`, `authority_sha256` equal to the source-lock digest, and null `gate_sha256`; legacy authority fields are omitted. Binary build identity remains independent of source weight identity.

## Semantic profile and boundaries

Production profile JSON lives in `src/mirage/adapters/profiles/`, included via setuptools package data. Every config/quantization semantic field is compared against this registered profile. Only top-level `_name_or_path`, `_commit_hash`, `transformers_version`, quantization_config.producer, and quantization metadata producer may differ; their exact bytes still enter the lock. Family planner, physical inventory checks, expert operands and full scalar validation remain mandatory.

`source_lock=` is optional and keyword-only on source admission, audit, normalization, source verifier, local acquisition verification, expert package building, stage planning/assembly and literal generation. `VerifiedNvfp4Source.source_lock` is null on legacy calls. Lock-aware CLI inputs use `--composition-lock` and select `.source`.

T2 obligation: `stage.bind_nvfp4_stage` / prepare/profile/publication and paired stage verification remain at the existing preparation boundary. Task 2 must thread the *whole* CompositionLock through prepare/publication, join source-lock provenance, and publish `composition-lock.json` at both ranks/common output. Source planning and assembly select only a source lock because patch composition is a later publication concern. Assembly emits `source-lock.json` for the configurable path. Do not bypass prepare's legacy pins; replace those with lock-aware checks in T2.

Configurable acquire verifies an already-complete local snapshot and writes its receipt; it does not download a new repository. Configurable source-audit CLI likewise requires a local full snapshot; its result explicitly remains metadata-only. Only the full source verifier establishes build admission.


## Verification and self-review

- Initial composition tests failed during collection because the new module did not exist.
- Initial focused stage/package run: 119 passed, with one failure and five setup errors in test doubles missing the new optional argument/attribute. Updated the doubles; admission remained strict.
- Full relevant focused suite: **206 passed in 196.88 s** (`test_model_composition`, NVFP4 `source`, `acquire`, `authority`, `package`, `stage`). Environment: `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest`.
- Self-review found that a synthesized receipt's canonical object hash would differ from its on-disk formatted bytes. Added `source_receipt_bytes(source_lock)` and use its actual byte hash consistently in verifier/package provenance and acquisition. Regression asserts actual receipt bytes match the claimed digest.
- Self-review also moved selected-audit comparison before the correct-total early return in normalization, and made semantic comparisons use canonical JSON bytes to reject boolean/numeric type substitutions.
- Following these changes, composition/source tests: **30 passed in 125.76 s**; added custom-identity public expert-package tests reaching the real compiler boundary for both ranks. The fixture explicitly substitutes header-only payload admission and stops before pretending to compile weights. Production package builder rehashes full payloads and checks every physical tensor against the verified source inventory.
- Final targeted receipt/profile/audit recheck: **3 passed in 0.19 s**; `compileall` and `git diff --check` pass.

The small full-byte tests substitute only family dimensions/tokenizer constants at test boundaries, exercising real scanner, payload hashes, scalar reads, lock creation/loading, acquisition, and metadata audit. Separate real-profile metadata tests cover all 184,320 routed operands, family checks, 40x384 ownership and both TP2 rank plans with a different model/revision and an already-correct index total. There are no production profile or source-pin overrides.

No SSH/live service operations, model downloads, kernel rebuilds, or GPU claims were made. The unrelated dirty Task 7d1 report was preserved.

## Commands and schema sample

```sh
python3 -m runtime.experiments.deepseek_v41.nvfp4.composition lock --recipe configs/models/deepseek-v41-nvfp4-base.json --source /full/snapshot --tokenizer /tokenizer.json --output /locks/base.json
# Patched recipe additionally requires --patch /full/wo_b_l10_35.safetensors.
python3 -m runtime.experiments.deepseek_v41.nvfp4.acquire --revision COMMIT40 --output /full/snapshot --composition-lock /locks/base.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.stage plan --source /full/snapshot --layout /kernel-layout.json --tokenizer /tokenizer.json --output /inputs --composition-lock /locks/base.json
python3 -m runtime.experiments.deepseek_v41.nvfp4.build_package --source /full/snapshot --layout /kernel-layout.json --rank 0 --physical-manifest /inputs/physical-manifest.json --rank-plan /inputs/rank0/plan.json --output /experts/rank0 --composition-lock /locks/base.json
# stage assemble, literals generate and source_audit also accept --composition-lock.
```

Schematic lock (digest placeholders are illustrative, not a loadable file):

```json
{
  "schema_version": 1,
  "kind": "mirage.model-composition-lock",
  "recipe": {"schema_version": 1, "kind": "mirage.model-composition", "architecture_profile": "deepseek-v41-flash-nvfp4-sm121a-v1", "served_model": "my-model", "base": {"model_id": "repo/model", "revision": "COMMIT40"}, "overlay": null},
  "source": {"model_id": "repo/model", "revision": "COMMIT40", "audit": {"model_id": "repo/model", "revision": "COMMIT40", "original_index_sha256": "HEX64", "normalized_index_sha256": "HEX64", "source_layout_sha256": "HEX64", "declared_bytes": 123, "observed_bytes": 123, "shard_headers_sha256": {"model.safetensors": "HEX64"}, "inspection_inventory_sha256": "HEX64"}, "files": [{"path": "config.json", "bytes": 123, "sha256": "HEX64"}], "config_sha256": "HEX64", "quantization_metadata_sha256": "HEX64", "tokenizer_sha256": "HEX64"},
  "replacement": null,
  "composition_sha256": "HEX64"
}
```

All exact source files are required in `.files`, sorted by path; the abbreviated example omits required quantization/index/shard entries. Lock loading rejects unknown/duplicate fields, missing explicit null replacement/overlay, malformed identities/digests/extents, unsafe names, mismatched recipe/source/patch joins, unsupported profile/tokenizer/transform and altered self-digests. Actual config/quantization compatibility is rechecked against bytes at source admission, not inferred from a caller-supplied digest.


## Review fix round 1

Two Important findings were reproduced with failing tests before changes: isolated `python3 -I` with only the installable `src/` package on its path failed lock creation with `ModuleNotFoundError: runtime`; selected metadata audit lacked `source_lock_sha256` (`KeyError` in the new regression).

Moved the complete explicit-lock payload verification primitive into `mirage.adapters.deepseek_v41_nvfp4_source`. Its installable entry point is `load_locked_nvfp4_source(source: Path, *, source_lock: Nvfp4SourceLock) -> VerifiedNvfp4Source`. The verifier result type, scalar validation, ordinary-file checks and before/after identity helpers live there once. `stage` re-exports those helpers/type and delegates selected-lock admission; its existing `load_verified_nvfp4_source(..., source_lock=None)` API still owns legacy publisher-authority validation. `create_composition_lock` now imports only the installable `mirage` verifier. No experiment tree was packaged, and the complete verifier was not duplicated. Stage's existing `LocalFileIdentity` import remains available for compatibility.

The isolated subprocess regression runs from a temporary directory outside the checkout, starts with `-I`, adds only `ROOT/src` (not the repository root), exercises public lock creation to its expected headers-only admission rejection, and asserts that no `runtime` module was imported. Existing real full-byte fixtures continue through the moved primitive for payload and scalar checking.

Selected `source_audit` receipts now include `source_lock_sha256` and `source_authority: adopted-local-bytes`, retaining `metadata_only: true` and `payload_verified: false`. A regression supplies two locks with identical headers/audit but distinct full-payload expectations and verifies distinct selected-source digests in the receipts without claiming payload verification.

Verification: both new regressions failed before the fix; initial targeted checks passed 3 tests afterward. Composition/stage/source run passed 117 tests and found 24 compatibility failures because the moved helpers had also removed stage's incidental `LocalFileIdentity` re-export. Restored that import and reran all 24 affected output-overlap cases successfully. `compileall` and `git diff --check` passed. No SSH, agents, live services, downloads or unrelated report edits occurred.
