# Configuration-driven model compositions Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Prepare and serve compatible V4.1 NVFP4 base-only and base+replacement combinations by configuration, reusing the same kernel binaries.

**Architecture:** A strict recipe is resolved into a portable content lock. The lock drives existing source, package, overlay and deployment stages; target schema3 binds the composition to both ranks and the frontend while legacy schemas retain their exact behavior.

**Tech Stack:** Python3.9+ stdlib, existing pytest/NumPy tests, C++20/nlohmann-json3.12/OpenSSL3 CPU harness, existing Rust2024 service dependencies.

**Spec:** `docs/superpowers/specs/2026-10-10-model-compositions-design.md`

## Global Constraints

- Profile `deepseek-v41-flash-nvfp4-sm121a-v1` supports the existing V4.1 NVFP4 geometry/tokenizer only; matching hashes never authorize unsupported computation.
- Recipe kind `mirage.model-composition`, lock kind `mirage.model-composition-lock`, schema1; revisions lowercase40hex, digests lowercase64hex. Explicit null overlay means base-only. Unknown/duplicate fields fail.
- Source build admission rehashes complete locked payloads, rescans metadata/scalars and detects file changes. Local locks establish adopted-byte reproducibility, not publisher authentication. Preserve legacy authenticated admission.
- Replacement scope: valid paired `layers.N.attn.wo_b.{weight,scale}` tensors, layers0..39, F8_E4M3 `[5120,8192]` and F8_E8M0 `[160,256]`, existing TP2 column-halves transform. No new quantization/architecture/LoRA.
- Schema3 has schema2's17 fields plus architecture_profile/composition_sha256/source_layout_sha256; overlay_sha256 is required but nullable, release_build_id required. Legacy target schemas1/2 remain exact.
- Keep1M capacity,1..8 histories, memory/lifecycle controls and kernel geometry. A composition change creates a new generation and cannot reuse an old conversation cache.
- Work in `/workspace/v41-nvfp4-work`, branch `codex/v41-model-compositions`; preserve unrelated dirty `task-7d1-report.md`. No Spark service mutations or model downloads in this plan. Commit only task-owned files.
- Verification uses `PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest`; controller toolchains are outside the repo. CPU tests make no GPU performance/quality claim.

## Review Focus

- A caller edits a recipe after locking: reject recipe/lock disagreement instead of applying the old patch under the new name (Tasks1/2).
- A valid new checkpoint has correct index totals: admit without inventing the historical correction; newly hashed incompatible formats still fail (Task1).
- A patch changes its filename, content or selected layers: actual compiler source lookup and byte verification must follow the selected lock (Task2).
- One rank carries another composition or stale binding: package/target/native admission reject it before serving (Task3).
- Explicit null versus missing overlay and custom alias: all three parsers and both readiness serializers agree, HTTP uses the selected name (Tasks3/4).

## Execution and interfaces

The user already selected per-task implementation and independent review. The latest explicit instruction approves implementing the configuration design discussed immediately beforehand; no repeated permission round is needed for reversible local work. Record implementation rulings in this plan's SDD ledger.

### Task 1: Add composition locks and configurable source preparation

**Files:** Create `src/mirage/model_composition.py`, family-specific source-lock helpers if needed, `runtime/experiments/deepseek_v41/nvfp4/composition.py`, `configs/models/deepseek-v41-nvfp4-drowzeys.json`, `configs/models/deepseek-v41-nvfp4-base.json`, `tests/test_model_composition.py`. Modify `src/mirage/adapters/deepseek_v41_nvfp4.py`, its forwarding wrapper in `deepseek_v41.py`, and NVFP4 `acquire.py`, `build_package.py`, `stage.py`, `source_audit.py`, `literals.py` where public source inputs flow. Extend their existing focused tests.

**Interfaces:** Produces immutable `CompositionRecipe`, `Nvfp4SourceLock`, `ReplacementLock`, `CompositionLock`; `load_composition_recipe(path)`, `load_composition_lock(path)`, `create_composition_lock(recipe, *, source: Path, tokenizer: Path, patch: Path | None) -> CompositionLock`, canonical `.to_dict()` and `.composition_sha256` on locks. Recipe exposes `.base`, `.overlay`, `.architecture_profile`, `.served_model`; source lock exposes model_id/revision/audit/files/config_sha256/quantization_metadata_sha256/tokenizer_sha256. Nested records may be typed immutable records, with exact access documented in the task report. Source-related public APIs accept optional keyword-only `source_lock: Nvfp4SourceLock | None`; `VerifiedNvfp4Source` carries it. Existing calls without it remain legacy-compatible.

- [x] Add failing tests for strict recipe/lock parsing, current built-in recipes, deterministic lock identity, local-path independence, tampered self-digest and unsupported profile/quantization. Use small full-byte fixtures for payload corruption and real-profile metadata fixtures for geometry.
- [x] Run the new focused tests and retain the expected failure evidence.
- [x] Implement typed strict configuration/lock loading and lock creation CLI: `python3 -m runtime.experiments.deepseek_v41.nvfp4.composition lock --recipe ... --source ... --tokenizer ... [--patch ...] --output ...`. Lock generation verifies actual bytes, no headers-only admission. Keep JSON output atomic and do not overwrite a differing lock.
- [x] Parameterize source admission, acquisition verification, expert compilation and stage/literal entry points with `source_lock=`; add `--composition-lock` to affected CLIs and propagate locked identity into all emitted provenance. Preserve existing native shape/scale checks and legacy source authority. A different compatible repo/revision and a correct index must pass; corrupt payload plus forged local receipt must still fail the selected lock. Model-specific legacy fixture constants may remain compatibility aliases but never select the configurable path.
- [x] Verify focused composition/source/acquire/package/stage tests once, self-review and commit. Report public signatures/schema sample and evidence for the following tasks.

### Task 2: Publish base-only and configurable replacement packages

**Files:** Modify `src/mirage/adapters/deepseek_v41_native_overlay.py`, `runtime/experiments/deepseek_v41/nvfp4/prepare.py`, source-stage call sites as needed. Extend `tests/test_deepseek_v41_native_overlay.py`, `test_deepseek_v41_nvfp4_overlay.py`, `test_deepseek_v41_nvfp4_stage.py` and `test_model_composition.py`.

**Interfaces:** Consumes Task1 `CompositionLock`. Public NVFP4 overlay manifest/inspection helpers accept `composition: CompositionLock | None = None`; `publish_nvfp4_profiles(stage, patch: Path | None, *, ..., composition: CompositionLock | None = None)`. New-path paired outputs carry `composition-lock.json` in each rank stage and in common output, plus a small verified composition receipt joining lock digest, rank/package hash and optional patch transform. Exact receipt shape must be documented in the report for Task3. Legacy no-composition behavior stays unchanged.

- [x] Add failing public-API fixture tests for two different patch filenames/content/layer subsets, base-only output and unchanged expert/unaffected resident bytes. Cover wrong tensor pairs/dtype/shape, recipe versus patch disagreement and rank composition mismatch.
- [x] Run the failing focused tests, then implement lock-driven patch inventory/identity/filename throughout manifest, TensorRecord, temporary source mapping and output provenance. Derive layer selection and changed bytes from validated inventory; preserve independent TP2 slice verification.
- [x] Implement immutable base-only publication with no fake overlay files, verified bindings and unchanged memory accounting. Thread composition/source contract through `_stage_documents`, NVFP4 base-provenance checks, profile preparation/validation and CLI `--composition-lock`. When recipe overlay is null, `--patch` must be absent; patched recipes require it and verify the selected digest.
- [x] Verify focused overlay/stage/profile tests and legacy paths, self-review, commit and report publication/receipt interfaces.

### Task 3: Bind configurable compositions through release and serving

**Files:** Modify NVFP4 `build.py`, `deploy.py`; `runtime/experiments/deepseek_v41/serve/{target_manifest.hpp,target_manifest.cpp,v41_serve.cpp}`; shared `runtime/modules/model_runtime/{session_backend_service.hpp,session_backend_service.cpp,cursor_backend_service.cpp}`; `dual_node/{target_contract.hpp,target_contract.cpp,owner_executor.cpp}` as required for kernel selection; Rust `deepseek_v41_agent/src/{engine.rs,main.rs,model_card.rs}`. Extend existing Python/C++/Rust target, release and provenance tests. The historical closed dual-node deployment schema is not a new composition entry point.

**Interfaces:** Consumes Task2 lock/receipts. Schema3 target fields and null semantics are exactly the spec. Add an explicit composition lock descriptor in the new pair-build input version and carry its digest through release identity. Expose target derivation with `composition: CompositionLock | None = None` without loosening old calls. `served_model` is read from schema3 manifest by the existing NVFP4 frontend; registered card remains architecture/encoder authority.

- [x] Add failing tests for schema3 patched and base-only targets, custom base/served name, absent versus null overlay, wrong profile/geometry/digest, extra/duplicate keys and stale rank/package/lock joins. Retain all legacy schema tests.
- [x] Implement composition-aware pair package mapping and deployment document sets. Base-only requires base identity; patched packages require full actual replacement joins. Preserve content/binding/binary/library checks. Neither a caller's lock digest alone nor a self-authored payload_verified boolean substitutes for package verification.
- [x] Extend C++ target parsing and native package startup joins, Engram source layout and serial/cursor provenance. Select NVFP4 backend from registered kernel/quantization compatibility after model admission, avoiding fixed NVIDIA source names. Preserve legacy source selection behavior.
- [x] Extend Rust closed wire parsing/serialization and backend validation, derive API name from admitted target and propagate it into models/health/request checks and deployment probes. Legacy fields/serialization stay unchanged; mismatched readiness must fail.
- [x] Verify relevant Python tests, native CPU target/provenance tests and Rust unit tests using controller toolchains. Self-review and commit with no CUDA arithmetic modifications.

### Task 4: Verify public workflow and document reproducible switching

**Files:** Extend cross-language fixtures/tests under `runtime/services/deepseek_v41_agent/tests`, `runtime/modules/model_runtime/tests`, `runtime/experiments/deepseek_v41/serve/tests` and Python composition integration tests. Add `docs/operations/model-compositions.md`; link from `docs/operations/v41-nvfp4.md` and relevant README. Update this plan checkboxes with actual results.

**Interfaces:** Exercises Task1 lock CLI → source/expert/stage preparation → Task2 optional overlay/publication → Task3 release/target/frontend. Existing native CPU harness must be built with production target-reader linkage and `MIRAGE_CURSOR_TARGET_FIXTURE=1` for schema3 integration. Preserve standalone CPU harness configuration.

- [x] Add an integration test that passes two distinct compositions through the same compiled native child and Rust HTTP frontend, including base-only null overlay and a custom API alias; check full provenance equality and refusal of cross-composition readiness. Use actual serializers/parsers, not source-text assertions.
- [x] Exercise public Python config/lock entry points for two patches and base-only with small real files, and separately pass all three forms through the public paired-publication CLI and package receipt verifier. Verify unchanged binary identity and distinct composition/package identities. The two fixture families have different source geometries; their boundary is recorded in the tracked validation report rather than claimed as one full-source compiler run.
- [x] Document exact current commands, supported replacement format, complete-local-source requirement, lock trust/verification, optional overlay, same-binary reuse, fresh generation/cache behavior and compatibility limits. Mark examples versus executable commands accurately.
- [x] Run the relevant combined Python, native CPU and Rust suites once after all fixes. Record observed counts and scope in [the tracked validation report](../../reports/2026-10-10-model-compositions.md); no live GPU/quality/speed claims. Commit results.
- [ ] Request independent whole-branch review; address material findings, integrate into `codex/v41-nvfp4`, push the authorized feature branch and delete only this task's temporary branch after verification.
