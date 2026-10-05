# Native drowzeys Package and Deployment Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development for task implementation and independent review. Root alone implements reviewed operational recipes and executes SSH/service/model effects. Steps use checkboxes.

**Goal:** Produce, verify and run isolated native drowzeys packages on both Spark machines with the proven cached-first frontend, then qualify actual business behavior.

**Architecture:** One model-specific adapter reuses the resident builder and TP2 byte-column compiler. A thin CLI handles shared identity, conversion and existing binding/activation seams. Root applies those artifacts with the existing TP2 backend in a continuous maintenance period, preserving the official source packages.

**Tech Stack:** Python standard library/existing Mirage package validators and resident builder, existing Rust frontend/native TP2 runtime, current CUDA container.

**Spec:** [Native overlay contract](../specs/2026-10-06-v41-native-overlay.md), under the [nine product targets](../specs/2026-10-06-v41-product-target.md).

## Global Constraints

- Use only the pinned drowzeys52-tensor native overlay and exact official base; no requantization, original mutation, publisher installer or full HF shard rewrite.
- Both ranks share one portable content manifest/composite model identity; preserve rank graph/tokenizer/arithmetic. Keep local binding/path/tuning observations outside portable weight identity.
- 1219views/rank,52changed views/rank,4096alignment; verify all changed bytes and every complementary byte including padding. Reuse original Expert/Engram inodes readonly, never hardlink them.
- Keep actual1M/four-state budget and admitted expert/stream/I/O capacities. Eight-way concurrency and new long fills/soaks are outside this deployment milestone, still in the overall goal.
- Root only remote/service/model effects after task-scoped recipe review. Continuous maintenance is authorized; repeated original-service restoration is not required. No push/reboot/firmware/power/clock changes or credentials in logs.
- Experimental machines target drowzeys; default public deployment documentation targets official original. CPU checks alone do not establish model quality or deployment success.

## Review Focus

- A shared model must not acquire different composite revisions on the two ranks: Task1 checks common-manifest identity and rank-specific graph retention.
- Corruption in an unchanged byte/padding must not be legitimized by recomputing metadata: Task1's independent complement check detects it.
- A changed input must not resume an old resident build or inherit stale large-file verification: Task1 checks expected source hashes, retained identity and binding refusal.
- Expert/profile/root joins and fixed Engram admission must all hold: Task1 validates copied metadata, profile origin, exactlyfour rank0 artifacts and unchanged budget numbers.
- The old guard or an unretired serving pair must not race deployment; a renamed checkpoint is not loaded-model evidence: Task2 observes guard/pair ownership, package/activation identity, same-weight reference and business output.

### Task 1: Implement and independently verify the scoped converter

**Files:** Create `src/mirage/adapters/deepseek_v41_native_overlay.py`, `runtime/experiments/deepseek_v41/full_target_build/build_native_overlay.py`, `tests/test_deepseek_v41_native_overlay.py`; use existing resident_build, source_reader, model_package, model_activation, deepseek_v41_resident and full_target_build/build_package binding helpers without weakening official-build validation.

**Interfaces:** `make_overlay_manifest(rank_metadata: dict[int, Path], patch: Path) -> dict`; `inspect_native_overlay(base_stage: Path, patch: Path, manifest: dict, tp_rank: int) -> OverlayDefinition`; `convert_native_overlay(definition: OverlayDefinition, output_stage: Path) -> dict`; `verify_native_overlay(base_stage: Path, output_stage: Path, definition: OverlayDefinition) -> dict`. `OverlayDefinition` is a frozen typed value carrying verified input/content pins, rank, derived Plan/inspection/recipes and expected affected ranges. CLI commands `manifest`, `convert`, `verify`, `bind`; explicit base/patch/manifest/rank/output/prior-binding paths, no machine-specific defaults. CLI binding reuses existing `bind_with_inheritance` and admission validators; success emits a publication receipt with local output/root/binding/activation hashes and common manifest hash.

- [ ] Add small-fixture tests for both rank halves and reassembly; exact production52-name/dtype/shape/range closure; wrong digest, truncated/overlapping payload, extra/missing tensor, wrong rank; run `PYTHONPATH=src python3 -m pytest -q tests/test_deepseek_v41_native_overlay.py` and retain an actual initial failure. Inject reduced fixture dimensions only in private test seams, never loosen CLI production closure.
- [ ] Implement common portable manifest and derived source inventory using the audited constructors; reuse `compile_resident_package` with externally expected source-hash wrapper and existing identity/columns compiler. Preserve original Plan operand order, descriptors and placement; pin file identities across conversion. Reuse builder recovery instead of inventing a second journal.
- [ ] Implement truthful metadata propagation and independent full complement/changed-view/full-pack verification. Add integration tests proving shared revision across ranks, preserved rank graphs, unchanged data/padding, copied Expert/profile identity joins, original Engram descriptors/four artifacts, exact numeric budget preservation; deliberate complement corruption must fail even with updated metadata hashes.
- [ ] Integrate CLI binding/publication using existing verified-inode inheritance. Add source/output alias rejection, changed-input resume and stale/unverified inherited-file tests; reuse existing builder recovery tests for the generic mechanism. Run new tests and only relevant existing builder/rank-package/activation tests; no GPU/dependency installs/remote actions by the implementer.
- [ ] Commit the scoped adapter/CLI/tests; independent task review, one fix dispatch per complete finding list and scoped rereview. Root verifies resulting CLI on the actual exported metadata before any machine conversion; metadata-only checks remain distinct from payload verification.

### Task 2: Build, run and qualify the actual selected model

**Files:** Root-owned operations `/home/developer/.cache/mirage-ops/v41-native-overlay-20261006` with source-pinned recipe/scripts/receipts; `docs/reports/2026-10-06-v41-native-overlay.md`; this plan. Any needed serving-identity source delta is implemented/reviewed as part of this task, with the default official label retained for default deployments.

**Interfaces:** Consume Task1 CLI/publication schema and the actual two-rank metadata inventory; produce two verified packages with common content identity, one observed serving pair using those packages and candidate frontend, and business/quality/performance results. Raw failed results and original packages remain available.

- [ ] Root writes concrete commands/owned paths for source transfer, pinned patch transfer, CPU conversion/binding, exact guard handoff, TP2 activation and business qualification. Review the recipe before effects; local process/fixture checks exercise ownership and guard-race rejection without a model. Reuse existing lifecycle primitives where their contracts fit, without carrying their obsolete per-window restoration requirement.
- [ ] Verify full base/patch content and fresh file identity, generate one shared manifest, convert both isolated packages and verify all actual changed/complement bytes. Validate mounts, reidentified Expert/profile joins, exact four-state budget and new binding/activation. Record full output hashes, two-rank identity agreement and unchanged original files.
- [ ] Quiesce the exact existing guard and serving pair, start the new packages with measured frontend, and observe loaded variant/package identities on both ranks. Root can keep the candidate active through follow-up checks; a failed/unknown ownership state must be reconciled before another pair starts.
- [ ] Establish frozen same-weight isolated outputs, verify concurrent progress/cancellation isolation and exact surviving outputs, then run six real Claude Code business categories with task assertions and original baseline comparison. Record default three-subtask combination honestly. Collect bounded mixed-load performance/thermal/memory data; do not run another full1M fill or long soak.
- [ ] Publish results and activate only after actual package/business/operating gates pass. If a gate fails, diagnose and fix the actual defect rather than lowering it. Include measured model quality limitations, context/concurrency scope and remaining profiling counters. Final whole-branch review, local merge and owned-worktree cleanup; overall nine-item goal remains active.

## Self-review and authorization

The model artifact and runtime/business deliverable form two independently reviewable tasks. Shared interfaces are the common content manifest, verified package/publication receipt, and actual serving identity; each Review Focus maps to a named check. Existing local/ARM and six-case frontend evidence are not repeated on unchanged source. User has already selected SDD, authorized execution/local merges/service downtime, and explicitly updated the maintenance policy; no new approval round is necessary for this concrete implementation. Broader throughput/concurrency/productization goals remain in the parent specification.
