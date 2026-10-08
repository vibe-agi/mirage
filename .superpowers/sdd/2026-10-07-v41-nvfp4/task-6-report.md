# Task 6 — NVFP4 overlay and full-context memory profiles

Status: Python consumer implementation and CPU verification complete; independent review pending. Full-model producer integration is not complete (follow-up 6b below). No SSH, model downloads, service starts, GPU execution or promotion effects occurred in this task.

## Scope and contract

- Added explicit NVIDIA overlay source admission while retaining the original source/revision checks and legacy activation/slot defaults. The production patch remains the pinned 52 attention operands, with original dtypes/shapes and TP2 rowwise column halves.
- NVIDIA admission binds the pinned revision, exact raw config/quant/index bytes, canonical metadata, corrected index/inventory/source layout, normalized kernel layout, target SM, code architecture, tokenizer and kernel/quantization identities. Raw NVIDIA files and the original producer identity are copied unchanged as provenance. External expert packs are hashed, including scalar payloads; stale base slot/workspace geometry is rejected.
- Added a schema-versioned NVFP4 profile derivation and startup-facing `validate_nvfp4_profile_document` / `validate_nvfp4_profile`. Stage-aware startup rederives the complete profile from the actual stage and verified binding. Layout objects are round-tripped through the strict normalized loader, so a mutable `raw` dictionary or forged dataclass fields cannot bypass admission.
- N=1..8 always reserves 1,048,576 positions per bank. Insufficient allocations fail; there is no memory-dependent context clamp. Rule H's legacy `headroom_bytes` remains a remainder after protecting the floor. The public profile exposes `8 GiB + remainder`, and separately records the protected floor and original Rule H result.
- Native planner ledger: 2,017,984,512 bytes of super-chunk arrays; 335,544,320 bytes of retained BF16 activation; three 75,497,472-byte BF16 projection staging buffers; 11,149,568-byte maximum projection packing/scales/accumulator workspace. FFN scratch is 1,312,702,720 bytes, FFN y+scratch 1,983,791,360 bytes, total prefill workspace 4,001,775,872 bytes. The profile also records alignment, per-projection packing/dynamic scales/status/CUTLASS regions, shared projection-workspace ownership, state-bank and checkpoint scratch, two node workspaces, metadata reserve and streaming ring bytes.
- Paired CLI: `python3 -m runtime.experiments.deepseek_v41.nvfp4.prepare --stage <parent-containing-rank0-and-rank1> --patch <patch> --rank 0|1 --resident-states <1..8> --output <new-directory> [--mem-total-bytes <observed-bytes>]`. Both ranks receive new overlays, budgets, activations, bindings, profiles and deployment identities. `--rank` selects the receipt's local rank. Publication uses temporary candidate directories and Linux `renameat2(RENAME_NOREPLACE)` after validation/fsync. Existing outputs survive errors and publication races. Mounted payloads are independently copied: hard links would change the original inode ctime and invalidate the baseline binding.
- Generic ExpertStore/transport and the MXFP4 contract/fixtures were not changed. Parent-owned native fixes are excluded from this commit.

## Producer → consumer gap (follow-up Task 6b, required before end-to-end qualification)

Task 3 `build_package.py` publishes `plan.json`, `experts/index.json`, `inputs/resident-inputs.json` and `package-identity.json`. It does **not** publish a complete `model/model.index.json` native stage with resident image, binding, activation and mounts. The public Task 6 consumer/CLI deliberately rejects that expert-only output with an actionable complete-native-stage error. A genuine resident compiler/importer bridge must preserve pinned source metadata and produce verified native stages for both ranks; it must not manufacture resident payloads from the expert-only receipt. Existing legacy resident publication tools were inspected, but their original source/quantization admission does not prove NVIDIA source reuse. No speculative importer extension was added.

Consequently a real production-sized paired CLI publication was not run. CPU overlay conversion uses an explicitly private small resident closure with all 52 operand names and real independently hashed/padded synthetic expert scalar bytes. Memory tests use frozen production rank-plan extents. `kernel-layout.synthetic.json` is openly labelled a CPU descriptor, never a probe or executable attestation. There is no eight-bank GPU allocation or filled-1M qualification claim.

## TDD RED evidence

All commands ran from `/workspace/v41-nvfp4-work` with `PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:.`.

1. `python3 -m pytest -q tests/test_deepseek_v41_nvfp4_budget.py`: **21 failed, 11 passed**; missing NV workspace/profile API. The extra 11 passes were an imported unittest class being collected; the test import was corrected to a module reference.
2. `python3 -m pytest -q tests/test_deepseek_v41_nvfp4_overlay.py`: **8 failed**, all at the absent NV overlay interface after the synthetic package fixture's placement/slot/schema errors were fixed. Earlier combined fixture-debug run: 21 failed, 49 passed, 1 skipped, 8 setup errors; those were not counted as feature RED evidence.
3. `python3 -m pytest -q tests/test_deepseek_v41_nvfp4_budget.py`: **18 failed, 20 passed**; profile preparation, startup validation and CLI immutable publication were absent.
4. `python3 -m pytest -q tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_nvfp4_budget.py`: **7 failed, 47 passed**; self-signed stale source layout/floor/scheduling/deployment/history-bank facts were wrongly accepted and atomic publication helper was absent.
5. Same two files: **2 failed, 55 passed**; NV overlay admitted an old arena slot and MXFP4 prefill ledger.
6. `python3 -m pytest -q tests/test_deepseek_v41_nvfp4_budget.py::test_materialization_preserves_original_binding_identity_and_independent_payload`: **1 failed**; hard-link materialization changed the original binding identity. Independent copies fixed this.

## GREEN and broad-suite evidence

- Focused new overlay/profile + existing native overlay/rank-budget suite: **106 passed, 1 skipped**, before the final independent-copy regression. Final broad command below includes that regression.
- The source/reference + new tests + legacy suite with only uppercase `NO_PROXY` still failed one source HTTP test: **1 failed, 136 passed, 1 skipped**. This environment has lowercase proxy settings, which take precedence; setting both uppercase and lowercase bypass variables makes localhost direct.
- `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_source.py::Nvfp4RangeTest tests/test_inspection.py::InspectionTest::test_remote_transport_follows_308_and_preserves_range`: **5 passed**.
- `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest -q tests --ignore=tests/test_deepseek_v41_nvfp4_package.py`: **582 passed, 33 skipped** (180.63s). This includes all changed tests, NVFP4 source/reference tests, existing native overlay/rank-budget tests and the independent-copy regression.
- `python3 -m compileall -q src/mirage/adapters/deepseek_v41_budget.py src/mirage/adapters/deepseek_v41_native_overlay.py runtime/experiments/deepseek_v41/nvfp4/prepare.py`: passed. `git diff --check`: passed.

The mandated bare `python3 -m pytest` command was run. Initial collection had **25 errors**; after installing NumPy into the isolated test dependency directory it still has **23 errors** (duplicate module names, missing `verify_resident_operand_oracle`/`torch`, missing private NVFP4 probe evidence). No missing evidence was fabricated or relabelled. The explicit NV suite including `tests/test_deepseek_v41_nvfp4_package.py` also stops at its `StopIteration` private-probe import, so that package suite is **not green**.

Initial bare-suite collection errors, all retained by name:

```
ERROR reports/glm53-753b-layer0-sequence/frozen-probe/test_sequence_gate.py
ERROR reports/glm53-753b-layer0-state/frozen-probe/test_state_gate.py
ERROR runtime/backends/glm_moe_dsa_resident/kw/tools/test_native_probe.py
ERROR runtime/backends/glm_moe_dsa_resident/norm_rope/tools/test_native_probe.py
ERROR runtime/backends/glm_moe_dsa_resident/q_b/tests/test_verify_native_probe.py
ERROR runtime/backends/glm_moe_dsa_resident/q_b/tools/test_attest_build.py
ERROR runtime/backends/glm_moe_dsa_resident/qkv_a/tools/test_attest_build.py
ERROR runtime/backends/glm_moe_dsa_resident/qkv_a/tools/test_native_probe.py
ERROR runtime/backends/glm_moe_dsa_resident/query_rope/tools/test_verify_m2_probe.py
ERROR runtime/backends/glm_moe_dsa_resident/sparse_mla/tools/test_attest_build.py
ERROR runtime/backends/qwen3_moe_resident/routed/indirect/test_overlay.py
ERROR runtime/backends/qwen3_moe_resident/routed/tools/test_embed.py
ERROR runtime/backends/qwen3_moe_resident/routed/tools/test_measure.py
ERROR runtime/experiments/deepseek_v4/official_reference/test_reference.py
ERROR runtime/experiments/deepseek_v41/full_target_build/test_compare_continuation.py
ERROR runtime/experiments/deepseek_v41/official_reference/test_reference.py
ERROR runtime/experiments/deepseek_v41/routing_profile/test_routing_profile.py
ERROR runtime/experiments/glm_moe_dsa/full_generation_reference/test_resume.py
ERROR runtime/experiments/glm_moe_dsa/layer0_sequence_reference/test_extract.py
ERROR runtime/experiments/glm_moe_dsa/lm_head_probe/test_probe.py
ERROR runtime/experiments/glm_moe_dsa/norm_oracle/test_oracle.py
ERROR runtime/experiments/glm_moe_dsa/test_native_reference_probe.py
ERROR runtime/experiments/glm_moe_dsa/test_sequence_reference.py
ERROR runtime/modules/text_frontend/tests/test_capture_official.py
ERROR tests/test_deepseek_v41_nvfp4_package.py - StopIteration
```

The first broader `tests/ --ignore=tests/test_deepseek_v41_nvfp4_package.py` run had **21 failed, 554 passed, 39 skipped**: 17 failures from missing NumPy, two localhost proxy-403 failures and two new geometry tests loaded before their just-completed implementation. NumPy 2.2.6 was installed only in `/workspace/.cache/mirage-nvfp4-testdeps`; no repository dependency files changed. No unrelated production code was modified to obtain green.

All first broader-run failures, retained by name:

```
FAILED tests/test_compiler.py::CompilerRegistryTest::test_glm_moe_dsa_adapter_uses_its_own_expert_kernel
FAILED tests/test_deepseek_v41_nvfp4_overlay.py::test_nvfp4_overlay_rejects_stale_base_budget_geometry[slot]
FAILED tests/test_deepseek_v41_nvfp4_overlay.py::test_nvfp4_overlay_rejects_stale_base_budget_geometry[scratch]
FAILED tests/test_deepseek_v41_nvfp4_source.py::Nvfp4RangeTest::test_exact_range_has_no_token_and_returns_extent
FAILED tests/test_glm_moe_dsa_compiler.py::GlmMoeDsaCompilerTest::test_compiles_final_deepgemm_operand_order_layout_and_provenance
FAILED tests/test_glm_moe_dsa_prefix_resident.py::PrefixResidentTest::test_prefix_build_preserves_full_source_identity_and_is_resumable
FAILED tests/test_inspection.py::InspectionTest::test_remote_transport_follows_308_and_preserves_range
FAILED tests/test_qwen3_moe_compiler.py::Qwen3MoeCompilerTest::test_existing_build_resumes_real_blocks_without_recompiling_the_durable_prefix
FAILED tests/test_qwen3_moe_compiler.py::Qwen3MoeCompilerTest::test_generic_build_publishes_exact_final_operands_and_source_identities
FAILED tests/test_qwen3_moe_compiler.py::Qwen3MoeCompilerTest::test_official_expert_dimensions_have_the_frozen_physical_scale_footprint
FAILED tests/test_qwen3_moe_resident.py::Qwen3ResidentBuildTest::test_adapter_follows_generic_plan_order_including_early_rope
FAILED tests/test_qwen3_moe_resident.py::Qwen3ResidentBuildTest::test_generic_idempotence_and_external_rope_identity_are_preserved
FAILED tests/test_qwen3_moe_resident.py::Qwen3ResidentBuildTest::test_real_reader_generic_build_preserves_exact_bytes_layout_sources_and_plan
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_finalized_rope_operand_is_bound_and_copied_without_source_tensor
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_fused_qkv_partial_final_block_emits_exact_cuda_operands
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_indexer_and_mla_recipes_are_strictly_detected_and_compiled
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_indexer_wk_dequantizes_to_bf16_and_stacks_projection
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_indexer_wk_rejects_invalid_quantized_source_values
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_mla_factor_rejects_invalid_quantized_source_values
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_mla_factors_materialize_pinned_head_split_and_transposes
FAILED tests/test_resident_build.py::GlmMoeDsaResidentAdapterTest::test_supported_recipes_emit_exact_identity_cast_and_deepgemm_views
```

The second broader run after NumPy installation but with only uppercase `NO_PROXY` yielded **2 failed, 580 passed, 33 skipped** (180.21s). The two failures were exactly `tests/test_deepseek_v41_nvfp4_source.py::Nvfp4RangeTest::test_exact_range_has_no_token_and_returns_extent` and `tests/test_inspection.py::InspectionTest::test_remote_transport_follows_308_and_preserves_range`; urllib still observed lowercase proxy settings. The final run sets both bypass variables.

## Remaining limits

- Task 6b's genuine NVIDIA resident-stage producer remains necessary before paired production publication or Task 7 end-to-end integration.
- Startup-facing validation is callable Python admission; native service wiring belongs to the following integration task. It does not claim actual CUDA allocation or numerical readiness.
- Complete pair publication requires both rank stages locally, and duplicates mounted payloads to preserve immutable source bindings. Disk admission counts actual resident and mounted-file sizes plus resident temporary rewrite space; no rounded model-card totals are used.
- The inherited private-probe package-test import and broad repository collection issues remain visible; none is treated as passing evidence.

## Independent review fix round 1

Review: `.superpowers/sdd/2026-10-07-v41-nvfp4/task-6-review.md`. Scoped review base: `19467de`; native fix `850c2b1` was already committed separately. This round changes only Task 6 Python implementation/tests and this report. No native, resident-stage bridge, public authority, SSH/GPU work or full-repository reruns occurred.

- **I1 fixed:** startup reads both actual `activation.json` and `memory-budget.json`, requires exact document equality and canonical identity joins with the supplied profile, and pins their file identities across stage rederivation. Preparation retains its intentional allocation derivation; startup can no longer repair stale slots/stream counts/queue depth/ceiling or a legacy budget slot/workspace into an accepted profile. Regressions mutate each consumed file while preserving a valid profile and verified synthetic package binding. Budget root/plan identity mismatches are also rejected.
- **M1 fixed:** NVFP4 mount admission resolves sources against the owning base stage and stores absolute paths in the admitted local metadata. Expert hashing, disk accounting, emitted mount documents and materialization then consume the same path. Raw input mount pins remain provenance. Materialization explicitly rejects any unnormalized relative source. Legacy mount handling is unchanged.
- **Global active-limit contract fixed:** profile preparation/CLI still default to `active_limit=N`. A consumer may configure any integer `1 <= active_limit <= N` in the profile. Startup admits that independently validated setting when rederiving the stage facts, instead of requiring the default N. The profile identity continues to bind the configured limit; changing it does not change resident-bank count, per-bank context, memory budget, slots or scratch. Stage-level regressions admit active limits 1, 2 and 3 with four unchanged 1M banks.

The stage regression fixture is explicitly CPU/synthetic: it invokes real metadata admission, binding validation and file I/O for a private small resident closure. Its budget declares the full expert-count extent to exercise the 192-slot streaming geometry; its two real padded scalar blocks are not represented as a full production model. This fixture provides startup-file consistency evidence only. Task 6b and genuine paired production publication remain unqualified.

RED command:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_budget.py tests/test_deepseek_v41_nvfp4_overlay.py
```

Result: **12 failed, 58 passed** (29.37s): eight actual startup-file corruption cases, three legal smaller active-limit cases and relative-source normalization. Failures were observed before implementation.

GREEN command:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/workspace/.cache/mirage-nvfp4-testdeps:src:tests:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_budget.py tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_native_overlay.py tests/test_deepseek_v41_rank_package.py
```

Result: **119 passed, 1 skipped** (24.94s). `git diff --check` passed. Independent scoped re-review is pending; the earlier explicit broad collection and private-probe limitations remain unchanged.
