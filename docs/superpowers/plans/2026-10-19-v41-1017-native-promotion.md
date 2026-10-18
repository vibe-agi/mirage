# Native 1017 Binding and Deployment Admission Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Complete native 1017 binding, optional overlay publication, portable release/deployment admission, and authenticated C++/Rust selection without changing the running service.

**Architecture:** Add native branches at the existing profile, overlay, build, target and deployment seams. One small installable native promotion helper owns native policy/document/ledger facts; existing publication, compiler, transport and supervisor implementations remain authoritative. Work serially; each task has an independent CPU acceptance gate.

**Tech Stack:** Python/pytest, C++20 CPU target/readiness tests, Rust unit/protocol tests, existing immutable artifact/binding formats and offline build recipes.

**Spec:** [native-promotion design](../specs/2026-10-19-v41-1017-native-promotion-design.md). Prerequisites: committed [native-stage spec](../../../docs/superpowers/specs/2026-10-19-v41-1017-native-stage-design.md), [native-stage plan](../../../docs/superpowers/plans/2026-10-19-v41-1017-native-stage.md), completed source admission and attention mechanism.

## Global Constraints

- Native architecture profile `deepseek-v41-flash-1017-mxfp4-sm121a-v1`; lock schema2; target/readiness schema3 with its existing exact field set. The registered native layout digest is `adf2142788fc99e43023cc1f76d5ef1f73bce8b39969d61352f59d29297026ad`, kernel `deepseek_v41.fp4_routed_expert.v1`, quantization `fp4-e2m1-ue8m0-group32-v1`, block bytes18800640, workspace bytes/token52480, layer blocks192, SM `sm_121`, code arch `sm_121a`.
- Official base `deepseek-ai/DeepSeek-V4.1-Flash-1017@1bae0e1088993b9b82de08f59de5be5a34e42170`, config canonical SHA `d7637228d27528f6bd259781b5a27258068f50bf637c9c83aab784d81579669d`, existing tokenizer pin. Optional patch is exactly the lock’s paired replacement. No fake `hf_quant_config.json`, NVFP4 calibration fields/kinds, corrected native totals, or old Engram embedding tables.
- Keep every old NVFP4 output byte/default, receipt/hash domain, legacy native check and no-target behavior. Add narrow profile-aware branches in existing historical modules and one small native promotion helper; do not clone or relocate giant producers.
- Candidate policy: alias `deepseek-v4.1-flash`, final API `http://100.64.0.9:18971/v1`, 4×1M resident histories, active4, 8GiB additional host reserve, fixed16384/duty75, joint0/speculation0/paired-quant0, lookahead0. `prefill_overlap` is an explicit boolean carried from root’s selected operator policy.
- Call `_check_native_exclusions` in addition to ordinary-file identity checks after long native operations and immediately before publication/reuse acceptance. Reject forbidden names and dangling symlinks; do not rehash the complete raw model solely for this check.
- The C++ attention enum is `std::uint32_t`; native profile selects `flash_1017_v1`, old profiles select `september_v1`. No environment/JSON attention bypass.
- Preserve unsupported `purpose=promoted` rejection. Manifest lifecycle labels are distinct from root’s eventual evidence-backed canonical service cutover.
- Implement and test with CPU/fake transports only. Actual builds/payload copies/GPU jobs/service actions belong to root. GPU qualification is exclusive and sequential, with no active model during component tests. Do not run broad GPU CTest or concurrent gates. Old generation `613e584d3274`, source `428e3be`, remains live and untouched.

## File structure and interface ownership

Create `src/mirage/adapters/deepseek_v41_native_promotion.py` for pure native constants, policy, document closure and budget/profile arithmetic. Runtime modules call it; it must not import `runtime.*`. Keep the existing `native_package.native_build_identity` interface, delegating its small dictionary construction to the installable helper if needed, with unchanged output. Existing orchestration stays in `nvfp4/{stage,prepare,build,deploy}.py`; neutral exports/CLI live in new `runtime/experiments/deepseek_v41/composition_promote.py`.

New tests: `tests/test_deepseek_v41_native_promotion.py`, `tests/test_deepseek_v41_native_release.py`, `tests/test_deepseek_v41_native_deploy.py`. Extend C++ `serve/tests/target_manifest_test.cpp`, `runtime/modules/model_runtime/tests/provenance_emission_cases.hpp`, and Rust’s existing `engine/main/model_card/v4_service` tests. Share synthetic target fixtures across languages by committing `tests/fixtures/v41_native_target_schema3.json`; label its non-payload digests synthetic. Use real native config/layout files, not empty fake profile documents.

The new Python function signatures and exact artifact names/kinds are normative in the spec. Add no additional receipt fields or fallback aliases without updating this design and every consuming validator. Source-only stage outputs remain unchanged and unbound until explicitly passed to the new binder.

---

### Task 1: Native runtime profile and base-stage binding

**Files:**
- Create: `src/mirage/adapters/deepseek_v41_native_promotion.py`.
- Modify: `runtime/experiments/deepseek_v41/nvfp4/prepare.py`, `nvfp4/stage.py` at their existing derive/bind seams.
- Modify only pure build-identity delegation if needed: `runtime/experiments/deepseek_v41/native_package.py`.
- Create: `tests/test_deepseek_v41_native_promotion.py`.

**Interfaces:**
- Pure helper: `native_scheduling(*, prefill_overlap: bool) -> dict`, `validate_native_scheduling(value: dict) -> dict`, `native_composition_files(*, patched: bool) -> tuple[str, ...]`, `derive_native_profile(**facts) -> dict`, `validate_native_profile_document(profile: dict) -> dict`.
- Runtime exports: `prepare_composition_profile`, `validate_composition_profile`, `bind_composition_stage` exactly as spec.
- Native profile retains a closed `derivation_inputs` object: `plan`, `resident_pack_bytes`, `expert_block_count`. Pure validation rederives from those facts; stage-aware validation first joins all three to actual stage files and their raw-byte hashes. Retained inputs cannot self-authorize a changed stage.
- `derive_native_profile` consumes the same factual inputs as old `_derive_profile` except no NVFP4 layout argument; adds required `source_lock_sha256`, `scheduling`, `additional_host_reserve_bytes` and uses the registered native layout. It does not read files.

- [ ] **Step 1: Add RED policy and ledger tests.** Build full native rank plans using the completed stage fixture or the real frozen inventory plus registered native config. Do not use a tiny fake geometry to prove a production memory budget. Compare native derivation to the independent existing `deepseek_v41_memory_budget`/`derive_rule_h` result, at distinct rank MemTotal values `130661142528` and `130661138432`.

```python
def test_native_policy_is_explicit_and_closed():
    from mirage.adapters.deepseek_v41_native_promotion import native_scheduling, validate_native_scheduling
    policy = native_scheduling(prefill_overlap=False)
    assert policy == {'joint_decode':0, 'speculation':False, 'lookahead':False,
        'prefill_overlap':False, 'prefill_mode':'fixed', 'quantum':16384,
        'duty_percent':75, 'paired_gathered_quant':False}
    assert validate_native_scheduling(policy) == policy
    for field, value in [('quantum',4096), ('duty_percent',50), ('joint_decode',2),
                         ('speculation',True), ('paired_gathered_quant',True)]:
        changed = dict(policy, **{field:value})
        with pytest.raises(MirageError):
            validate_native_scheduling(changed)
```

For ledger tests, construct the existing neutral activation seed from the actual plan/index hashes and native pool. Assert four 1M banks, native prefill bytes, one 192-slot stream ring/minimum cache, 18,800,640-byte slots, queue depth `cache_slots+192`, independent MemTotal preservation, exact additional8GiB external reserve, and no NVFP4 projection ledger. Calculate the minimum allowed memory using existing budget terms and assert one byte below fails without changing the input plan. Reuse the boundary pattern in `tests/test_deepseek_v41_nvfp4_budget.py:57`.

- [ ] **Step 2: Run RED before implementing.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_promotion.py -k 'policy or ledger or memory' -q
```

- [ ] **Step 3: Implement native-only profile arithmetic with unchanged legacy defaults.** Do not pass a native layout into `validate_nvfp4_layout`. Native scratch excludes the old `projections` map and includes the real native prefill ledger, `projection_workspace_bytes=52480`, common bank/checkpoint/store/ring/max-node terms. Include native architecture/attention/source-lock identity and canonical profile/budget/activation/deployment hashes. Re-derive the entire expected document during validation; a self-consistent edited profile cannot change reserve/geometry.

```python
prefill = deepseek_v41_prefill_workspace_bytes()
budget = deepseek_v41_memory_budget(
    plan, tp_rank=rank, model_index_sha256=model_index_sha256,
    plan_sha256=plan_sha256, resident_pack_bytes=resident_pack_bytes,
    expert_block_count=expert_block_count, slot_bytes=layout.block_bytes,
    resident_states=4, side_slots=0, prefill_workspace=prefill,
    layer_blocks=layout.layer_blocks)
budget['external_baseline_bytes'] += 8 * 1024**3
rule_h = derive_rule_h(budget, mem_total_bytes=mem_total_bytes)
```

Factor only shared activation/profile assembly arithmetic from `_derive_profile` if it removes duplication; preserve exact legacy document hashes in regression tests. Native profile filename/kind is fixed by the spec, with no `gate_sha256` or scalar-calibration claims.

- [ ] **Step 4: Implement bound-base admission and cleanup.** Extend the native branch of stage-provenance validation to consume the previous phase’s exact incomplete stage. Require actual materialized/mounted payloads, verify package and retained source/producer/literal joins, seed activation, derive native profile before publishing binding/activation/budget/profile. Reuse `.bind.lock`, fsync, no-overwrite and failure cleanup. A base completion has source/profile identity only; it writes no composition-lock/receipt or overlay documents, allowing reuse with either base-only or patched recipes. End with selected-file identity checks and `_check_native_exclusions(stage)`; also recheck any raw source root already retained by this operation without a redundant model rehash.

Test the real tiny package/binding seam from `tests/test_deepseek_v41_nvfp4_stage.py`, with private native closure substitution only in tests. Zero placeholders, corrupted resident/expert/Engram bytes, stale source provenance, existing completion, a concurrent bind lock, and a failure after actual binding must fail without a final completion. Inject each forbidden name during the bind callback and assert cleanup; protect original stage/source inodes.

- [ ] **Step 5: Verify and commit.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_promotion.py tests/test_deepseek_v41_nvfp4_budget.py tests/test_deepseek_v41_nvfp4_stage.py -q
git diff --check
git add src/mirage/adapters/deepseek_v41_native_promotion.py runtime/experiments/deepseek_v41/nvfp4/prepare.py runtime/experiments/deepseek_v41/nvfp4/stage.py runtime/experiments/deepseek_v41/native_package.py tests/test_deepseek_v41_native_promotion.py
git commit -m "feat: bind native 1017 stages with derived runtime profiles"
```

### Task 2: Optional overlay and immutable native composition publication

**Files:**
- Modify: `src/mirage/adapters/deepseek_v41_native_overlay.py` at `_composition_source`, `_base_metadata`, `_with_local_metadata`, provenance preservation and composition receipt seams.
- Modify: `runtime/experiments/deepseek_v41/nvfp4/prepare.py` paired publication/verification dispatch.
- Test: `tests/test_deepseek_v41_native_promotion.py`, existing native/NVFP4 overlay tests.

**Interfaces:**
- Produce the spec’s `make_composition_overlay_manifest`, `inspect_composition_overlay`, `write_composition_receipt`, `verify_composition_receipt`, `publish_composition_profiles`, `verify_composition_publication`.
- Existing NVFP4 wrappers retain strict NVFP4 inputs and exact output bytes.

- [ ] **Step 1: Write RED native base-only/patched tests using real tiny files.** Extend the existing paired-publication fixture seam; keep private synthetic geometry clearly separate from public native source admission. Verify exact optional-patch argument matching, one replacement, TP2 weight/scale half reassembly, unchanged complement, independent payload inodes, and the native receipt file set from the spec. Pin both original literal receipt byte strings and verify them after overlay publication.

```python
@pytest.mark.parametrize('patched', (False, True))
def test_native_composition_file_closure_is_exact(patched):
    from mirage.adapters.deepseek_v41_native_promotion import native_composition_files
    files = set(native_composition_files(patched=patched))
    assert 'runtime-profile.json' in files
    assert {'literal-provenance.json', 'literal-inputs/rope-generation-receipt.json',
            'literal-inputs/engram-hash-receipt.json'} <= files
    assert not {'hf_quant_config.json', 'nvfp4-profile.json', 'colsplit-provenance.json'} & files
    overlays = {'overlay-manifest.json','overlay-provenance.json','overlay-verification.json'}
    assert (files & overlays) == (overlays if patched else set())
```

- [ ] **Step 2: Run RED.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_promotion.py -k 'composition or overlay or publication' -q
```

- [ ] **Step 3: Add exact native source/provenance dispatch.** A selected native composition is not `_LEGACY_SOURCE`. Keep `_with_local_metadata`’s old fixed capacity branch only for `composition is None`; selected native stages validate Task1’s actual native profile. Add a native source/provenance checker using the admitted source lock, native producer/layout/config/graph/source-receipt joins and the existing full mounted-expert checks. Do not call `_nvfp4_base_provenance` or insert fake fields to satisfy it.

```python
if definition.source_contract.composition is None and not definition.source_contract.nvfp4:
    expected_slots = (4141, 4188)[definition.tp_rank]
    terms = {row['name']:row['bytes'] for row in budget['terms']}
    require(definition.plan['limits']['max_positions'] == 1048576 and
        act['limits']['positions'] == 1048576 and act['limits']['sessions'] == 1 and
        len(pools) == 1 and pools[0]['slots'] == expected_slots and
        pools[0].get('stream_slots') == budget['stream_slots'] == 192 and
        act['io']['queue_depth'] == expected_slots + 192 and
        terms.get('runtime_state_bank') == 13515721979 and
        terms.get('runtime_state_bank_alignment') == 3060,
        'production 1M/four-state admitted capacity differs')
elif native_selected:
    validate_native_profile_document(profile)
    require(profile['activation'] == act and profile['memory_budget'] == budget,
            'native base activation/budget differs')
```

Keep the existing inline legacy capacity block at `_with_local_metadata:482`; the change is its condition, not its numbers. Use that module’s existing `_require` spelling when integrating the shown assertions. Derive `native_selected` by the closed architecture profile, not filename presence.

- [ ] **Step 4: Reuse converter/publication loops and finalize exact receipts.** Preserve source-only provenance, byte audit and original literal receipts in the native branch. Do not reuse original base `publication.json` as output completion. For both ranks, optional conversion/copy → materialize as existing policy requires → actual binding → new native budget/profile → composition lock → exact native rank receipt. Verify the whole pair and original source identities/exclusions before atomic publish. Use `rank_mem_total_bytes={0:...,1:...}` only in the new interface; reject missing/ambiguous rank observations.

Recompute native composition receipts from actual files and binding using the spec’s exact closure/kind. After each long hash/copy/verification and at final boundary call `_check_native_exclusions` on native stage roots; explicitly reject `nvfp4-profile.json` and colsplit evidence too. Test mutations added during verification, including dangling links. Stage origin documents are preserved byte-for-byte and checked as original-base evidence; do not compare their original model root hash to the patched root.

- [ ] **Step 5: Verify and commit.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_promotion.py tests/test_deepseek_v41_native_overlay.py tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_nvfp4_stage.py -q
git diff --check
git add src/mirage/adapters/deepseek_v41_native_overlay.py runtime/experiments/deepseek_v41/nvfp4/prepare.py tests/test_deepseek_v41_native_promotion.py
git commit -m "feat: publish native 1017 compositions with verified overlays"
```

### Task 3: Truthful native runtime builds, pair release and destination admission

**Files:**
- Modify: `runtime/experiments/deepseek_v41/nvfp4/build.py`, `deploy.py` only build/release/package/destination functions.
- Create: `tests/test_deepseek_v41_native_release.py`.
- Extend: `tests/test_deepseek_v41_composition_serving.py`, `tests/test_deepseek_v41_nvfp4_deploy.py` only shared regression coverage.

**Interfaces:**
- Produce `build_composition_release(config: dict, output: Path) -> dict`.
- Keep existing `derive_target`, `finalize_rank`, `observe_rank` signatures with explicit profile dispatch.
- New native local config schema2 = existing local config fields plus `architecture_profile`; native pair config schema3 = current composition-aware pair config fields plus `architecture_profile`. Reject native profile in legacy config versions.

- [ ] **Step 1: Write RED pure schema/build-command and fake-execution tests.** Native build command selection includes all current common targets plus `mirage_deepseek_v41_fp4_gemv_test`, `mirage_deepseek_v41_prefill_ffn_test`, `mirage_deepseek_v41_decode_twins_test`, `mirage_deepseek_v41_prefill_attention_test`. No GPU executable is run by the local build recipe; CTest remains the exact CPU regex. Assert native local/pair kinds and hash domains from the spec, old default command vectors unchanged, actual native artifact substitution rejection, and `gpu_evidence=not_run`.

For target tests, build a native schema3 fixture from the actual native layout/build identity and a structurally valid synthetic schema2 lock. Verify the same target profile/tuple/revision/overlay null-vs-hash and exact native integer fields. Mutation tests cover each tuple field, fractional/bool integer values, missing profile/source lock, stale producer digest and NVFP4 kind/domain substitution.

- [ ] **Step 2: Run RED.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_release.py -q
```

- [ ] **Step 3: Add profile-aware build artifact/identity selection.** Add private `profile_id=None` parameters to `_native_commands`, `_output_artifacts`, `_completed_cpu_execution`, `_pair_host` as needed; old calls produce exact old values. Native receipt identities add `architecture_profile` in their closed identity sets. Use native local/bundle/pair domains; do not broaden old validation to accept either kind regardless profile. Keep the real common CUTLASS/toolchain/runtime-library closure because the shared binary still compiles both backends. Do not copy those runtime dependency claims into the native model producer identity.

In `_package_mapping`, native selected publication uses Task2’s verifier and runtime profile filename; `_build_identity` uses the exact stage native dictionary. Preserve all full tree/index/payload joins and source-receipt **raw-byte** hashing. `_complementary_packages` additionally requires equal profile/attention/native source identity and the existing opposite EP2 ownership; no colsplit native shortcut.

- [ ] **Step 4: Extend portable finalization and test real tiny copies.** In `deploy._documents`, `_fast_package`, `_rank_acceptance`, and `finalize_rank`, use the exact native closure/profile kinds. Skip stale local binding/profile/completion/receipt on copy; preserve original source/literal documents. Rebind actual destination files and rederive profile from observed MemTotal/reserve/policy. Preserve existing same-path acceptance pins before stat checks; neither rehashed corruption nor stale copied binding can self-authorize reuse. Assert destination receipt/activation file hashes change when local file facts change, while model/source/literal bytes stay exact. Inject exclusion entries during long copy/admission and reject before completion.

Use existing `tests/test_deepseek_v41_composition_serving.py:124` as the real-file pattern, replacing only private native profile/closure facts. Explicitly test one rank having insufficient memory and a 4096-byte difference between host totals. Final target generation must use final destination activation **file-byte** hashes rather than profile canonical digests.

- [ ] **Step 5: Verify and commit.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_release.py tests/test_deepseek_v41_composition_serving.py tests/test_deepseek_v41_nvfp4_deploy.py tests/test_deepseek_v41_nvfp4_build_checks.py -q
git diff --check
git add runtime/experiments/deepseek_v41/nvfp4/build.py runtime/experiments/deepseek_v41/nvfp4/deploy.py tests/test_deepseek_v41_native_release.py tests/test_deepseek_v41_composition_serving.py tests/test_deepseek_v41_nvfp4_deploy.py
git commit -m "feat: admit native 1017 runtime releases and portable destinations"
```

### Task 4: C++ target admission, attention selection and cross-rank target binding

**Files:**
- Modify: `runtime/experiments/deepseek_v41/serve/{target_manifest.hpp,target_manifest.cpp,v41_serve.cpp,CMakeLists.txt}`.
- Modify: `runtime/modules/model_runtime/session_backend_service.cpp`, `tests/provenance_emission_cases.hpp`.
- Extend: `serve/tests/target_manifest_test.cpp`.
- Create shared synthetic target fixture: `tests/fixtures/v41_native_target_schema3.json`.

**Interfaces:**

```text
V41AttentionProfile attention_profile_for(const TargetManifestV1& target);
std::array<std::byte,32> native_target_connection(
    const std::array<std::byte,32>& nonce, const TargetManifestV1& target);
```

The connection helper validates the native tuple, serializes all existing target fields canonically from the typed value (including both ordered rank hashes and release ID), and hashes exactly the spec’s domain + original32 nonce + canonical-target32 digest. Do not cache a digest that could become stale after an in-memory field mutation, and add no wire/JSON field. Existing old profiles do not call it and retain original connection bytes.

- [ ] **Step 1: Add RED CPU acceptance/mutation tests.** Extend the existing real-file target fixture builder with actual registered native config/layout, schema2 lock, native receipt closure, native source receipt formatting and build dictionary. Keep current NVFP4 tests unchanged. A native minimal target must select 1017; every unsupported profile/tuple/source/graph mismatch fails before attention assignment.

```cpp
using P = mirage::backends::deepseek_v41_ffn::V41AttentionProfile;
auto native = read_target_manifest(native_target_path);
check(attention_profile_for(native) == P::flash_1017_v1, "native profile selector");
check(attention_profile_for(legacy_target) == P::september_v1, "legacy selector drift");
std::array<std::byte,32> nonce{};
nonce[0] = std::byte{1};
const auto first = native_target_connection(nonce, native);
nonce[0] = std::byte{2};
check(first != native_target_connection(nonce, native), "nonce discarded");
```

Also mutate each target package/activation/release/profile field and assert a different derived connection digest; identical canonical target values with different JSON whitespace give the same digest. Construct existing transport headers with the derived digests and prove mismatched targets/native-vs-legacy produce unequal authenticated header identities; do not claim to execute NCCL or assume an existing SPMD fake-peer harness. Old wire vectors remain unchanged. The actual two-rank rejection is a later root-owned exclusive integration gate.

- [ ] **Step 2: Build/run only the targeted CPU tests for RED.** Use an existing configured CPU-capable build directory supplied by the executor; the task must not bootstrap network dependencies or run GPU tests. Required targets are `mirage_deepseek_v41_target_manifest_test`, `mirage_session_backend_service_test`, `mirage_cursor_backend_service_test`, plus existing `mirage_tp2_serving_test` as transport/session regression coverage. Record the exact configure/build directory and commands in execution evidence:

```sh
cmake --build "$MIRAGE_CPU_BUILD" --parallel 2 --target mirage_deepseek_v41_target_manifest_test mirage_session_backend_service_test mirage_cursor_backend_service_test mirage_tp2_serving_test
ctest --test-dir "$MIRAGE_CPU_BUILD" --output-on-failure -R '^mirage_(deepseek_v41_target_manifest|session_backend_service|cursor_backend_service|tp2_serving)_test$'
```

`MIRAGE_CPU_BUILD` is an explicit executor-selected existing build directory, not a repository default. Failures must identify missing native acceptance before implementation.

- [ ] **Step 3: Implement exact native document validation and selector.** Branch by registered architecture profile; native requires lock2/source exact six fields, uncorrected totals, no quant metadata key/file, native config canonical pin, complete registered native layout including six views and `block_bytes/workspace_bytes_per_token`, native source receipt kind and formatting, native producer kind/build identity, correct 1017 graph variant/provider hash, and Task2’s exact composition receipt files. Reuse common overlay pair/extents/current-identity joins. Reject excluded entries via `symlink_status`/lexistence semantics, including dangling symlinks, at entry and final boundary. Do not let a self-consistent native JSON digest replace exact registered geometry/profile values.

Join the native profile’s retained derivation inputs to the actual stage plan and package byte/count facts; they are not a separate source authority. Add the backend’s CUDA-independent include directory to the CPU target build; do not link CUDA for the selector tests. Native config/source/literal records are hash-checked; original stage provenance remains original-base evidence after patch. Extend `SessionBackendInfo::Provenance::validate_release_identity` with the same closed native tuple while retaining all old schema branches.

- [ ] **Step 4: Wire after validation and before plugin creation.** Parse native target before cluster bootstrap and bind the existing `EndpointConfig.connection` to its canonical target, retaining the original nonce in the digest. Use the same modified config for collective and session links. Validate each rank package/target/graph before plugin instantiation, then assign the enum and reject conflicting backend environment. Missing target for a 1017 graph fails; no-target old graph retains September. Existing prefill propagation copies the assigned enum and needs no second quantizer or new allocation.

```cpp
validate_composition_package(stage, target, rank);
activation.attention_profile = attention_profile_for(target);
// Register/create resident and routed plugin instances only after this point.
```

Add a CPU test seam around admission/activation configuration that records whether plugin creation was reached. A rejected native target must never reach it. Successful native configuration must reach it with the 1017 enum; retained fixtures reach it with September. Do not claim this CPU seam executes CUDA.

- [ ] **Step 5: Run targeted CPU checks and commit.** Re-run the exact CPU tests after implementation and `git diff --check`; inspect that no generic wire schema or legacy connection path changed. Commit the C++ and shared fixture files with message `feat: bind native 1017 execution to authenticated target`.

### Task 5: Rust target selection, provenance equality and unchanged public alias

**Files:**
- Modify: `runtime/services/deepseek_v41_agent/src/{engine.rs,main.rs,model_card.rs,v4_service.rs,dsv41.rs}`.
- Create: `runtime/services/deepseek_v41_agent/tests/dsv41_1017_fixtures.rs` and a separately pinned `tests/fixtures/dsv41_1017/` text fixture set. Extend the common fixture helper only if it retains explicit per-source identity checks; do not weaken or relabel the September fixtures.
- Test: those modules’ existing unit/protocol tests; use the shared native target fixture.

**Interfaces:**
- Add `TargetProvenance::validate_target(&self) -> Result<(),String>` and `ServiceConfig::select_target(&mut self, &TargetProvenance) -> Result<(),String>`.
- Retain `validate_nvfp4`/`select_nvfp4_target` as old NVFP4-only wrappers, so callers cannot silently broaden historical contracts.
- Neutral manifest reader `read_target_manifest(path: &str)` preserves exact unknown/duplicate/type/null rejection; old reader can delegate then require NVFP4.

- [ ] **Step 1: Add RED native parse/card/health tests.** Parse the shared fixture, require profile/native kernel/layout/source revision/build digests and nullable overlay semantics. Mutate each cross-field tuple and verify errors. Native card with supplied expected target requires `BackendInfo.provenance == expected`; missing/different actual provenance fails, even with matching display name. Old native card without a target and old NVFP4 fixtures behave identically.

```rust
let native: TargetProvenance = serde_json::from_str(NATIVE_SCHEMA3).unwrap();
native.validate_target().unwrap();
assert!(native.validate_nvfp4().is_err());
assert_eq!(native.served_model, "deepseek-v4.1-flash");
let mut config = ServiceConfig::for_card(&DEEPSEEK_V41_FLASH);
config.select_target(&native).unwrap();
assert_eq!(config.aliases, vec!["deepseek-v4.1-flash"]);
assert!(!config.accept_any_model);
```

`NATIVE_SCHEMA3` is `include_str!` of the shared fixture; compute its relative path from the Rust source file and keep the fixture bytes common with C++/Python tests.

- [ ] **Step 1b: Add RED official 1017 tool-continuation and text-golden tests.** Read the authenticated local evidence `reports/v41-1017-adoption-20261018/encoding-1017/` and its copy receipt (13 Git blobs verified against the pinned official download manifest). The exact source SHA is in the spec; these are primary examples, not model output. For `q1 → assistant(a1,r1) → q2 → assistant(r2,lookup) → tool(value)` with thinking, dropping enabled and no tools declaration, assert `r1` is gone, `<think>r2</think>` remains, and the suffix is `<tool_result>value</tool_result><｜Assistant｜><think>`. Appending real user `q3` must remove `r2`. Exercise joined segments plus full `encode_messages` bytes, the service `Conversation` path with `tool_choice=none`, declared-tools retention, mixed text/tool-result blocks, and retained empty/missing-block/mid-system behavior.

Use official text input/output pairs 1–4 for a distinct 1017 fixture set with raw source/file hashes and provenance. Attach top-level tools as official `load_cases` specifies. Preserve every existing September fixture byte/hash; the current common harness intentionally pins that source. Do not execute the downloaded Python suite or import publisher helpers merely to copy these already authenticated expected outputs. Current parser namespace normalization and permissive malformed-output handling remain unchanged; valid spaced-completion coverage is scoped accordingly. Record the pre-fix missing-current-reasoning failure.

- [ ] **Step 2: Run RED with the existing Cargo lock/dependency environment.**

```sh
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline native_target
```

Name the new focused tests with `native_target` so this filter executes them; assert the selected test count is nonzero. No live backend/model calls.

- [ ] **Step 3: Implement neutral target validation and selection.** Deserialization of schema3 calls `validate_target`; legacy schemas keep their old requirements. In main, read a supplied `MIRAGE_TARGET_MANIFEST` for the native card too; existing NVFP4 card still requires one. Require encoder/tokenizer/vocab compatibility and exact profile-to-card backend compatibility. In `ModelCard::validate_backend`, selected target changes expected base identity and requires exact provenance equality for both formats. Do not accept arbitrary backend IDs just because a target exists. Preserve explicit served-model/alias conflict rejection.

Port only the official nonempty-block guard in `dsv41.rs::find_last_user_index` so tool-only messages remain in their current turn. Do not add a new chat abstraction or revision flag; this narrow correctness fix is the explicit rendering exception in the spec. Health/model display must show actual 1017 source revision/new patch SHA/profile/composition/release, while API requests retain the alias. Existing card sampling/encoder defaults remain unchanged; this task changes provenance selection only. Add a test where a request uses `deepseek-v4.1-flash` but a September or wrong-patch backend is supplied: startup fails rather than hiding it behind the alias.

- [ ] **Step 4: Run affected Rust CPU tests and commit.** Run the focused tests, then the existing engine target/protocol, model card, main manifest and service health tests. Record nonzero counts and existing ignores separately; no broad GPU work. `git diff --check`; commit message `feat: validate native 1017 frontend target provenance`.

```sh
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --lib target
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --lib model_card
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --lib health
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --bin mirage-model-server target_manifest_schema
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --lib dsv41
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --test dsv41_fixtures
cargo test --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --locked --offline --test dsv41_1017_fixtures
git diff --check
```

### Task 6: Native generation policy, exclusive evidence and thin operator CLI

**Files:**
- Modify: `runtime/experiments/deepseek_v41/nvfp4/deploy.py` generation/evidence/runtime-command branches, `guard.py` only profile-specific prerequisite kind if needed.
- Create: `runtime/experiments/deepseek_v41/composition_promote.py`.
- Audit only here: old `ops/make_operator.py` / `operator_colsplit2.py`; Task7 supplies the separate thin native generator and recovery contract. Do not import or execute those top-level historical templates.
- Create: `tests/test_deepseek_v41_native_deploy.py`.
- Update: `docs/operations/model-compositions.md`.

**Interfaces:**
- Existing `prepare_generation`, `validate_generation`, `runtime_commands`, `_check_health`, `start_generation`, stop/status/controller interfaces remain; native kinds/domains/policy/evidence are exact branches.
- Add pure `validate_native_exclusivity(receipt: dict, gate_intervals: list[dict]) -> None` for already byte-authenticated root-owned maintenance/job evidence. It checks host/boot/generation identities, confirmed prior model stops, complete job start/end intervals, and no overlap. Its private `_validate_native_job_intervals(jobs: list[dict]) -> None` accepts unique job IDs, nonempty distinct host IDs, finite `started_at < ended_at`, and rejects intersecting intervals across the whole two-host reservation. It never operates on hosts.
- CLI exports `bind`, `publish`, `verify-publication`, `build` via the spec functions; operational destination/generation commands retain the existing module/parser with strict native dispatch. No new autonomous operator or transport.

- [ ] **Step 1: Add RED policy/runtime/fake transport tests.** Native runtime env must set `MIRAGE_V41_EXPERT_BACKEND=mxfp4`, `MIRAGE_FRONTEND=deepseek-v4.1`, required target path, fixed16384/duty75, resident4/active4, spec0/joint0 and `MIRAGE_V41_NVFP4_PAIRED_GATHERED_QUANT=0`. It must not take legacy non-diagnostic 4096/50 defaults. Target-derived alias and configured canonical port18971 remain. Reject JSON booleans masquerading as integer policy fields, alias/env conflicts, changed reserve, and mismatched host/runtime profile.

Add exact native generation-digest/kind/draft tests and preserve old generation fixtures unchanged. `purpose=promoted` remains rejected; a healthy candidate/diagnostic is never silently labeled promoted. Same policy must reach frontend health checks, not just argv.

- [ ] **Step 2: Add RED component/exclusivity evidence tests using fake receipts.** Validate raw evidence bytes before parsing. Require the seven native gates in the spec. Sequential jobs can run across both GPUs as one explicitly identified TP2 job, but independent component jobs may not overlap the maintenance interval or a model job. Include adversarial tests for missing confirmed old stop, `exclusive=true` without underlying records, reversed/incomplete time bounds, wrong boot/job IDs, overlapping gate intervals, telemetry gaps, OOM/reserve stops, missing negative control and replayed old binary hashes.

```python
def test_exclusivity_rejects_overlapping_independent_gpu_jobs():
    from runtime.experiments.deepseek_v41.nvfp4.deploy import _validate_native_job_intervals
    jobs = [
        {'job_id':'a', 'hosts':['h0'], 'started_at':12, 'ended_at':30},
        {'job_id':'b', 'hosts':['h1'], 'started_at':30, 'ended_at':40},
    ]
    _validate_native_job_intervals(jobs)
    jobs[1]['started_at'] = 20
    with pytest.raises(DeployError):
        _validate_native_job_intervals(jobs)
```

This test proves the overlap rule after a valid baseline. The outer evidence tests separately include actual small files and pins to prior stop/launch/completion/telemetry records, derive these intervals from them, and require exact equality with the declared job list. A TP2 model is one unique job with both host IDs; it cannot overlap any component job. Do not accept an outer rejection test merely because an unrelated required field was absent.

- [ ] **Step 3: Implement profile-specific generation/evidence branches.** Use the native domains/kinds from the spec for local/pair/destination/component/draft/generation artifacts and the native io_uring prerequisite receipt; retain actual shared prerequisite checks. Derive runtime controls from the sealed native target/profile/policy, with exact rank acceptance and release joins. Reuse current guard/lease/fail-stop/cleanup logic and private state identities; do not weaken deadlines, reserve, ownership or supervisor rollback.

Native numerical evidence parsers require these actual executions and distinguishing output:

| Gate | Admitted command shape | Required evidence |
| --- | --- | --- |
| `fp8` | Existing fixed FP8 gate args | Existing 96-case/700416-value and plugin checks. |
| `engram-positive`, `engram-negative` | Existing fixed original-fixture commands | Existing exact summary, hashes/guards and intentional negative result. |
| `native-fp4` | `mirage_deepseek_v41_fp4_gemv_test --rounds=1` | `V4.1 fp4_gemv_m1 bit-exact gate passed`, owner cases0..6, original AOT/twin pins and a positive mismatch count for the intended negative control; reject rounds0/bench-only evidence. |
| `native-prefill-ffn` | `mirage_deepseek_v41_prefill_ffn_test --rounds=1 --sizes=1,16,256,16384 --wave-pairs=4096` | Actual gate coverage for all requested sizes, ordered arrival/subset checks and final PASS; reject skipped/benchmark-only flags. |
| `attention-1017-quant` | `mirage_deepseek_v41_decode_twins_test` | `attention profiles (N512 oracle, complete BF16 bytes + scratch guards): bit-identical` and final nonzero cases/zero failing. |
| `attention-1017-wo` | `mirage_deepseek_v41_prefill_attention_test --components` | PASS for profile1 rows1/2/4/8/16/33, both alias modes, attended/WO-A/FP8/WO-B/tail/invalid-profile checks; final zero failures. |

These commands are validator/recipe definitions, **not instructions to execute GPU work during this implementation**. Root must fit the measured exclusive job within reserve and finite bounds. If stdout lacks enough explicit coverage for an exact parser, add a small deterministic summary line to that existing test executable and pin its new build; do not infer success from exit0 alone.

- [ ] **Step 4: Implement the thin CLI.** CLI `bind` requires stage/lock/rank/MemTotal/reserve/states/scheduling file. `publish` requires the base pair, lock, optional patch, both rank memory observations, reserve/states/scheduling and new output. `verify-publication` only reads files. `build` consumes the exact local/pair config and output. All parsing/dispatch routes to the normative functions; no duplicate business logic. Task7 produces the native recovery-compatible operator and its pinned configuration; neither is installed by tests.

Document base binding → optional pair publication → runtime builds → portable finalization → native release/target → exclusive root-owned gates → one TP2 candidate at a time → evidence-backed canonical cutover. Preserve the old rollback generation recipe; do not stop it or overwrite installed state. Explain that actual canonical native service is still required after external numerical/capability/performance/rollback evidence; CPU implementation completion is not the user’s final deployment completion.

- [ ] **Step 5: Verify the complete CPU chain and commit.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_promotion.py tests/test_deepseek_v41_native_release.py tests/test_deepseek_v41_native_deploy.py tests/test_deepseek_v41_composition_serving.py tests/test_deepseek_v41_nvfp4_deploy.py tests/test_deepseek_v41_nvfp4_supervisor.py -q
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m runtime.experiments.deepseek_v41.composition_promote --help
git diff --check
```

Repeat the targeted C++/Rust CPU tests after any shared target-fixture changes, then stop testing once affected checks pass. Commit implementation/docs with message `feat: add guarded native 1017 candidate deployment policy`. Report actual test counts, native schema/kind/domain/target parity, old byte-golden preservation, skips, commits and any remaining issues. Do not run model jobs, GPU CTest, payload copies, or service cutover.

### Task 7: Recovery-compatible native operator without colsplit-template drift

**Files:**
- Create: `runtime/experiments/deepseek_v41/nvfp4/ops/make_native_operator.py` and `ops/native_operator.py`.
- Modify narrowly: `runtime/experiments/deepseek_v41/nvfp4/supervisor.py` (closed native config and target-aware health); `deploy.py` (optional controller-start notification hook only).
- Extend: `tests/test_deepseek_v41_nvfp4_supervisor.py`; create `tests/test_deepseek_v41_native_operator.py`.
- Update: `docs/operations/model-compositions.md`.

**Interfaces:**
- `write_native_operator(config: dict, output: Path) -> dict` publishes a fresh directory containing `llc2-<tag>-operator.py` and `llc2-<tag>-operator.json`; `tag` is the first12 characters of its pinned full runtime source revision.
- `native_operator.main(config_path: Path, expected_sha256: str, argv: list[str] | None = None) -> int` admits the actual config bytes, then supports `start`, `status`, `stop` through existing deploy functions.
- Add optional keyword `on_controller_started=None` to `deploy.start_generation`. Invoke it only after durable ownership/controller identity publication and before the wait-for-ready loop; default callers retain existing behavior. Callback failure takes the existing fail-stop cleanup path.
- Existing supervisor config remains exactly `{operator: filename}`. Native config is `{operator: filename, native: {...}}`, where native has exactly `operator_sha256`, `operator_config_sha256`, `architecture_profile`, `source_revision`, `source_root`, `release_build_id`, `served_model`, `policy_sha256`. All hashes/source/profile fields are validated before any mutation; no present-null compatibility alias.

- [ ] **Step 1: Record the exact call-site audit and write RED tests.** `source_env` accepts only `llc2-([0-9a-f]{12})-operator.py` and derives `BASE/latest-<tag>-source`; retain both strings for native. `supervisor.start` parses the JSON line `phase=controller_started` and then waits for `status=ready` plus health. `current_state` reads `BASE/first-model-smoke-current.json`. Existing `make_operator` rewrites an installed old colsplit template at import time and `operator_colsplit2.start` selects old draft/release, diagnostic domains and flags; the new generator must never import or text-rewrite either file.

```python
def test_native_operator_keeps_supervisor_filename_mapping(tmp_path, monkeypatch):
    from runtime.experiments.deepseek_v41.nvfp4 import supervisor
    monkeypatch.setattr(supervisor, 'BASE', tmp_path)
    env = supervisor.source_env('llc2-012345abcdef-operator.py')
    root = tmp_path/'latest-012345abcdef-source'
    assert env['PYTHONPATH'] == f'{root}/src:{root}'
    for name in ('native-012345abcdef-operator.py', '../llc2-012345abcdef-operator.py',
                 'llc2-012345ABCDEf-operator.py', 'llc2-012345abcdef0-operator.py'):
        with pytest.raises(ValueError):
            supervisor.source_env(name)
```

Add meaningful generator tests: raw script/config pins agree, generated script compiles without executing, imports are side-effect free, old template is never read, caller-selected paths replace hardcoded home paths, no overwrite occurs, and native profile/release/target/policy failures reject before deploy calls. Add one valid fake start followed by one valid supervisor recovery: assert same native source/profile/release/alias/fixed16K-duty75/four banks/8GiB reserve, fresh generation+connection nonces, correct event/current-pointer, and exact fake guard cleanup on failure. Keep the old supervisor fixture expectations unchanged.

- [ ] **Step 2: Run RED.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_nvfp4_supervisor.py -q
```

- [ ] **Step 3: Implement the small config-driven wrapper.** The generated Python script embeds the native operator-config raw SHA and invokes `native_operator.main`; it contains no copied SSH/controller/lease/runtime environment logic. The operator config pins the approved draft/recipe and release descriptor, source tree/full revision, native profile, output/state base, endpoint/alias/policy and rollback operator/config descriptors. It is a new native kind `mirage.v41.native.operator`, schema1. The script hash is pinned by supervisor config, so there is no script↔config self-hash cycle.

On every start, verify config/recipe/release/source pins and call `prepare_generation`/`start_generation` through the native path. The controller-start callback atomically writes the existing current-pointer shape `{state, generation_id}` and emits `{'phase':'controller_started','state':str(state)}` to stdout. Do not claim ready there; return the deployment status only after the existing controller’s real readiness checks. A restart redoes admission and uses new nonces; it must not invoke old `diagnostic_rebuild`, old release domain, colsplit kernel/layout, joint4 or NVFP4-specific environment overrides.

```python
def announced(state, manifest):
    guard.put(base/'first-model-smoke-current.json',
              {'state':str(state), 'generation_id':manifest['generation_id']})
    print(json.dumps({'phase':'controller_started','state':str(state)}), flush=True)
```

`base`, `state` and `manifest` come from the already validated operator config/generation, not ambient unchecked environment. Reuse the same actual source-root validation used by the supervisor filename mapping. Historical `llc2` in the filename does not justify native metadata describing colsplit.

- [ ] **Step 4: Make native recovery health strict without changing old defaults.** Parse the optional native supervisor object with exact fields and validate script/config pins plus matching source-root/tag/full revision. For native config only, use current generation’s admitted target and policy with `deploy._check_health`; reject an old source, wrong overlay/release, wrong backend/profile, or wrong scheduling despite `status=ok`. Keep legacy `healthy()` behavior for the original one-key config. The supervisor retains existing pause, rate-limit, cooling, peer-readiness and confirmed-stop ordering, and must not install/select the new config automatically.

Tests use fake clocks, subprocesses and transport from the existing `rig`: native recovery remains paused when requested, never starts while another GPU/model job is active, waits for both hosts stopped/cool, and retains old ownership protections. A failed native restart leaves inspectable failure evidence and the pinned rollback operator/config available; do not silently rewrite supervisor config to a different model.

Audit the public-start lifecycle too: `start_generation` initially writes `validated`, whereas the historical supervisor’s starting set names `diagnostic_prepared/preparing/starting/verifying`. For an admitted native current generation, treat a live matching controller in `validated` as an in-progress start within the existing finite readiness deadline; add fake tests for transition to ready and expiration/controller death. Do not turn an unowned/stale `validated` status into indefinite immunity from recovery, or change the old state behavior silently.

- [ ] **Step 5: Verify and commit recovery support.**

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests python3 -m pytest tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_native_deploy.py tests/test_deepseek_v41_nvfp4_supervisor.py tests/test_deepseek_v41_nvfp4_deploy.py -q
git diff --check
git add runtime/experiments/deepseek_v41/nvfp4/ops/make_native_operator.py runtime/experiments/deepseek_v41/nvfp4/ops/native_operator.py runtime/experiments/deepseek_v41/nvfp4/supervisor.py runtime/experiments/deepseek_v41/nvfp4/deploy.py tests/test_deepseek_v41_native_operator.py tests/test_deepseek_v41_nvfp4_supervisor.py docs/operations/model-compositions.md
git commit -m "feat: preserve native 1017 identity through supervisor recovery"
```

Root’s later operational gate must exercise one exclusive recovery/restart of the actual admitted native service, confirm its target/policy/alias and reserve again, then restore/verify the chosen final state. Fake recovery tests do not satisfy that physical gate. Do not run it during implementation or disturb current old generation `613e584d3274`.

## Final handoff checklist

- [ ] Native binding derives its own ledger; no legacy slot pin/cached budget leaks through.
- [ ] Base-only and patched receipts close native source, actual Engram payloads, original deterministic literal receipts and complete current package bytes.
- [ ] Native runtime build/release/destination IDs are truthful and cannot accept old NVFP4 kinds after resealing.
- [ ] Python/C++/Rust agree on one synthetic target fixture and reject the same tuple/profile/schema mutations.
- [ ] Target admission sets uint32 1017 attention before plugins; prefill inherits it; nonce and canonical target jointly bind both ranks without changing old wire bytes.
- [ ] Native API alias/endpoint and fixed16K/duty75/four-bank/reserve controls are explicit and health-checked.
- [ ] Exclusive evidence rejects model/gate overlap; no automatic parallel GPU execution was introduced.
- [ ] Native generated operator matches supervisor filename/source-root validation; fake restart preserves target/policy and rollback artifacts, with actual recovery qualification still assigned to root.
- [ ] Root receives a reviewable recipe and clear remaining external qualification/cutover work; old generation remains untouched.
