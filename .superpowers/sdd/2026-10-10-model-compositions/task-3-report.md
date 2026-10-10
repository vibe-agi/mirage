# Task 3 implementation report

Implemented configurable composition release, deployment, native startup admission and Rust frontend provenance. No CUDA arithmetic, historical closed cluster deployment schema, permission guard, live service, or GPU build changes. Task 1/2 receipts remain the publication authority. This report accompanies the Task 3 commit; controller-owned plan and historical task-7d1 report edits are excluded.

## Interfaces and closed inputs

`build.derive_target(base, release_build_id, *, composition: CompositionLock | None = None)` retains the exact 16-field schema1 input template. Existing calls produce the unchanged 17-field schema2 output and fixed legacy source/API identity. Explicit composition produces the exact 20-field schema3 target. The three additions are `architecture_profile`, `composition_sha256`, `source_layout_sha256`; `overlay_sha256` remains required and is JSON null only for base-only composition. Caller-supplied source/model/API/overlay values must agree with the selected lock; they are not silently overwritten. Registered architecture, kernel, quantization and geometry remain fixed. Integer checks reject bool/float equality aliases.

Pair input schema1 is unchanged. New pair input schema2 has the same closed outer keys `{schema_version, mode, hosts, packages, common, comparison, target_inputs}` and `mode: "pair"`. Its closed `common` keys are `{source, layout, overlay, tokenizer, composition}`. Each non-null value is the existing exact `{path, bytes, sha256}` descriptor; overlay is required and may be null only for the base-only lock. Composition points to the complete composition-lock.json, not a digest assertion. Source points to the actual acquisition/source receipt JSON emitted by `source_receipt_bytes(composition.source)` (not the historical source-verification document). Layout is kernel-layout.json, tokenizer is the selected tokenizer bytes, and patched overlay is the actual replacement file. Packages retain exact `{rank, root, inventory, build_id, package_sha256}`, ordered ranks 0 and 1; selected roots must be one verified paired publication's `rank0/model` and `rank1/model`. Existing host, comparison, target_inputs and artifact schemas/gates are unchanged. `target_inputs.target` still describes the 16-field schema1 template; its selected values must match the lock.

Release remains the existing schema1 pair-release. Its identity embeds full `composition` and the raw `common.composition` descriptor pin, so the release digest commits both semantic and byte identity. The package producer build ID is recomputed from compiler/kernel/layout/scratch/alignment facts and stays independent of source weights. Producer source receipt digest is joined to exact serialized acquisition receipt bytes. Common tokenizer/source/layout, both ranks, actual package payload inventory, native binding, profile, optional replacement, and T2 paired publication receipts are checked before release. Existing executable, runtime-library and host artifact checks remain in force.

Deployment explicitly selects composition from the pinned rank lock. Destination document sets include composition lock/receipt, source lock and raw config/quant/index/mount documents; only patched sets include the three overlay documents. Independent copy excludes the old dynamic binding/profile/composition receipt, rebinds and regenerates receipts before acceptance and completion. Repeated fast observation checks sealed acceptance metadata and current receipt files plus local binding/stat checks; full payload verification remains at initial release/reuse preparation and copy receipt creation. Base-only deployment does not invent overlay documents. Target/package/activation/release/lock joins remain exact. HTTP request, response and health probes use the target's served_model.

Public API handoff: `mirage.model_composition.parse_composition_lock(value: dict)` validates an already duplicate-rejected embedded JSON object; file consumers should continue using `load_composition_lock`. Rust `ServiceConfig::select_nvfp4_target(&TargetProvenance) -> Result<(), String>` is the production target-derived configuration seam used by main and available for Task 4 HTTP integration tests. It validates the target and sets schema3 served_model, sole alias and accept_any_model=false. Registered Dsv41 card encoder/tokenizer/vocabulary authority remains in place; conflicting API alias environment settings fail.

## Native and Rust admission

The existing target_manifest library now provides `validate_composition_package(stage, target, rank)` and production v41_serve invokes it before activation. CPU tests exercise actual temporary source/lock/rank/receipt files, including stale and mixed identities. Admission verifies full lock self identity, source audit and normalized layout, raw source metadata hashes and closed source inventory, registered semantic configuration/quantization profile, exact receipt file hashes, producer build/source receipt identity, package/rank/activation/model/plan joins, and optional replacement manifest/provenance/verification plus resident view identity. Base-only rejects overlay documents. Actual payload and binding admission continues through the existing native activation path; the metadata helper does not claim GPU execution or replace those checks. Native Engram source layout comes from schema3 source_layout_sha256. Owner executor selects the backend from admitted kernel/quantization compatibility, without fabricating a fixed repository identity.

C++ and Rust enforce required nullable overlay, exact field sets, duplicate rejection at their JSON boundaries, lowercase digest/revision syntax, ASCII model/API names of length 1..256 with safe slash components, and fixed profile/geometry. Empty-string overlay is rejected (not treated as null). Shared serial/cursor provenance emits schema3 exactly while preserving legacy shapes. Rust ready validation checks complete selected provenance and backend base identity. Optional new fields explicitly set to null are rejected. Existing Rust schema1/2 validations remain unchanged.

The CPU cursor harness carries new provenance but retains its existing `cursor-cpu-fixture` model/1024 vocabulary. Parent explicitly assigned actual HTTP/child fixture adaptation to Task 4; Task 3 supplies the production config hook so that integration need not manually inject an alias.

## TDD and focused iteration

Python commands below use prefix `NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q` from the worktree.

- `tests/test_deepseek_v41_nvfp4_deploy.py -k composition_target`: initial 2 failures on missing composition keyword; after implementation selected target/legacy derivation selection passed 3 tests (203 deselected).
- Native target_manifest test initially failed at case 65 because schema3 base/null was unsupported. Implementation passed 129 parser cases and actual document fixtures. Later an explicit empty-string/null regression failed at case 93 before its parser fix; final CTest passes below include that regression.
- Rust `cargo test --locked --offline --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml composition_provenance_required_null --lib`: initial failure because null expected string; after wire change 1 passed.
- New composition_serving tests initially hit strict owner admission because fixture names were node-a instead of rank0/rank1; corrected the fixture. Actual release checks then passed 2 tests while both independent-copy tests failed on copied immutable composition receipt. Excluding the source receipt and regenerating destination receipt made focused `-k destination` pass 2 tests (38.02s).
- `tests/test_deepseek_v41_composition_serving.py -k pair_v2`: 2 passed (48.88s), including closed v2 inputs and stale paired receipt rejection.
- Deploy probe fixture initially lacked its expected health method; corrected fixture construction. Combined composition/real_response/http_success selection passed 4 tests (203 deselected, 0.62s).
- `tests/test_deepseek_v41_composition_serving.py -k false_source`: after resealing dependent profile/receipt so admission reached the intended join, failed with DID NOT RAISE (1 failed, 12.51s). Added exact producer/source-receipt check to release and native helper. Final whole module below passes 7 tests, including this regression. An earlier version of this regression correctly failed earlier on stale profile; the fixture was corrected rather than weakening admission.

The new Python fixture uses real small resident payload bytes, inventories, binding, profiles, locks, receipts and T2 publication verifier. It substitutes tiny resident/memory/tokenizer/replacement authority at existing fixture seams. The pair test mocks the already-covered host binary boundary and makes the tiny replicated fixture's returned routed domains complementary; it does not claim two production-size expert partitions. Native startup fixtures use real registered config/quant metadata and actual file hashing, with small rank/replacement documents; no fake CUDA execution is claimed.

## Verification and retained failures

Broad affected Python run:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_deploy.py tests/test_deepseek_v41_composition_serving.py tests/test_model_composition.py tests/test_deepseek_v41_native_overlay.py tests/test_deepseek_v41_nvfp4_overlay.py tests/test_deepseek_v41_nvfp4_stage.py tests/test_deepseek_v41_nvfp4_budget.py --basetemp=.superpowers/sdd/2026-10-10-model-compositions/pytest-task3 > .superpowers/sdd/2026-10-10-model-compositions/task-3-python.log 2>&1
```

Result: **472 passed, 2 failed, 448.61s**. Both failures were existing `test_generation_initialize_pins_seccomp_in_create_and_actual_inspection_cpu_fake[False/True]`, immediately after mkdir in guard.protect_directory: `GuardError: state must be owned mode 0700`. Later stat showed owned mode0700. Focused rerun passed both. Entire deploy module repeated on workspace virtiofs still had 205 passed/2 failed (21.40s), now including a different existing seccomp permission fixture; log `task-3-deploy-rerun.log`. Entire same deploy module on local /tmp:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_nvfp4_deploy.py --basetemp=/tmp/mirage-composition-pytest-task3-deploy > .superpowers/sdd/2026-10-10-model-compositions/task-3-deploy-local.log 2>&1
```

Result: **207 passed, 16.48s**. Evidence points to transient virtiofs metadata behavior; no guard or tests were weakened. This is combined coverage from separate runs, not a single 474/474 pass. Logs retain original failures. Local /tmp fixture root above is completed and safe to remove; unknown `/tmp/pytest-of-developer` roots were left alone.

After the source receipt fix, the complete new module was rerun:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_composition_serving.py --basetemp=.superpowers/sdd/2026-10-10-model-compositions/pytest-task3-composition-final > .superpowers/sdd/2026-10-10-model-compositions/task-3-composition-final.log 2>&1
```

Result: **7 passed, 79.46s**. No unjustified repeat of the large unaffected suite.

Rust command prefix: `PATH=/tmp/mirage-composition-rust/bin:$PATH CARGO_HOME=/tmp/mirage-composition-cargo CARGO_TARGET_DIR=/tmp/mirage-composition-cargo-target`.

```sh
cargo test --locked --offline --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml --lib --bins
```

Result: **186 lib passed / 1 ignored; 6 bin passed / 1 ignored** (7.85s/0.95s), retained in `task-3-rust.log`. After adding the production config hook, focused `composition_target_selects --lib` passed 1 (187 filtered, 0.03s), and `target_manifest --bins` passed 4 (3 filtered, 0.21s), compiling final main wiring. Baseline was 184 lib +6 bin; ignored tests remained ignored.

Native CPU build and tests:

```sh
/tmp/mirage-composition-cmake/cmake/data/bin/cmake --build /tmp/mirage-composition-cpu-build --parallel 2 --target mirage_deepseek_v41_target_manifest_test mirage_cursor_backend_harness mirage_session_backend_service_test mirage_cursor_backend_service_test mirage_deepseek_v41_target_contract_test
/tmp/mirage-composition-cmake/cmake/data/bin/ctest --test-dir /tmp/mirage-composition-cpu-build --output-on-failure -R '^mirage_(deepseek_v41_target_manifest|deepseek_v41_target_contract|session_backend_service|cursor_backend_service)_test$'
```

All **4/4 passed**, including actual serial/cursor emission and selected startup document fixtures. After final source-receipt check, rebuilt target_manifest test and cursor harness; same CTest selection **4/4 passed in 1.69s**. The external CPU wrapper CMakeLists was updated to link target_manifest to mirage_sha256, matching repository CMake.

Production CUDA/NCCL header syntax checks used the exact prepared argv from `/tmp/mirage-composition-native-syntax.json` plus each amended absolute `serve/v41_serve.cpp` and `dual_node/owner_executor.cpp`, through Python `subprocess.run(argv + [source], check=True)`. Both passed with actual CUDA13/NCCL/OpenSSL headers, C++20, `-fsyntax-only -Wall -Wextra -Wpedantic -Werror`. This is syntax validation, not a GPU rebuild or runtime/quality/performance claim.

`python3 -m compileall -q runtime/experiments/deepseek_v41/nvfp4/build.py runtime/experiments/deepseek_v41/nvfp4/deploy.py src/mirage/model_composition.py` and `git diff --check` passed. Self-review checked target null/type behavior, source receipt sealing, paired rank joins, portable versus destination receipt identity and selected frontend configuration. Final integrated HTTP coverage and independent review remain the parent Task 4/review handoff.

## Independent review fix round 1

Review found that the selected source receipt's raw bytes were checked against common.source, but that digest was not equated to the producer's generated receipt digest. Semantically identical reserialization could therefore pass despite differing from producer-pinned receipt bytes. Added the missing `common["source"]["sha256"] == producer["source_receipt_sha256"]` equality alongside all existing actual-file, generated-receipt and decoded-content checks. No other admission behavior or files changed.

Added `test_composition_release_rejects_reserialized_source_receipt`: first admits the valid fixture, reserializes its receipt to compact JSON, proves unchanged decoded content but changed bytes, updates the common descriptor, proves its hash differs from the producer pin, and requires rejection.

Exact red command, before production fix:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_composition_serving.py -k reserialized_source_receipt --basetemp=.superpowers/sdd/2026-10-10-model-compositions/pytest-task3-fix1-red > .superpowers/sdd/2026-10-10-model-compositions/task-3-fix1-red.log 2>&1
```

Result: **1 failed, 7 deselected, 14.73s**, `DID NOT RAISE BuildError`, demonstrating the reviewed gap.

Exact green command after the one-line join fix:

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. python3 -m pytest -q tests/test_deepseek_v41_composition_serving.py -k 'source_receipt or joins_actual_package' --basetemp=.superpowers/sdd/2026-10-10-model-compositions/pytest-task3-fix1-green > .superpowers/sdd/2026-10-10-model-compositions/task-3-fix1-green.log 2>&1
```

Result: **4 passed, 4 deselected, 46.61s**, covering valid base-only/patched package admission, the existing resealed false producer receipt, and the new raw reserialization rejection. `git diff --check` passed. No full suites repeated; no native/Rust changes in this fix round.
