# V4.1 NVFP4 model compositions: controller validation

The configuration path is implemented and integrated into `codex/v41-nvfp4`
for the registered `deepseek-v41-flash-nvfp4-sm121a-v1` profile. All four tasks
received independent review, one fix round each, and a clean scoped re-review.
The whole-branch reviewer found no Critical or Important issues; its two Minor
findings were fixed and independently re-reviewed before integration. The
[operator commands](../operations/model-compositions.md) and
[final independent review record](2026-10-10-model-compositions-review.md)
are retained with the implementation.

## Task 4 behavior checked

The actual C++ CPU cursor child is linked to the production target reader.
Only in its `MIRAGE_CURSOR_TARGET_FIXTURE` test build, an explicit fixture
option makes readiness report the admitted target's model and registered
129,280-token vocabulary. The standalone harness and product startup policy
retain their existing behavior. One Rust integration test launches the **same
compiled child executable** twice with distinct schema-3 target files: a
base-only target with required `overlay_sha256: null`, and a patched target
with a full overlay digest. The child emits the target through its real
serializer; Rust parses readiness and checks full provenance equality. The
registered card accepts the matching target and refuses each crossed target.
The production `ServiceConfig::select_nvfp4_target` feeds the HTTP router:
`/healthz` reports exact target provenance, `/v1/models` reports each custom
name, and `/v1/messages/count_tokens` accepts the selected name while refusing
the old name with HTTP 404. Slash-containing names also resolve at
`/v1/models/{id}` when the slash is URL-encoded as `%2F`. This is a CPU metadata/protocol and tokenizer
request-path check, not a model-generation or GPU arithmetic result.

Python creates three strict locks through the public `composition lock` CLI
using actual local safetensors bytes: base-only and two different patch
filenames/layer subsets. The tiny source contains paired `wo_b` base tensors;
only their private fixture dimensions substitute for the registered full
tensor dimensions. Each lock is loaded and the three portable composition
digests differ while the source lock digest is equal. A separate three-case
test writes each publication fixture's lock to disk, then uses the real
`prepare.main` CLI to load that file, publish both ranks and run the unmodified
paired-publication verifier. Both patches use distinct actual byte payloads;
the base-only case omits the patch and all three overlay documents. Composition
and model-index package identities differ, while the registered binary build
identity derived from kernel, quantization, layout, scratch and alignment is
the same.

These two Python fixture families have different synthetic source layouts.
They do **not** claim one CLI-created tiny source lock flowed through a real
full-size source compiler into the published native package. Rebuilding the
second fixture's complete producer/index/plan/binding/activation receipt chain
solely to connect those incompatible test geometries would duplicate the
producer in test code. The chosen boundary keeps actual public serializers,
CLI file loading, payload hashing, publication and receipt verification under
test without creating a misleading compiler proof. Real complete-source →
stage → pair release → generation admission still requires exact deployed
artifact checks.

## Final validation on the Task 4 tree

Environment: controller-only Python 3.10 with `PYTHONPATH=/tmp/mirage-composition-python:src:.`
and both `NO_PROXY` and `no_proxy` set to `127.0.0.1,localhost`; official Rust 1.93.1 with
`--locked --offline`; out-of-tree CMake CPU wrapper with the production target
reader linked and `MIRAGE_CURSOR_TARGET_FIXTURE=1`. No Spark SSH, full model
download, live GPU build or service mutation occurred.

| Run | Scope | Observed result |
| --- | --- | --- |
| Python main | `test_model_composition`, selected/public native overlay, composition serving, NVFP4 stage/source/acquire/package/budget | **351 passed**, 362.06 s, workspace task-owned `--basetemp` |
| Python deploy | complete `test_deepseek_v41_nvfp4_deploy.py` on task-owned local `/tmp` `--basetemp` | **207 passed**, 6.74 s |
| Native CPU | target manifest, target contract, serial backend and cursor backend CTests | **4/4 passed**, 1.15 s |
| Rust | `--lib --bins --test composition_http --test resident_http --test cursor_stdio_interop` with actual compiled CPU child | **187 library + 6 binary + 1 composition HTTP + 12 cursor interop + 11 resident HTTP passed**; 2 pre-existing intentional ignored |

Exact suite commands (from the repository root; the task-owned log redirections
used during execution are omitted):

```sh
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. \
  python3 -m pytest -q tests/test_model_composition.py tests/test_deepseek_v41_nvfp4_overlay.py \
  tests/test_deepseek_v41_composition_serving.py tests/test_deepseek_v41_nvfp4_stage.py \
  tests/test_deepseek_v41_nvfp4_source.py tests/test_deepseek_v41_nvfp4_acquire.py \
  tests/test_deepseek_v41_nvfp4_package.py tests/test_deepseek_v41_nvfp4_budget.py \
  tests/test_deepseek_v41_native_overlay.py \
  --basetemp=.superpowers/sdd/2026-10-10-model-compositions/pytest-task4-final
NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost PYTHONPATH=/tmp/mirage-composition-python:src:. \
  python3 -m pytest -q tests/test_deepseek_v41_nvfp4_deploy.py \
  --basetemp=/tmp/mirage-composition-task4-deploy-final
/tmp/mirage-composition-cmake/cmake/data/bin/cmake --build /tmp/mirage-composition-cpu-build \
  --parallel 2 --target mirage_deepseek_v41_target_manifest_test \
  mirage_deepseek_v41_target_contract_test mirage_cursor_backend_harness \
  mirage_session_backend_service_test mirage_cursor_backend_service_test
/tmp/mirage-composition-cmake/cmake/data/bin/ctest --test-dir /tmp/mirage-composition-cpu-build \
  --output-on-failure -R '^mirage_(deepseek_v41_target_manifest|deepseek_v41_target_contract|session_backend_service|cursor_backend_service)_test$'
PATH=/tmp/mirage-composition-rust/bin:$PATH CARGO_HOME=/tmp/mirage-composition-cargo \
  CARGO_TARGET_DIR=/tmp/mirage-composition-cargo-target \
  MIRAGE_CURSOR_CPU_BACKEND=/tmp/mirage-composition-cpu-build/model_runtime/mirage_cursor_backend_harness \
  cargo test --locked --offline --manifest-path runtime/services/deepseek_v41_agent/Cargo.toml \
  --lib --bins --test composition_http --test resident_http --test cursor_stdio_interop
```

Python tests are two separate runs because virtualized workspace filesystem
permissions caused transient deploy state-mode failures in the earlier Task 3
broad run. The entire deploy module passes on local `/tmp`; no production guard
was weakened. Focused Task 4 tests also passed before the final suites:
three-case CLI lock 1/1, paired-publication CLI 1/1 and actual child-to-HTTP
1/1. The first attempted CLI lock fixture failed as expected because its toy
source lacked `wo_b` base views; adding real tiny paired source bytes resolved
it. The C++ harness was rebuilt successfully before Rust integration. Rust's
ignored `reviewed_cpp_child_two_cursors` is an older opt-in harness case; the
new actual-child composition test was explicitly run. Ignored
`shutdown_runtime_child` is a helper launched by its watchdog parent test.

## Decisions and limits

The user authorized implementation, integration, push and temporary-branch
cleanup. The existing isolated worktree was used, preserving the unrelated
modified Task 7d1 report. Lock creation is local/offline; legacy target schemas
1/2 remain compatibility paths and schema 3 is the configurable path. The
chronological rulings below include the superseded fixture proposal and each
behavior explicitly set aside by the final reviewer.

The supported selection is one registered V4.1 NVFP4 base plus either no
overlay or one paired `wo_b` tensor-replacement patch. Changing client model
text does not load weights. New weight packages, full-byte receipt admission
and a fresh generation are required; KV state remains private to it. No result
here qualifies model quality, GPU numerical correctness, throughput,
1,048,576-token filling, long-duration stability or production deployment.

## Final review, focused fix and delivery

Whole-branch review covered `e507d78527daa23c4551b76470ec1fe45554713b` through
`f8b188266b55d758b03037e7d0353f857e6177f5`. The one final fix wave,
`e362064631f10ade1caf87f41a3fc61da75ef904`, aligned native optional-replacement
name/path validation with Python and removed an extra source-loader EOF blank.
The native fixture rebuilds all name-dependent lock/manifest/package/receipt
pins, so rejection is caused by the name rule. Traversal acceptance reproduced
before the fix (CTest exit 8); afterward the actual production library passed
**25 composition name cases and 131 target cases** in the focused CTest
(1/1 passed, 0.73 s), and the actual-child harness rebuilt. Valid punctuation,
repository slash names, base-only and the inclusive 256-character boundary
remain covered. The scoped final review found both findings addressed and no
new breakage. No findings remain open.

The controller independently inspected the external CPU CMake wrapper and its
generated compile/link commands: `MIRAGE_CURSOR_TARGET_FIXTURE=1` is set, and
the child links the library compiled from production `serve/target_manifest.cpp`.
Final whole-range `git diff --check` passes. The focused native fix did not
change Rust or the protocol; the earlier Rust/HTTP evidence remains the stated
run, without claiming it was repeated. Python changed only by EOF whitespace
in this final wave. No broad suite was redundantly repeated.

Delivery was verified before this documentation closeout:

- Fast-forward integrated the reviewed implementation into `codex/v41-nvfp4`.
- Pushed and independently checked the remote branch at
  `e362064631f10ade1caf87f41a3fc61da75ef904`; integrated tree
  `595cfb0e94c2f69647bb11cd8f9e3113f07b4f49` exactly matched the reviewed branch.
- Deleted only the local temporary `codex/v41-model-compositions` branch after
  confirming that merge and remote push.
- Retained this report, final review and all 14 rulings before cleaning this
  plan's scratch workspace; other plan directories and the existing worktree
  are preserved. The unrelated Task 7d1 report retains SHA-256
  `8a943d8d20033e9d1fa82417e26655eb8a93221b4b191621e6bc87ed6e6c77f5`.
- The closeout commit contains documentation and this plan's scratch-report
  removals only; implementation files remain byte-identical to `e362064`.

## Rulings I made

These are every ledger ruling, in chronological order. The eighth was an
intermediate permission superseded by the ninth; it is retained to make the
change of decision explicit. Each consequence states the cost or evidence
limit, rather than silently treating it as verified behavior.

1. execute the recorded configuration design without another approval question — the user explicitly requested implementation after the A+B configuration/build design; developer instructions preserve that authorization over skill approval repetition — wrong scope would be reversible local rework.

   **Consequence:** A mistaken interpretation of the authorized scope would require reversible local rework.

2. use the existing isolated worktree rather than create another — git-dir differs from common-dir, no superproject, prior feature checkout is already isolated — preserve its one unrelated modified task-7d1-report.md.

   **Consequence:** The cost of mistaken isolation would be conflicting edits; the unrelated report hash was explicitly preserved throughout.

3. full-byte lock creation is local/offline; downloading any new model is outside this change — same-format configuration is the requested capability — network acquisition remains supported by explicit locked files where that CLI is used.

   **Consequence:** Operators must acquire and authenticate complete new snapshots separately before using this configuration path.

4. keep legacy schemas1/2 and historical narrow deployment documents closed; schema3 is the new configurable path — compatibility and truthful scope — new compositions must use documented new path.

   **Consequence:** New compositions require schema3-aware binaries once and the documented new release path; legacy schemas do not gain configurable behavior.

5. integrate and push to the existing codex/v41-nvfp4 feature branch after review, then delete this task temporary branch — user already authorized integration, pushing and cleanup; full NVFP4 qualification remains a separate active feature scope — do not blindly merge the entire unfinished feature into main or remove its externally managed worktree.

   **Consequence:** The broader NVFP4 feature still needs its own qualification before integration into main; this delivery is on the feature branch.

6. use meaningful final Task4 suites on the exact reviewed tree and focused checks for any later fixes; no redundant full suite after an identical-tree fast-forward — developer verification guidance takes precedence over generic finishing-skill repeat/menu steps — preserve exact commands/results and remote/tree identity in completion evidence.

   **Consequence:** Later code changes still need covering checks; identical-tree integration and documentation cleanup add no new runtime coverage.

7. Task4 assigned to the previously uninitialized /root/nvfp4_actual_prepare seat after three fresh-spawn attempts returned "agent thread limit reached" — no implementation had run in that seat for this plan, and its new explicit task replaces the stale preparation request — retain independent task/branch review and avoid stalling authorized work on thread allocation.

   **Consequence:** A stale seat assignment could require task rework; its explicit replacement task and independent review preserved the intended scope.

8. the CLI-to-publication integration may reconstruct a tiny stage fixture's source metadata/identity/plan/receipt around the actual CLI-generated lock, while executing unmodified public publication and identity/receipt verifiers — the existing two fixture families have different synthetic geometry/source inventories, and the spec explicitly allows small full-byte fixtures — report this as CLI-lock-to-publication evidence, not full production-size source compilation or GPU math; do not build an unrelated fixture framework.

   **Consequence:** This intermediate proposal risked duplicating producer logic and overstating compiler proof; it was superseded by the next ruling and not used as acceptance.

9. retain separate real-byte public lock-creation and paired-publication tests instead of adding100+ lines that manually reconstruct producer/index/plan/binding/activation identities solely to join incompatible tiny fixtures — this would mirror the producer implementation without verifying genuine source compilation; developer guidance favors meaningful tests, and the user explicitly favors concrete progress over artificial gates — exercise publication through its real file-loading CLI and unmodified publisher/verifiers, record the split honestly, and leave real full-source→stage→GPU artifact qualification as a stated later deployment limit. Whole-branch reviewer must assess this adjustment explicitly.

   **Consequence:** No unified complete-source-to-service execution was proved; later exact deployed-artifact validation remains required.

10. GPU numerical correctness, model quality and throughput remain unqualified by this code-only plan — reviewer declined because no GPU execution is in this scope and no performance claim is made — exact-artifact deployment could still expose numerical/performance issues, so later deployment must measure them.

   **Consequence:** Actual GPU numerics, quality and performance remain unmeasured by this delivery and could reveal new issues.

11. 1M filling and long-duration stability remain separate exact-artifact checks — this change preserves existing controls without exercising those loads — resource behavior under real long sessions remains unproved by this delivery.

   **Consequence:** Real 1M resource behavior and long-session stability remain unproved by this code/data-flow validation.

12. accept the explicitly separated source-lock and paired-publication fixture boundaries for this feature merge — whole-branch inspection found no material integration gap and reproducing the producer manually would not prove compilation — a complete real source-to-service run remains necessary for deployment qualification.

   **Consequence:** The reviewer accepted boundary coverage for the feature merge, while a real source-to-service deployment run remains outstanding.

13. operator-created locks prove adopted-byte reproducibility, not publisher authentication — that is the documented trust boundary and legacy authority checks remain — operators must independently authenticate newly selected model/patch bytes.

   **Consequence:** A lock alone cannot establish that bytes came from the claimed publisher; new selections require independent origin authentication.

14. configurable compositions use schema3 NVFP4; historical MXFP4 and old dual-node deployment instructions remain legacy paths — the registered compute/profile scope is unchanged — other architectures or legacy configurable deployment require separate implementation.

   **Consequence:** Other architectures, quantization formats or configuration through legacy deployment paths need separate support work.
