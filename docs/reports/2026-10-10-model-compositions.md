# V4.1 NVFP4 model compositions: controller validation

The configuration path is implemented on `codex/v41-model-compositions` for
the registered `deepseek-v41-flash-nvfp4-sm121a-v1` profile. Task 1, Task 2
and Task 3 each received one independent-review fix round and then a clean
scoped review. Task 4 adds the public workflow, cross-language integration and
[operator commands](../operations/model-compositions.md). Whole-branch review,
integration into `codex/v41-nvfp4` and feature-branch push are owned by the
controller and will be recorded after they occur.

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

The user authorized implementation of the recorded configuration design;
another approval question is unnecessary. The existing isolated worktree was
used, preserving the unrelated modified Task 7d1 scratch report. Lock creation
is local/offline and does not download arbitrary repositories. Legacy target
schemas 1/2 and their historical deployment documents remain closed;
schema 3 is the configurable path. The Task 4 seat was reassigned after
fresh-agent thread-limit errors; it ceased its earlier operations-preparation
work and performed only Task 4. The controller will run one independent
whole-branch review, then integrate/push the already authorized feature branch
and remove only this task's temporary branch after verification. Identical-tree
fast-forward does not require repeating these full suites; focused reruns cover
any later fixes.

The supported selection is one registered V4.1 NVFP4 base plus either no
overlay or one paired `wo_b` tensor-replacement patch. Changing client model
text does not load weights. New weight packages, full-byte receipt admission
and a fresh generation are required; KV state remains private to it. No result
here qualifies model quality, GPU numerical correctness, throughput,
1,048,576-token filling, long-duration stability or production deployment.
