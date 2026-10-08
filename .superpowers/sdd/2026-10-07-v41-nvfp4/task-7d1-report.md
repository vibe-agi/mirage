# Task 7d1 implementation and CPU evidence

2026-10-08. Source worktree `/workspace/v41-nvfp4-work`, branch `codex/v41-nvfp4`, base `9ece409`. Sole code implementer; no subagents. Final tested source revision: `e562c7ee2bb800ee9463b3c0261733794fd41163`. Report/evidence commits after this revision change no production or test source.

## Contract and implementation

Schema1 accepts exactly the existing sixteen required fields and excludes `release_build_id`, including a null key. Schema2 accepts exactly those fields plus a required string `release_build_id`, exactly 64 lowercase hexadecimal characters. Unsupported versions, missing/unknown/duplicate keys, trailing JSON, forbidden nulls and malformed release digests fail. The exact schema2 field set is:

```text
schema_version kind model_id source_revision kernel_id target_sm code_arch
 overlay_sha256 quantization_id package_sha256 build_id activation_sha256
 block_bytes workspace_bytes_per_token layout_sha256 served_model release_build_id
```

`build_id` remains the package producer's `build_identity_sha256`. The existing server comparisons with package facts and rank activation hashes remain intact. The parsed target schema and optional release label now reach readiness and typed health serialization. Equality compares the new field, including the model-card release-only mismatch case. A configured/echoed release label and provenance equality do not authenticate executable bytes or qualify a deployment.

The production native reader and data struct moved narrowly into `serve/target_manifest.{hpp,cpp}`. Both serve and the CPU arithmetic child use that reader; the new native reader test exercises its file-based entry point. Both actual C++ readiness serializers reject inconsistent schema/optional-release combinations and omit the release key for schema1. Rust `TargetProvenance` delegates deserialization to one closed wire type with required old fields, duplicate/unknown rejection, and a custom present-string decoder that rejects null; its shared schema rule governs direct typed, serial and cursor parsing. Production health code remains unchanged; new tests exercise its existing clone/serialization path. Serial protocol2 and cursor protocols3/4 are unchanged.

The test-only CPU harness gains `--target-fixture PATH`. Its normal arithmetic mode is unchanged. This option reads a pinned fixture through the production reader and publishes it through the production cursor serializer. Its model remains `cursor-cpu-fixture`; these tests cover CPU arithmetic-child transport and provenance propagation.

## Exposed stale layout pin and ruling

The first actual native positive reader test failed, and the first actual Rust positive main-parser test failed. The existing consumer pin was 63 characters:

```text
297ec0ff95e41a73bf4a86c761747f52881e716587a6c320753e353fffd2510
```

Both existing readers also required a 64-character layout digest, so no target could satisfy both checks. The controller explicitly authorized correcting this impossible pre-existing consumer bug, retaining the SHA256 length checks. The authoritative public `nvfp4/probe.cu` raw layout and the controller's independently recomputed normalized/staged layout have the correct digest:

```text
297ec0ff95e41a73bf4a86c761747f52881e7165873a6c320753e353fffd2510
```

The native reader, frontend pin and compatibility fixtures now use that exact value. Both new native and Rust tests parse the actual public probe layout and recompute SHA256 over canonical JSON with the declared digest removed. The Rust test initially serialized insertion order because a dependency enables serde_json `preserve_order`; its regression failed with `241f0b...`. The final test explicitly sorts all nested objects before hashing. This correction is test-only. A local Python canonical recomputation also matched the authoritative digest exactly.

Retained failures and intermediate receipts are in `task-7d1-evidence/native-red.json`, `rust-red.json`, `rust-layout-regression-red.json`, and `native-green.json`. No failed/partial run is counted as final success.

## Immutable exports and execution bounds

| Source revision | Archive SHA256 | Bytes | Purpose |
| --- | --- | ---: | --- |
| `bb0064e9608946b134a68fb1201d230a7497f39f` | `30737cc8664314d5fb0917ff997a50718055dcb39498837a22f33d0177d8a1cb` | 11594095 | Initial real positive RED, stale layout pin |
| `74e006830e0e5ae67361bb6862025b0fd527635b` | `2b88f1c6b52a82c581a8d1867564448ae8b5bd1a1261f82ccd7851a9d3a7170a` | 11595717 | Native GREEN; Rust canonical regression RED |
| `e562c7ee2bb800ee9463b3c0261733794fd41163` | `e8ca2266f5437d314da163a78cabc20981db3372c33fc355f35f58d7595b776f` | 11595335 | Final native and Rust source |

Archives were generated with `git archive REV | gzip -n`, transferred to fresh task-owned Head input directories, and checked for exact hash/size before native extraction. All directories are under `/home/null/mirage-nvfp4-20261008/task7d1-*`. Native and Rust runs were sequential. Containers use the verified public image, `--network none`, `--read-only`, source/dependency read-only mounts, fresh owned writable outputs, `--cpus 6`, native memory16GiB / Rust memory12GiB, and finite per-command deadlines: configure120s, build/cargo1500s, CTest180s (closed Rust check120s). No GPU device was provided. The serving executable was compiled but never launched as a model. No model weights, service state, root package/stage trees, host packages, private controller inputs, or other jobs were modified.

Exact owned script adaptations, including complete configure/Docker/Cargo commands and cleanup logic, are retained as `task-7d1-evidence/run-native.py` and `run-rust.py`. Root's templates were not changed.

## Public toolchain inputs

`task-7d1-evidence/public-inputs.json` retains the read source paths, hashes and scalar receipt summaries. Inputs were:

- Public installed image `sha256:c5cfdf9f11e46ee840f309e0642c8726e045edf77671bea3d6f7c25c012b34fe`; image-ID file SHA256 `6227d4af9aad01653b37a8dd8a11c99d7ba1f4008df41c712872741c3e4f74f9`.
- Public AOT toolchain provenance SHA256 `42f5eeb07079a6c3ecc6f6fe5a5393252356e4e4ec9c95af67f1056373b03041`; installed package inventory digest `2572fd68069afc21b1a62b10a8229ce7c65d19f1432b918b5886a80b1bef426e`. Native configure observed GCC13.3.0 and nvcc13.0.88; CMake3.28.3 from the public image.
- TileLang0.1.12 wheel SHA256 `a1701eba4ad603d73f1b128b88f6a2350f1b1161729e5b2d1e540a1ec7a82d52`; CUTLASS public revision `0b55a2f691d69981583568fd9eb69687b1f0de8a` mounted read-only.
- JSON/Rust completion receipt SHA256 `4022219b928119b04af7f8f820267fcc692a32e3fff5dd2cd645449d49f54640`, existing nlohmann/json3.12.0 and Rust/cargo1.93.1 installation; rustc commit `01f6ddf7588f42ae2d7eb0a2f21d44e8e96674cf`.
- Verified 259-crate vendor receipt SHA256 `1f718035332ef138483d03aa2473449d9f9cbe01329e245b00ddf338ebe117e4`; Cargo.lock SHA256 `7313d92a2c9d433a168e5812d6b994823a05cdbc1412c746b85b09dd29a1b0a1`; vendor archive SHA256 `b1aee25f358ef9be13ffd036f473819c9c83d9c81208adc2447d6ca565f821c8`. Rust runs use the same offline vendor `--config /inputs/config.toml` and explicit `/opt/rust/bin/cargo` tool path.

## Actual final commands and results

Native receipt: Head `/home/null/mirage-nvfp4-20261008/task7d1-native-e562c7e/completion.json`; local `task-7d1-evidence/native-final.json`. Configure exit0. The final build and CTest commands were:

```sh
cmake --build /workspace/output/native --parallel 2 --target mirage_deepseek_v41_serve mirage_deepseek_v41_target_manifest_test mirage_session_backend_service_test mirage_cursor_backend_service_test mirage_cursor_backend_harness
ctest --test-dir /workspace/output/native --output-on-failure -V -R '^mirage_(deepseek_v41_target_manifest|session_backend_service|cursor_backend_service)_test$'
```

Build exit0; CTest exit0, **3/3 targets passed**. New reader: **67 cases passed**, including public-layout regression, valid schema1/schema2, release presence/value rejection, every missing field, unknown/duplicate keys, wrong schemas, trailing JSON, pin/rank-array checks, missing-file/directory checks. Each serializer executes **2 positive schema emissions and 8 inconsistent/malformed release refusals**, alongside its existing CPU cases. Actual schema1/schema2 nested wire JSON is retained in `task-7d1-evidence/native-final-ctest.stdout`.

Rust receipt: Head `/home/null/mirage-nvfp4-20261008/task7d1-rust-e562c7e/completion.json`; local `task-7d1-evidence/rust-final.json`. The actual commands, including the explicit offline vendor configuration, were:

```sh
/opt/rust/bin/cargo build --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --release --bin mirage-model-server
/opt/rust/bin/cargo test --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --bin mirage-model-server target_manifest_schema_ -- --nocapture
/opt/rust/bin/cargo test --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --lib nvfp4_ -- --nocapture
/opt/rust/bin/cargo test --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --lib readiness_rejects_unknown_nested_provenance_and_slot_fields -- --nocapture
/opt/rust/bin/cargo test --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --test cursor_stdio_interop nvfp4_schema2_child_provenance -- --nocapture
/opt/rust/bin/cargo test --locked --offline --manifest-path /workspace/src/runtime/services/deepseek_v41_agent/Cargo.toml --jobs 4 --config /inputs/config.toml --test resident_http nvfp4_schema2_health_provenance -- --nocapture

```

For both integration commands the container supplies `MIRAGE_CURSOR_CPU_BACKEND=/native/modules/model_runtime/mirage_cursor_backend_harness`, a read-only mount of the newly built final native tree. The tests require that variable and never silently skip. All phases exited0. Actual inspected counts:

| Selection | Passed | Failed/ignored | Evidence |
| --- | ---: | --- | --- |
| `--bin mirage-model-server target_manifest_schema_` | 4 | 0/0 | Exact schema/presence/field/pin rules and public layout digest regression |
| `--lib nvfp4_` | 5 | 0/0 | Typed provenance, serial/cursor readiness, model-card release-only mismatch, health |
| `--lib readiness_rejects_unknown_nested_provenance_and_slot_fields` | 1 | 0/0 | Existing closed nested contract preserved |
| `--test cursor_stdio_interop nvfp4_schema2_child_provenance` | 1 | 0/0 | Actual C++ CPU arithmetic child; schema1 and schema2; awaited shutdown/reap |
| `--test resident_http nvfp4_schema2_health_provenance` | 1 | 0/0 | Actual C++ CPU arithmetic child → Rust parser → router health; schema1 and schema2; awaited shutdown/reap |

Total selected Rust tests: **12 passed**, no zero-match filters and no ignored tests. Library release build and all test executables compiled successfully. `rust-final.json` retains exact argv, elapsed times, exits, test names/counts and actual nested child/health provenance JSON. No unconfigured serial `cxx_interop` invocation is used as evidence.

`task-7d1-evidence/observed-provenance.json` collects the eight exact observed nested schema1/schema2 JSON objects from native serial/cursor serializer output, actual CPU-child readiness parsing, and health response serialization. Every schema1 object has16 fields with no release key; every schema2 object has17 fields and exact fixture release digest `ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff`. Existing package build digest remains `cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc` in each object. These synthetic labels exercise propagation and equality, not byte authentication.


## Artifacts and limits

All final artifacts below came from source `e562c7ee2bb800ee9463b3c0261733794fd41163` on Head. Native paths are relative to `/home/null/mirage-nvfp4-20261008/task7d1-native-e562c7e/output`; the frontend path is in `task7d1-rust-e562c7e/output/target/release`.

| Artifact | Bytes | SHA256 |
| --- | ---: | --- |
| `mirage_deepseek_v41_serve` | 9533464 | `2bb180710d0b0a93dc79a76eb61768a51a170524452e47f5464672fe265cb6dd` |
| `mirage_deepseek_v41_target_manifest_test` | 326936 | `571dd004cde952f7ca3576ce8d6c5b8e63cd1b6cb2eddae6d469a181a0116338` |
| `mirage_session_backend_service_test` | 559888 | `d449a34ae2bbdc25b5feb626db5caefb6f0962778ccf404b9e4129fab16d87a8` |
| `mirage_cursor_backend_service_test` | 564808 | `5616c35f8c882fdc09dd14b799e2ee226acf2931b4cc1d194a1033c9f5579a4e` |
| `mirage_cursor_backend_harness` | 494672 | `ecb612cfbeffbae2b9ae22470c66353b74b27d1ea836ebdabb740eb3550fe022` |
| `mirage-model-server` | 10349112 | `dd0bfcc41740c5f83386ada99fcf68043dbb9672cc92ec38ae5c10777148121f` |

Final native source-build AOT set: **27 cubins**, artifact-set ID `c9e3b6e647fde900de7f33edf1ab048c17011eda28623b327f80e30479744a48`. No cubin was executed in this slice. Full paths, sizes and hashes are in the final receipts.

Both native and Rust Docker jobs used exact owned names with `--rm`. After all runs, `docker inspect` was called only for the six task-owned native/Rust names covering `bb0064e`, `74e0068`, and `e562c7e`. All six were absent; `task-7d1-evidence/cleanup.json` and Head `task7d1-inputs-e562c7e/cleanup.json` retain the exact names and inspect exits. The child tests await the existing bounded shutdown path, which waits/reaps the child; its source path is `src/cursor_backend.rs`.

Self-review completed with `git diff 9ece409..e562c7e --check` (exit0), construction-site review, unchanged package-facts/rank activation comparisons, schema1 omission checks, the shared null-sensitive Rust rule, test count inspection, and exact source/input/artifact receipt review.

These are Head CPU build outputs. No Worker serving/frontend build was performed in this slice. Artifact provenance equality does not authenticate bytes. New serving/AOT artifacts require exact receipts and later GPU/release qualification; Task7c's qualified `79af074` artifact receipts do not automatically cover them.

7d2 owns public paired serving/frontend artifacts and release-build binding; 7d3 owns generation, full model artifacts, service startup and real-model qualification. The schema1 static fixture proves parser compatibility and is separate from the schema2 public deployment policy.
