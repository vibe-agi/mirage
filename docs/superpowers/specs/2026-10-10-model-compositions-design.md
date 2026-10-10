# Configuration-driven V4.1 NVFP4 model compositions

Status: implementation authorized by the user's “请推进通用化的能力” after the configuration, offline-build and kernel-reuse design in conversation. This document records that scope. It does not expand support to other architectures or declare a new model qualified.

## Outcome

An operator selects a compatible V4.1 NVFP4 base A, optionally applies one replacement patch B, and prepares/serves the result through configuration. A different compatible repository, revision or patch must not require editing source or rebuilding CUDA kernels. The current NVIDIA+drowzeys combination remains a provided recipe. Base-only is a first-class configuration.

The existing TP2 kernels, 1,048,576-position capacity, configurable 1..8 state banks, scheduling, memory accounting and lifecycle controls remain applicable. This work does not claim new throughput or increase the set of supported graph/quantization layouts. Weight changes require new execution packages and a fresh service generation; in-place hot switching and cross-composition KV reuse are excluded.

## Composition and lock boundary

A strict JSON recipe has `schema_version: 1`, `kind: "mirage.model-composition"`, `architecture_profile: "deepseek-v41-flash-nvfp4-sm121a-v1"`, a bounded nonempty `served_model`, `base: {model_id, revision}`, and required `overlay`, either null or `{kind: "tensor-replace", model_id, revision, filename, sha256}`. Revisions are immutable 40-character lowercase hex commits; hashes are 64-character lowercase hex. Names/paths are validated, duplicate/unknown keys rejected. The patch filename is a safe relative file name. Recipe values contain no executable code.

An explicit offline lock operation consumes that recipe, complete local base files, the profile-compatible tokenizer and optional patch. It generates a strict, portable `mirage.model-composition-lock` document containing the recipe, a source lock and optional replacement lock. Its `composition_sha256` is the canonical SHA256 of the entire lock payload excluding only this digest. Paths, inode identities and timestamps never enter portable identity.

The source lock records exact file names, sizes and full payload SHA256, canonical config/quantization hashes, the complete observed index/header/layout/inventory audit and tokenizer hash. The replacement lock records file extent/hash/header, exact tensor inventory and the existing TP2 transform identity. A lock generated from local files establishes deliberate adoption and reproducibility of those bytes; it must not claim independent publisher authentication. Legacy NVIDIA authority validation remains available for the old no-config workflow.

Loading a lock verifies its structure and self-digest; using it to build additionally rehashes actual source payloads, rescans metadata, checks all scalar operands, and preserves before/after file-identity checks. Metadata-only evidence cannot create or replace full-byte build admission. An index-total discrepancy requires an explicit locked audit; the existing pinned NVIDIA correction remains supported. A correct index must also work without pretending it needed that correction.

## Registered compatibility profile

Repository/revision/weight fingerprints are data. The profile in code validates the existing V4.1 Flash graph, supported quantization semantics, tokenizer, 40 layers, 384 experts, top-k 6, hidden5120/intermediate2304, TP2/EP2 ownership, native layouts, scales, workspace and memory geometry. A new lock cannot authorize unsupported shapes or quantization. Reuse the full family planner and operand checks; retain the semantics formerly protected by whole-config pins through comparison with the registered semantic profile (only explicitly harmless provenance metadata may differ).

The profile uses kernel `deepseek_v41.nvfp4_routed_expert.v1`, quantization `nvfp4-e2m1-e4m3-group16-w4a4-v1`, hardware `sm_121`, code `sm_121a`, block19910656, workspace11149568, current kernel-layout digest and current Dsv41 tokenizer/vocabulary/encoding. These are compatibility facts, not operator-selectable overrides.

## Optional replacement path

First support the existing `layers.N.attn.wo_b.weight` F8_E4M3 `[5120,8192]` and paired `.scale` F8_E8M0 `[160,256]` tensors for any nonempty valid subset of layers0..39. Infer the selected layers and extents from the locked tensor inventory. Reject unpaired names, unsupported tensors, dimensions/dtypes and incompatible base views. Use `tp2-rowwise-column-halves-v1` with independent per-rank byte verification; preserve every unaffected resident byte and reuse unchanged expert packages. No floating-point delta arithmetic or LoRA is implied.

Base-only publication verifies and publishes the base packages, memory profiles and local bindings with the composition lock. It preserves base model identity and produces no fictitious overlay manifest or replacement provenance. Patched publication carries the actual patch identity and transformed layout. Both rank outputs include the same portable composition lock; each retains its own package/activation/binding hashes.

## Serving contract

Preserve exact legacy target schemas1/2. Add schema3: schema2's seventeen fields plus `architecture_profile`, `composition_sha256`, `source_layout_sha256` (twenty total). `overlay_sha256` remains required, is null only for base-only, otherwise a full SHA256. `release_build_id` remains required. `model_id` and `source_revision` identify the base; `served_model` is configurable. The source layout is the normalized base layout for Engram checks.

Python, C++ and Rust must agree on absent/null/unknown/duplicate fields and supported profile geometry. Package/release admission joins the selected lock, actual package contents, base provenance, optional replacement provenance, both ranks and target. Keep binary build identity independent of weight identity. Native backend selection uses registered kernel/quantization compatibility after package admission, not a repository string. Engram, serial readiness and cursor readiness use the admitted source/composition fields. Backend readiness must exactly match the frontend's selected target.

The frontend retains a registered Dsv41 architecture card. For schema3 it takes backend identity and API name from the admitted target and verifies vocabulary/tokenizer/encoding. `/v1/models`, health, request validation and deployment probes use that name. Changing client `model` never loads another model. Existing schema1/2 clients and commands retain their behavior.

The current public NVFP4 build/prepare/deploy path is in scope. Historical MXFP4 and old dual-node deployment documents remain compatibility paths; new compositions use the schema3 NVFP4 serving path rather than silently broadening legacy schemas. Shared native target selection must work for admitted new NVFP4 identities.

## Implementation and acceptance

Use dependency-free Python JSON configuration and the existing Rust/C++ dependencies. Keep public APIs backward compatible with optional keyword-only lock inputs. Provide checked-in recipes and exact commands for lock creation, source/weight preparation, paired publication and serving. Document every CLI boundary that receives the lock.

Acceptance includes two distinct same-format patches, a base-only composition, and a different compatible base identity without modifying implementation constants. Exercise public entry points using small full-byte fixtures; retain real-profile metadata tests for shape coverage. Corruption, changed lock, wrong quantization, unknown profile, mixed-rank compositions and stale target/ready identities must fail. Compile native CPU tests and Rust tests on the controller, including a real native child → Rust → HTTP schema3/custom-alias test. Verify same binaries can serve distinct admitted composition metadata. Do not turn CPU evidence into model-quality or GPU throughput claims.

Existing live Spark generation need not be stopped for this code/data-flow change. No full-model downloads, multi-hour context fills or stability soaks are required. A later deployment can use the current weight bytes through the supplied recipe after exact-artifact build validation.
