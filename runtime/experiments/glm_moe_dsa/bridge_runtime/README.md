# Official layer-3 routed-MLP Bridge Runtime

This isolated experiment exercises the `zai-org/GLM-5.3` FP8 layer-3
routed-MLP seam through generic `ModelRuntime`. Official acceptance must use
an extraction from the authenticated complete Adapter Plan, not the handwritten
synthetic Plan builder. Both paths contain four ordered nodes:

```text
router_gate -> router_topk -> routed_expert -> shared_expert/final-add
```

The Plan uses the already-frozen v1 Kernel IDs, a BF16 `[1,6144]` input and
output, FP32 `[1,256]` Router logits, I32/F32 `[1,8]` route payloads, and the
existing FP8 routed domain. All model-specific dimensions and operand layouts
remain in this experiment; no GLM fact is added to Generic ModelRuntime.

## Official Plan extraction and bounded loader

`extract_bridge_plan.py` reads the complete official Adapter Plan supplied by
Main, checks the expected **file-byte** SHA-256, rejects duplicate/non-finite
JSON, and calls the existing public `validate_model_plan` on the entire source.
Invalid unselected layers therefore fail extraction too. It selects the four
contiguous layer-3 FFN nodes and six referenced Resident views in source order.
It never constructs or repairs their tensor descriptors or workspaces.

```bash
PYTHONPATH=src python3 runtime/experiments/glm_moe_dsa/bridge_runtime/extract_bridge_plan.py \
  --plan /path/to/official-adapter-plan.json \
  --expected-plan-sha256 "$BRIDGE_SOURCE_PLAN_SHA256" \
  --output /path/to/new-layer3-bridge-plan.json
```

The output is a bounded JSON artifact (maximum 128 KiB), plus a stdout receipt
with its SHA-256. Existing output files are never overwritten. Publication is
not resumable; after an interrupted write, the caller must discard that partial
artifact explicitly and extract to a new path. Native callers require the exact
artifact digest, so a partial file cannot be accepted.

The artifact records source rows/ordinals alongside a projection. Only the
external FFN input/output storage roles, local liveness, and dependencies crossing
the seam change. Buffer order, input/output/operand order within each node,
shapes, complete strides, kernel IDs, workspaces, limits, and routed-domain facts
are inherited. For example, the current Adapter places `ffn_output` before the
Router scratch buffers and represents correction bias as rank-1 `[256]`; the
loader does not reshape it to fit a mismatched Plugin. If a reviewed Plan has
zero shared workspace, extraction preserves zero and the native Plugin must
reject it—extraction is not permission to fix the Plan silently.

`load_bridge_plan` authenticates the bounded artifact and its expected source
Plan digest, preserves the extracted descriptors, and converts its references
to the existing `PlanSpec` ordinals. It takes an already-verified `ResidentImage`
and six `ResidentBindingV1 {view_id, offset}` entries from that image's index.
It neither compiles nor uploads Resident data. Source-Plan verification is done
offline; the loader is an activation-only target, separate from the execution
library. The expected hashes must come from reviewed evidence, not be copied
blindly from the artifact being checked. `ModelRuntime::activate` still performs
its normal generic validation and Plugin/store compatibility checks.

External session-state records are preserved and explicitly marked as needing
fixture initialization. The native loader currently rejects such extra state
until Main provides a transfer contract, instead of silently initializing a
previously populated state to zero. The current four-node FFN subgraph needs none.

## Injection boundary

The explicitly test-only `SyntheticActivationV1` and
`activate_synthetic_layer3_bridge` accept injected dependencies for the
handwritten synthetic Plan:

- an already-verified and already-device-resident `ResidentImage`;
- the six offsets obtained from its Resident index;
- a `KernelRegistry` containing the synthetic Router/shared plugins;
- the host-test `ExecutionPlatform`; and
- the synthetic `ExpertStorePort` with its immutable Block contract.

These helpers are synthetic regressions only and must not assemble official
acceptance. There is deliberately no generic `activate` helper or compatibility
alias in this namespace.

The production injection path does not contain a fixed route. The native
Router plugin writes route IDs and weights; Generic ModelRuntime snapshots
those IDs, creates the stable-unique demand, acquires the Blocks, reconstructs
route-order bindings, launches the routed plugin, waits for completion, and
releases every Lease.

Official acceptance calls `acceptance::run(RunInputV1, ...)` with the
`ActivatedModel` returned by the extracted-Plan loader, plus the real platform,
store, fixture transfer, pool-snapshot callback, and activation-owned
`SharedOutputCaptureV1`. It does not call the handwritten
`make_synthetic_layer3_bridge_model`. Main's `mirage_glm53_native_bridge`
executable assembles reviewed native Resident/routed Plugins, a real CUDA
platform, authenticated bounded Resident placement, and a concrete owned
`PackageRuntime` wrapped by the existing `PackageRuntimeExpertStore`. This is
not the complete Resident Package loader. Host tests establish no GPU numerical
result; only an independently checked real-input invocation can do that.

`ContentAddressedFfnInputV1` carries authenticated fixture bytes and their
SHA-256. `FixtureTransferPort::upload_verified` must verify the bytes before
its first device write and return only when the upload is complete and visible
to the separate nonblocking Session stream; releasing the source alone is not
that guarantee. `download` returns with the complete payload. The Bridge neither opens a path
nor parses a source checkpoint online. A CUDA acceptance driver can therefore
use an explicitly completed device transfer without changing the
Bridge or public runtime ABI.

The acceptance-only store observer records stable-unique demand **before**
delegating acquire. A caller-supplied `DemandDiagnosticV1` retains that demand
when a bounded package cannot supply a Router-selected Expert. It never writes
route IDs or weights. It captures completed routed and combined outputs through
the transfer port; these diagnostic downloads are not a performance claim.

Shared output is captured directly, before final addition. The acceptance-only
observer delegates to the same native implementation; after its `w2` projection,
it enqueues a device-to-pinned-host copy on that same stream, before `add_routed`
overwrites the output in place. ModelRuntime drains the stream before acceptance
reads the capture. The observer does not synchronize or allocate during launch.
`SharedOutputCaptureV1::capture` is the separate already-completed transfer helper
used by host tests, not the native enqueue callback. The caller must supply this observer;
capturing after the complete shared Plugin launch is too late. No Plan node,
generic ABI, alternate shared math, or `combined - routed` reconstruction is
introduced. `run` clears the capture count before each step and requires exactly
one successful, correctly shaped BF16 `[1,6144]` capture. Missing, duplicate or
failed captures cannot authorize success, nor can a prior standalone capture.

The runner rejects non-fresh/prewarmed pools. Cold execution must add exactly
eight Faults/reads and `8 * block_bytes` useful bytes; warm and post-reset runs
must add no Faults/reads/bytes. Each run adds one acquisition and releases all
leases. Pool resource counts remain stable, and cold/warm/reset routes, weights,
routed, directly captured shared, and combined outputs must repeat bit-for-bit. Reset evidence is
1,000 resets plus one subsequent run, not 1,000 decode steps or a process restart.
The fixture is verified and uploaded once: the existing `ModelSession::reset`
zeros only `session_state` storage, leaving caller input intact. The host test
asserts the same input address and exact nonzero bytes before execution, after
execution/reset, and after each of 1,000 resets; it also asserts one upload.

`run` returning successfully proves execution and repeatability, not agreement
with the official reference. Before publishing success, the native entry point
must call `acceptance::verify_reference(evidence, reference)`. Build
`ReferenceOutputsV1` from the existing authenticated Bridge capture artifacts
(`load_fixture` and `load_router_fixture`, anchored to the same externally pinned
receipt SHA-256), not from observed Mirage outputs. Keep those artifact owners
alive through comparison. The verifier applies every gate to all three steps:

- ordered route IDs match exactly; no floating tolerance excuses a route change;
- route weights, routed output, shared output and combined output are finite,
  with cosine `>= 0.9999` and normalized RMSE `<= 0.01`;
- Router weights additionally have nonzero norms and maximum absolute error
  `<= 2e-6`, preserving the standalone Router gate; and
- all five reference artifact extents match their frozen dtype/shape.

Any mismatch throws with the step/role and must prevent a success receipt.
Returned metrics contain cosine, normalized RMSE, maximum absolute error and
exact-element counts. These comparisons do not implement an Oracle: all expected
values must come from the pinned upstream capture. Process-restart, memory,
registered-Arena safety and online-purity receipts remain separate integration
gates. Neither this comparator nor host test success closes official Bridge GPU
acceptance.

`completed_evidence` is an optional acceptance-only output for failure analysis.
Only its `completed_steps` prefix contains fully captured executions; completion
does not mean the numerical or resource gate passed. The CLI preserves that
prefix, with raw bytes and hashes, after a later I/O, capture or numerical failure.
It publishes `passed: false` for such failures. Raw data is synchronized before
the receipt; both the output directory and its canonical parent are then synced.
A directory fsync/close failure retracts this invocation's final receipt and
exits nonzero. An existing output directory is never overwritten. This protects
diagnostics on recoverable failures, not on fatal CUDA cleanup termination or
SIGKILL. Invalid UTF-8 input is replaced only in the final error diagnostic;
successful artifact serialization remains strict.

## Bounded host evidence

The host test intentionally uses synthetic BF16 bytes and deterministic
synthetic plugins. It does **not** claim official numerical closure. It proves:

- exact four-node Plan order and frozen Kernel IDs;
- per-fixture Resident activation ownership through Registry `activation_input`,
  including two simultaneously live Runtime instances without global context;
- route ID and weight propagation through an eight-Block fake store;
- cold faults followed by warm hits;
- stable-unique acquire, direct bindings, launch, completion, and release;
- routed plus shared final addition;
- the synthetic shared node's strict 16,896-byte, 256-byte-aligned workspace,
  including activation-before-allocation negative gates;
- reset and 1,000 repeated resets without new platform allocations or changes
  to the authenticated caller input;
- pre-dispatch cancellation with reset recovery;
- fail-closed I/O, routed-launch, and final-Resident errors with Lease cleanup
  and reset recovery; and
- acceptance observation, demand-on-acquire-failure diagnostics, fresh/cold/warm
  telemetry gates, capture-failure cleanup, and repeatability failure gates;
- direct pre-add shared capture, malformed/duplicate/stale capture rejection,
  and failed final-add cleanup even after shared capture succeeds; and
- official-comparison gate behavior with independent literal fixtures: stable
  but wrong outputs, route reordering, non-finite/short artifacts, all-zero Router
  weights and weight error above `2e-6` all fail, while in-gate rounding passes.

The Python/C++ extraction tests compile a full Plan through the real Adapter,
then verify descriptor/order preservation and fail-closed loading. Their test
identity/tokenizer values and host Resident allocation are test fixtures; a
successful loader test is explicitly `loaded_only`, not an official execution.
The tests use the repository's frozen graph receipt and require Python 3.9+.

The [2026-09-05 official Bridge evidence](../../../../reports/glm53-753b-plan-review/README.md)
now uses content-addressed upstream `ffn_input`, real Resident placement, native
Router-selected official Blocks and CUDA Plugins. Release and ASan/UBSan each
match all 15 captured raw outputs exactly to the pinned reference. This closes
the bounded FFN Bridge only; it does not turn the synthetic tests into an Oracle
or establish full-layer attention, process restart, registered-Arena safety,
complete Resident activation, allocation tracing or a full-model memory budget.

## Standalone host verification

```bash
set -eu
cmake -S runtime/experiments/glm_moe_dsa/bridge_runtime \
  -B /tmp/mirage-bridge-release -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/mirage-bridge-release -j
ctest --test-dir /tmp/mirage-bridge-release --output-on-failure --no-tests=error
```

The isolated loader reuses the Runtime's SHA-256 implementation and its pinned
`nlohmann_json` 3.12.0 dependency. Existing integrated targets are reused; only
the standalone build resolves the dependency itself. No shared CMake or ABI is
modified here.

ASan/UBSan:

```bash
set -eu
cmake -S runtime/experiments/glm_moe_dsa/bridge_runtime \
  -B /tmp/mirage-bridge-sanitize -DCMAKE_BUILD_TYPE=Debug \
  -DCMAKE_CXX_FLAGS='-fsanitize=address,undefined -fno-omit-frame-pointer' \
  -DCMAKE_EXE_LINKER_FLAGS='-fsanitize=address,undefined'
cmake --build /tmp/mirage-bridge-sanitize -j
ASAN_OPTIONS=detect_leaks=0:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1 \
ctest --test-dir /tmp/mirage-bridge-sanitize --output-on-failure --no-tests=error
```
