# Full-model Exact Mode bring-up plan

Status: superseded as the final Target on 2026-09-04  
Date: 2026-09-03  
Goal: active (`01a00576-beb4-74a0-9eb8-aa4988f4d909`)  
Predecessor: [Generic C++ Package Runtime](generic-cpp-package-runtime.md) (complete)  
Successor: [Official GLM-5.3 753B Exact Mode](glm53-753b-exact-mode.md)  
Scope: one DGX Spark, batch 1, short-context correctness, full Target graph

The official GLM-5.3-Flash FP8 work in this plan remains valid bring-up and
reference evidence. It is no longer the final capacity acceptance Target: the
project owner selected the official 753B GLM-5.3 FP8 and BF16 repositories for
that role. The unfinished Flash 8×16-token expansion is therefore not pursued.
No EXL3 checkpoint is an acceptance authority.

## Outcome

Turn the verified one-routed-layer data plane into the first complete-model
correctness baseline. Given one Model Activation Manifest, Mirage must load a
compiled Resident Core, activate all routed-Expert Execution Packages, prefill a
short token sequence, and greedily decode tokens through the complete Target graph.

The result is a model runner, not yet a serving system. It must prove that Exact
Expert Virtual Memory can execute the full model without PyTorch, vLLM, safetensors
interpretation, runtime repacking, a predictor, or remote owners on the online path.

The milestone is successful only when the Target Router remains authoritative at
every routed layer and the generated token sequence matches the frozen reference.
Performance is measured and reported, but it is not a completion gate in this
correctness-first milestone.

## Frozen starting facts

The initial acceptance fixture is the already inspected pinned FP8 Target:

- model: `zai-org/GLM-5.3-Flash`;
- revision: `03eb5366286afd40d2221b1d9c63a6dd1ba4832e`;
- indexed checkpoint bytes: `328,326,771,576`;
- hidden layers: 45;
- routed layers: 42;
- routed Experts per layer: 288;
- selected Experts per token/layer: 8;
- routed Expert Blocks: 12,096;
- routed Expert storage bytes: `304,480,124,928`;
- non-routed checkpoint-byte upper bound: `23,846,646,648`.

These values describe the acceptance Adapter fixture, not generic Runtime
constants. R0 must re-derive them from the pinned checkpoint and fail if they do
not match the existing inspection evidence.

Already complete and reused unchanged:

- Expert Execution Package schema v1;
- Local Binding and Activation Manifest schema v1;
- model-independent `PackageRuntime` activation;
- bounded Expert Arena and device Page Table;
- synchronous `O_DIRECT` reference and `io_uring` fixed-file/fixed-buffer Adapter;
- Demand Set deduplication, coalescing, cancellation, recovery, and RAII Leases;
- exact Router and one real routed-layer acceptance fixture.

Not yet implemented:

- a complete Target execution graph;
- a portable Resident Package and its Local Binding;
- Resident Core activation and lifetime management;
- CUDA Plugins for every required resident operation;
- bounded KV cache and session state;
- a multi-layer execution coordinator;
- end-to-end prefill, logits, sampling, and decode.

## Version policy

Mirage is still before its first release. Every new public format and ABI in this
plan is version 1:

- Model Execution Plan schema v1;
- Resident Package schema v1;
- Model Activation Manifest schema v1;
- Model Runtime ABI v1;
- Resident Kernel Plugin ABI v1.

Existing v1 formats may receive pre-release corrections, but no development
artifact may be called v2 or v3. Temporary builds use `exp-*`, `build-*`, or an
explicit A/B policy name. External dependency and model version numbers retain
their upstream names.

## Deep modules and seams

### External Model Runtime seam

The external module is `ModelRuntime`. It hides graph traversal, Resident Core
storage, KV layout, buffer liveness, streams/events, Router launches,
`PackageRuntime`, Expert Leases, accumulation, logits, and sampling.

```cpp
class ModelRuntime {
 public:
  static std::unique_ptr<ModelRuntime> activate(
      const std::filesystem::path& model_activation_manifest,
      KernelRegistry& kernels);

  ModelSession open_session(const SessionConfig& config);
  ModelRuntimeSnapshot snapshot() const;
  void shutdown() noexcept;
};

class ModelSession {
 public:
  PrefillResult prefill(std::span<const TokenId> tokens);
  DecodeResult decode(TokenId token);
  void reset();
};
```

Interface contract:

- `ModelRuntime` owns immutable model resources and a bounded number of session
  slots; `ModelSession` is a move-only RAII lease on one slot.
- `prefill` is valid only on a new or reset session, consumes the complete prompt,
  and returns the next-token result after its final token. Tokenization and text
  rendering remain outside the Runtime for this milestone.
- `decode` consumes the token selected from the preceding result, advances exactly
  one position, and returns the following next-token logits result plus
  deterministic greedy-token metadata required for acceptance.
- callers never invoke layers, Routers, Experts, kernels, or KV operations
  directly.
- all memory ceilings and sequence limits are declared at activation; exhaustion
  returns a typed error rather than allocating beyond the declared budget.
- session and Runtime shutdown ordering is explicit; in-flight CUDA work owns the
  resources it references until its completion event has retired.

The interface is the end-to-end test surface. Per-layer entry points may exist as
internal experiment seams, but they must not become part of the public interface.

### Offline compiler seam

Extend `ModelCompilerAdapter` with one deep operation:

```python
compile_model(request: ModelCompileRequest) -> ModelExecutionManifest
```

The Adapter owns model-family interpretation: tensor naming, layer topology,
optional graph branches, dtype rules, quantization semantics, operand ordering,
and Kernel IDs. The generic compiler owns content identity, alignment, crash-safe
publication, receipts, indexes, and package verification.

One `mirage compile-model` invocation produces a complete immutable package root:

```text
model-package/
  model.index.json
  model.plan.json
  resident/
    resident.index.json
    resident.pack
  experts/
    <opaque-owner>/index.json
    <opaque-owner>/experts.pack
```

The root manifest references packages by content identity. Local paths, inode,
device, extent, and retained-FD facts belong only to machine-local Binding
receipts and never enter portable package identity.

### Model Execution Plan seam

`model.plan.json` is an immutable, model-independent execution plan. It records:

- ordered graph nodes and their data dependencies;
- resident tensor views and Kernel Descriptors;
- routed-layer Expert domains and Router descriptors;
- logical activation buffers, dtype/shape, and liveness intervals;
- KV cache layout, position semantics, and checked size formula;
- graph inputs, final hidden state, logits, and optional graph branches;
- target SM, Plugin ABIs, model identity, and all referenced package identities.

Generic code treats operation and Kernel IDs as opaque. It validates dependencies,
buffer bounds, liveness, package identity, and Plugin availability; it never
branches on GLM, DeepSeek, layer count, hidden size, Expert count, tensor names, or
quantization method.

### Resident Kernel seam

Resident CUDA behavior is supplied by a `ResidentKernelPluginV1` selected by
immutable descriptors. Its generic launch record receives validated tensor views,
logical input/output buffers, session/KV state, token range, preallocated
workspace, and a CUDA stream. Model-specific numerical meaning stays in the
Plugin.

The seam must have at least two Adapters before it is accepted:

1. the real acceptance-model CUDA Plugin; and
2. a synthetic test Plugin with different shapes, graph length, operation IDs,
   workspace sizes, and dense/routed ordering.

No Plugin may fall back to CPU, PyTorch, vLLM, or runtime checkpoint parsing.

## Online execution shape

```text
token IDs
   │
   ▼
Resident embedding / dense prefix
   │
   ▼
attention + KV update + residual/norm
   │
   ▼
Target Router ── exact Expert Keys
   │
   ▼
PackageRuntime.acquire(keys)
   │
   ├── HIT
   └── Expert Fault → NVMe → Expert Arena
   │
   ▼
Expert Kernel Plugin + shared path + accumulation
   │
   ▼
next planned layer ... final norm → logits → greedy token
```

For initial prefill, the Runtime processes one token position at a time using the
same decode-compatible KV path. This is intentionally slow but bounded and easy to
compare. Bounded multi-token prefill is a later optimization after the complete
sequential path is correct.

## Memory contract

Activation computes and reports, before allocating:

- Resident Package bytes;
- Expert Arena bytes;
- Page Table and catalog bytes;
- per-session KV bytes at the declared sequence limit;
- activation-buffer plan bytes;
- Plugin workspace bytes;
- I/O registration and completion-record bytes;
- total requested CUDA/UMA bytes with checked arithmetic.

The acceptance configuration is batch 1, one session slot, and at most 128 token
positions. Its declared CUDA/UMA allocation ceiling is 64 GiB. Activation must
fail before partial publication if the compiled plan exceeds the ceiling or an
integer calculation overflows. Host RSS and CUDA/UMA allocation are reported
separately on DGX Spark and are not incorrectly added as independent memory on a
unified-memory machine.

This milestone does not claim 1M context. The plan and size formula must be capable
of representing a later 1M configuration, but allocating, executing, and compacting
1M context are separate acceptance work.

## Acceptance fixture policy

R0 freezes inputs before implementation changes:

- immutable Target and tokenizer revisions;
- exact source layout and config hashes;
- reference engine/container/version and launch flags;
- deterministic token-ID prompts with no private conversation content;
- greedy decoding (`temperature=0`, no speculative decoding);
- prefix caching and CUDA graph behavior explicitly recorded;
- per-operation, per-layer, routing, hidden-state, logits, and generated-token
  reference artifacts with hashes.

Reference generation may use vLLM/PyTorch offline. The Mirage online process may
not import, launch, or call either implementation.

## Acceptance gates

### R0 — Freeze the complete graph and byte accounting

- [x] Re-inspect the pinned Target and reproduce exactly `328,326,771,576`
  indexed bytes with no missing shard or tensor.
- [x] Classify every checkpoint tensor exactly once as `resident-required`,
  `routed-expert`, or `optional-excluded`; no overlap and no unclassified bytes.
- [x] Derive 45 hidden layers, 42 routed layers, 288 Experts per routed layer,
  Top-8 routing, 12,096 Expert Blocks, and `304,480,124,928` routed bytes from
  checkpoint/config data rather than Runtime constants.
- [x] Trace the selected base-generation graph from inputs to logits and prove why
  every optional-excluded tensor is unreachable (for example, an unused auxiliary
  speculative head).
- [x] Produce a complete operation inventory: tensor operands, shapes, storage,
  compute/accumulation/output dtypes, KV behavior, workspace, and Kernel ID.
- [x] Calculate Resident Package and acceptance-runtime memory budgets. Required
  resident bytes must be at most 32 GiB and the complete acceptance allocation at
  most 64 GiB.
- [x] Freeze public, non-sensitive reference prompts and the offline reference
  environment before implementing new kernels.
- [x] Publish `reports/full-model-r0-inventory.json` and a narrative experiment
  note; both bind every input and output to content hashes.

Gate: byte accounting is an exact partition; the graph has no unknown operation,
tensor, dtype, shape, or optional branch. Any mismatch stops the milestone before
package or Runtime implementation.

Current evidence: [R0 experiment](../experiments/full-model-r0.md),
[machine inventory](../../reports/full-model-r0-inventory.json), and
[frozen prompt token IDs](../../reports/full-model-r0-prompts.json), plus the
[independent full-model agreement](../../reports/glm53-full-model-reference-agreement.json),
[native source/workspace probe](../../reports/glm53-native-reference-probe.json),
the [native operation contracts](../../reports/glm53-native-operation-contracts.json),
and the [eight-prompt baseline agreement](../../reports/glm53-sequence-reference-agreement.json).
Byte, topology, graph/exclusion, memory, input/reference-environment, and the
single-token 45-layer official-FP8 output are closed. All 15 operation families
now bind semantic operands/dtypes/KV behavior to content-addressed dispatch
sources, selected native/JIT artifact groups, and explicit workspace ownership.
The prompt-only suite also agrees across 14,448 routed rows; it must still be
extended through 16 official greedy tokens per prompt and independently repeated.

Current R0 execution ledger:

- [x] Prove one official-FP8 KDA+dense layer loads, finalizes, executes, mutates
  the active recurrent state, and leaves the reserved null block unchanged.
- [x] Prove one official-FP8 DSA+MoE layer executes four consecutive decode
  positions through the first kpool compression boundary with exact causal
  token sets and byte-stable independent repeats.
- [x] Derive the SM12 cache layout from config, hardware, and backend constraints:
  logical block 256, main physical page 64, indexer storage tile 64; update the
  complete checked memory budget rather than retaining the invalid 128 setting.
- [x] Implement atomic, content-checked, implementation-bound layer-streamed
  reference checkpoints and resume layers 0..3 across two processes.
- [x] Complete layers 0..44 from a clean identity-bound run while retaining at
  most one decoder layer after each checkpoint; require 45 contiguous receipts,
  42 Top-8 route receipts, and final mHC contraction.
- [x] Load the pinned final norm/LM head through upstream vLLM modules and publish
  finite full logits, exact greedy token, Top-10 IDs, per-layer hidden hashes,
  peak memory, and the complete reference receipt.
- [x] Repeat the complete frozen-token run independently and require every route,
  hidden digest, final logits digest, and greedy token to match before promoting
  it from feasibility evidence to the R0 golden reference.
- [ ] Expand the same independent reference path to all eight frozen prompt
  fixtures needed by later R5/R6 acceptance, without substituting proxy-model
  candidates for Target truth.

### R1 — Specify Model Package, Plan, Binding, and Plugin contracts

- [ ] Define strict schema-v1 documents for Model Execution Plan, Resident
  Package, root Model Package, Local Binding, and Model Activation Manifest.
- [ ] Define `ResidentKernelPluginV1`, its descriptor validation, generic launch
  record, error codes, workspace ownership, and stream/event lifetime.
- [ ] Define checked logical buffers and liveness intervals without exposing raw
  allocator decisions to the Model Plan producer.
- [ ] Bind model/revision/source layout, target SM, compiler identity, graph
  variant, Kernel/Plugin IDs, quantization facts, tokenizer identity, and child
  package hashes into the root identity.
- [ ] Keep portable content identity separate from machine-local file identity;
  copy/reflink to another inode must be re-bindable after content verification.
- [ ] Reject missing and unknown fields, duplicate node/tensor/buffer IDs, cycles,
  out-of-range views, use-before-definition, overlapping live writes, unsupported
  Plugin ABI, stale Binding, and mismatched child-package identity.
- [ ] Add valid and negative fixtures plus round-trip tests for every contract.
- [ ] Record all contracts in public docs and keep every schema/ABI at v1.

Gate: a synthetic model with arbitrary names, shapes, layers, and owner names can
compile, bind, validate, and activate through the contracts; generic source has no
acceptance-model identifiers.

### R2 — Build and verify the complete execution package

- [ ] Implement `compile-model` as a resumable, crash-safe Offline Build that
  delegates tensor/graph meaning to the selected Model Adapter.
- [ ] Build the Resident Package directly into final CUDA-consumable operand order;
  no online concatenation, transpose, quantization, or repacking is permitted.
- [ ] Build all 12,096 routed Expert Blocks into owner packages using the existing
  Expert Package v1 contract and the frozen ownership plan.
- [ ] Preserve completed durable prefixes across SIGKILL and truncate orphaned or
  partial tails before resuming.
- [ ] Publish child indexes before the root index and atomically publish the root
  only after full verification.
- [ ] Verify every resident tensor view, every Expert Block, every child package,
  and the root content identity against the pinned checkpoint.
- [ ] Generate machine-local Binding receipts without embedding local paths or
  inode values in portable indexes.
- [ ] Publish `reports/full-model-package-contracts.json`, build/recovery evidence,
  byte totals, and package digests without machine paths or credentials.

Gate: exactly one complete root package verifies from a clean process; it contains
the full required Resident graph and all selected routed Experts, and interrupted
build recovery produces byte-identical final indexes and packs.

### R3 — Close resident CUDA Kernel coverage

- [ ] Implement real Plugin entries for every required Resident operation from the
  frozen R0 inventory, including embedding, normalization/residual, attention,
  positional/KV operations, dense projections/MLP where present, Router, shared
  path, final normalization, and logits.
- [ ] Use CUDA/cuBLASLt/CUTLASS implementations behind the Plugin seam; no CPU or
  framework fallback is accepted.
- [ ] Preallocate all Plugin workspaces declared by the plan; no `cudaMalloc`,
  `cudaHostAlloc`, or general heap allocation occurs inside a kernel launch path.
- [ ] Compare every Plugin against its frozen reference fixture on DGX Spark.
- [ ] Require 100% exact Router Expert IDs; Router weights must have maximum
  absolute error at most `1e-6` for the frozen direct-input fixtures.
- [ ] For floating outputs, require no non-finite values, cosine similarity at
  least `0.99999`, and normalized RMSE at most `1e-3` per operation unless R0
  declares a stricter exact contract.
- [ ] Run the synthetic Plugin through the same Registry and launch interface.
- [ ] Publish `reports/full-model-kernel-conformance.json` with every operation
  listed; an omitted operation is a failure, not a skip.

Gate: every Model Plan node resolves exactly one validated Plugin entry and passes
its declared numerical contract. Unsupported nodes stop here; they are not handled
by a branch in generic Runtime code.

### R4 — Implement the deep Model Runtime and multi-layer coordinator

- [ ] Implement `ModelRuntime`, move-only `ModelSession`, bounded session slots,
  typed errors, snapshots, reset, and shutdown.
- [ ] Load and retain the Resident Package once during activation; inference uses
  validated views and does not reopen source checkpoint files.
- [ ] Validate the entire Model Plan and allocate Resident memory, Expert Runtime,
  KV, activation buffers, workspaces, streams, events, logits state, and session
  bookkeeping before publishing an active Runtime.
- [ ] Execute the plan in dependency order with liveness-based buffer reuse hidden
  inside the module.
- [ ] For routed nodes, launch the real Router, acquire its exact Demand Set from
  `PackageRuntime`, retain Leases until CUDA completion, execute Experts/shared
  paths, and release only after the consuming event retires.
- [ ] Keep Expert Page Table generation checks and failure rollback authoritative;
  a failed Fault or launch cannot advance session position or KV state.
- [ ] After activation, forbid JSON parsing, file lookup/open, tensor-name lookup,
  repacking, heap allocation, and weight H2D copy on `prefill`/`decode` paths.
- [ ] Test observable behavior through the `ModelRuntime` interface using the
  synthetic graph; internal coordinator seams stay private.
- [ ] Split a portable contract/synthetic-Runtime test target from the production
  CUDA Runtime target. The former must configure without `nvcc`; the latter must
  continue to require CUDA explicitly rather than compiling a behavioral stub.
- [ ] Run generic build/tests with real model experiments disabled and scan generic
  source for model-family names and fixed topology/dimension constants.

Gate: the synthetic complete graph executes dense and routed paths, handles reset,
resource exhaustion, injected I/O/kernel failures, and clean shutdown without
leaks, stale KV, stale Page Table publication, or exposed per-layer calls.

### R5 — Execute one complete real forward path

- [ ] Run one frozen token-ID input from embedding through all planned layers and
  final logits on a single DGX Spark.
- [ ] Prove the executed graph contains all 45 hidden layers and all 42 routed
  layers, with exactly eight selected Experts at every routed layer.
- [ ] Compare per-layer route IDs against the offline reference and require 100%
  exact correspondence.
- [ ] Compare per-layer hidden-state digests/metrics, locating any first divergence
  rather than judging only final text.
- [ ] Require final hidden-state cosine similarity at least `0.9999`, normalized
  RMSE at most `1e-2`, exact greedy top-1 token, and at least 9-of-10 Top-10 logit
  overlap with the frozen reference.
- [ ] Require cold, warm, and repeated Runtime executions to choose identical
  routes and produce identical token IDs.
- [ ] Record Expert Faults, hits, bytes, I/O latency, kernel latency, memory, and
  per-node numerical metrics in `reports/full-model-forward.json`.

Gate: one complete real forward pass reaches logits without a reference framework
in the Mirage process and satisfies every graph, routing, numerical, and memory
criterion.

### R6 — Sequential prefill and deterministic decode

- [ ] Implement batch-1 token-at-a-time prefill using the bounded KV path; reject
  empty prompts, over-limit prompts, invalid token IDs, and position overflow.
- [ ] Implement one-token decode and deterministic greedy selection without
  speculative decoding, sampling randomness, or prefix-cache reuse.
- [ ] Run at least eight frozen prompts covering Chinese, English, code, arithmetic,
  and long-enough multi-token attention behavior.
- [ ] Generate at least 16 tokens per prompt and require all 128 generated token IDs
  to match the frozen reference exactly.
- [ ] Require every routed-layer Expert-ID set to match reference across the full
  prefill/decode trace; report route weights and first-divergence diagnostics.
- [ ] Run each prompt in a fresh cold Runtime and again in a warm Runtime; output
  token sequences must be identical.
- [ ] Restart the process, reactivate only from compiled packages/Bindings, and
  reproduce the same sequences without reading source checkpoint tensors.
- [ ] Publish `reports/full-model-generation.json` with prompt hashes/token IDs,
  reference identity, output tokens, routing agreement, TTFT, prefill rate, decode
  rate, cache hits, Fault bytes, and memory. Do not publish private prompt text.

Gate: 128/128 greedy tokens and every observed route match the reference; no online
framework/checkpoint dependency or unbounded allocation is present.

### R7 — Reliability, audit, and milestone closure

- [ ] Run Python tests, Ruff, sdist/wheel build, generic C++ Release tests, expanded
  warning build, ASan/UBSan/LSan where applicable, synthetic CPU-arena TSan, and
  Compute Sanitizer on bounded CUDA fixtures.
- [ ] Inject stale Binding, missing package, corrupt resident view, short Expert
  read, I/O completion error, Kernel error, CUDA event error, session exhaustion,
  shutdown during work, and sequence-limit failure; each must fail deterministically
  without publishing partial model/session state.
- [ ] Repeat at least 1,000 synthetic session open/reset/close cycles and at least
  128 real decode steps while reporting steady-state RSS/CUDA allocation deltas.
- [ ] Require zero growth in open files, registered buffers, session slots, pinned
  Expert pages, loading pages, and KV allocations after resources are released.
- [ ] Trace one real generation with Nsight Systems and syscall tracing. After
  activation, model execution may read only registered Expert package descriptors;
  no source-checkpoint `openat`, `pread`, `mmap`, Python, or weight H2D path exists.
- [ ] Confirm acceptance CUDA/UMA allocation is at most 64 GiB and every configured
  limit fails closed before over-allocation.
- [ ] Run JSON/JSONL parse, Markdown-link, public-v1, genericity, artifact-size,
  license, credential, private-IP, username/path, and raw-model-data scans.
- [ ] Perform a final whole-diff review from the `ModelRuntime` interface inward;
  remove pass-through interfaces, dead experiments, debug fallbacks, and duplicate
  sources of truth.
- [ ] Publish `reports/full-model-validation.json` and a narrative experiment note
  linking all raw evidence and recording every measured non-gating performance
  result.

Gate: R0--R7 are all closed with machine-readable evidence, no waived correctness
or resource gate, no model knowledge in generic Runtime, and no unreported online
dependency on the original checkpoint or reference engine.

## Test matrix

### Local/portable

```bash
uvx ruff check .
uv run --with numpy python -m unittest discover -s tests -v
uv build
```

The current production `PackageRuntime` is intentionally CUDA-backed: it maps the
Arena, allocates the device Page Table/workspace, and therefore requires a CUDA
toolkit even when model experiments are disabled. R4 must add a separate portable
contract/synthetic-Runtime target before the C++ part of this section becomes a
local gate. The production target is not allowed to hide CUDA behind a no-op stub;
until that seam exists, its complete C++ gate runs on DGX Spark below.

Required portable fixtures:

- tiny dense-only model;
- tiny mixed dense/routed model;
- arbitrary owner names and non-GLM dimensions;
- invalid/cyclic/liveness-overlap plans;
- corrupt/stale/mismatched resident and Expert packages;
- bounded-memory and session-exhaustion cases;
- deterministic fake Kernel and injected failure Adapters.

### DGX Spark

```bash
CUDACXX=/usr/local/cuda/bin/nvcc cmake \
  -S runtime -B /tmp/mirage-full-model \
  -DMIRAGE_BUILD_MODEL_EXPERIMENTS=ON \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build /tmp/mirage-full-model -j
ctest --test-dir /tmp/mirage-full-model --output-on-failure
```

The final runner command shape is:

```bash
/tmp/mirage-full-model/mirage_model_runner \
  --activation /path/to/model-activation.json \
  --input-token-ids /path/to/public-prompt-token-ids.json \
  --max-new-tokens 16 \
  --greedy \
  --report /path/to/full-model-generation.json
```

The exact command, source-tree hash, binary hash, CUDA/driver/kernel versions,
model/package identities, environment, and raw distributions must be recorded in
the final report.

## Execution order

1. Close R0 and freeze the complete graph/reference evidence before changing
   contracts or writing kernels.
2. Close R1 on synthetic fixtures; contracts precede the 300+ GB build.
3. Implement resumable R2 and verify the full package before Runtime activation.
4. Close R3 one operation at a time against frozen fixtures, always fixing the
   earliest unsupported or divergent operation.
5. Implement R4 through the synthetic complete graph before running the real
   package.
6. Close R5 for one real full forward pass.
7. Add sequential prefill/decode and close R6.
8. Run R7 only after correctness is stable; then perform the final whole-diff
   review and publish the validation matrix.

## Explicitly deferred

- multi-token/vectorized prefill and 1M context;
- context compaction;
- multiple concurrent users or sessions beyond the bounded test Adapter;
- dual-node transport and remote Expert Owners;
- OpenAI/Anthropic-compatible serving;
- Tensor Core performance rewrites beyond what is required for CUDA correctness;
- CUDA Graph capture;
- predictive prefetch or any Proxy model;
- speculative decoding/MTP;
- quantization changes or alternate model families;
- commit or push unless the user requests it separately.

## Stop conditions

- Stop if R0 cannot account for every checkpoint byte or cannot prove the selected
  graph's optional exclusions.
- Stop if Resident Core exceeds 32 GiB or the acceptance configuration exceeds
  64 GiB; revise the graph/package design rather than relying on overcommit.
- Stop at the first unsupported operation or earliest numerical divergence; do not
  compensate in later layers or judge correctness only from plausible text.
- Do not put model-family names, fixed dimensions, fixed layer counts, tensor names,
  quantization rules, or topology branches in generic Runtime code.
- Do not add per-layer methods to the external `ModelRuntime` interface for testing.
- Do not call vLLM, PyTorch, Transformers, safetensors parsing, or Python from the
  online Runtime.
- Do not silently fall back to CPU, buffered I/O, dynamic allocation, missing
  Plugin behavior, or a different graph branch.
- Do not begin dual-node, serving, 1M context, Tensor Core tuning, or prediction
  work to hide an incomplete single-node Exact Mode path.
- Do not report a model as runnable until R6 emits the reference-matching token
  sequences from a clean process.
- Do not create a public v2/v3 name during pre-release development.
- Do not commit or push without a separate user request.

## Definition of done

From a clean process on one DGX Spark, a caller supplies only a Model Activation
Manifest and token IDs. Mirage validates and loads compiled v1 packages, executes
the full Target graph with bounded resources, resolves every routed selection via
the real Target Router and `PackageRuntime`, maintains KV state, and produces at
least 128/128 reference-matching greedy tokens across the frozen prompt suite.

All graph nodes and checkpoint bytes are accounted for; all model-specific logic
is confined to the Model Adapter and Kernel Plugins; the online path does not read
or interpret the source checkpoint and does not call a reference framework. R0--R7
are checked with linked machine-readable evidence. Performance is honestly
reported without becoming a correctness waiver. The resulting capability is a
short-context full-model runner, not yet a server, dual-node Runtime, or 1M-context
claim.
