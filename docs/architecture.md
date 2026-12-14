# Architecture

## Decision order

Mirage follows this order strictly:

1. compile and measure the Target Resident Core and Expert Blocks;
2. execute Exact Mode with a small Expert Arena and synchronous Expert Faults;
3. add cache, prefill slicing, and asynchronous materialization;
4. add dual-node Expert Ownership;
5. attach predictive prefetchers and measure avoided Expert Faults.

The C++20 + CUDA Runtime no longer depends on cross-precision prediction being
viable. The Target Router is authoritative and Exact Mode remains correct at a
zero-percent prefetch hit rate.

## Optional optimization contract

All optional optimizations can be absent or disabled while the supported Exact
Mode execution path remains complete. Prediction models, calibration data and
online training dependencies are not prerequisites for building, activating or
running the base Runtime.

New predictive optimizations default to Off. Observe runs predictions for
measurement without applying cache/prefetch hints; Active allows Runtime to admit
bounded hints. Online learning and individual prefetch/retention features remain
independently selectable. Off removes optional model/state loading and feature
work, while preserving demand loading and the basic cache policy.

An optimization Adapter provides advice through a small internal seam. Runtime
owns admission, demand priority, I/O, eviction and Lease lifetime. Recoverable
optimization failures disable advice and leave exact demand execution available;
required package/kernel failures retain their normal error contracts. Required
Kernel Plugins implement model execution and are distinct from optional
optimization plugins.

These are design and acceptance requirements, not an already implemented native
plugin/configuration ABI. See [optional Runtime optimizations](optional-runtime-optimizations.md)
for activation modes, resource limits, graceful disable and baseline acceptance.

## Offline Build boundary

Mirage has two deliberately different physical formats:

```text
HF/safetensors checkpoint
          │
          ▼
  Source Owner Pack          byte-preserving, resumable, indexed
          │
          ▼
  Offline Compiler           target SM + quantization + Kernel/Plugin IDs
          │
          ▼
  Execution Package          directly materializable and executable
```

The current `pack-owner` command completes only the first transformation. The
Execution Package is the hard compiler/runtime seam: Expert Fault handling may do
bounded I/O, integrity verification, Arena placement, and Page Table publication,
but it must not reconstruct PyTorch modules or repack weights for each fault.

"CUDA Build" is intentionally not used as a standalone novelty claim. Kernel AOT,
checkpoint partitioning, and CUDA expert offload all have prior art. Mirage's
engineering target is the stronger package contract plus bounded-host, UMA-aware,
separate-machine execution. See
[ADR-0002](adr/0002-separate-source-packs-from-execution-packages.md).

Model-family logic is outside this Runtime. Offline tensor interpretation is a
Model Adapter; online CUDA is a Kernel Plugin selected through an immutable Package
Kernel Descriptor. See
[ADR-0004](adr/0004-model-families-are-compiler-and-kernel-plugins.md) and the
[kernel-plugin interface](runtime-kernel-plugins.md).

Adapter 的粒度是“架构与 checkpoint 语义家族”，不是模型文件或每个版本。相同
tensor naming、shape formula、量化元数据和图语义的不同尺寸/修订由同一个 Adapter
从 `config.json` 与完整 tensor inventory 自动推导；新的架构或不兼容 serialization
才增加薄 Adapter。最终 CUDA operator/layout 由可复用 Kernel Plugin 负责，因此
新增模型通常是组合既有 Plugin，只有真正缺失的算子才需要新 kernel。自动探测若
得到零个或多个匹配必须 fail closed，不能猜一个“最像”的模型继续运行。

## Exact Expert Virtual Memory module

The implemented external seam is deliberately small:

```text
activate(Activation Manifest, Kernel Registry) -> Package Runtime
acquire(Expert Keys) -> Expert Lease Set
prefetch(Expert Keys) -> Hint Receipt
shutdown()
```

`acquire` is the correctness path: it returns only when every requested Expert
Block is executable and pinned against eviction. `prefetch` is a non-binding
latency hint. The implementation hides the Expert Page Table, fault
coalescing, Block Store reads, Arena allocation, eviction, checksums, and
logical-to-slot remapping.

Activation parses and verifies package/binding metadata, opens each pack once,
registers fixed files and the mapped Arena when `io-uring-direct` is selected, and
allocates every bounded request structure. The request/Fault path performs no path
lookup, file open, JSON parsing, tensor reconstruction, or heap allocation.

The CUDA execution topology is fixed, but Expert weight contents are not baked
into a graph. Kernels read stable Arena slots through a device-visible Expert
Page Table. Updating table data does not require changing the graph topology.

### Exact Mode flow

```text
Resident Core computes hidden state
              │
              ▼
       Target Router selects keys
              │
              ▼
         acquire(keys)
          │         │
         hit    Expert Fault
          │         │
          │    Block Store → Arena
          └────┬────┘
               ▼
        remap keys to slots
               │
               ▼
       CUDA Expert execution
```

Prefill and decode are distinct scheduling regimes. Decode can exploit
cross-token locality. Prefill must route and execute bounded token slices so a
single layer does not demand nearly every Expert at once.

## Next-stage dependency map

The v1 Package Runtime closes routed-Expert activation; earlier one-layer pilot
evidence is not official 753B full-layer evidence. The current authority is the
official GLM-5.3 753B Exact Mode plan, decomposed
by the native execution workplan.
Later work depends on
it in this order; none of these items is silently included in the completed
Package Runtime milestone:

```text
PackageRuntime v1 + Execution Package v1
  ├── Resident-component packages
  │     └── multi-layer coordinator
  │           ├── decode cache policy
  │           ├── bounded prefill slicing
  │           └── remote Expert Owner transport
  ├── second Model Adapter + Kernel Plugin
  │     └── cross-family genericity acceptance
  ├── Tensor Core Expert Plugin
  │     └── compute-latency optimization
  └── exact route/deadline telemetry
        └── optional Predictive Prefetcher
```

The multi-layer coordinator must remain correct with only exact demand Faults.
Transport and prediction may change placement or timing, never the Target Router's
selected Expert Keys. A faster Tensor Core Plugin may replace the pilot Plugin
without changing the package/runtime ownership or fault state machines.

## Predictive Prefetcher research module

The external seams are two functions:

```python
fit_correspondence(calibration_proxy, calibration_target, config) -> ExecutionMap
simulate(proxy_events, target_events, layout, config, execution_map) -> ExperimentReport
```

Callers do not need to know how events are joined, conditional correspondence
is counted, evidence is aggregated, candidate units are ranked, budgets are
enforced, or metrics are reduced. File parsing and report serialization are
adapters outside these seams.

The simulator is authoritative only about capacity and coverage under its
declared policy. It does not claim that Proxy scores are calibrated Target
probabilities. `rank` evidence is intentionally conservative and reproducible.
The first learned predictor is also deliberately simple: it estimates
`P(Target Expert | observed Proxy Expert, layer)` by conditional coactivation
counts on a calibration split, then combines those probabilities with Proxy
rank or softmax evidence.

This is a measurable baseline, not the final predictor. It omits interactions
between multiple Proxy Experts, token history, hidden-state features, and
deadline timing. Those features should be added only when held-out results show
which failure mode matters.

Calibration and evaluation traces must be disjoint by request. Mirage does not
silently use identity prediction for an unseen Proxy Expert: missing mapping
coverage must reduce `candidate_ceiling_recall`. Otherwise a learned predictor
could appear successful because the evaluator repaired it.

When `fit-map` receives a manifest, the Execution Map carries Proxy and Target
IDs/hashes. Simulation rejects a mismatch whenever both the map and layout
declare a value.

The initial planner selects a score-density-ranked prefix. This deliberately
keeps selected sets nested as memory grows, so recall cannot fall at a larger
budget. A later solver may improve packing, but must preserve that observable
monotonicity.

## Why multiple scopes are mandatory

For a long prefill, the union of routed Experts across every token can approach
the full model even when each token activates only a few Experts. A single
request-level curve therefore mixes two questions:

- can the whole request working set reside at once?
- can weights be materialized before their execution deadline?

V0 reports:

- `request`: request-wide union;
- `layer`: request/layer union;
- `window:N`: all layer Experts needed by an N-token prediction window.

If request coverage fails but layer/window coverage succeeds, the result points
to progressive materialization rather than a failed predictor.

## Invariants

- Target selected routes are ground truth.
- Proxy and Target events join exactly by request, token, and layer.
- Missing or duplicate events fail closed.
- Every referenced Expert has a resident-byte entry.
- Curves never hide candidates omitted by the Proxy: candidate-ceiling recall
  is reported separately from budgeted recall.
- Learned-map evaluation never falls back to identity Expert IDs.
- Evaluation request IDs must not overlap the map's calibration request IDs.
- An Execution Map can only connect Experts in corresponding layer IDs in V0.
- Increasing a budget must not reduce path recall.
- V0 reports do not mutate traces or layout data.

## Runtime seams

- Block Store: in-memory/Python reference adapters, synchronous `O_DIRECT`
  behavioral oracle, and fixed-file/fixed-buffer `io_uring` Runtime adapter.
- Executor: in-memory correctness adapter, then indirect CUDA Expert adapter.
- Transport: local test adapter, then NCCL/RDMA Expert Ownership adapter.

The predictor seam now has two implementations: identity/rank and offline
conditional correspondence. A richer model must preserve the same simulator
contract so it can be compared on exactly the same held-out traces.

## Exact Mode invariants

- The Target Router is the sole routing authority.
- An Expert Block cannot execute without a live Expert Lease.
- A leased Arena slot cannot be evicted or overwritten.
- Every materialized byte range is bound to model revision and layout identity.
- An Expert Fault may stall execution but cannot alter the selected Expert Key.
- Predictor output can schedule prefetch but cannot satisfy `acquire` by itself.
- Missing or disabled optional optimization capabilities never replace or remove
  the exact demand path.
- Optimization failure cannot suppress a required package, I/O or kernel error.

## Unified 4-Node Native Runtime Stack (L1 / L2 / L3)

Multi-node native engines (**GLM-5.3-Flash** and **Kimi K3.1 Pro V2**) share a three-layer substrate under `runtime/modules/` so transport, Blackwell kernel, and serving improvements land once and benefit every model without code duplication:

```text
  L3 Native Serving Shell   runtime/modules/native_serve/
     worker_pipe · deploy_utils · vision_worker · prefix_cache · verify_harness · arm_sha256
              │
  L2 sm_121a CUDA Core      runtime/modules/cuda_core/
     sm121_ptx.cuh · moe_expert_loop.cuh · dflash_core.cuh · sparse_mla_core.cuh
              │
  L1 Collective Fabric      runtime/modules/tp2_serving/rdma_fabric.{hpp,cu}
     dual-ring RoCE · Split-Relay AG/A2A · 2-phase RS+AG · 1-warp wait · DevView stage · coolidle
```

- **Legacy preservation**: `tp2_serving/rdma_gather.{hpp,cu}` remains untouched behind `tests/rdma_gather_gated_diff.py` and `MIRAGE_GLM53_RDMA_FABRIC=0` for instant rollback.
- **Ergo decoupling**: **Amazon Ergo 1.1T** (`dgpp-serve`) stays cleanly decoupled in `runtime/experiments/ergo/patches/dgpp-switchless-nccl.patch`, absorbing GB10 microarchitecture lessons (48 KiB 2-CTA/SM full-`K=128` `exl3::Core`, fused `up+relu2+down-rotate`, tiered `kMT∈{1,2,4}` grouped MoE; toggle `DGPP_EXL3_OPT=0`).
