# Complete Model Runtime Activation v1

The Model Activation Manifest is the machine-local request that turns one
verified complete Model Package into bounded Runtime resources. It is not
portable Package Identity and may be regenerated after copying a package to a
different filesystem.

This contract is distinct from the earlier routed-Expert-only
[PackageRuntime manifest](activation-manifest.md). Both remain v1 before the
first release; the complete model uses Runtime ABI `mirage-model-runtime-v1`.

## Shape

```json
{
  "schema_version": 1,
  "runtime_abi": "mirage-model-runtime-v1",
  "target": {
    "model_id": "publisher/model",
    "revision": "immutable-revision",
    "source_layout_sha256": "<64 lowercase hex>",
    "graph_sha256": "<64 lowercase hex>",
    "graph_variant": "base-generation-graph",
    "target_sm": "sm_121",
    "kernel_plugin_abi": 1,
    "checkpoint_storage_dtype": "opaque-dtype-name",
    "compute_dtype": "opaque-dtype-name",
    "accumulation_dtype": "opaque-dtype-name",
    "router_scoring_dtype": "opaque-dtype-name",
    "tokenizer_sha256": "<64 lowercase hex>"
  },
  "model_package_dir": "packages/target",
  "binding_receipt": "bindings/target.json",
  "model_index_sha256": "<64 lowercase hex>",
  "limits": {
    "sessions": 1,
    "positions": 128,
    "cuda_uma_ceiling_bytes": 103079215104
  },
  "expert_pools": [
    {
      "pool_id": "primary",
      "kernel_id": "adapter.expert-kernel.v1",
      "quantization_id": "adapter.quantization.v1",
      "slots": 16,
      "demand_slots": 1,
      "prewarm_blocks": 0
    }
  ],
  "io": {
    "mode": "io-uring-direct",
    "queue_depth": 16,
    "register_files": true,
    "register_buffers": "required"
  },
  "integrity": {
    "activation": "verified-model-binding",
    "fault": "retained-fd"
  }
}
```

Only the package directory and Binding path are local paths. Relative paths are
resolved against the manifest directory. The complete Target identity and root
hash must match the Model Package and Binding exactly.

## Pool semantics

One pool corresponds to one opaque `(kernel_id, quantization_id)` contract.
Packages sharing that pair must also agree on slot size, alignment,
quantization document, workspace document, and Plugin ABI.

- `slots` is the number of simultaneously resident Expert Blocks in that pool.
  It must be at least the largest Top-K domain using the pool and no larger than
  the number of available Blocks.
- `demand_slots` is the number of concurrently live acquire/Lease contexts. It
  is not a Top-K value and does not count Experts.
- `prewarm_blocks` fills at most that many free cache slots, asynchronously
  after `PackageRuntime::start_prewarm()` (call it once startup is done, e.g.
  after NCCL initialization), in `prewarm_profile` order when present. Prewarm
  never evicts and never changes Target routing.
- `stream_slots` (optional, default 0) adds the scan-resistant streaming ring to
  the same Arena. Prefill-streamed Experts (`ExpertAdmission::stream`) are read
  only into the ring (or into a free cache slot while the cache is not yet full)
  and never evict a cache slot; a streamed hit does not change LRU order. A ring
  must hold every admitted Expert of one layer (V4.1: 192).
- `expert_id_range` (optional `[begin, end)`) is the owner filter for a pool
  that sees more Expert IDs than its host owns (e.g. the Head's full pack view:
  `[0, 192)`); blocks outside it are validated but never admitted. Each Plan
  domain then covers exactly its IDs inside the range.
- `prewarm_profile` (optional path) names a `mirage-expert-profile-v1` file:
  `{"schema", "model_id", "revision", "owners": [{"expert_id_begin",
  "expert_id_end", "order": [[layer, expert], ...]}]}`, most popular first. The
  entry whose ID range equals the pool's admitted range is used; another
  model/revision, a duplicate key or an out-of-range ID fails activation.
- `queue_depth` must cover one maximum Arena fault wave. A smaller queue would
  make a legal cold demand impossible to submit as one bounded operation. The
  native Loader and retained Catalog enforce
  `queue_depth >= min(slots + stream_slots, 65536)` for every pool in both I/O
  modes (so an Arena above 32768 slots cannot be admitted); `io-uring-direct`
  also requires `register_files: true`.
  `register_buffers: required` registers the whole Arena as one fixed buffer,
  which Linux rejects above 1 GiB, so real Arenas use `disabled`. The process
  must be allowed the io_uring syscalls (a container needs, for example,
  `seccomp=unconfined`). `mirage derive-activation-io --manifest A --output B`
  writes such a sibling Activation without editing `A`; `--check` reports the
  native admission errors of an existing manifest.

Multiple pools allow one graph to use different Expert layouts or kernels. The
manifest must cover every Plan pool exactly once and cannot invent an unused
pool. Runtime dispatches only by the opaque pair; it does not branch on model ID,
repository name, or dtype spelling.

A Plan without routed domains has `expert_pools: []` and no Expert Arena or
Page Table allocation. Empty pools do not bypass coverage checks for a routed
Plan, and a Resident-only Plan must not invent an unused pool.

## Checked preallocation budget

Validation rejects uint64 overflow before allocation and reports these
components independently:

```text
Resident Package bytes
+ Plan logical buffers × active sessions
+ maximum node workspace × active sessions
+ Σ(pool slots × pool slot bytes)
+ Expert Block count × 24-byte Model Runtime v1 Page Table entry
+ registered I/O staging buffers (zero in v1 direct-to-Arena mode)
= minimum CUDA/UMA bytes
```

The Plan buffer sum is intentionally conservative before liveness-based reuse.
ModelRuntime requires a Routed Expert Plugin and owns its workspace once per
session, using the maximum node workspace above. The v1 ledger field
`expert_workspace_bytes` is therefore zero. Standalone legacy PackageRuntime
launches still allocate separate workspace per demand/slot; that allocation is
not present in the ModelRuntime routed path and must not be counted again.
Direct I/O writes into the registered Arena, so v1 has no second staging allocation.

The Arena term counts `slots + stream_slots`. The native Loader's own ledger is
peak-aware: when a Resident factory releases its mapped source after placement,
the check is `max(source + placement, placement + pools + sessions + factories)
<= cuda_uma_ceiling_bytes`, and Memory Rule H1 additionally requires that
known peak `+ 16 GiB <= MemTotal` (read from `/proc/meminfo`); either
violation fails activation. `mirage size-activation` derives slots and
the ceiling from the Rule H budget; `mirage.cache_sizing.expert_store_bytes`
gives the Expert store's exact ledger term (Arena, Page Table, metadata).

`minimum_cuda_uma_bytes` is a checked lower bound, not a claim about total
process RSS. Native container/vector/string, CUDA context, allocator, driver,
and I/O-ring metadata depend on the compiled platform and must be reported by
native activation without double-counting coherent UMA. The configured ceiling
must exceed both this lower bound and the later native overhead check; no Runtime
may start and hope allocation succeeds partway through.

## Integrity modes

`activation=verified-model-binding` requires that every portable byte was fully
verified when the Binding was published and that every current local file still
has the same filesystem identity. Native Runtime then retains the opened file
descriptors for its lifetime, so a later pathname replacement cannot redirect a
fault.

Optional Model Package artifacts use the same proof. Their full content hash is
paid at Build/Binding publication, not on each activation or row access. Native
activation opens each path beneath the retained package directory with
`O_NOFOLLOW|O_NONBLOCK`, validates the actual FD as a regular file, compares its
Binding identity, and passes only that retained FD to model-specific Plugin
activation.

`fault=retained-fd` trusts that activation proof on the hot path.
`fault=sha256` additionally hashes each materialized Block before publication;
it is a diagnostic mode because it adds critical-path work. In both modes a
short read, stale identity, wrong generation, I/O error, or Plugin failure must
leave the Page Table entry unpublished.

## Validation status

Python `load_model_activation_manifest` rejects duplicate JSON keys, unknown or
missing fields, unsupported modes, unsafe numbers, duplicate pools, and invalid
slot policies. `validate_model_activation` then closes Binding, package,
identity, Plan limits, pool coverage, queue depth, and the checked allocation
budget.

The current code validates synthetic fixtures and native Model Package
activation. Official DeepSeek-V4.1 evidence now covers retained Expert packs,
Resident images and bound random-access artifacts through the same generic
loader; model-specific numerical acceptance remains a separate evidence gate.
