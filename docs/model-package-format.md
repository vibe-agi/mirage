# Complete Model Package v1

The complete Model Package is the immutable compiler/runtime boundary for one
Target model. It composes an ordered execution plan, one Resident Package, and
one or more routed-Expert Execution Packages without putting model-family logic
inside the Runtime.

Mirage has not shipped a release, so this remains v1 while the implementation is
under development. Unknown or missing v1 fields fail closed. A new experiment,
checkpoint precision, owner split, or physical layout is not a schema version.

## Package tree

```text
model-package/
├── model.index.json          portable root and child hashes
├── plan.json                 complete ordered execution graph
├── resident/
│   ├── index.json            Resident operand descriptors and hashes
│   └── resident.pack         final Kernel-consumable Resident bytes
├── experts/
    ├── owner-a/
    │   ├── index.json        Expert Keys, Blocks, Kernel contract
    │   └── experts.pack      final materialization Blocks
    └── owner-b/
        ├── index.json
        └── experts.pack
└── artifacts/                optional immutable random-access model data
    └── model-family-defined.pack
```

The source checkpoint is not part of this tree and is never opened after
activation. Expert pack ownership may be split differently without changing
the model graph. All child paths are safe relative paths; absolute paths,
`..`, device numbers, inodes, filesystem extents, hostnames, and mirror URLs are
forbidden from portable identity.

## One identity across every child

`identity` is repeated in the root, Plan, and Resident Package:

```json
{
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
}
```

The Expert Package v1 predates the complete root and carries the corresponding
model, revision, source-layout, SM, and Plugin-ABI fields at its top level. Root
verification requires equality. Dtype strings describe facts; they never select
code in generic Runtime. Only opaque `kernel_id` and `quantization_id` pairs
select compatible Plugin entries.

## Model Execution Plan

`plan.json` has exactly these root fields:

- `schema_version`, fixed to `1`;
- `plan_kind`, fixed to `mirage-model-execution-plan`;
- `identity`;
- `limits`: compiled maxima for sessions, positions, and vocabulary;
- `buffers`: input, scratch, session-state, and output buffers;
- `resident_operands`: logical immutable views consumed by resident nodes;
- `nodes`: execution-ordered resident, Router, and routed-Expert operations;
- `routed_domains`: authoritative Router-to-Expert dataflow and Expert ranges;
- `outputs`: final hidden, logits, and greedy-token buffers.

A buffer descriptor declares ID, storage class, dtype, element bytes, shape,
total bytes, alignment, initialization, and exact liveness ordinals. Shapes are
non-empty, positive, at most rank four, and representable by the v1 C++ ABI's
signed 64-bit extents. Shape multiplication and all byte arithmetic are checked
against uint64 overflow.

A node declares an opaque operation and Kernel ID, ABI, earlier dependencies,
inputs, outputs, mutable session state, Resident operand views, and bounded
workspace. The array order is the execution order; dependencies form a DAG and
must point backward. Every produced buffer must reach each consumer through the
dependency closure. A node may not alias a buffer across input, output, and
mutable-state roles.

A routed domain binds one Router node and one routed-Expert node to the exact
route-ID and route-weight buffers. It declares a layer-local uint32 Expert range,
Top-K, Expert Kernel ID, Plugin ABI, and quantization ID. Same-layer ranges may
be disjoint, but may not overlap. Every Router and routed-Expert node belongs to
exactly one domain, and every domain must be closed by Expert Package Blocks.

The two route buffers have one strict v1 wire shape. Route IDs are dense
`int32`, route weights are dense `fp32`, and both are rank two with identical
shape `[compiled_tokens, top_k]` and element strides `[top_k, 1]`. Their byte
ranges must cover that full dense payload. A different integer width, a
strided/subview representation, or an undersized allocation is not silently
converted by generic Runtime; it is rejected during Plan validation or native
activation. The Router may emit the same Expert for different tokens, but may
not emit a duplicate Expert within one token's Top-K row.

## Resident Package

`resident/index.json` binds every Plan operand to a final physical range:

- one safe relative pack path and complete pack SHA-256;
- package/data/padding byte accounting and power-of-two alignment;
- ordered, non-overlapping views with offset, length, dtype, shape, explicit
  element strides, per-view SHA-256, complete canonical source identities, and
  their source-set digest;
- the exact Plan hash, complete Build-contract hash, and complete Target identity.

Derived operands need not pretend to originate in a checkpoint tensor. Their
`sources` is `[]`, with SHA-256 of canonical `[]` as `source_set_sha256`; the
immutable Build contract binds config, generator/transform identity and any
precomputed artifact hashes. Payload hash, layout and exact Plan closure remain
mandatory. Derived-only Build and resume do not instantiate a source reader.

The MoE-DSA Resident Adapter consumes a finalized native RoPE table through
`rope_table_dir` and `rope_table_sha256`. The latter is an externally approved
**raw receipt-file** SHA, not a hash taken on trust from that same directory.
It authenticates the complete producer receipt before matching the current
config, target, generation semantics, prefix extent and physical Plan view.
The receipt and its SHA participate in the existing Build contract; a changed
producer identity cannot reuse a previous durable package. No online table
generation, experiment import or new public ABI is introduced.

Full verification streams the pack in fixed 8 MiB reads rather than allocating
the entire Resident Core in host memory. It verifies the complete pack and every
view, then requires exact Plan/Resident ID, dtype, element-size, shape, and byte
closure.

## Root index and publication

`model.index.json` contains the common identity, compiler ID, hashed child
references, and exact totals for Resident bytes, Expert bytes, Expert Blocks,
and Expert packages. Every `(layer_id, expert_id)` appears exactly once and its
Kernel/quantization pair must match the Plan domain covering that key.

The optional `artifacts` array binds immutable model-family random-access data
that is neither a Resident operand nor an Expert Block. Each entry has an opaque
`artifact_id`, opaque `role`, safe relative path, complete SHA-256 and byte
extent. The generic loader verifies and retains the exact opened FD but never
interprets the ID, role or payload. A model-specific activation callback may
attach those already-admitted FDs to a pre-registered Plugin; it may not reopen
paths or change Plan/Plugin ABI.

Build publishes in dependency order:

1. each pack and its child index;
2. `plan.json` and the Resident index;
3. the root index last, by atomic rename followed by directory `fsync`.

An absent root therefore means incomplete Build. A present root is still not
trusted until `verify_model_package` has closed all child hashes and payloads.

## Portable verification versus local activation

`verify_model_package` is the slow, content-complete operation. After it passes,
`bind_model_package` records the same portable identities alongside local
`device`, `inode`, `size`, `mtime_ns`, and `ctime_ns` facts for every package
file. Those local facts live only in a Model Local Binding receipt.

Activation first validates that receipt and current filesystem identities, then
uses `describe_model_runtime_package` to read bounded indexes without hashing
hundreds of gigabytes again. Native activation must open and retain descriptors
and repeat `fstat` before publishing the Runtime. Artifact FD ownership is kept
separate from Resident CUDA/UMA ownership, so a Plugin retaining a file cannot
keep a destroyed Runtime's GPU allocation alive. A rename of the same inode is
safe; a copied/reflinked file has a new inode and requires a new Binding;
mutation invalidates reactivation.

## Current contract evidence

[`glm53-753b-model-plan-contracts.json`](../reports/glm53-753b-model-plan-contracts.json)
was generated from the frozen official graph and both official checkpoint
inspections. At 128 positions it records one common 1,150-node / 75-domain graph,
19,200 routed Expert Blocks, distinct FP8/BF16 Expert Kernel IDs, and separate
source-versus-final Resident byte totals. In particular, the official BF16
source Resident set is 37,202,615,808 bytes while final operands are
37,202,642,944 bytes: 10,752 bytes expand the 21 main full-indexer layers'
`k_norm.weight/bias` from BF16 to FP32; a further 16,384 bytes hold the shared
derived BF16 RoPE table for 128 positions. Its status is deliberately
`contract-validated-not-executable`: CUDA Plugin implementation is a later gate.

The Python tests also compile a deliberately unrelated synthetic architecture
through the same public Plan validator. The matching C++ synthetic Plugin uses
the same opaque fixture Kernel IDs, demonstrating that model names and dtype
names are not Runtime dispatch conditions.
