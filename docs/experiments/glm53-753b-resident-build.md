# Official GLM-5.3 753B FP8 Resident Build

Status: synthetic recovery gate plus bounded official layer-0 `q_b`, fused QKV
final-partial, indexer `wk`, and both MLA-factor Oracles passed; complete Resident
Build remains open
Date: 2026-09-05

## Scope

This work adds the Offline Build path for `resident/index.json` and
`resident/resident.pack`. It does not close M4: no complete Resident Core has
been built, and no unverified DSA/MLA transform is treated as executable.

The generic module has one deep interface:

```text
validated Plan + complete inspection + ordered recipes + Adapter compiler
    -> crash-safe CUDA-ready Resident Package
```

The Model Adapter owns source names, transform semantics, and Plugin-native
layouts. The generic Build owns Plan closure, retained positional reads,
alignment, hashing, durable recovery, publication, and independent package
verification. No GLM name, shape, dtype dispatch, or layer count appears in the
generic module.

## Recovery and publication contract

Each Adapter recipe covers one or more consecutive Plan views. A recipe becomes
durable only after all of its data and journal rows have been written and both
files have been `fsync`ed, followed by atomic receipt replacement. Recovery:

1. validates the receipt against the exact Plan, complete source inventory,
   compiler contract, recipe order, and source descriptors;
2. re-hashes the acknowledged pack and journal prefixes;
3. truncates bytes and rows beyond the acknowledged prefix;
4. never recompiles an acknowledged recipe;
5. renames `resident.pack.partial` to `resident.pack` and fsyncs the directory;
6. publishes `index.json` atomically only after final data exists;
7. runs `verify_resident_package` over the complete pack and every view before
   deleting recovery metadata.

Every persistent payload, padding, journal, receipt, and index write requires a
full-length write. A short write fails immediately; the durable receipt remains
the recovery boundary, so retry truncates any unacknowledged tail or republishes
the index from finalized data without reopening checkpoint shards.

If final data exists after a crash but the index does not, recovery constructs
the index from the durable journal without opening source shards. If both final
data and index exist, idempotent invocation independently verifies them before
cleaning a stale receipt or journal.

Synthetic tests inject interruption or corruption at receipt, journal, data,
data-publication, index-publication, and verification windows. They also cover
stale contracts, orphan-tail truncation, exact Plan order, source-inventory
membership, idempotence, and source-free recovery after final data.

## Source provenance

The frozen Resident Package v1 schema stores both the complete `sources` list and
its `source_set_sha256` per view. Build derives both from the sorted set of
actual retained-read identities:

```text
(tensor name, shard, offset, length, content SHA-256)
```

The Resident index's `build_contract_sha256` binds the complete portable
inspection (all identity, topology, quantization, aggregate, router-hash,
category, Expert, shard, and tensor-record evidence, excluding only the local
source-root path), Adapter transform contract, and ordered recipe descriptors.
Thus neither a durable prefix nor an already published package can be reused
under a different tensor inventory or transform. Verification independently
checks each expanded source identity, canonical ordering, range arithmetic,
and the source-set digest. Build recovery additionally reconciles static source
descriptors with the exact recipe bound by `build_contract_sha256`, and requires
every view emitted by a multi-view recipe to carry identical provenance.

The per-source content hashes record the bytes actually consumed; they are not
a pre-Build whole-checkpoint content commitment. Crash recovery therefore
assumes the acquisition gate has verified an immutable snapshot for the entire
Build. The final Model Package later authenticates this Resident index by its
own digest. Supporting same-length checkpoint mutation during a partial Build
would require either binding the acquisition receipt into the Build contract or
re-reading durable sources, and is deliberately outside this no-recompile,
source-free-final-recovery contract.

## Current FP8 Adapter coverage

The Adapter derives all recipes from `config.json`, the complete tensor
inventory, and Plan operands. It accepts the GLM MoE-DSA E4M3 block-FP8
serialization family with 128x128 source scales and rejects missing, duplicate,
unknown, or unconsumed main-graph tensors. Layer modes, topology, vocabulary,
hidden/rank/head/intermediate dimensions, source scale grids, output shapes,
element strides, and byte counts must all reconcile across config, inspection,
source inventory, and Plan before a recipe is accepted. This is an Adapter
family check; it does not encode the official checkpoint's 78 layers, 256
Experts, or concrete widths as Runtime constants.

| Transform family | Current behavior | Evidence level |
|---|---|---|
| BF16/F32 identity | implemented | synthetic byte exact |
| BF16 parameter to FP32 | implemented as exact BF16-bit expansion | synthetic byte exact |
| FP8 matrix/axis-0 stack to DeepGEMM E4M3 + packed UE8M0 | implemented for complete 128x128 source blocks and for a final output partition aligned to 64 rows via the pinned zero-pad/requantize/crop rule | synthetic byte exact; routed-Expert and layer-0 `q_b` Resident recipes have official byte Oracles |
| fused QKV with partial output block | implemented as one atomic weight/scale recipe; only the last source partition may be partial, every preceding partition must be 128-row aligned, and both the partial partition and merged output must be 64-row aligned | synthetic literal byte exact; official layer-0 two-view byte Oracle pass |
| FP8 indexer `wk` dequantize + BF16 stack | implemented as FP8 E4M3FN decode, FP32 128x128 block-scale multiplication, BF16 round-to-nearest-even, then row stack with the BF16 projection | synthetic literal/RNE fixtures; official layer-0 byte Oracle pass |
| MLA `W_UK_T` / `W_UV` derivation | finalizes source FP8 into the pinned DeepGEMM E4M3/UE8M0 values, dequantizes in FP32, rounds BF16 RNE, splits `[QK-noPE \| V]` per head, and emits both Plan-contiguous factors | synthetic literal byte exact; both official layer-0 byte Oracles pass |

No transform family is promoted from a descriptor-only match: each implemented
family has deterministic fixture coverage, and every model-specific transform
has at least one bounded official Oracle. Complete-package construction and
verification remain a separate gate.

### Fused QKV final-partial contract

The frozen official layer-load evidence gives this exact source-to-native
shape transition:

```text
q_a weight / FP32 scale:  [2048, 6144] / [16, 48]
kv_a weight / FP32 scale:  [576, 6144] /  [5, 48]
loaded FP8 / FP32 scale:   [2624, 6144] / [21, 48]
final FP8 / packed UE8M0: [2624, 6144] / [2624, 12]
final scale strides: [1, 2624]
```

The output is split as Q `[2048]`, compressed KV `[512]`, and RoPE key `[64]`.
The pinned native finalizer operates on the merged 2,624-row matrix: it pads the
trailing output block to 2,688 rows, dequantizes with the source FP32 block
scales, derives the power-of-two UE8M0 grid from the padded blocks, requantizes
E4M3, then crops the weight back to 2,624 logical rows while retaining the
ceil-sized scale grid. The Adapter performs the equivalent operation
independently on the final 576-row partition, concatenates Q before KV, expands
the combined grid to 2,624 logical rows, and packs four UE8M0 bytes into each
little-endian I32 in MN-major physical order. The two operations are equivalent
because every partition before the final one ends on a 128-row block boundary.

Metadata is rejected before source shards are opened unless K is 128 aligned,
all non-final output partitions are 128 aligned, the final partial partition is
64 aligned, the merged N is 64 aligned, every source scale grid is exactly the
ceil-divided 128x128 grid, and the Plan requests the final FP8 and I32 views with
the pinned shapes and element strides. The two output views share the same
canonical four-tensor source list and `source_set_sha256`.

The local non-128 fixture uses `[128, 512] + [192, 512] -> [320, 512]` and
checks the final E4M3 bytes and packed UE8M0 I32 bytes against independent
literals. Negative fixtures cover a partial non-final partition, a final
partition not aligned to 64, a wrong source scale grid, and a non-native Plan
scale stride. These fixtures establish the compiler rule, not equality with
the official checkpoint; that requires the bounded native Oracle below.

## Bounded official Oracle

`verify_resident_operand_oracle.py` is intended to run only in the pinned
reference image on a DGX Spark. It derives the full Adapter recipe inventory,
compiles one requested supported recipe, independently loads and finalizes one
official upstream decoder layer, extracts physical tensor storage including
element strides, and requires byte equality.

The first bounded run completed against official `zai-org/GLM-5.3` at revision
`187fb9fff6319062325ff825627ef6db084d9bc6`. The immutable result is
[the layer-0 q_b Resident Oracle](../../reports/glm53-753b-resident-layer0-qb-oracle.json).
Requesting the weight checked the complete two-view atomic recipe against the
pinned native vLLM finalizer:

| View | Final shape | Element strides | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `resident.layer.0.q_b.weight` | `[16384, 2048]` | `[2048, 1]` | 33,554,432 | `9a8dd99233621cf016d54ecb339ea6d71607aff60549062358df4c55ec471552` |
| `resident.layer.0.q_b.inverse_scale` | `[16384, 4]` | `[1, 16384]` | 262,144 | `a5fc2623087496918d822820b0a75e4db3b82b1fe9c60581aec4c065c09b7954` |

Both operands were byte-exact. The run took 9.732997 seconds. Peak CUDA
allocated memory was 2,389,444,608 bytes, peak CUDA reserved memory was
4,018,143,232 bytes, and process RSS was 1,784,774,656 bytes. The largest
measurement remained below the explicit 96 GiB (103,079,215,104-byte) gate.
The source-set SHA-256 was
`134bb8ecbfc4c0c97aa5e6f934bc880c54178192a325c003719ae89c6f6c506d`.

The reproducer is:

```bash
PYTHONPATH=src:runtime/experiments/glm_moe_dsa \
python runtime/experiments/glm_moe_dsa/verify_resident_operand_oracle.py \
  --model /path/to/immutable/snapshot \
  --plan /path/to/plan.json \
  --view resident.layer.0.q_b.weight \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 CONFIG_SHA256 \
  --expected-index-sha256 INDEX_SHA256 \
  --expected-layout-sha256 LAYOUT_SHA256 \
  --container-image PINNED_IMAGE_NAME \
  --container-image-id sha256:PINNED_IMAGE_ID \
  --output /path/to/path-free-report.json
```

The same bounded run has now closed the official final-partial fused-QKV recipe.
Its immutable report is [the layer-0 qkv_a Resident Oracle](../../reports/glm53-753b-resident-layer0-qkv-a-oracle.json):

| View | Final shape | Element strides | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `resident.layer.0.qkv_a.weight` | `[2624, 6144]` | `[6144, 1]` | 16,121,856 | `4d8cdf283cf93848783dd602f94579766534a789a450162b5af3cc46364a6678` |
| `resident.layer.0.qkv_a.inverse_scale` | `[2624, 12]` | `[1, 2624]` | 125,952 | `2122cc281e2f28386a885f5b90ec8f193c3dab185f58a721b3c791b96a2cd733` |

Both views were byte-exact. The run took 8.868298 seconds, peaked at
2,389,444,608 allocated CUDA bytes and 4,018,143,232 reserved CUDA bytes, and
used 1,707,663,360 bytes of process RSS, below the 96 GiB gate. The reproducer
is:

```bash
PYTHONPATH=src:runtime/experiments/glm_moe_dsa \
python runtime/experiments/glm_moe_dsa/verify_resident_operand_oracle.py \
  --model /path/to/immutable/snapshot \
  --plan /path/to/plan.json \
  --view resident.layer.0.qkv_a.weight \
  --model-id zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-index-sha256 e0fe7f28c1f853d4824e4d796374e3dacf1fe470988773952c79b063768134bf \
  --expected-layout-sha256 395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb \
  --container-image ghcr.io/miaai-lab/glm-5.3-flash-2x-dgx-sparks:exl3 \
  --container-image-id sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa \
  --memory-ceiling-bytes 103079215104 \
  --output reports/glm53-753b-resident-layer0-qkv-a-oracle.json
```

The Oracle resolves the requested weight to its two-view recipe and compares
both atomic views with the pinned native parameters. Its source list uses the
same canonical ordering as the Resident Package.

The indexer transform is now independently closed by
[the layer-0 indexer `wk` Oracle](../../reports/glm53-753b-resident-layer0-indexer-wk-oracle.json).
The Adapter consumed official FP8 `wk`, its FP32 block scales, and the BF16
projection, then emitted the final contiguous BF16 `[160, 6144]` native operand.
All 1,966,080 bytes matched `indexer.wk_weights_proj.weight`; its SHA-256 is
`2f1e6275d0af2116e3ed86cea928949a7993144a277f42c03856dce98598899b`.
The run took 9.10963 seconds, peaked at 2,389,444,608 allocated CUDA bytes and
4,018,143,232 reserved CUDA bytes, and used 1,689,104,384 bytes of process RSS.
The report pins the official Target hashes, SM121, reference image ID, vLLM
revision, Plan hash, three source tensors, and Oracle runner hash.

The two MLA factors are independently closed by
[the layer-0 `W_UK_T` Oracle](../../reports/glm53-753b-resident-layer0-w-uk-t-oracle.json)
and [the layer-0 `W_UV` Oracle](../../reports/glm53-753b-resident-layer0-w-uv-oracle.json).
The Adapter consumes the same official `kv_b_proj` FP8 weight and FP32 scales,
matches pinned DeepGEMM finalization, and publishes Plan-contiguous BF16 views:

| View | Final shape | Element strides | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| `resident.layer.0.w_uk_t` | `[64,192,512]` | `[98304,512,1]` | 12,582,912 | `598b6100a066b526a95a048d936fb60f03ff1ba1e7e5c11ff80e36795f6882b0` |
| `resident.layer.0.w_uv` | `[64,512,256]` | `[131072,256,1]` | 16,777,216 | `c51fc018bc1ae865f64f1f3947364595ed53b759914e6bfc04057b33ed250497` |

Both comparisons are byte-exact. Main Review also froze the actual upstream
non-contiguous views before materialization: `W_UK_T` has strides
`[448,1,28672]` and storage offset `0`; `W_UV` has strides
`[448,28672,1]` and storage offset `192`. This matters because the pinned
DeepGEMM dequantizer produces a transposed-contiguous matrix; deriving these
strides from checkpoint row-major storage would be wrong. Runs took 9.116976
and 9.179363 seconds, respectively, and both peaked at 4,018,143,232 CUDA
reserved bytes, below the 96 GiB gate.

All currently declared Resident transform families now have bounded official
evidence. The complete Resident Core has not been built or independently
verified, so M4 remains open.

## Local verification

```bash
PYTHONPATH=src:tests uv run --with numpy \
  python -m unittest tests/test_resident_build.py -v

uv run --with ruff ruff check \
  src/mirage/resident_build.py \
  src/mirage/adapters/glm_moe_dsa_resident.py \
  tests/test_resident_build.py \
  runtime/experiments/glm_moe_dsa/verify_resident_operand_oracle.py
```

Passing these local commands proves the bounded Build/recovery behavior. The
five DGX reports additionally prove official Resident operand equality for
layer-0 `q_b`, fused `qkv_a`, indexer `wk`, `W_UK_T`, and `W_UV`. This evidence
does not prove complete Resident construction, full Plugin coverage, or model
execution.
