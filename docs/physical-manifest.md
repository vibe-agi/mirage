# Physical Manifest and owner packs

The Physical Manifest binds logical Experts to exact safetensors byte ranges
and one owner. It is the seam between offline model inspection and the future
materializer.

Generate it from a local model or a pinned Hugging Face revision:

```bash
mirage build-physical-manifest \
  --hf-repo zai-org/GLM-5.3-Flash \
  --revision 03eb5366286afd40d2221b1d9c63a6dd1ba4832e \
  --owners node-a,node-b \
  --output reports/physical-manifest.json
```

The builder validates:

- model/revision/layout identity against the ownership plan;
- every tensor range against its shard size;
- absence of overlapping tensor ranges;
- exactly one owner for every main Expert;
- equality of tensor, inspection, ownership, and coalesced-range byte totals.

## GLM-5.3-Flash result

The pinned official Target contains:

- 304,480,124,928 bytes of main routed Experts;
- 16,353,247,480 bytes of main always-resident parameters;
- 7,493,399,168 bytes of auxiliary MTP parameters;
- 72,576 main Expert tensors grouped into 12,096 Expert blocks;
- 2,697 exact contiguous materialization ranges across 59 data-bearing shards.

No checkpoint shard is exclusive to one owner: copying complete shards to both
nodes would retain almost the entire model. Exact byte extraction is required.

## Source Owner Pack

After the complete source checkpoint is present locally, build one pack per
owner:

```bash
mirage pack-owner \
  --model /path/to/complete/target-snapshot \
  --owners node-a,node-b \
  --owner node-a \
  --alignment 4096 \
  --checkpoint-ranges 8 \
  --output-dir /path/to/node-a-pack
```

The writer reads coalesced source ranges in order and emits:

```text
node-a-pack/
├── experts.pack
└── index.json
```

`index.json` relocates every tensor to a pack offset and records shape, dtype,
Expert coordinate, byte accounting, alignment padding, layout identity, and a
streaming SHA-256 of the complete pack. The pack is first written as
`experts.pack.partial`, checkpointed, fsynced, and atomically renamed.

Each durable checkpoint updates `receipt.json` atomically. The receipt binds the
model revision, layout, owner, alignment, and complete range-list hash. A retry
validates the receipt, truncates an unconfirmed tail, rebuilds the streaming
SHA-256 from the durable prefix, and resumes at the next range. Orphaned,
mismatched, final, or index-partial output is never overwritten automatically.

For development and I/O measurements, a pinned Physical Manifest can build a
strict subset without re-inspecting or requiring unrelated shards:

```bash
mirage pack-owner-manifest \
  --manifest reports/glm53-target-physical-manifest.json \
  --source-root /path/to/pinned/hf/snapshot \
  --owner node-a \
  --layers 3 \
  --expert-ids 0-15 \
  --output-dir /path/to/layer3-experts0-15
```

The subset is explicit in the resulting tensor index. It is a development input,
not a claim that the complete owner package was built.

This output deliberately preserves each safetensors payload's source dtype, shape,
and byte order. Alignment and relocation make it a better Block Store input, but
they do **not** make it CUDA-ready. In particular, `pack-owner` does not fuse,
transpose, interleave, quantize/dequantize, or pack scales for a particular kernel.

The next Offline Build stage consumes Source Owner Packs and emits a
kernel-native **Execution Package**. Its contract is defined in
[ADR-0002](adr/0002-separate-source-packs-from-execution-packages.md). Storage
bytes reported in this document must not be used as Arena-capacity estimates until
that compiler has fixed the execution dtype and layout.

## Activate a local binding

Before a Runtime uses a pack, verify its portable content digest and write a
machine-local receipt:

```bash
mirage bind-owner-pack \
  --pack-dir /path/to/node-a-pack \
  --owner node-a \
  --receipt /path/to/local-bindings/node-a.json
```

The receipt records the index/content identity separately from local
device/inode/size/timestamps. `PackedBlockStore` opens `experts.pack` once and keeps
that descriptor for its lifetime; all subsequent tensor loads use positional reads.
Moving or atomically replacing the pathname cannot redirect an active Runtime to a
different file. Reactivation always resolves and verifies the current file again.

After binding, compare readers against the exact same logical Experts:

```bash
mirage benchmark-pack-io \
  --pack-dir /path/to/layer3-experts0-15 \
  --owner node-a \
  --binding-receipt /path/to/local-bindings/node-a.json \
  --reader direct \
  --cache-control fadvise-dontneed \
  --rounds 3 \
  --output reports/io-direct.json
```

The first pass is not labelled cold unless cache state was controlled externally.
Direct I/O reports its aligned submitted bytes separately from useful bytes, making
small-read amplification visible rather than hiding it in throughput.
