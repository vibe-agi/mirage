# Expert Ownership

The Flash command and numerical split below are **historical ownership-pilot
examples**, not the formal Target or current acceptance gate. The current
authority is [official GLM-5.3 753B](plans/glm53-753b-exact-mode.md): pinned FP8
revision `187fb9fff6319062325ff825627ef6db084d9bc6`, 19,200 Experts and a 96 GiB
execution gate. Dual-node transport remains downstream of native single-layer
and model correctness; no current two-node execution is claimed here.

`mirage plan-ownership` assigns every main routed Expert to exactly one owner.
The default policy partitions Expert IDs into contiguous byte-balanced ranges
inside every layer. This gives each node predictable per-layer responsibility and
preserves checkpoint locality.

For a local model:

```bash
mirage plan-ownership \
  --model /path/to/target \
  --owners node-a,node-b \
  --ownership-policy contiguous \
  --output reports/ownership.json
```

For a pinned public Hugging Face model, only cached headers are required:

```bash
mirage plan-ownership \
  --hf-repo zai-org/GLM-5.3-Flash \
  --revision 03eb5366286afd40d2221b1d9c63a6dd1ba4832e \
  --owners node-a,node-b \
  --ownership-policy contiguous \
  --output reports/ownership.json
```

The selected GLM Target produces an exact split:

- 6,048 main Experts per node;
- 152,240,062,464 bytes (141.785 GiB) of on-disk Expert representation per
  node;
- Expert IDs 0–143 on the first owner and 144–287 on the second owner in each
  of 42 MoE layers.

These numbers are ownership, not residency. 141.785 GiB does not fit in one
Spark's 121 GiB usable memory together with Runtime state. Mirage must retain
only a bounded active working set; prediction may warm that set but is not
required. A remote Expert executes at its owner and returns its activation result
over the transport seam.

The Physical Manifest records every tensor's shard, offset, length, dtype, and
owner. It determines which exact source ranges feed each Source Owner Pack; the
later Execution Package compiler will add transformed-block and package checksums.

An optional `--ownership-policy striped` greedily assigns each next Expert to the
owner with the fewest bytes, breaking contiguous-ID correlation while preserving
per-layer byte balance. It is not the default: on the single-node layer-3
acceptance route, changing the observed owner split from 6/2 to 3/5 did not improve
cold I/O. A future dual-node route-profiled policy needs held-out route evidence,
not one prompt's Top-8.
