# Model inspection

Model inspection is the gate before route collection. A pair is not useful
merely because one directory is smaller than the other: the topology must be
compatible, the physical Expert representation must actually differ, and the
Router relationship must be known.

## What is read

`inspect-model` reads:

- `config.json`;
- `model.safetensors.index.json`;
- every safetensors header;
- Router tensor bytes when Router hashing is enabled.

It does not read routed Expert tensor contents and does not allocate CUDA
memory. Expert resident size is the sum of all indexed tensors belonging to one
`(layer_id, expert_id)` coordinate, including quantization metadata.

Add `--include-tensors` when an Offline Build needs an auditable input. The
result then contains every checked tensor's shard, absolute byte offset, byte
length, dtype, shape, category, and Expert coordinate. This can be large for a
full MoE checkpoint, so it is opt-in.

The tensor classifier recognizes exact `gate` / `router` parameters separately
from Expert `gate_proj` weights. Shared Experts are also kept separate from
routed Experts.

`layout_sha256` fingerprints config, index, shard sizes, tensor names, dtypes,
shapes, and storage lengths. It is a layout fingerprint, not a full model
content hash. `router_content_sha256` includes the actual bytes of all matched
Router tensors.

## Hugging Face adapter

`inspect-hf-model` creates a temporary sparse metadata mirror. It downloads
JSON metadata, shard headers, and the exact Router ranges, runs the same local
inspection implementation, then removes the mirror. The apparent sparse-file
size can equal the complete model, but only headers and Router ranges consume
disk or network bytes.

The CLI caches every full metadata response and byte range atomically under
`~/.cache/mirage/hf-inspection`. Interrupted runs resume from completed ranges;
use `--cache-dir` to place or isolate the cache elsewhere.

`freeze-hf-snapshot` is the companion acquisition gate. It freezes the complete
remote sibling list with Git blob or LFS object identities and hashes the model's
license/config/tokenizer/index metadata without downloading weight payloads. A
later local acquisition must match this receipt before Build is allowed.

```bash
mirage freeze-hf-snapshot \
  --repo zai-org/GLM-5.3 \
  --revision 187fb9fff6319062325ff825627ef6db084d9bc6 \
  --hf-endpoint https://hf-mirror.com \
  --output reports/glm53-753b-fp8-snapshot.json
```

After acquisition, close the loop with `verify-hf-snapshot`. `metadata` mode is
only download triage; `all` streams every file and is required before Build.
Hugging Face cache snapshots normally contain symlinks into a sibling `blobs`
directory, which must be named explicitly rather than trusted implicitly:

```bash
mirage verify-hf-snapshot \
  --root /cache/models--owner--model/snapshots/REVISION \
  --receipt reports/model-snapshot.json \
  --allow-content-root /cache/models--owner--model/blobs \
  --hash-mode all \
  --output /local/path/acquisition-verification.json
```

The verification output is path-free. Keep filesystem paths, device/inode facts,
and download logs in machine-local Binding evidence rather than public reports.

`--hf-endpoint` may select a Hugging Face-compatible mirror for transport. The
endpoint is deliberately absent from model identity: reports continue to identify
the official repository and immutable revision, while the URL remains a local
acquisition choice.

Tensors whose layer index is greater than or equal to `num_hidden_layers` are
reported as auxiliary. This keeps appended MTP/draft layers out of the main
Router hash and main routed-Expert capacity.

Always pass an immutable commit revision. Branch names such as `main` are
accepted by Hugging Face but do not produce a reproducible experiment.

The adapter supports public repositories only in V0. It deliberately aborts if
the server answers a Range request with a full-file response.
