# Official GLM-5.3 layer-3 Bridge fixture

This is an **Offline Build / acceptance** tool, never an online Runtime path.
It captures `zai-org/GLM-5.3` **753B FP8** at revision
`187fb9fff6319062325ff825627ef6db084d9bc6`. It does not load GLM-5.3-Flash,
build a complete Resident Core, or establish complete Target execution in Mirage.

The pinned reference image ID is
`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`.
Its historical `glm-5.3-flash-2x-dgx-sparks:exl3` tag identifies the toolchain,
not the Target checkpoint. Only Main/operator may schedule the GPU run.

## Acceptance seam

`capture_official.py` advances token 42, position 0, through official layers
0–2 and then layer 3. The MLP pre-hook observes the real layer-3 FFN input
**after attention and post-attention normalization**, not an embedding or a
synthetic hidden state. Each prefix layer must match the immutable official
hidden/residual/top-k hashes. Layer 3 must reproduce the already-frozen hidden
hash `255a897dcad6e1f593949354f30066e05993e2d274a88a641a00a834825f3716`
and residual hash, and the route must be:

```text
[250, 82, 183, 102, 248, 160, 140, 211]
```

Each capture is a fresh streamed prefix with fresh carry/cache state. Only one
decoder layer is held between loads; the `LoadedLayer` reference is explicitly
released before loading the next. The runner checks CUDA allocated/reserved
peaks and sampled process RSS against 96 GiB after each layer. This is a
fail-closed observed-memory gate, not an OS-enforced process memory limit.

The Mirage Adapter independently compiles only four atomic Resident recipes
(six operands, 41,190,400 final bytes). It consumes retained source tensor reads;
no routed Expert payload or complete Resident package is built here. During
**each** upstream pass, the runner independently loads/finalizes the official
layer and snapshots all six native parameters' physical storage. The freezer
requires exact dtype, shape, strides, and byte equality against the Adapter
payloads. The Adapter never supplies the native expected values. Both passes
must also yield bitwise-identical activations, finite values, correct routing
weights, and the BF16 `shared + routed` final output.

Before capture, the runner strictly validates the supplied Model Plan and
hashes its actual raw bytes. It never hardcodes a Plan hash. Main must freeze
the corrected Plan (including shared workspace and physical KV contracts)
before the GPU invocation. Existing historical reports must not be edited.

## Main/operator preparation

- Run from the repository root inside the **already approved, immutable image**
  on an SM121 GB10. This CLI does not start a container or select a different image.
- Mount the verified official checkpoint snapshot read-only. Config, index, and
  complete inventory hashes are checked, but do not independently authenticate
  every checkpoint tensor byte; the prior acquisition gate and immutable mount
  remain prerequisites.
- Mount Main's frozen Plan, this code, and
  `reports/glm53-753b-vllm-reference-image.json` read-only. The latter's immutable
  SHA-256 is `112390f952f2aad1832aa58ad633488812feeafa840cc745424b4ec398c68851`.
  The runner reuses `bind_reference_image.build_binding` to re-hash all 35 bound
  Python sources and six native artifacts, including the three pre-reviewed
  source allowances. It additionally verifies the three wrapped MoE source
  files against the pinned vLLM revision and checks runtime versions.
- Choose a new output leaf beneath a writable, operator-controlled local
  directory with sufficient space. Output, lock, staging, receipt, and payload
  symlinks are rejected. Cooperative writers are serialized with `flock`;
  hostile concurrent changes to the parent directory are outside this contract.
- Set `BRIDGE_MODEL_ROOT`, `BRIDGE_PLAN_PATH`, and `BRIDGE_OUTPUT_DIR` to those
  mounted paths. Do not put the output inside the checkpoint or historical reports.

The single capture command is:

```bash
set -eu
: "${BRIDGE_MODEL_ROOT:?set the verified official 753B snapshot path}"
: "${BRIDGE_PLAN_PATH:?wait for Main to freeze the corrected Plan}"
: "${BRIDGE_OUTPUT_DIR:?set a new fixture output leaf}"
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python3 -B runtime/experiments/glm_moe_dsa/bridge_fixture/capture_official.py \
  --model "$BRIDGE_MODEL_ROOT" \
  --plan "$BRIDGE_PLAN_PATH" \
  --image-binding reports/glm53-753b-vllm-reference-image.json \
  --output-dir "$BRIDGE_OUTPUT_DIR" \
  --memory-ceiling-bytes 103079215104
```

On success, retain the printed `receipt_sha256` externally as the complete
fixture's content address. It is the SHA-256 of UTF-8 canonical JSON
(`sort_keys=True`, separators `(',', ':')`, `allow_nan=False`), not the hash of
the indented receipt file. It binds Target, actual Plan hash, code provenance,
all activation hashes, native Oracle result, and all Resident/source hashes.

## Published files and consumers

`receipt.json` contains `artifacts` and `resident_views` mappings. Each `file`
is relative to the published root; each descriptor includes exact `bytes` and
`sha256`. Native consumers must authenticate the receipt and payloads before
their first device writes. They must not open the Target or import upstream/Python
as part of online inference.

| Activation key | File | Dtype / shape | Bytes |
|---|---|---|---:|
| `ffn_input` | `ffn_input.bf16.bin` | BF16 `[1,6144]` | 12,288 |
| `router_logits` | `router_logits.fp32.bin` | FP32 `[1,256]` | 1,024 |
| `route_ids` | `route_ids.i32.bin` | I32 `[1,8]` | 32 |
| `route_weights` | `route_weights.fp32.bin` | FP32 `[1,8]` | 32 |
| `routed_output` | `routed_output.bf16.bin` | BF16 `[1,6144]` | 12,288 |
| `shared_output` | `shared_output.bf16.bin` | BF16 `[1,6144]` | 12,288 |
| `combined_output` | `combined_output.bf16.bin` | BF16 `[1,6144]` | 12,288 |

Each Resident file is named `<view_id>.<sha256>.bin`. The mapping keys below
are prefixed with `resident.layer.3.`. Payloads use little-endian physical
storage; packed inverse scales **must not be made row-contiguous**.

| Resident key suffix | Native role | Dtype / shape | Element strides | Bytes |
|---|---|---|---|---:|
| `router.weight` | Router Gate | BF16 `[256,6144]` | `[6144,1]` | 3,145,728 |
| `router.correction_bias` | correction bias | FP32 `[256]` | `[1]` | 1,024 |
| `shared.gate_up.weight` | `w13` | E4M3 `[4096,6144]` | `[6144,1]` | 25,165,824 |
| `shared.gate_up.inverse_scale` | `s13` | I32 `[4096,12]` | `[1,4096]` | 196,608 |
| `shared.down.weight` | `w2` | E4M3 `[6144,2048]` | `[2048,1]` | 12,582,912 |
| `shared.down.inverse_scale` | `s2` | I32 `[6144,4]` | `[1,6144]` | 98,304 |

Each Resident row also includes its transform ID and the exact canonical source
identities `(name, shard, offset, length, SHA-256)` with `source_set_sha256`.
Weight/scale outputs of each atomic recipe share identical provenance.

## Verification and recovery

Standalone verification needs only Python's standard library, not Torch,
vLLM, CUDA, the checkpoint, or the Plan:

```bash
set -eu
: "${BRIDGE_OUTPUT_DIR:?set the published fixture path}"
: "${BRIDGE_RECEIPT_SHA256:?set the externally retained canonical receipt hash}"
python3 -B runtime/experiments/glm_moe_dsa/bridge_fixture/capture_official.py \
  --verify-only --output-dir "$BRIDGE_OUTPUT_DIR" \
  --expected-receipt-sha256 "$BRIDGE_RECEIPT_SHA256"
```

Without an external expected hash, verification checks internal consistency,
not authenticity against coordinated receipt-and-payload rewriting.

The freezer writes/fsyncs every file in `.OUTPUT.partial`, atomically replaces
the receipt, verifies the complete staging directory, then renames the directory
and fsyncs its parent. A fully durable staging directory is promoted on retry
without recapture. A recognized incomplete staging directory is rebuilt;
unknown files, links, and stale complete requests fail closed and are preserved.
An existing complete fixture is immutable and must match the current request.
The capture CLI revalidates the current installation, Plan, and source operands
before reuse; use `--verify-only` for source-free, GPU-free verification.

## CPU gate

The explicit runner rejects **zero discovered tests** and exits nonzero for
import failures, failed assertions, or errors:

```bash
set -eu
PYTHONDONTWRITEBYTECODE=1 python3 -B \
  runtime/experiments/glm_moe_dsa/bridge_fixture/run_tests.py
uv tool run ruff check runtime/experiments/glm_moe_dsa/bridge_fixture
uv tool run ruff format --check runtime/experiments/glm_moe_dsa/bridge_fixture
```

CPU fixtures are synthetic and prove publication, rejection, and recovery
behavior only. Real six-operand Oracle, two-pass official capture, and native
Bridge numerical/lifecycle acceptance remain separate Main-scheduled GPU gates.
