# Offline native RoPE table

This is a table capture/verification tool, not a layer or operator numerical
receipt. It loads no checkpoint tensors and runs no model forward. CUDA capture
must be scheduled by the GPU owner; the host tests do not execute Torch/vLLM.

## Artifact and API

An immutable output directory contains exactly:

- `cos_sin_cache.bf16.bin`: little-endian BF16 `[max_positions, 64]`, element
  strides `[64, 1]`; 16,384 bytes at the default 128 positions.
- `receipt.json`: UTF-8 JSON, schema version 1, kind
  `glm-moe-dsa-rope-table`, profile `glm53-sm121-bf16-default-rope-v1`.

The two public Python functions in `rope_table.py` return `(payload_bytes,
receipt_dict)`:

```python
capture_rope_table(config_path, output_dir, *, max_positions=128)
validate_rope_table(
    root, *, expected_receipt_sha256, expected_config_sha256, max_positions
)
```

`validate` is stdlib-only. The expected receipt SHA must come from the caller's
trusted build contract, not a claim inside the artifact. It is the hash of the
**raw receipt file bytes**, including whitespace/newline, not canonical JSON.
It returns the verified payload, so consumers need not reopen an unchecked file.

The closed receipt schema is defined by the constants and validation in
`rope_table.py`; `test_rope_table.py::fixture` is a complete host-only format
example, explicitly not native numerical evidence. Every object rejects unknown
or missing keys, and scalar types must match (for example, `true` is not integer
`1`, and `8000000.0` is not integer `8000000`). Its root fields are:

| Field | Bound information |
| --- | --- |
| `schema_version`, `kind`, `profile` | Exact version and numerical/physical profile |
| `target` | Official model ID, model revision, raw config SHA |
| `generation` | Complete RoPE call/default-device/default-dtype parameters, norm/head/interleave semantics, full table layout/hash, prefix extent, observed main/indexer cache identity and FlashInfer flags |
| `reference` | Pinned vLLM revision, five exact installed source-file hashes, capture-tool and file-I/O-helper source hashes |
| `environment` | Exact Torch/vLLM/CUDA build versions and GB10 capability; recorded Torch git revision, CUDA driver version, Torch build configuration plus its hash |
| `tensor` | View ID `resident.rope.cos_sin_cache`, fixed filename, BF16 dtype, shape/strides/byte count and payload SHA |

The verifier enforces official config SHA
`3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69`,
model revision `187fb9fff6319062325ff825627ef6db084d9bc6`, vLLM revision
`487ecf187d3dfe74d2cf6119a92881dba403c219`, all source pins, and the requested
prefix length. It rejects non-regular files, symlinks (including ancestors),
hard-linked files, traversal, duplicate JSON keys, nonfinite JSON numbers,
incomplete directories, extra files, oversized/truncated data and hash mismatch.

## Native generation semantics

The implementation calls the installed, source-hash-checked vLLM `get_rope`
exactly as pinned `vllm/models/deepseek_v32/attention.py:317-330` does for main
attention and the indexer. It does not reimplement the table formula.

- Official head/rotary dimension is 64, `rope_theta=8000000`, `rope_type=default`,
  `max_position_embeddings=1048576`; both interleave flags are true and both
  `is_neox_style` arguments are false. Main RMS epsilon is `1e-5`; indexer LN
  epsilon is the pinned native `1e-6` (not a config override).
- Generation runs under CUDA default device `cuda:0` and BF16 default dtype;
  `dtype` is omitted in both calls. The minimal `VllmConfig` only supplies the
  CustomOp construction context; compilation and CUDA graphs are explicitly
  `NONE`. No RoPE forward or Torch compilation is requested.
- Pinned `base.py:80-102` constructs frequencies and cos/sin with FP32 Torch
  operations **on CUDA**. `base.py:58-62` then rounds the concatenated table to
  BF16 because `use_flashinfer` is false. FlashInfer's alternate FP32-cache path
  is not accepted. A CPU-generated table moved to CUDA is not this reference.
- The full official `[1048576, 64]` table is generated first. Capture verifies
  both calls return the same object/cache, actual CUDA/BF16 dtype/device and
  contiguous strides. It independently copies the full table and selected
  prefix as raw byte views and compares the prefix bytes. Only the prefix is
  saved; the full table SHA is retained in the receipt.
- The full BF16 table occupies 128 MiB; official FP32 intermediate tensors add
  several hundred MiB of transient GPU memory. This is not weight materialization.
  Prefix requests must be integer values in `[1, 1048576]`.

Capture requires a fresh process with an empty native RoPE object cache. This
prevents an earlier cached constructor result from standing in for generation.
It also means two calls in one Python process are not a repeatability test.

## CLI and byte Oracle handoff

Run in the pinned CUDA reference environment, from the repo root. Pass an actual
regular config file: if an HF snapshot entry is a symlink, explicitly select its
resolved regular blob path. The output parent must already exist, and the output
directory must not exist. No downloads or dependency installation are performed.

```sh
python3 -B runtime/experiments/glm_moe_dsa/rope_table/rope_table.py capture \
  --config /absolute/regular/config.json \
  --output-dir /absolute/existing-parent/rope-a --max-positions 128

python3 -B runtime/experiments/glm_moe_dsa/rope_table/rope_table.py validate \
  --artifact-dir /absolute/existing-parent/rope-a --max-positions 128 \
  --expected-config-sha256 3ac72612095574542f7fff847ada8e59d9199dd8af44bdf625d7e02615572e69 \
  --expected-receipt-sha256 RECEIPT_SHA_FROM_TRUSTED_CAPTURE_HANDOFF
```

The final CLI JSON reports status `captured` or `verified`, receipt/payload SHA,
shape and profile; neither status means a numerical comparison passed.

For the independent byte-repeat gate, the GPU owner runs capture again in a
**second fresh process** into `rope-b`, then compares both payload files and both
`generation.source_table_sha256` values. Record that comparison separately.
The same-capture full/prefix equality check is not independent repeat evidence.
Neither table receipt proves fused norm/RoPE, cache writes, attention or a layer.

Publication reuses `bridge_fixture/freezer.py` durable file writes, fsync and
strict file reads. A sibling advisory lock serializes cooperating captures; a
private staging directory is validated before its atomic rename. Failures before
publication remove only recognized private staging files, never an existing
output. A sibling lock file may remain. Use a trusted, exclusively managed parent
directory; no claim is made against an adversary concurrently replacing ancestors.

## Adapter integration and host checks

The core Adapter must not import this experiments module. Its existing
source-free recipe should read the same strict format using core file helpers,
bind config SHA, profile/generator identity, prefix extent, raw receipt SHA and
payload SHA in its existing build contract, and emit the bytes as the explicit
shared Resident view. Empty recipe sources are genuine derived provenance, not
invented checkpoint tensor names. No runtime table generation/repack or public
ABI is added here.

```sh
python3 -B -m unittest discover \
  -s runtime/experiments/glm_moe_dsa/rope_table -p 'test_*.py' -v
```

These tests cover host file/schema/CLI behavior only. Real CUDA generation,
independent full-table/prefix repeatability, and downstream fused-kernel byte
comparisons remain separately scheduled gates.
