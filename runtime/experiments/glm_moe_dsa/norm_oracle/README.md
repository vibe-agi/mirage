# Isolated official-weight native Norm Oracle

Offline P6 experiment, not a Runtime dependency. No GPU result is asserted by
this source change. Host tests use literal protocol fixtures, not an independent
RMSNorm implementation or official numerical evidence.

The capture uses official `zai-org/GLM-5.3` FP8 revision
`187fb9fff6319062325ff825627ef6db084d9bc6`, but reads only two BF16 embedding rows
(token IDs 42 and 43), layer-0 input/post-attention gamma, and the actual final
gamma. It does not load a decoder layer, attention, Experts, KV, or an LM head.
The two tokens are **isolated native-library inputs**, not two complete token
forwards. This proves neither a complete layer nor generation nor a 96 GiB UMA
budget. The additive cases deliberately use one official embedding as `hidden`
and the other as the residual; neither is claimed to be a real intermediate
attention/MLP output. Complete-layer numerical inputs remain a later gate.

## Frozen case and input contract

All raw files are little-endian BF16, contiguous, exactly 12,288 bytes. Only
these five files are inputs to the native harness; do not upload expected
outputs or expected residuals to its device buffers.

| File | Shape | Official source |
| --- | --- | --- |
| `embedding_token42.bf16.bin` | `[1,6144]` | `model.embed_tokens.weight[42:43]` |
| `embedding_token43.bf16.bin` | `[1,6144]` | `model.embed_tokens.weight[43:44]` |
| `input_gamma.bf16.bin` | `[6144]` | `model.layers.0.input_layernorm.weight` |
| `post_gamma.bf16.bin` | `[6144]` | `model.layers.0.post_attention_layernorm.weight` |
| `final_gamma.bf16.bin` | `[6144]` | `model.norm.weight` |

Each row below generates cases suffixed `_token42` and `_token43`. For token
42, input is embedding 42 and additive residual input is embedding 43; token
43 reverses those roles. This is a fixed bounded profile, not a general Norm
fixture format.

| Case prefix | Gamma | Actual pinned native call | Expected residual |
| --- | --- | --- | --- |
| `first_init` | input | `RMSNorm(hidden)`; no residual argument/add | Current input, replacing any old residual |
| `input_residual` | input | `fused_allreduce_rms_norm(hidden, residual, norm)` | Actual native returned residual |
| `post_attention` | post | Same TP=1 fused helper | Actual native returned residual |
| `final_norm` | final | Same TP=1 fused helper | Diagnostic only; no Plan writeback |

Every case freezes `<case>.output.bf16.bin` and `<case>.residual.bf16.bin`.
The first-initialization branch follows the pinned decoder convention of
returning the current input as residual while calling plain RMSNorm. It does
not obtain a fictitious residual output from a fused-add call. The native
harness should reuse one residual allocation for both initialization cases,
without re-uploading it before token 43, to test actual overwrite behavior.
For final Norm, the native harness must independently prove its two Plan
inputs remain unchanged; the Oracle's returned additive residual is not a
required Plan output.

## Capture, only when Main schedules the approved GPU run

Use the already approved immutable reference image
`sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa`
on GB10/SM121. This CLI neither selects/starts a container nor installs packages.
Mount these inputs read-only:

- The complete current repository: `src`, the experiment/helpers, backend
  comparison/hash helpers, and `reports/glm53-753b-vllm-reference-image.json`.
- The previously verified official snapshot. Config and index hashes are
  checked, but this small capture does not re-hash every checkpoint shard.
  Prior acquisition verification and an immutable mount are prerequisites.
- The pinned vLLM checkout, including `.git` and `csrc`, at revision
  `487ecf187d3dfe74d2cf6119a92881dba403c219`. The known local checkout is
  `/tmp/mirage-aot-upstream.cjUmmh/vllm`; use Main's approved remote copy.

The snapshot's remote absolute path is operator-owned, not invented here.
Neither a Bridge fixture nor a Model Plan is required. Do **not** add the
vLLM source checkout to `PYTHONPATH`: the installed, bound reference package
must execute. Make only the output parent writable, and choose a new leaf.

From the mounted repository root:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}" \
python3 -B runtime/experiments/glm_moe_dsa/norm_oracle/oracle.py capture \
  --model-root "$OFFICIAL_SNAPSHOT" \
  --vllm-source "$PINNED_VLLM_SOURCE" \
  --image-binding reports/glm53-753b-vllm-reference-image.json \
  --output /tmp/mirage-p6-review.D87Z3q/norm-oracle
```

The output parent must already exist. Existing output directories/files and
symlink leaves are rejected before importing the native reference. The runner
forces Hugging Face offline/no-telemetry flags, validates the existing image
binding (`112390f952f2aad1832aa58ad633488812feeafa840cc745424b4ec398c68851`),
checks all 13 selected **upstream** source files against the original pin, and
records the actually loaded `vllm/_C_stable_libtorch.abi3.so` path/hash. Python callable
body hashes are separate from source-file hashes. The CUDA kernel's entire
source-file hash and native-library hash bind its implementation; no individual
compiled-symbol hash is claimed.

The old image binding's three reviewed modifications do **not** include
`vllm/platforms/cuda.py`. The initial Norm capture correctly rejected that
previously uncovered installed-source difference before any Norm execution.
Read-only inspection of the fixed image found 11 of the 12 selected Python
files byte-identical to upstream. Only `cuda.py` differs:

- Upstream SHA-256 remains
  `3e8e250f07800c418d6ec88e5161938b44accd0c819fa15f70c5454b62ad7815`.
- The sole accepted installed SHA-256 is
  `654e62487ecc059feefe204897012622ec4ea85907775d37b9dde5fec47e3e7e`.
- The two edits restrict SM12x `index_kpool` page alignment to page size 64,
  and change `is_arch_support_pdl` from `major >= 9` to `major in (9, 10)`
  to avoid KDA state races. Neither changes this isolated TP=1 `vllm_c` Norm
  launch: no attention executes, its CUDA Norm entrypoints have no PDL flag,
  and the fused helper's TP=1 branch exits before the FlashInfer/PDL branch.

A scope-limited installed-source extension reuses `bind_reference_image.build_binding`
to re-hash all 12 Python files with precisely that one reviewed allowance.
The receipt separately records original upstream hashes, actual installed
hashes and the two-edit review; unknown hashes or widened scope are rejected.
`CudaPlatformBase.get_default_ir_op_priority` is unchanged: both its upstream
and actual installed function-body hashes must be
`e76566e9930f7123b9608ed1fef3d43b5c2dd91c55ba8cc7c82b7ef7cb25f3c2`.
The existing image binding, pinned checkout and image are not rewritten.
This extension qualifies only isolated BF16 M1 TP=1 Norm, **not** the effects
of those platform edits on a complete layer. Retry Main's rejected capture
using a fresh output leaf, for example `norm-oracle-image-bound`.

The fixed execution profile is BF16 `[1,6144]`, epsilon `1e-5`, TP=1,
contiguous 16-byte-aligned native inputs, `VLLM_BATCH_INVARIANT=false`, and
`ir_enable_torch_wrap=false`. Like the real worker, the capture installs the
resolved `kernel_config.ir_op_priority`, using its scoped context. The complete
priority object must be `{"rms_norm":["vllm_c","native"],
"fused_add_rms_norm":["vllm_c","native"]}`. A temporary observer records the
**actual** `IrOp.dispatch` call for each case, rejects any provider except
`vllm_c` before its implementation executes, and restores the original method
on success or exception. Exactly one dispatch is required per case. Merely
selecting a CUDA device or calling `RMSNorm.forward_native` is not provenance.
Earlier layer-streamed `native`-provider results are not this Oracle profile.

Two separately loaded sets of the five inputs and three native Norm modules
must produce bitwise-identical raw artifacts. The receipt binds all 21 raw
files, exact source tensor names/rows/shards, per-case provider/batch-invariance,
config/source/native identities, and capture/helper hashes. Its two measured
RSS/CUDA-peak samples are explicitly not an aggregate UMA/page-cache budget.

Files are fsynced before the receipt is atomically replaced and the output
directory and its parent are fsynced. Any subsequent failure withdraws this
run's receipt and retains raw evidence; choose a different leaf to retry.
The parent must be operator-controlled; hostile concurrent filesystem mutation
is outside this experiment's contract. Success prints `captured: true`, **not**
a native Plugin parity result. Preserve its external `oracle_sha256`: SHA-256
of canonical receipt JSON, not the indented file bytes.

## Host comparison and acceptance boundary

The candidate must supply eight output files and the six non-final residual
files under the names above. Extra final readonly-state diagnostics are allowed
but are not silently treated as additive residual outputs.

```sh
uv run --offline python -B runtime/experiments/glm_moe_dsa/norm_oracle/oracle.py compare \
  --oracle /path/to/norm-oracle --oracle-sha256 "$NORM_ORACLE_SHA256" \
  --candidate /path/to/native-norm-output
```

Comparison imports no Torch/vLLM. It authenticates the entire Oracle and uses
the existing shared-MLP BF16 comparator: finite outputs, cosine >= `0.9999`,
normalized RMSE <= `0.01`. All six state residuals additionally require
bit-exact equality. It reports actual/expected raw SHA-256, exact elements and
error metrics for all 14 compared artifacts. Malformed metadata, unsupported
provider/epsilon/profile, missing/hash-mismatched/non-finite Oracle data, unsafe
files and candidate extent errors fail closed. It writes no files.

This raw comparator does not execute the Plugin or authenticate the native
harness's execution receipt. Main must independently bind the native harness's
five uploaded-input hashes to the authenticated Oracle input descriptors,
verify final readonly-input diagnostics, and bind the 14 downloaded-output
hashes to this comparison. `execution_passed` or a successful capture is never
substituted for this numerical comparison. Full-layer inputs, representative
0/3/6 execution, continuous state, and full-model gates remain separate.

## Host regression commands

```sh
uv run --offline python -B -m unittest discover \
  -s runtime/experiments/glm_moe_dsa/norm_oracle -p 'test_*.py' -v
uv run --offline --with ruff ruff check runtime/experiments/glm_moe_dsa/norm_oracle
uv run --offline --with ruff ruff format --check runtime/experiments/glm_moe_dsa/norm_oracle
```
