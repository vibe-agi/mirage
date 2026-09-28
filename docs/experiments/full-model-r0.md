# Full-model Exact Mode R0 inventory

Status: accounting, native-operation closure, and independently repeated
single-token full-output capture complete; eight-prompt sequence closure pending  
Date: 2026-09-03  
Scope: base text generation, batch 1, at most 128 positions

This note freezes the first full-model acceptance fixture before Mirage adds a
complete-model package or new resident kernels. It is deliberately not a claim
that Mirage can run the model yet. The current implementation has already proved
checkpoint inspection, exact Router execution, one routed layer, Expert Faults,
and the generic Package Runtime. The upstream reference now executes all 45 layers
from one frozen token ID to logits under bounded memory; Mirage itself does not yet
execute that complete graph.

Machine-readable evidence:

- [R0 inventory](../../reports/full-model-r0-inventory.json)
- [public prompt token IDs](../../reports/full-model-r0-prompts.json)
- [source public prompts](../../examples/pilot-prompts.jsonl)
- [upstream graph audit](../research/glm53-full-model-graph.md)
- [layerwise reference feasibility](glm53-layerwise-reference.md)
- [independent full-model reference agreement](../../reports/glm53-full-model-reference-agreement.json)
- [native source and workspace probe](../../reports/glm53-native-reference-probe.json)
- [native operation contracts](../../reports/glm53-native-operation-contracts.json)
- [eight-prompt baseline agreement](../../reports/glm53-sequence-reference-agreement.json)
- [implementation and acceptance plan](../plans/full-model-exact-mode.md)

## Frozen Target

The Target is `zai-org/GLM-5.3-Flash` at revision
`03eb5366286afd40d2221b1d9c63a6dd1ba4832e`. The strict local inspector read all
62 safetensors headers and verified that the index and headers contain exactly the
same tensor names, each dtype/shape implies its recorded byte range, ranges do not
overlap, and every shard exists.

The resulting checkpoint identity is:

| Fact | Value |
|---|---:|
| Indexed tensors | 76,108 |
| Indexed bytes | 328,326,771,576 |
| Observed bytes | 328,326,771,576 |
| Layout SHA-256 | `bff4bfe3df64a6708fc1a9ecac745e32a6961152cfa3da2f57c3665801da740c` |
| Router-content SHA-256 | `d0f03d7f710045b463ea6af675ab14d390d473022de8efba93813fab963edba7` |
| Canonical tensor-metadata SHA-256 | `374ea2e225181a2423f2038f2910fd7035161a176139427cff0f11a9e117484d` |

The exact byte partition is:

| Class | Tensors | Bytes | Meaning |
|---|---:|---:|---|
| Resident required | 1,425 | 15,225,993,464 | embedding, 45-layer dense backbone, Target Routers, shared Experts, final norm and head |
| Routed Expert | 72,576 | 304,480,124,928 | 12,096 independent Expert Blocks, six tensors each |
| Optional excluded: MTP | 1,760 | 7,493,399,168 | speculative layer 45 only |
| Optional excluded: vision | 347 | 1,127,254,016 | image/video tower only |
| Total | 76,108 | 328,326,771,576 | exact, with no overlap or remainder |

The top-level acceptance partition has only the three contract classes
`resident-required`, `routed-expert`, and `optional-excluded`; MTP and vision are
reason codes under the last class.

## Selected graph

The base text graph has 45 hidden layers. Layers 0--2 have dense MLPs and layers
3--44 have 288 routed Experts plus one shared Expert. Every routed layer uses
sigmoid `noaux_tc` routing, a correction bias, normalized Top-8 weights, and a
2.5 output scale. This produces exactly `42 × 288 = 12,096` Expert Blocks.

Attention alternates by explicit config rather than a Runtime convention:

- 34 layers use KDA linear attention with 64 heads of width 128 and a
  four-position short-convolution state;
- layers `3,7,11,...,43` use rope-free sparse MLA with a 512-wide latent KV,
  Top-2048 token indexer, and four-token k-pooling;
- all 45 layers use four-stream mHC around attention and MLP; the last layer
  materializes and contracts the deferred mHC state before final RMSNorm.

The complete operation-family inventory, operand shapes, checkpoint storage
dtypes, accumulation/output dtypes, KV behavior, workspace reservations, and
future Plugin Kernel IDs are frozen in the R0 JSON. Model semantics belong to the
GLM Adapter/Plugin; none of these dimensions or layer choices may enter generic
Runtime code.

### Why the excluded tensors are unreachable

This milestone accepts token IDs and calls the language-model graph directly. It
does not accept pixel/video inputs, so the multimodal wrapper never invokes the
vision tower. It also disables speculative decoding; the base model constructs and
iterates exactly 45 layers, while the loader identifies layer 45 as an additional
speculative layer and excludes it from the main model. The source-level call path
and exact symbols are recorded in the linked upstream graph audit.

## Storage versus compute dtype

Checkpoint dtype is not automatically the CUDA operand dtype. The reference model
implementation performs several load-time transformations which Mirage must do in
the Offline Build, never during inference:

- sparse-MLA `q_a`, `q_b`, `kv_a`, and `o` block-FP8 weights are dequantized to
  BF16 and fused where applicable;
- BF16 mHC function matrices and KDA short-convolution weights are promoted to
  F32;
- the indexer keeps `wk` in BF16 but promotes its scoring projection and pool APE
  to F32;
- dense, shared, and routed MLP weights remain block-FP8 with F32 inverse scales,
  while gate/up tensors are concatenated into the final `w13` operand order.

After those transformations and worst-case 4 KiB padding per source tensor, the
Resident Package upper bound is 16,419,213,159 bytes (15.292 GiB), below the
32 GiB gate. The conservative complete acceptance reservation is
17,979,815,527 bytes (16.745 GiB), including an eight-slot Expert Arena, exact
128-position KDA/MLA state, and deliberately generous activation, kernel-workspace,
metadata, and I/O reservations.

The frozen native path now closes the previously conservative 1 GiB workspace
line with an exact 421,527,552-byte (402 MiB) upper bound for the acceptance
shape. FlashInfer owns a separate 413,138,944-byte (394 MiB) process-global sparse
MLA buffer. Radix Top-K and modular MoE share one growable WorkspaceManager
allocation, whose peak is 8 MiB: the MoE request dominates the 1 MiB radix request.
The configured 512 MiB sparse-indexer logits value is a profiling cap, not a
decode-time opaque workspace allocation. The remaining 652,214,272 bytes are
verified headroom inside the existing 1 GiB reservation. R1 must express these
facts as checked Plugin descriptor formulas before activation; it must not copy a
model-family constant into generic Runtime code.

The same probe freezes the CUDA math policy rather than calling every GEMM simply
"FP32": Torch float32 matmul precision is `highest`, TF32 is disabled, and the
cuBLAS policy permits reduced-precision intermediate reductions for BF16 and FP16.
The inventory names F32 accumulator domains where the native sources expose them,
while reduction order, optional reduced-precision intermediates, block scaling,
and BF16 store rounding remain bound to the content-addressed native artifacts.
Later Plugins must meet the numerical gates; they need not reproduce an unnamed
implementation detail by guesswork.

## Reference environment

Transformers 5.16.0 was tested and rejected as a reference: its AutoConfig does not
register `glm5_next`, even though the checkpoint metadata names that version.
Silently substituting another model class is forbidden.

The reference image reports vLLM commit
[`487ecf187d3dfe74d2cf6119a92881dba403c219`](https://github.com/vllm-project/vllm/tree/487ecf187d3dfe74d2cf6119a92881dba403c219/vllm/models/glm5next),
from the still-open [GLM-5.3 support pull request](https://github.com/vllm-project/vllm/pull/53906),
as its provenance base. The image is not a clean checkout: 7 of the 9 exported
GLM5Next Python files match that commit, while `model.py` and `mtp.py` contain
image-local changes. The machine report therefore binds the actual nine files,
their aggregate hash, the two public-base hashes, their semantic deltas, and the
container identity rather than treating the commit label as sufficient. Native
kernel artifacts and launch flags are bound by the single-token agreement
receipt. A separate frozen-image probe and checked join report now bind all 15
operation families to 24 callable entry points in 18 content-addressed source
files, the selected mapped/JIT artifact groups, and explicit workspace owners.
Portable evidence retains normalized logical artifact paths only.
Because upstream says only its first PR commit was fully verified,
Mirage does not treat plausible generated text as sufficient evidence; operation,
route, hidden-state, logits, and token fixtures must all be content-addressed.

Eight public prompts are frozen as already-rendered token IDs. They cover Chinese,
English, Python, Rust, arithmetic, protocol debugging, summarization, and planning;
each asks for 16 greedy tokens and remains below 128 total positions. Published
evidence contains hashes and token IDs, not private conversation content.

The prompt-only baseline has also completed two independent clean captures. Across
344 input positions, both runs agree exactly for all 45 layers, all hidden/mHC and
attention-state receipts, complete final logits, eight next-token decisions, and
14,448 routed rows (`42 × 344`), each containing eight unique Expert IDs. This
closes the common prompt prefix and yields one authoritative continuation token per
fixture; it does not yet satisfy the 16-token generation gate.

## Full-model single-token reference result

The official FP8 checkpoint is about 328 GB and cannot be conventionally resident
on one 128 GB DGX Spark. The bounded layer-streaming path solved the reference
capacity problem without changing Target math: it loaded and finalized exactly one
upstream decoder layer at a time, carried the real hidden/mHC state forward, and
unloaded the layer before constructing the next one.

Two independent numerical paths now agree exactly. The first durably completed all
decoder layers, then used a separately content-identified recovery finalizer after
exposing a safetensors membership-API bug at the LM head. The second clean run used
the fixed reader and completed all layers plus final head in one process. The
machine-readable agreement proves:

- 45 contiguous layer receipts and 42 authoritative Top-8 Router receipts;
- exact equality of every load contract, hidden/mHC state, Router selection, and
  KDA/DSA cache receipt;
- final hidden SHA-256
  `ec02a1c0c25774a31432093540128d97b5d8f7f1fff22ced7c835fc8fc61233d`;
- logits SHA-256
  `0df5f247f57fca37cf3f4a5de97e6de65f990eeeeafdfcf8a6aacf6ccc3711fe`;
- observed logits dtype/shape `BF16[1,154880]`, correcting the earlier unverified
  F32-output assumption;
- greedy token `154822` and exact Top-10 agreement;
- maximum CUDA reserve 8,923,381,760 bytes (8.31 GiB), below the 64 GiB gate;
- actual mapped-native and generated-JIT artifact-manifest identities.

R0 remains open only for sequence breadth: extend and independently repeat this
path for all eight frozen prompt fixtures through 16 greedy tokens each. The
native operation inventory and workspace ownership are closed as reference
evidence; R1 still has to turn them into validated Mirage Plugin descriptors.
This result is reference truth for later R3/R5 comparisons; it is not evidence
that Mirage already runs the full model.

The bounded upstream branch probes are also closed for the two distinct decoder
shapes: KDA state mutation and four consecutive DSA decode steps through the
first kpool-compression boundary all pass deterministic GPU checks. See
[`glm53-layerwise-reference.md`](glm53-layerwise-reference.md) and its
machine-readable forward receipt. These probes also froze the SM12 layout: a
256-token logical MLA page maps to 4 × 64-token physical pages, while the
128-position acceptance run uses only its first half. They are operation evidence,
and the complete-model receipt confirms those states inside the real 45-layer
hidden chain.

## Reproduction shape

The strict inventory is regenerated from the pinned local snapshot without loading
the model into GPU memory:

```bash
mirage inspect-model \
  --model <MODEL_ROOT> \
  --output <INSPECTION_REPORT>
```

The report must reproduce all 76,108 tensor records and 328,326,771,576 bytes. A
missing/unindexed tensor, dtype-size mismatch, overlapping range, missing shard, or
changed content hash is a hard failure rather than a warning.

The native-dispatch probe runs inside the same frozen image without loading the
checkpoint. It derives backend alignment and workspace facts from the actual
installed implementation:

```bash
python3 /probe/native_reference_probe.py \
  --hidden-size 4096 \
  --routed-experts 288 \
  --top-k 8 \
  --expert-intermediate-size 2048 \
  --hc-residual-streams 4 \
  --output /probe/native-reference-probe.json
```

The public contract report is then built from that probe, the frozen inventory,
accepted full-model agreement, and the raw manifests/log retained with the run:

```bash
python3 runtime/experiments/glm5_next/native_reference_report.py \
  --inventory reports/full-model-r0-inventory.json \
  --source-probe reports/glm53-native-reference-probe.json \
  --full-model-agreement reports/glm53-full-model-reference-agreement.json \
  --mapped-manifest <NATIVE_MAPPED_MANIFEST> \
  --jit-manifest <NATIVE_JIT_MANIFEST> \
  --reference-log <REFERENCE_LOG> \
  --output reports/glm53-native-operation-contracts.json
```

The join fails on an identity/hash mismatch, missing backend-selection marker,
unbound Kernel ID, missing source binding, absent native artifact group, or an
overflow of the frozen workspace reserve.
