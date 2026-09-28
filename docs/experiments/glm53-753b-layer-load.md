# Official GLM-5.3 753B FP8 bounded layer-load gate

Status: three representative load/finalize profiles and complete layer-streamed
reference passed  
Date: 2026-09-04

## Question

Can the immutable official FP8 snapshot be consumed by the pinned upstream
vLLM implementation on one DGX Spark without constructing the 753B model, and
does native post-load finalization produce a stable CUDA operand inventory?

This is an offline reference gate. It does not validate Mirage's future online
Runtime, numerical outputs, or the complete 78-layer graph.

## Method

`layer_load_probe.py` constructs only one upstream decoder layer, selects only
that layer's indexed source tensors, passes them through vLLM's own loader, and
runs `process_weights_after_loading`. Dense/full-indexer layer 0,
MoE/shared-indexer layer 3, and MoE/full-indexer layer 6 each ran in a fresh
container twice against the fully content-verified, read-only official snapshot.

The repeatability projection includes the complete target and implementation
identity plus every source, loaded, and final CUDA parameter name/shape/dtype/
byte count. It excludes only resource telemetry; that telemetry differs between
the two executions and remains in the raw reports.

## Results

| Case | Source | Before finalize | After finalize | Peak CUDA reserved | Stable repeat |
|---|---:|---:|---:|---:|---|
| Layer 0: dense + full indexer | 401,208,448 B | 401,995,200 B | 434,381,824 B | 4,018,143,232 B | exact |
| Layer 3: MoE + shared indexer | 9,872,030,144 B | 9,872,030,144 B | 9,976,062,976 B | 11,735,662,592 B | exact |
| Layer 6: MoE + full indexer | 9,881,601,152 B | 9,882,387,904 B | 9,986,484,224 B | 11,735,662,592 B | exact |

The clean pair projections are SHA-256 `f1868400…ca26` for layer 0,
`8162f2e5…72e8` for layer 3, and `d618b100…ec95` for layer 6.

The pinned implementation selected DeepGEMM block-FP8 linear and MoE kernels,
FlashInfer Sparse MLA SM120, and `fp8_ds_mla` KV layout. Finalization changes
the operand inventory in all three profiles, so source safetensors are not an
online execution package. A routed Expert grows from 37,757,952 source bytes to
38,043,648 final CUDA bytes; across 19,200 blocks the CUDA-ready store is
730,438,041,600 bytes. The Build must reproduce and bind this layout rather than
defer stacking or E8M0 scale repacking to an Expert Fault.

## First compiled Expert byte oracle

Mirage subsequently compiled official `layer=3, expert=0` directly from its six
source tensors, using the model Adapter but the generic crash-safe package Build.
A fresh process in the pinned upstream CUDA image loaded and finalized layer 3,
then compared native physical storage with the package:

| Operand | Bytes | Result |
|---|---:|---|
| `w13_weight` | 25,165,824 | exact |
| `w13_weight_scale_inv` | 196,608 | exact |
| `w2_weight` | 12,582,912 | exact |
| `w2_weight_scale_inv` | 98,304 | exact |
| Complete Expert Block | 38,043,648 | exact |

Logical shape alone was insufficient for the scales: native DeepGEMM storage
has element strides `[1, 4096]` and `[1, 6144]`. These strides are now explicit
in package v1 and the generic C++ descriptor. The full evidence is the
[path-free oracle receipt](../../reports/glm53-753b-layer3-expert0-package-oracle.json).
This closes the numerical byte transform for one real Expert only; completing
all 19,200 Blocks and the Resident Core remains M4 work.

## Evidence and boundary

- [layer 0 first run](../../reports/glm53-753b-layer0-load.json) and
  [independent repeat](../../reports/glm53-753b-layer0-load-repeat.json);
- [layer 3 first run](../../reports/glm53-753b-layer3-load.json) and
  [independent repeat](../../reports/glm53-753b-layer3-load-repeat.json);
- [layer 6 first run](../../reports/glm53-753b-layer6-load.json) and
  [independent repeat](../../reports/glm53-753b-layer6-load-repeat.json);
- [source-to-CUDA transform inventory](../../reports/glm53-753b-load-transform-inventory.json).

The inventory digest hashes descriptors, not transformed numerical bytes. Full
source content has an independent whole-snapshot hash, while two complete
78-layer references now close deterministic route, hidden-state, logits, and
greedy-token semantics. Mirage's future CUDA Plugin still requires its own
operand-byte and numerical conformance gates.

## Layer 0 forward gate

Token ID 42 was subsequently executed twice in each of two fresh processes.
Both process-level reports have the same stable projection SHA-256
`fe99fda0b4a60c89bb7050d15b4f4a2f037fc69697a52fd32f4fb5a718d65ffc`.
The inner clean-cache repeats share forward receipt SHA-256
`b8683584e86bc91c64afa02e0931de57dbca233cba3c4ad36ac2dd642e10d5e4`.

Observed native state was structurally exact:

- hidden SHA-256
  `9c0582d1ae3d54b0c7f96a8d5cae5615069d4504bd82fb69d90a8892590832e4`;
- residual SHA-256
  `86d4e204b69bfeea1f96a508ff94da3361e896f1721306e849b2b76e934095cf`;
- packed `fp8_ds_mla` page `[1,64,656]`, 41,984 bytes, nonzero;
- uint8 indexer page `[1,64,132]`, 8,448 bytes, nonzero;
- exact causal sparse-token set `[0]`;
- peak CUDA reserve 4,018,143,232 bytes.

See the [first process](../../reports/glm53-753b-layer0-forward.json),
[fresh-process repeat](../../reports/glm53-753b-layer0-forward-repeat.json), and
[repeatability receipt](../../reports/glm53-753b-layer0-forward-repeatability.json).
This closes the representative layer-0 state transition. The complete-model
Router, final logits, and greedy-token evidence lives in the two full reference
receipts linked from the execution-graph research note.
