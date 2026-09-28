# GLM-5.3 layerwise reference feasibility

Date: 2026-09-03  
Status: load/finalize, bounded branch-forward, and independently repeated
single-token full-model reference passed; eight-prompt expansion pending

This experiment answers the R0 capacity question without claiming that Mirage
can run the model: can the pinned upstream vLLM representation load one complete
official-FP8 decoder layer at a time on one DGX Spark, while every other decoder
layer remains absent?

The answer is yes. The executable probe is
[`layerwise_reference.py`](../../runtime/experiments/glm5_next/layerwise_reference.py)
and the machine-readable results are in the
[`load receipt`](../../reports/glm53-layerwise-reference-load.json). The bounded
forward hashes and invariants are in the
[`forward receipt`](../../reports/glm53-layerwise-reference-forward.json).

## Frozen setup

- Target: `zai-org/GLM-5.3-Flash` at
  `03eb5366286afd40d2221b1d9c63a6dd1ba4832e`;
- one GB10, TP/PP/EP 1, BF16 model dtype, 128 positions;
- eager execution, prefix caching off, speculation off;
- launch block size 256: on SM12 the FP8 kpool indexer requires a 64-token
  storage tile, so `index_kpool=4` requires 256 even though the bounded run uses
  at most 128 positions;
- `kv-cache-dtype=auto`, resolved by the pinned GB10 backend to
  `fp8_ds_mla` for DSA;
- upstream weight loaders and `process_weights_after_loading`, not a Mirage
  reimplementation.

The script parses the checkpoint index, selects only the requested layer prefix,
constructs only that decoder layer, streams its safetensors, maps source names to
the upstream runtime hierarchy, and invokes vLLM's own load/finalize path. Missing
parameters before finalize are a hard, reported failure signal.

## Results

| branch | source | finalized parameters | peak reserved | elapsed | missing |
|---|---:|---:|---:|---:|---:|
| layer 0: KDA + dense FP8 | 428,102,360 B / 29 tensors | 431,014,616 B | 1,656,750,080 B | 7.22 s | 0 |
| layer 3: DSA + routed/shared FP8 | 7,427,838,808 B / 1,762 tensors | 7,618,650,456 B | 8,099,201,024 B | 65.92 s | 0 |

Layer 3 is the worst shape class for model weights because it materializes all
288 routed Experts for that layer. Its 8.10 GB peak is far below the 64 GiB R0
gate. The result proves a bounded reference does not need a 328 GB resident
checkpoint or a memory-sufficient cloud host.

The probe also corrected two earlier assumptions:

1. the local experiment image is the MiaAI-Lab EXL3 image carrying a locally
   patched vLLM tree, not an official `vllm/vllm-openai` tag;
2. on GB10, `auto` uses `FLASHINFER_MLA_SPARSE_SM120` and packed
   `fp8_ds_mla`, while FP8 linear and MoE use DeepGEMM.

## Bounded branch-forward results

Two independent executions of each branch produced bitwise-identical output,
carry-state, cache, top-k, and route hashes.

- Layer 0 KDA advanced the real cache block (`1`) while vLLM's reserved null
  block (`0`) remained byte-zero. The active convolution state contained 24,576
  nonzero values and the recurrent state contained 1,048,576. An earlier probe
  incorrectly used block 0 and therefore returned a plausible tensor while both
  states stayed zero; state transition is now a hard acceptance condition.
- Layer 3 exercised four consecutive true SM120 decode steps, packed MLA, the
  kpool indexer/tail path, all 288 loaded
  Experts, and the actual MoE Router. The first incomplete four-token pool
  correctly remained absent from the compressed index cache, while its raw K and
  gate data populated the tail cache. The selected logical Experts were
  `[10, 128, 134, 42, 236, 19, 221, 22]` for the frozen synthetic branch input.
- The DSA probe exposed an important physical-layout contract: the 256-token
  logical MLA page is presented to the SM120 kernel as four 64-token physical
  pages. The packed cache is therefore `[4, 64, 656]` and occupies 167,936
  bytes. The indexer page is independently `[1, 64, 132]` (8,448 bytes).
  Mirage derives both tiles from CUDA capability and backend constraints; it
  does not hardcode a model-family name.
- The valid sparse token index was `0` at implementation-private buffer position
  2044. Acceptance checks the semantic invariant (exactly one valid index equal
  to zero) rather than treating that buffer position as an ABI.
- Across positions 0..3, the exact causal token sets were `{0}`, `{0,1}`,
  `{0,1,2}`, and `{0,1,2,3}`. The compressed index page remained byte-zero for
  the first three incomplete-pool steps, then position 3 completed the first
  four-token pool and wrote 130 nonzero bytes. Main-cache nonzero counts advanced
  528 → 1,056 → 1,584 → 2,112, while the tail advanced 256 → 512 → 768 →
  1,024. Two independent four-step executions matched byte-for-byte.

Layer 3 deliberately uses a synthetic standalone mHC stream expansion of the
frozen embedding. It proves the operation/cache/Router path and its deterministic
layout, but its route is not a full-model layer-3 golden route.

## Layer-streamed full-graph harness

The follow-on [`full_model_reference.py`](../../runtime/experiments/glm5_next/full_model_reference.py)
now carries the real hidden/residual/post/comb tuple from one loaded layer into the
next while keeping only one upstream layer resident. Each completed layer publishes
an atomic, content-checked safetensors carry plus a JSON receipt. Resume rejects a
different checkpoint, input token, launch/cache shape, CUDA capability, container
identity, runner source, or support source.

A bounded resume test first closed layers 0..3 in two processes. Layer 0 reproduced all
four independent branch-probe hashes exactly. Layers 1 and 2 advanced the same mHC
chain, and layer 3 consumed that real carry through DSA and MoE. Its full-chain
route was `[42, 7, 246, 19, 63, 169, 29, 251]`, distinct from the standalone
synthetic-input route as expected. The layer-3 hidden-state digest was
`8b975e63e8c8064bbbdd1395e370b8371ebbd30ed64fc4c25f632330004be98a`.

The complete reference then advanced the same frozen token through all 45 layers,
captured all 42 authoritative Top-8 Router selections, and proved that layer 44
contracts the deferred mHC carry before final RMSNorm. The first run durably
finished every decoder layer but exposed a final-head compatibility bug: the
installed safetensors `safe_open` object requires membership checks through
`.keys()`. A separately identified recovery finalizer verified the immutable
progress/carry hashes and produced the logits without rewriting the first run's
identity. A second clean run with the fixed reader completed layers and final head
in one process.

[`glm53-full-model-reference-agreement.json`](../../reports/glm53-full-model-reference-agreement.json)
compares both complete numerical paths. All load contracts, 45 hidden/mHC states,
42 Router selections, KDA/DSA cache receipts, normalized hidden, full-logits
digest, Top-10, and greedy token match exactly. The final hidden digest is
`ec02a1c0c25774a31432093540128d97b5d8f7f1fff22ced7c835fc8fc61233d`;
the logits digest is
`0df5f247f57fca37cf3f4a5de97e6de65f990eeeeafdfcf8a6aacf6ccc3711fe`;
the greedy token is `154822`. The maximum observed CUDA reserve was
8,923,381,760 bytes (8.31 GiB), below the 64 GiB acceptance ceiling, and
post-unload CUDA reserve never exceeded 874,512,384 bytes.

## What this does not prove

This is still an offline upstream-vLLM reference, not Mirage's online Runtime. It
proves the exact single-token Target chain is reproducible under bounded memory;
it does not prove that compiled Mirage packages can execute the model, nor does it
prove multi-token KV behavior across the eight frozen prompts. R0 still requires
that prompt-suite expansion and closure of per-operation native Kernel/workspace
contracts. Mirage itself is not called a runnable full-model engine until the R5
and R6 gates pass without PyTorch, vLLM, or source-checkpoint parsing online.
