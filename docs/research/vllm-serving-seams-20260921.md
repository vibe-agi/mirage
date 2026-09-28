# vLLM serving seam review (2026-09-21)

## Decision

Mirage keeps three independent boundaries:

```text
Protocol/model FrontendAdapter
    request conversion + tokenizer + prompt rendering + output/tool parser
        ↓ token ids
Generic token-in/token-out backend client
    request identity + bounds + stream framing + failure isolation
        ↓
ModelRuntime / model adapter / native CUDA backend
```

The generic server must not know DeepSeek special tokens, DSML, vocabulary,
Anthropic messages, layer shapes or CUDA execution details. A model frontend
must not acquire cache/profile/weight-transfer controls merely because it needs
tokenization. This follows the direction of vLLM's
[disaggregated frontend RFC #34407](https://github.com/vllm-project/vllm/issues/34407),
[Renderer/EngineClient split #35213](https://github.com/vllm-project/vllm/issues/35213),
[Renderer proposal #22880](https://github.com/vllm-project/vllm/issues/22880), and
[owned Renderer/Frontend/Generation components #56993](https://github.com/vllm-project/vllm/issues/56993).

## Upstream failures that apply to Mirage

| Upstream evidence | Failure to avoid | Mirage rule / acceptance |
|---|---|---|
| [#2012](https://github.com/vllm-project/vllm/issues/2012) | Chat template and tokenizer both add a BOS token. | The admitted model frontend owns both rendering and tokenization. DeepSeek uses the pinned official encoder, which calls the tokenizer with `add_special_tokens=false`; a regression test requires exactly one BOS. |
| [#39614](https://github.com/vllm-project/vllm/issues/39614) | Generic content-format conversion replaces a tool result with unrelated template content. | Tool-message normalization stays in the model frontend. A round-trip regression test requires the literal tool result in the rendered prompt. |
| [#48931](https://github.com/vllm-project/vllm/issues/48931) | At long context DeepSeek V4 can omit the outer DSML `tool_calls` marker, leaking raw invocation markup. | The pinned parser must recognize a bare V4.1 `invoke`; a parser-level regression test covers this without a GPU. |
| [#40801](https://github.com/vllm-project/vllm/issues/40801) and [#51914](https://github.com/vllm-project/vllm/issues/51914) | A DSML start marker split across streaming chunks, or a malformed outer wrapper, can leak into normal content. | The admitted parser retains incomplete markers across chunks and recognizes the inner `invoke`; a regression test exercises every valid UTF-8 split boundary. Recovery remains limited to structurally complete invocations. |
| [#48089](https://github.com/vllm-project/vllm/issues/48089) | Shared reasoning/tool parser state can corrupt concurrent requests. | Every Mirage request constructs its own `StreamProcessor` and state machine. No parser object is stored in shared application state. |
| [#53831](https://github.com/vllm-project/vllm/issues/53831) | With `tool_choice=auto`, high reasoning effort can end after reasoning without emitting a tool call. | The frontend must not invent a call or disguise an empty model action as parser success. Agent acceptance measures this model behavior separately from transport/parser correctness. |
| [#52393](https://github.com/vllm-project/vllm/issues/52393) | Applying caller stop strings to an open reasoning segment can truncate before `</think>` and produce an empty answer. | The pinned frontend state machine applies stop strings only to answer/JSON content, not reasoning or tool markup. A regression covers an incremental `</think>` boundary. |
| [#48645](https://github.com/vllm-project/vllm/issues/48645) | An unterminated reasoning segment can consume the answer, while a trailing EOS leaks into public content. | The frontend owns reasoning recovery. The native generation loop records EOS for exact evidence but never sends it to the public token sink; zero-visible-token EOS has a regression at both wire endpoints. |
| [#43728](https://github.com/vllm-project/vllm/issues/43728) | `thinking` and `enable_thinking` diverge between renderer and parser. | Only the frontend adapter translates public protocol fields into one internal parsing configuration. The token backend has no thinking flags. |
| [#40949](https://github.com/vllm-project/vllm/issues/40949) | Tokenizer ownership/concurrency becomes entangled with the engine client. | Tokenizer lifetime belongs solely to the frontend. Backend metadata is immutable and contains no tokenizer object. |
| [#52489](https://github.com/vllm-project/vllm/issues/52489) | Anthropic `tool_reference` blocks inside a `tool_result` reach a template in the wrong shape and crash later turns. | Conversion is completed inside the Anthropic/DeepSeek frontend; a regression requires both result text and the referenced tool name to survive rendering. |
| [#48874](https://github.com/vllm-project/vllm/issues/48874) | Newer Claude Code can send positional `system` messages inside `messages`; treating them as an unsupported role breaks tool loops. | The frontend renders these compatibility messages as explicit `system-reminder` user turns; the backend never sees protocol roles. |
| [#52693](https://github.com/vllm-project/vllm/issues/52693) | A valid zero-token/per-request edge case takes down the shared engine. | A framed backend `error` ends only that request. Wire corruption or identity mismatch poisons and terminates the child instead of reusing a desynchronized stream. |
| [#53257](https://github.com/vllm-project/vllm/issues/53257) | Greedy DeepSeek output can vary with concurrency when request-owned state or buffers are reused incorrectly. | First acceptance remains one serialized session. Multi-session admission later requires repeated identical prompts to remain token-exact under concurrency. |
| [GHSA-69j4-grxj-j64p](https://github.com/vllm-project/vllm/security/advisories/GHSA-69j4-grxj-j64p) | Caller-controlled chat-template kwargs can cause CPU denial of service. | Mirage accepts no caller-supplied template. The admitted adapter and pinned tokenizer fully determine rendering. |
| [GHSA-8737-qx52-hjff](https://github.com/vllm-project/vllm/security/advisories/GHSA-8737-qx52-hjff) | Unbounded caller-supplied token arrays exhaust CPU/RAM during decode. | HTTP body, token IDs, vocabulary, prompt plus output positions, request ID and backend event sizes are bounded before execution. |

## Implemented now

- `FrontendAdapter` exposes only admission, served identity and protocol routes.
- `BackendHandle` learns model/vocabulary/context capacity from backend
  readiness; it contains no model constants.
- The stdio protocol includes prompt IDs, EOS IDs and maximum output tokens.
- A disconnected HTTP peer does not abandon a backend stream: the client keeps
  draining it to the request boundary.
- A per-request backend error leaves framing reusable; malformed or mismatched
  wire output kills the child and fails closed.
- DeepSeek-specific tokenizer hash, EOS token, model identity, Anthropic route,
  prompt encoding, reasoning and DSML parsing live in the DeepSeek V4.1
  frontend only.
- The DeepSeek Plan already declares sparse index/top-k/candidate buffers as
  `session-state`; Generic Runtime allocates a disjoint arena for each session.

## Deliberately deferred

- No generic cache/profile/weight-management API: it would recreate the broad
  `EngineClient` problem from #35213.
- No request abort endpoint until `ModelSession` can cancel at a proven safe
  boundary. Disconnect draining preserves correctness in the meantime.
- No incremental prompt-tokenization cache yet. vLLM
  [#47582](https://github.com/vllm-project/vllm/issues/47582) shows it can matter
  at long context, but Mirage should add it only after the real 32K/1M frontend
  profile identifies tokenization as a material TTFT component.
- No dynamic plugin registry for one frontend. Add a second explicit adapter
  branch when a second model family is admitted.

## DeepSeek V4.1 runtime watchlist

The pinned official checkpoint/reference remains Mirage's numerical contract;
vLLM's current [V4.1 tracking issue #57448](https://github.com/vllm-project/vllm/issues/57448)
is a pitfall and optimization watchlist, not a replacement oracle.

The tracker explicitly treats V4.1 as a distinct architecture with its own
config, tokenizer mode and parsers. Mirage mirrors that ownership: model and
protocol behavior belongs behind the model adapter/frontend, while the generic
runtime consumes only admitted Package/Plan/kernel contracts.

- Keep `max_sessions=1` and serialized inference for the first service gate.
  [#56440](https://github.com/vllm-project/vllm/pull/56440) shows that batching
  must preserve absolute positions, pre-microbatch Engram history, graph replay
  inputs and per-microbatch staging. Mirage must add an exact multi-request
  reference before enabling batching.
- Sparse top-k indices and candidate blocks are model-owned state spanning
  multiple layers, not disposable kernel workspace. vLLM
  [#56476](https://github.com/vllm-project/vllm/pull/56476) demonstrates that
  sharing these buffers across microbatches lets a later batch overwrite state
  before its consumer layer. The DeepSeek Adapter must declare disjoint
  session/microbatch state; Generic Runtime only allocates the declared Plan.
- Keep the current central Resident runtime plus distributed Expert owners for
  the first two-node path. Layer/pipeline partitioning is not a free split: the
  closed-without-merge prototype
  [#56223](https://github.com/vllm-project/vllm/pull/56223) has to relay active
  KV/index-K blocks, top-k indices and candidate blocks while preserving
  model-owned axes. Mirage should not introduce that state-transfer problem
  unless measured Expert-owner distribution is insufficient.
- Do not replace the bounded owner request/reply protocol with a generic
  multi-node all-to-all. [#23448](https://github.com/vllm-project/vllm/issues/23448)
  documents the default all-to-all hanging or crashing during multi-node MoE
  execution. The first Mirage gate needs explicit ownership, message bounds,
  request identity and timeout/failure propagation; a faster collective is a
  later measured substitution behind the same contract.
- The admitted frontend is text-only and rejects vision. Do not derive text
  sparse-attention dispatch width from the checkpoint's maximum image-token
  capacity; [#56837](https://github.com/vllm-project/vllm/issues/56837) documents
  the resulting 128-versus-1152 SM120 dispatch failure in vLLM.
- Validate every SM121 physical kernel key before loading the large Package.
  [#56461](https://github.com/vllm-project/vllm/issues/56461) shows that seemingly
  compatible logical attention shapes can still fail because SWA page size,
  compression ratio and the native SM120 `block_kv` table disagree. These
  geometry choices remain model-adapter/kernel-plugin data, never generic
  `ModelRuntime` branches. Its proposed fix
  [#56509](https://github.com/vllm-project/vllm/pull/56509) also demonstrates why
  one global block constant is wrong: ratio-1 needs a 64-token physical block
  and ratio-2 needs 128 so both present 64 kernel states. The Adapter must emit
  each layer's admitted physical key; activation rejects an unavailable key
  before loading Resident data.
- Do not enable CUDA Graph or speculative decoding merely because short decode
  works. [#40969](https://github.com/vllm-project/vllm/issues/40969) reports an
  SM121 graph replay hang after several requests, while
  [#56771](https://github.com/vllm-project/vllm/issues/56771) reports corrupted
  sparse-attention metadata during long prefill with DSpark plus graph replay.
  A two-node GB10 report, [#54385](https://github.com/vllm-project/vllm/issues/54385),
  also reached TP=2 initialization and weight loading but then faulted both GPUs
  during PIECEWISE graph warmup. Forming the cluster is therefore not an
  execution-correctness gate.
  Mirage must first pass eager/native exact long-prefill and repeated-request
  gates; each optimization then gets its own differential gate.
- Current decoding is unconstrained greedy generation. The prompt names tool
  schemas, but Mirage has not implemented structural grammar masking like
  [#56235](https://github.com/vllm-project/vllm/pull/56235). Before claiming a
  robust agent tool boundary, run a real round trip and fail closed on an
  undeclared tool, parameter or invalid typed argument; do not silently coerce
  malformed arguments to `{}`.
- Mega-Gate, Mega-mHC, sparse-indexer, DeepSelect and FlashMLA work is tracked in
  [#56217](https://github.com/vllm-project/vllm/issues/56217). These are later
  performance candidates, after the exact service and two-node lifecycle gates;
  they are not reasons to disturb the correctness baseline now.

### C2 Prefill implementation audit (2026-09-22)

The first native batched gate remains deliberately fixed at one contiguous,
two-token prompt and one serialized session. Current vLLM work confirms the
following constraints before Mirage expands beyond C2:

| Upstream evidence | C2 consequence |
|---|---|
| [Attention MegaKernel prototype #56344](https://github.com/vllm-project/vllm/pull/56344) (closed without merge; its fused-backend successor [#56935](https://github.com/vllm-project/vllm/pull/56935) merged) | The prototype exposed that a reused Top-K output cannot rely on caller prefill: every invalid slot must be overwritten with `-1`, or stale indices can gather uninitialized rows and produce NaNs. This remains a Mirage regression invariant, not a claim that #56344 landed. Mirage's fixed-width C2 kernel writes every slot of both rows, including all sentinels. |
| [Open combine-topk fixes #56638](https://github.com/vllm-project/vllm/pull/56638) | Empty batches, negative effective lengths and row-count/metadata disagreement need separate tests. Mirage admits only exactly C1/C2 here and must reject run sizes 0 and 3 before launch; general chunk metadata is deferred until it has its own reference. |
| Open [microbatch history #56440](https://github.com/vllm-project/vllm/pull/56440) and [state isolation #56476](https://github.com/vllm-project/vllm/pull/56476) fixes | Absolute positions, pre-slice Engram history and sparse-index state cannot be reconstructed by slicing token rows. C2 is one unsplit prompt at position zero; DBO/multi-request batching remains disabled. |
| [Open SM120 text-width bug #56837](https://github.com/vllm-project/vllm/issues/56837) | Text sparse-attention rows must use the text window, not checkpoint vision capacity. Mirage's text-only Adapter emits the exact C2 widths `2`, `3` or `4`; the generic Runtime never derives them. |
| [Open DeepGEMM live-JIT stall #56684](https://github.com/vllm-project/vllm/issues/56684) | Runtime token counts must not create new kernel shapes. Mirage reuses an AOT-frozen dynamic-M cubin for C1/C2 and fails activation if its kernel identity is absent. |
| [Open SM120 DSpark long-prefill fault #56771](https://github.com/vllm-project/vllm/issues/56771) | Graph/speculative paths can expose cross-stream scratch aliasing even when eager execution works. C2 stays one stream, eager, non-speculative, with disjoint declared state/workspace. |

Two upstream ideas are intentionally **not** copied into this gate. The draft
[tiny-M dispatch #56751](https://github.com/vllm-project/vllm/pull/56751) is an
SM100/TP8 performance table, not a GB10 correctness contract. The
closed-without-merge Engram prefetch experiment
[#56357](https://github.com/vllm-project/vllm/pull/56357) recovered less than one
percent TTFT in its GB200 measurements, so it does not justify delaying the
Package → `ModelRuntime.run(2)` numerical gate.

## 2026-09-22: CED prefill correction

DeepSeek's official model card defines V4.1 as a 20-layer causal encoder followed
by a 20-layer decoder. The decoder's global KV is projected from the encoder's
final hidden states. That fact does **not** make `run L0-L19 and stop` a complete
serving implementation: the L20 boundary projections, decoder SWA dependencies,
first-token state and optional draft initialization still have to be produced.

Current vLLM work makes the implementation boundary unusually clear:

| Upstream evidence | What it proves | Mirage consequence |
|---|---|---|
| [Encoder-only Prefill RFC #57738](https://github.com/vllm-project/vllm/issues/57738) | The proposed P worker runs all prompt rows through L0-L19 plus the minimal L20 Main-KV/Indexer producer path; the D worker rebuilds SWA and samples. It is explicitly a design proposal, not implemented or benchmarked. | Do not copy an assumed encoder-only fast path. First freeze the exact L20 producer outputs and handoff state against the official reference. |
| [Asymmetric P/D RFC #57383](https://github.com/vllm-project/vllm/issues/57383) | Current Prefill still loads the full model; moving the last 128 prompt rows to Decode is proposed, not established. | Keep Mirage's first two-node milestone as central execution plus distributed Expert owners. P/D is a later Plan/placement policy, not a new Generic Runtime API. |
| [Exact decoder-tail draft #57281](https://github.com/vllm-project/vllm/pull/57281) | Exact causal coverage for L21-L39 needs `128 + 18 * 127 = 2414` rows, rounded to 2560 in the draft. It improves large-batch prefill but is still draft and not bitwise by construction because GEMM shapes change rounding. | The first batched Prefill gate runs the full rows as the correctness baseline. A later Adapter-emitted compact Plan may retain the dependency halo, but must pass Mirage's fixed first-token and state Oracle before activation. |
| [128-row decoder replay #56752](https://github.com/vllm-project/vllm/pull/56752) (closed without merge) | Keeping only the trailing SWA window is deliberately approximate and changes cold-Prefill output; GSM8K was used as a quality proxy. | Never label a 128-row tail as Exact mode or treat this prototype as an upstream implementation. It belongs behind a separately named approximate policy only if the user later asks for that quality/speed trade-off. |
| [DeepGEMM live-JIT stall #56684](https://github.com/vllm-project/vllm/issues/56684) | A previously unseen Prefill token shape can trigger a multi-second kernel compile inside serving. | Mirage's existing no-online-JIT rule stays mandatory. Build admits the required kernel shapes/buckets; activation fails before loading the large Package if a physical kernel key is absent. |
| [SM120/121 graph null-block corruption #57156](https://github.com/vllm-project/vllm/issues/57156) | Dummy graph capture can poison the reserved KV block; masked invalid indices still propagate `0 * NaN`. | Keep eager/native execution until an explicit finite-null-block invariant and changed-input replay Oracle pass. Do not add CUDA Graph merely to chase decode speed. |
| [NIXL alias corruption #57661](https://github.com/vllm-project/vllm/issues/57661) | Deduplicating transferred hybrid-cache regions by base address alone silently truncates views with different block geometry. | Every Mirage distributed state descriptor is identified and validated by artifact identity plus offset, length, stride/layout and dtype/quantization geometry. Pointer equality is never a transfer contract. |

### Current implementation status, not just RFCs

The RFC has now gained a first code contribution, but it is not an upstream
correctness oracle yet:

- [Mooncake encoder-only Prefill draft #57872](https://github.com/vllm-project/vllm/pull/57872)
  implements the L0-L19 plus L20 producer boundary and an explicit zero-token
  cache-only completion. It remains Draft, has no target-GPU result, still
  loads the complete target on Prefill, and deliberately supports only a
  narrow Mooncake/MRV2/PP1/text configuration. Mirage can reuse its ownership
  checklist—global groups, completion event, coverage, replay and failure
  rules—but cannot treat its output or 128-row replay as established evidence.
- The patch spreads `dsv41_encoder_only_prefill` checks through generic config,
  scheduler, runner and connector code. Mirage will not copy that coupling.
  The model Adapter emits a typed Plan/handoff profile; generic Runtime and
  transport validate and execute only its declared nodes, views and state.
- vLLM's PP series
  open PRs [#56437](https://github.com/vllm-project/vllm/pull/56437),
  [#56438](https://github.com/vllm-project/vllm/pull/56438) and
  [#56439](https://github.com/vllm-project/vllm/pull/56439) confirm that a
  layer cut must carry much more than hidden state: cache block IDs and bytes,
  index keys, Top-K/candidate state, delayed `pre_mix`, sequence ownership and
  send-buffer lifetime. Their measured PP paths also remained slower than TP4.
  Mirage therefore keeps central layer execution plus distributed Expert
  owners until that path is measured insufficient; it does not add PP merely
  because two nodes exist.

Additional implementation traps worth converting into acceptance tests:

| Upstream evidence | Mirage acceptance consequence |
|---|---|
| [Open SM120 DSpark sparse-MLA fix #57388](https://github.com/vllm-project/vllm/pull/57388) | Prefill and graph/decode scratch must not alias; physical index rank/strides are part of the kernel key; invalid rows and empty batches are initialized and bounded before launch. |
| [Open sparse block-table bounds issue #55636](https://github.com/vllm-project/vllm/issues/55636) and fix [#55692](https://github.com/vllm-project/vllm/pull/55692) | Validate logical request-row and block-column extents before every gather, not allocation stride; invalid mappings become `-1` and do not contribute to the valid prefix length. The issue reproduced both a silent wrong KV slot and an illegal address on TP2 GB10. |
| [Open DeepSeek V4 MLA KV-offload layout bug #53607](https://github.com/vllm-project/vllm/issues/53607) | A KV page descriptor carries each group's physical dtype, padded byte extent and stride. Do not derive transfer addresses from a single flat int8 `bytes_per_block`, and bounds-check the computed physical range before transfer. |
| [Open mHC JIT warmup #57843](https://github.com/vllm-project/vllm/pull/57843) | Build/freeze every admitted width and split specialization. Runtime compilation remains a hard failure, not a latency fallback. |
| Open [SM120 serving bundle #57028](https://github.com/vllm-project/vllm/pull/57028) and [page geometry #56509](https://github.com/vllm-project/vllm/pull/56509) fixes | Empty batches, page geometry and multi-stream capture are separate contracts. A short endpoint smoke cannot certify long Prefill or graph replay. |
| [Open Anthropic inline-system fix #56520](https://github.com/vllm-project/vllm/pull/56520) | Preserve inline system-message position for DeepSeek's encoder; moving it to the prefix destroys incremental prefix reuse on every agent tool turn. |
| [Open V4.1 generation controls #57882](https://github.com/vllm-project/vllm/pull/57882) | `add_generation_prompt` and `continue_final_message` are frontend-owned, mutually coherent controls. Exact prompt-ID fixtures must cover both before agent admission. |

The next Prefill contract is therefore model-generic at Runtime level and
model-specific only at compilation:

```text
Adapter: phase + ordered nodes + row selection + state dependencies
    -> admitted Plan variant
Generic ModelRuntime: execute the admitted Plan and declared lifetimes
    -> KernelPlugin physical keys
```

No `if DeepSeek` or encoder/decoder layer number belongs in Generic
`ModelRuntime`. The existing 17-position sequential Oracle remains a decode
correctness gate; it is not evidence that a multi-token Prefill Plan is correct.

### Official GitHub status delta (checked 2026-09-22 SGT)

GitHub merge state is recorded here because a useful prototype is not the same
thing as code available from vLLM `main`. A merged vLLM path is likewise not a
Mirage/GB10 correctness oracle.

| Official evidence / state | Mirage constraint | Do not copy / infer |
| --- | --- | --- |
| Base V4.1 support [#56214](https://github.com/vllm-project/vllm/pull/56214) and model definitions [#56228](https://github.com/vllm-project/vllm/pull/56228) are merged. The closed original tracker [#56400](https://github.com/vllm-project/vllm/issues/56400) records its recipe as verified on H200, GB200, GB300 and MI350X—not GB10—while the current optimization tracker [#57448](https://github.com/vllm-project/vllm/issues/57448) remains open. The merged SM100 fused-attention path [#56935](https://github.com/vllm-project/vllm/pull/56935) supersedes closed PR #56344, but explicitly leaves Prefill performance unmeasured and non-SM100 architectures untouched. | Keep model/config/tokenizer ownership in the Adapter and continue validating C2 against the pinned official checkpoint/reference. Select kernels by an admitted physical key that includes the target architecture. | Do not translate “model supported on `main`” or an official recipe into “V4.1 Prefill is certified on GB10,” and do not make the SM100 MegaAttention/NVFP4 default a Generic Runtime policy. |
| The two-level sparse-logits indexer [#56254](https://github.com/vllm-project/vllm/pull/56254) is merged, but is opt-in and requires SM100-class hardware, MXFP4 indexer KV, DeepGEMM >= 2.8, DeepSelect, aligned page stride, and no DCP/PCP. It changes indexer scoring from fp32 to bf16 and reports that greedy output need not be token-identical; its benefit starts at long context and it is slower at 8K in the submitted measurements. | A future sparse Plan must declare candidate-source ownership, shared per-step scratch/lifetime, page alignment, score dtype and the exact hardware/dependency key. Exact mode needs its own first-token/state Oracle against the dense baseline. | Do not import this SM100 long-context optimization into the two-token GB10 C2 gate, call it bitwise exact, or hide an unsupported key behind a per-step fallback. |
| DeepSelect decode Top-K [#56464](https://github.com/vllm-project/vllm/pull/56464) is merged. The proposed Prefill use [#57206](https://github.com/vllm-project/vllm/pull/57206) is closed without merge and its captured real-model logits showed regressions through much of the 4K-50K range. Deterministic Prefill tie handling [#56749](https://github.com/vllm-project/vllm/pull/56749) remains a draft with a documented absolute-versus-row-relative index bug in its published revision; GVR2 [#57109](https://github.com/vllm-project/vllm/pull/57109) remains an open decode-only proposal. | Keep C2's phase-specific, fixed-width exact selector, overwrite every output/sentinel, and pin whether indices are row-relative or absolute. Any later backend dispatch needs separate Prefill/decode eligibility and tests for empty/short rows, nonzero row starts, equal scores and changed batch shape. | Do not reuse a decode Top-K route for Prefill, copy #56749's published helper, or choose a backend from synthetic/random-logit speedups alone. |
| Candidate storage semantics changed in merged [#57454](https://github.com/vllm-project/vllm/pull/57454): selected NaN-scored block IDs must survive while only the `-inf` padding sentinel is discarded, otherwise an underfilled “unique” prefix repeats one block and violates DeepGEMM metadata. It explicitly does not repair the NaN source. The all-blocks-fit shortcut [#56558](https://github.com/vllm-project/vllm/pull/56558) remains a draft and leaves candidate order unspecified because its consumers use membership only. | Validate finiteness separately from structural candidate validity; every active candidate prefix is unique and every inactive slot is `-1`. Exact Mirage fixtures also pin order where downstream state/oracle bytes observe it. | Do not “sanitize” a selected NaN by dropping its index, and do not copy a membership-only, unspecified-order shortcut into Exact mode without proving order is unobservable. |
| Decode global-Top-K reuse [#57659](https://github.com/vllm-project/vllm/pull/57659) is open and keys one step's cache by `(index source, compression ratio)`, clearing it on every draft-metadata update. Cross-layer Prefill main-KV reuse [#56986](https://github.com/vllm-project/vllm/pull/56986) remains a draft with `TODO` tests/results; it proposes a model-owned 0–512 MiB BF16 buffer, refilled by the first layer of each producer group/forward, only for single-request FlashMLA Prefill without DBO/PCP/DCP/SP. | Any future reuse identity includes forward/step, phase, producer group, index source, compression ratio, logical extents and owning session; invalidation happens on every metadata transition. C2 keeps recomputing/publishing its tiny state until a byte-exact reuse Oracle exists. | Do not promote either proposal's buffer or cache lifetime into a Generic Runtime cache, and do not reuse across a new forward, draft update, producer group or differently compressed consumer. |
| Merged metadata cleanup [#57885](https://github.com/vllm-project/vllm/pull/57885) writes SWA validity into a persistent buffer and computes compressed Prefill lengths only when a batch contains Prefill. Its GB200 TP4 validation claimed only a small performance change and only 3/8 serving texts were bitwise identical. | Phase-owned persistent metadata is explicitly refreshed for each step, and decode-only work must not read stale Prefill lengths. Mirage exactness continues to come from its own state Oracle. | Do not treat this graph/persistent-buffer optimization or its smoke evaluation as a C2 exactness oracle. |
| Mega-mHC [#56962](https://github.com/vllm-project/vllm/pull/56962) and Mega-Gate [#56266](https://github.com/vllm-project/vllm/pull/56266) are merged. The merged dispatch fix [#57874](https://github.com/vllm-project/vllm/pull/57874) restricts mHC overlap to FULL graph capture; eager warmup and PIECEWISE keep native dispatch so stream-local barriers are initialized. | Dispatch identity includes execution/capture mode and stream-owned initialization state. C2 stays on the eager native path; any later FULL-graph overlap gets a separate changed-input replay and barrier-lifetime gate. | Do not run the FULL-capture overlap path in eager/PIECEWISE or infer cross-path bitwise equivalence from its two-request smoke. |
| DeepGEMM AOT is still an open cleanup item [#42431](https://github.com/vllm-project/vllm/issues/42431): vLLM currently ships headers and JIT-compiles kernels at runtime. Broader FP8 warmup coverage [#56452](https://github.com/vllm-project/vllm/pull/56452) merged, yet V4.1 still has an open request-time Prefill compile report [#56684](https://github.com/vllm-project/vllm/issues/56684), an open missing-mHC-specialization fix [#57843](https://github.com/vllm-project/vllm/pull/57843), a combined bucketing/warmup draft [#56686](https://github.com/vllm-project/vllm/pull/56686), and a new FP8-chain draft [#57977](https://github.com/vllm-project/vllm/pull/57977) that says its FP8-output Mega-mHC variants first-use JIT per Prefill shape. | Mirage must freeze every admitted C1/C2 compile key/cubin into the Package, validate the complete set before Resident loading, and make any runtime miss a hard activation/execution failure with the missing physical key named. | Do not call startup warmup “AOT,” assume representative maximum-Prefill shapes cover dynamic split counts, or permit compile-on-miss in a serving request. |
| The old DeepSeek-V4 GB10 startup report [#52732](https://github.com/vllm-project/vllm/issues/52732#issuecomment-5480373824) is closed as resolved by the merged DeepGEMM pin update [#52035](https://github.com/vllm-project/vllm/pull/52035); its reporter explicitly withdrew the proposed blanket SM121 exclusion. V4.1 still has an open page/state-geometry blocker [#56461](https://github.com/vllm-project/vllm/issues/56461), and both proposed bundles [#56509](https://github.com/vllm-project/vllm/pull/56509) and [#57028](https://github.com/vllm-project/vllm/pull/57028) remain open. Alternative [#57292](https://github.com/vllm-project/vllm/pull/57292) is a draft that says not to merge it standalone because the pinned DeepGEMM page-32 dependency is missing. The open SM121 report's exact-shape follow-up [#54125](https://github.com/vllm-project/vllm/issues/54125#issuecomment-5447254673) records corruption despite a positive family capability gate; scale-format routing also has open fix [#57512](https://github.com/vllm-project/vllm/pull/57512). | Probe each physical operation on the packaged SM121 artifact. Kernel admission includes architecture, exact M/N/K and page geometry, compression ratio/state count, scale representation, dtype and toolchain/build identity; reject only the unavailable key. | Do not copy the stale blanket “disable DeepGEMM on SM121” conclusion, but never treat an architecture-family gate, a newer pin, or a short serving smoke as proof for every V4.1 physical shape. |
| Long-Prefill/DSpark corruption [#56771](https://github.com/vllm-project/vllm/issues/56771) and its proposed scratch fix [#57388](https://github.com/vllm-project/vllm/pull/57388) are both open. Open scratch-bound fix [#57918](https://github.com/vllm-project/vllm/pull/57918) derives live Prefill pages from host sequence bounds, includes the reserved page and preserves contiguous dequantization strides rather than allocating by block-table capacity. Graph-capture null-block NaNs [#57156](https://github.com/vllm-project/vllm/issues/57156) have an open fix [#57158](https://github.com/vllm-project/vllm/pull/57158), validated on GB10 but not merged. The 1M-context SM120 field report [#56700](https://github.com/vllm-project/vllm/issues/56700) is useful operating evidence, not an upstream contract. | C2 stays eager, single-stream and non-speculative. Before long Prefill or graphs, require scratch sized from live logical extents plus explicit reserved pages, preserve physical stride, keep Prefill/decode scratch disjoint, enforce a finite null block after capture, and run changed-input plus long-context differential tests on the exact SM121 Package. | Do not size work from allocation capacity, compact away a required physical stride/reserved page, or treat a field report/open target fix as certification of graph replay, speculative decode or 1M Prefill. |
| Encoder-side SWA bounded replay [#56227](https://github.com/vllm-project/vllm/pull/56227) is merged and defaults on for V4.1 Model Runner V2. After a prefix hit at `H` it recomputes `[H-128,H)` and explicitly makes hit output non-bit-identical to a cold run; `kv_load_failure_policy=recompute` also has a documented stale replay-boundary gap. | Exact mode and its Oracle disable bounded replay or treat every hit/replay state as a separately named approximate policy. C2 starts cold at position zero, so its present gate is unaffected. | Do not copy the default-on policy into Exact mode or substitute GSM8K parity/noise for token- and state-exact cold-versus-hit validation. |
| Several cited design probes remain non-landed: PP relay #56223 and Engram prefetch #56357 are closed without merge; their current PP replacement [#56439](https://github.com/vllm-project/vllm/pull/56439) is open. Decoder replay #56752 is closed without merge, compact decoder Prefill [#57281](https://github.com/vllm-project/vllm/pull/57281) and encoder-only Mooncake Prefill [#57872](https://github.com/vllm-project/vllm/pull/57872) remain drafts. | Retain these as dependency/lifetime test inventories only. The next implemented step remains the full-row, central layer-execution baseline with distributed Expert owners. | Do not copy their generic-code feature checks, handoff APIs, approximate row selection or unmerged placement policy into Mirage's public/runtime contract. |
| The SM120 compatibility report [#47266](https://github.com/vllm-project/vllm/issues/47266) records several independent cases where a broad architecture/configuration gate selected an unsupported physical implementation: an SM90-only CUTLASS block-scaled GEMM, SM100-only `fp8_einsum`/MQA-logits paths, an invalid cooperative Top-K launch, and warmup that ignored the model's own DeepGEMM-disable decision. | Provider admission belongs to the model Plugin and is keyed by the complete physical operation: architecture, exact shape/page geometry, operand/scale layout, execution mode, workspace and build identity. Every admitted key is executed on the target during Package qualification. | Do not implement `if Blackwell`/`major >= ...` as proof that a provider works, and do not silently cross-provider fallback after Package activation. |
| The 2×GB10 DeepGEMM report [#49905](https://github.com/vllm-project/vllm/issues/49905) found that vLLM warmed only 2 of 24 DeepGEMM entry points; an unseen `fp8_einsum` shape could first load its module hours into serving. The broader zero-JIT tracker [#49349](https://github.com/vllm-project/vllm/issues/49349) confirms that warmup coverage is an explicit per-provider task, not a property implied by model startup. | A Mirage Package contains every admitted cubin and physical key. Activation must load/resolve all required modules and entry points before accepting a session; a request-time key miss or driver module load is an error. | Do not call representative-shape warmup AOT, and do not permit a new token count to synthesize or lazily load a kernel during a request. |
| The loader-finalization correction [#57733](https://github.com/vllm-project/vllm/pull/57733) shows that DeepSeek shared-Expert scales are order-sensitive: a generic per-layer quantization hook can consume/repack the checkpoint layout before a model-specific finalizer derives its own layout. Lazy `forward()` finalization also makes reload and graph lifetime unsafe. | Mirage keeps this model-specific transformation in the Adapter's offline Build transaction. It consumes admitted source layouts once, publishes every derived operand with provenance, and only then publishes the root. Generic Runtime consumes immutable final operands and never finalizes or repacks weights. | Do not add a generic Runtime finalizer interface, a `did_finalize` flag, or a launch-time repair path. If another checkpoint family needs a different order, its Adapter declares and proves that order. |

This delta does **not** change the C2 route. The merged additions are chiefly
SM100 and long-context performance paths; the target-specific SM121 geometry,
graph and JIT-completeness fixes remain open. C2 therefore stays one contiguous
two-token prompt, one serialized session, full-row/eager execution, AOT-frozen
physical keys and an exact numerical Oracle before any sparse/graph/P-D variant.

### Local consequence

That conservative route exposed two local physical-provider mismatches rather
than a Generic Runtime defect: C2 reduction geometry and the BF16 cuBLAS
algorithm differed from the pinned PyTorch execution. After matching the
observed providers, Mirage's C2 Package is exact for all 40 layer outputs,
final logits/greedy and all 420 unique Expert routes; see the
[native C2 receipt](../../reports/deepseek-v41-flash-admission-20260919/modelruntime-batched-prefill2-native/receipt.json).
The next C16 Oracle expands the working set to 1,737 unique `(layer, Expert)`
blocks, so its physical keys will be measured independently rather than inferred
from C2 or copied from an SM100 vLLM path.

### Focused delta: speculation and two-node EP (checked 2026-09-22 SGT)

No cited SM121 geometry, long-Prefill, DeepGEMM AOT or loader-finalizer blocker
changed state during this refresh. The material additions are below; evidence is
classified so an open field report is not promoted into an upstream-confirmed
root cause.

| Official evidence / state | Evidence strength | Mirage decision |
| --- | --- | --- |
| DSpark non-causal attention fix [#57432](https://github.com/vllm-project/vllm/pull/57432) merged 2026-09-17. vLLM had passed the padded width (256) instead of the 133 valid keys into softmax and inherited causal visibility for a non-causal draft window. The PR's GB200 tests recovered acceptance, but explicitly did **not** establish exact greedy-output equivalence or long-context behavior. | **Confirmed upstream bug and merged fix.** The faulty metadata semantics have a regression; GB10 and exactness remain unproven. | **Defer** MTP/DSpark/speculative decode beyond the eager C16 exact gate. Later adopt its invariants—valid length distinct from padded capacity, explicit draft visibility and replay-refreshed metadata—and require token/state equality with speculation disabled. |
| DSpark startup failure [#56443](https://github.com/vllm-project/vllm/issues/56443) closed 2026-09-16 after the reporter reproduced and validated open fix [#56448](https://github.com/vllm-project/vllm/pull/56448): profiling synthesized `max_num_seqs * draft_width` rows beyond the speculator buffer even though normal scheduling enforced a token budget. As of this check, #56448 is still open. | **Confirmed failure and validated root cause; fix not merged.** It is a profiling/warmup admission bug, not evidence that Marlin or the later surfaced mapping call was faulty. | **Avoid** treating warmup success as proof that runtime shapes are admitted. A future speculative Plan must separately bound target tokens, draft query rows and mapping buffers; Package qualification executes the maximum admitted tuple without allocation, JIT or fallback. |
| Async EPLB issue [#57883](https://github.com/vllm-project/vllm/issues/57883), opened 2026-09-21, reports a two-node EP16/NIXL deployment silently ceasing rearrangement while health and completions stay green; the pending-result handshake has no progress timeout and continues cross-node collectives. The official [EP deployment guide](https://github.com/vllm-project/vllm/blob/main/docs/serving/expert_parallel_deployment.md) documents two-node DP+EP and defaults `use_async` to true. | **Open field report, not yet an upstream-confirmed root cause.** The guide establishes a supported topology, not DeepSeek V4.1/GB10 liveness or exactness. | **Avoid** async EPLB in Mirage's first two-node gate. Keep static Expert ownership and bounded request/reply with per-peer deadlines, progress counters and fail-closed health. **Defer** online expert migration until stalled-rank and partial-transfer recovery are acceptance-tested. |
| The local-MegaMoE selector [#57220](https://github.com/vllm-project/vllm/pull/57220) closed without merge on 2026-09-21; its proposed fast path was limited to SM100 plus fully local NVLink EP and explicitly excluded remote DP, Ray, speculation and microbatching. Separately, open GB10 report [#46253](https://github.com/vllm-project/vllm/issues/46253) says eager TP2 works while host-staged cross-node all-reduce inside graph capture faults, and its prototype graph break still produced incorrect replay. | **Non-landed scope guard plus an open hardware field report.** Neither proves that all vLLM multi-node execution is broken; together they show local-kernel eligibility and graph-safe transport are separate capabilities. | **Adopt** only explicit per-operation/provider and transport capability keys in the native seam. **Avoid** an `is_blackwell` or `multi_node=true` shortcut and do not expose vLLM's DP/EP/EPLB controls through Mirage's stable ABI. **Defer** TP/DP/EP collectives and graph capture; the first two-node route remains central eager execution plus static Expert owners. |

Thus C16 remains eager, serialized and non-speculative. The two-node milestone is
not "vLLM-style EP": it is the smaller existing owner protocol, with static
placement and observable failure. Speculation, online rebalance and graphable
cross-node collectives each need an independent exactness and liveness gate.

### C16 determinism correction (checked 2026-09-22 SGT)

The official streamed TP2 script is a semantic reference, but one arbitrary
execution of its CUDA providers is not a stable bytewise golden. With identical
script, checkpoint, token IDs, TP2 topology and eager settings, Mirage observed:

- two independent `--stop-layer 11` runs were byte-identical and matched the
  native Mirage trajectory through layer 11;
- the earlier 40-layer run first differed after layer 11;
- a fresh 40-layer run first differed after layer 3, only for token 9 at that
  boundary, and eventually selected a different greedy token;
- layer-3 token 9 had the same six selected Experts, but Top-K order changed
  from `[172,297,53,141,332,354]` to `[172,297,53,332,354,141]`.

This is evidence of an unstable reference-provider trajectory, not proof of a
specific kernel root cause. It would be incorrect either to chase whichever
full run happened last or to relax every numerical gate.

The corresponding upstream warnings are narrower but directly useful:

| Official evidence | Mirage consequence |
| --- | --- |
| Open batch-invariance bug [#57016](https://github.com/vllm-project/vllm/issues/57016) shows fused-MoE output can depend on batch composition, quantization scale scope and token-count-selected kernels even when dense linears remain invariant. | Provider identity includes the admitted batch/row geometry and quantization scope. A correctness receipt must repeat the same physical case; a single successful greedy response is insufficient. |
| Open Marlin issue [#52525](https://github.com/vllm-project/vllm/issues/52525) shows equivalent within-Expert token order can change BF16 outputs. | Canonicalize and record token/Expert order at the Adapter/Plugin boundary. Never use set equality alone as a byte-exact MoE Oracle. This issue is analogous evidence, not an attribution of Mirage's layer-3 split to Marlin. |
| V4.1 performance RFC [#56506](https://github.com/vllm-project/vllm/issues/56506) attributes most single-stream launch count to mHC bookkeeping and shows shared/routed Expert overlap or fusion is strongly geometry-specific. | After C16 exactness, profile Mirage's native path for mHC launch count and serialized shared/routed work. Add a specialized kernel only behind the existing physical-key seam and only with a differential gate; do not add a generic Runtime branch. |

The corrected acceptance route is therefore:

1. retain per-operation byte-exact Oracles where the pinned provider is itself
   reproducible;
2. freeze one deterministic canonical full-layer path, including route order,
   reduction tree and physical provider identity;
3. require that canonical path to reproduce byte-for-byte twice;
4. compare the canonical path against repeated official executions with a
   separately stated numerical/route/greedy agreement gate;
5. never replace the canonical receipt merely because a new official run took
   another legal floating-point trajectory.

Until that canonical C16 reference is frozen, the candidate remains unqualified
even though the current native run matches two independent 12-layer executions.

### C16 / Plugin admission delta (checked 2026-09-22 SGT)

These findings refine the physical Plugin seam; none justifies a new Generic
Runtime API or identifies the cause of Mirage's observed C16 divergence by
itself.

| Official evidence / status | Proven scope | Mirage action |
| --- | --- | --- |
| Merged Mega-Gate integration [#56266](https://github.com/vllm-project/vllm/pull/56266) and [current V4/V4.1 source](https://github.com/vllm-project/vllm/blob/main/vllm/models/deepseek_v4/nvidia/model.py) use `GateLinear + top-k` for a 384-Expert gate at `M <= 16`, but `bf16_mega_gate` at `M > 16`. Upstream correctness checked exact Expert IDs, routing weights only at `rtol=1e-3, atol=1e-4`, and deliberately avoided ambiguous top-k boundaries. | **Confirmed merged dispatch boundary, not a confirmed output bug or bitwise-equivalence result.** | Treat C16 and C17+ routing as distinct physical cases. The exact gate compares C16 alone with the first 16 rows of admitted C17/C32 cases—IDs, weights, order and downstream bytes—or pins one qualified router provider across the admitted range. Do not let an unrelated co-batched row silently change the Exact provider. |
| The [SM12x sparse-indexer selector](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/layers/indexer_topk.py) falls back from unsupported cooperative Top-K to `persistent_topk`. Open [#55122](https://github.com/vllm-project/vllm/pull/55122) demonstrates on GB10 that the stock kernel's output order varies and a tied boundary can vary the selected set, but the author explicitly withdrew the claim that this explains the motivating full-model failures. Separately, open issue [#54945](https://github.com/vllm-project/vllm/issues/54945) and fix [#54948](https://github.com/vllm-project/vllm/pull/54948) isolate request-to-request variation to an atomic FlashInfer NVFP4 MoE finalize on GB10; neither is a DeepGEMM/V4.1 attribution. | **Target-hardware kernel evidence; both fixes remain open and the full-model scope is deliberately limited.** | Exact mode requires deterministic selection order **and** a fixed-order Expert combine/finalize. Test identical routes repeatedly, including ties and changed batch shape. Do not import #55122's complex kernel before it is needed, use an atomic finalize, or cite either report as Mirage's root cause. |
| Open fix [#57092](https://github.com/vllm-project/vllm/pull/57092) completes already-cited #57016: online per-tensor FP8 MoE chose one activation scale across all co-batched tokens, and enabling per-token scales exposed a launcher bug that used expert 0's scale or read past a 1-D/singleton scale buffer. Its eager BS1-vs-BS8 regression fails on main and passes with the patch on SM120 and independently on H20. | **Cross-architecture validated open fix for online FP8 Triton experts, not for V4.1's MXFP4/DeepGEMM path.** | Put activation-scale scope plus value/scale shape and element strides in the physical key and receipt. For every admitted FP8 provider, compare a row alone and unchanged inside C16/co-batches. Do not allow batch-wide dynamic scaling in Exact mode or assume logical dtype/shape determines scale addressing. |
| Open V4.1 mHC fix [#53055](https://github.com/vllm-project/vllm/pull/53055) guards `mhc_pre_broadcast_tilelang` because main still reaches a DeepGEMM prenorm projection when the capability predicate is false. Its current revision was validated on GB10 for `T={1,7,128}`, `H={4096,5120}` by forcing that predicate false; the Torch fallback was selected and stayed finite, with worst relative L2 0.078% versus DeepGEMM. | **Validated guard/fallback mechanics on GB10; the PR is unmerged and does not prove that current GB10 disables DeepGEMM or establish full-model exactness.** | Admit and freeze the mHC-pre provider as its own physical operation during Package build, then qualify its C16 bytes/numerics. Do not infer all mHC or all DeepGEMM support from an architecture flag, and do not add a request-time fallback branch to Generic Runtime. |
| Merged capability fixes [#57866](https://github.com/vllm-project/vllm/pull/57866) and [#57867](https://github.com/vllm-project/vllm/pull/57867) reject monolithic MoE backends that receive global Expert IDs while holding only local weights, or cannot consume required token/hash-routing inputs. Open GB10 fix [#57946](https://github.com/vllm-project/vllm/pull/57946) shows another interface hole: FlashInfer b12x indexed Expert state with the valid padding sentinel `-1`, causing an MMU fault. | **The two capability rejections are merged; the b12x sentinel fix has a direct GB10 reproducer but remains open.** | A routed-Expert Plugin declares ID namespace, ownership map, token/hash inputs, active-row mask and sentinel semantics. Activation rejects a provider that cannot consume the full contract. Generic Runtime must not infer that no all-to-all means all Experts are local, remap model routing, or assume `-1` is universally safe. |
| Open reports [#52291](https://github.com/vllm-project/vllm/issues/52291) and [#57423](https://github.com/vllm-project/vllm/issues/57423) show distributed FlashInfer autotune deadlocking when ranks enter different tuning rounds or only rank 0 hits a persisted tactic cache; #52291 reproduces deterministically on multi-node GB10 without GPUDirect, while proposed opt-out [#52292](https://github.com/vllm-project/vllm/pull/52292) is still open. | **Repeated field failures with proposed fixes, not merged upstream guarantees.** | Keep compilation/autotuning offline. Before activation collectives, every rank resolves the same ordered physical-key manifest and compares its digest; phase progress has deadlines and names the missing rank/key. Do not branch a collective lifecycle on a per-rank cache hit or run synchronized online tuning/JIT in the two-node service. |

The immediate path remains the smallest one: qualify a fixed eager C16 Plan and
its exact providers first. Batch-dependent router substitution, alternative
selectors/finalizers, padded routing and distributed activation are separate
Plan/provider gates, not hidden flexibility in the runtime seam.
