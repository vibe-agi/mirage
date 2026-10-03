# DeepSeek-V4.1: output-invariant speculative decoding (design note, V3, 2026-10-02)

Status: design and cost model. Nothing is built or measured yet.
Source: V10 §14 (`~/.cache/mirage-scratch/v10/v10-report.md`). It finds a draft at 37% of decode steps (prompt lookup, nmin 2, nmax 5, k = 4), 1.79 accepted per verify, and a projection of ×1.18–1.33 on int10. The checkpoint has no MTP layers.

## 1. Contract

**Speculation never changes an output byte.** With speculation on, the token stream, the logits of every emitted token and the session state equal the non-speculative run bit for bit, for greedy and for seeded sampling. The S1 gate (C1 digest 5bf092c5cb94, generation16, W2 92eecee1/18524) runs unchanged with speculation on.

How the contract holds:

1. **Row identity.** Each row of a w-row verify forward (w = 1 + k ≤ 5) performs, for its position, exactly the arithmetic of today's one-row decode step at that position. Rows share only weight and Expert reads.
2. **Position-keyed sampling, already in place.** The M7 sampler draws with Philox4x32-10, key = seed, counter = absolute position (`deepseek_v4_ffn/sampler.hpp` §7). So the token drawn at position p from bit-identical logits is the same whether or not the step was speculative.
3. **Acceptance.**
   - Row j sits at position p0 + j and holds draft token d_j; d_0 is the real next input.
   - Draw t_j from row j's logits.
   - If j < w − 1 and t_j = d_{j+1}, row j + 1's input was right: continue.
   - Otherwise emit t_0 … t_j and stop.
   - Emitted tokens are exactly the ones sequential decoding would emit. There is no rejection-sampling correction, because acceptance is equality with the drawn sample. Greedy is the special case.
4. **Exact rollback.** Rows after the last accepted one leave the session state byte-identical to "never run" (§4).

**Not covered by the contract: Expert cache residency.** A verify forward pins its resident-only Blocks (V7 v7j, `acquire_set(keys, required)`). While pinned they can't be eviction victims, so a required miss in the same call may evict a different Block than the non-speculative run would.
- Only LRU touches and LFU scores are guaranteed unchanged.
- Outputs never depend on residency, so this affects speed only.
- The gates compare tokens, logits and session state, never cache contents. Don't add a cache-state equality check to them.

## 2. The verify forward is a short layer-major span

**The M-row prefill path already has the row identity we need.** It is gated per row against the C1 decode:
- V5 attention side: `tests/v41_prefill_attention_test.cu` checks every row and every state byte equal to M composed C1 decode steps, for M in {1, 17, 256, 4096} and p0 in {0, 1000, 1001, 20000, 131000}.
- V6 FFN side: Router twin; W4A8 grouped GEMM equal to the owner-subset decode per row; ascending-id FP32 accumulation.
- `prefill_driver` executes a span layer-major through ports.

**A verify forward is that driver on one span** [p0, p0 + w), with every row a full row (no projection or window-only rows). It differs from prefill in five places:

| | prefill span | verify span |
|---|---|---|
| rows | ≤ S per super-chunk | w ≤ 5 |
| Expert admission | streaming ring, all rows demand | cache admission (decode LRU/LFU). Row 0 demands, so a miss is paged in. Rows ≥ 1 are **resident-only** (§3) |
| output | last row's state (decode_last) | final norm + LM head for **every** row, then the sampler per row |
| checkpoints | periodic | none. A per-forward journal instead (§4) |
| issued by | rank 0's PREFILL link frame | a new VERIFY link frame carrying the w input tokens. Rank 1 follows; both ranks draw identically from the same all-gathered logits, so both accept the same prefix |

**Drafting:** prompt lookup over the slot's token history (prompt plus generated), on rank 0's host.
- Suffix n-gram match, n from 5 down to 2, most recent earlier occurrence, k = 4.
- k adapts to recent acceptance and to the Expert union (§5).
- When no draft exists, run the normal one-row decode step unchanged. That covers 63% of steps.

**Phases:**
- **P0 (correctness):** run the existing M-row kernels at M = w.
- **P1 (speed):** add wide-row decode twins where the M-row kernels are slow at tiny M. Each must be row-identical to the m1 twins:
  - FP8 GEMV m ≤ 5: one weight read, w accumulators with each row's chain unchanged;
  - FP4 Expert m ≤ 5 over the union;
  - gemvx LM head and wo_a at w rows;
  - per-row act_quant and the mHC dot.

## 3. Miss-aware truncation with no extra collective

**What it does:** a speculative row must never page in an Expert. Truncating needs the decision on both ranks, but residency is rank-local, and a per-layer exchange would cost about 40 collectives (≈ 2 ms).

**Local rule instead:**
- After route(L), a rank that finds an owned Expert of a speculative row j not resident marks row j *invalid* from layer L on. It excludes the row from that Expert's row list, so there is no read, no wait and no stall.
- The row's FP32 partial is then incomplete. After the all-reduce, row j is wrong on **both** ranks, in a deterministic way.
- By causality, rows i < j never read row j: their attention sees the prefix and rows < i. They stay exact.
- Rows > j may be contaminated. The accept loop never reaches them, because it stops at the first invalid row.

**Exchange, once per forward:** the invalid masks (w bits per rank) ride on the LM-head FP32 all-gather, appended to each rank's half.
- The effective limit is J = min over ranks of the first invalid row.
- Acceptance runs over rows < J. Row J − 1's draw is the bonus token.
- Row 0 is never invalid; it demand-pages, as decode does today.

**Requirement on the attention and Indexer side:** an invalid row may carry NaN or Inf. It must stay row-local and must not fault. Top-k ties and candidates are per row.

## 4. Rollback journal (rejected and invalid rows)

**What needs restoring.** A row at position q writes:
- the window ring slot q mod 128;
- compressed KV and index-key rows when a ratio-2 or ratio-1 block completes;
- the ratio-2 compressor tails;
- the layer-20 candidate state;
- the Engram token cache;
- per-step outputs (top-k lists, mHC).

After a rollback to position p0 + a, the next stepwise decode must find every byte it reads as if the rejected rows never ran. Two cases:
- **Ring slots and compressor tails** of the rejected positions overwrote data the future still reads: ring slot q mod 128 held position q − 128. **These are journaled.** Before the forward, copy, per layer, the w ring slots the span will write (w × 1 KiB) and the tails (8 KiB at ratio-2 layers): about 0.25 MB per forward, device to device. Restore the rejected ones after acceptance.
- **Compressed KV, index rows and Engram cache entries at positions ≥ p0 + a** are rewritten before anything reads them, because a compressed row is visible only once its block completes. They need no journal. **V5 is to confirm this for every state tensor**, especially the layer-20 candidates and the top-k state.

The existing checkpoint `capture(position, layer)` (ring rows plus tails) is this journal at w-row granularity. Reuse its copy kernels.

## 5. Cost model, all-hit (rows like the next tokens)

**Basis:**
- int10 all-hit one-row step: 49.5 ms (S1 gen16 warm).
- Split from the full-clock real-TP2 profile (window2, 2,080 kernels per step), scaled to int10:
  - FP8 weight GEMVs ≈ 18.5 ms;
  - FP4 routed Experts ≈ 12 ms;
  - cuBLAS-replay twins (LM head, wo_a, Router, compressor) ≈ 7.5 ms;
  - NCCL ≈ 7 ms;
  - small per-row kernels (norms, mHC, act_quant, RoPE, attention at short context) ≈ 3 ms;
  - idle and host syncs ≈ 1.5 ms.
- Expert union per forward from V10 §14.3: ×2.20 at w = 3, ×3.12 at w = 5.

| component | w = 1 | w = 3 | w = 5 | scaling assumption (to measure) |
|---|---|---|---|---|
| FP8 GEMVs (weights read once) | 18.5 | 20.4 | 23.1 | ×1.10 / ×1.25: w FMAs per byte; may turn compute-bound at w = 5 |
| FP4 Experts (union) | 12.0 | 26.4 | 37.4 | union bytes; bandwidth-bound |
| gemvx twins | 7.5 | 7.9 | 8.6 | ×1.05 / ×1.15 |
| NCCL | 7.0 | 7.7 | 8.4 | latency-bound; payload ×w |
| per-row kernels | 3.0 | 4.8 | 6.6 | about ×1.6 / ×2.2 (batched per launch) |
| idle, host syncs | 1.5 | 1.5 | 1.5 | same kernel and sync count |
| **forward (ms)** | **49.5** | **≈ 69** | **≈ 86** | |

**Long context:** the per-row attention and Indexer work grows. At 16–64K that adds about +0.3–0.5 ms per extra row, unless the Indexer's key reads are shared across rows (V5).

**Effect on the all-hit part,** using V10's acceptance (k = 4: draft at 37% of steps, 2.79 tokens per verify forward):
- time per step = 0.63 × 49.5 + 0.37 × 86 ≈ 63.0 ms, for 1.66 tokens;
- **≈ 37.9 ms per token, against 49.5 (×1.31)**.
- k = 2 gives the same: 0.57 × 49.5 + 0.43 × 69 over 1.53 tokens ≈ 37.7 ms.
- Miss stall (≈ 11 ms per token on int10) is unchanged at best: row 0's misses as today, rows ≥ 1 resident-only.
- **Expected end to end: ×1.2–1.3 (16.5 → about 20–21 tok/s).**

**The two numbers that decide it,** measured in the first GPU window:
1. FP4 cost per union block (t_blk), with the M-row W4A8 path against a wide decode twin.
2. The wide FP8 GEMV at w = 3 and 5 against w = 1 (c_row).

**A cheap lever if the union dominates:** truncate the draft where a row would add more than N new owned blocks. The acceptance gain per row falls with depth (V10: 45% overall at k = 4), while union growth per row is roughly constant.

## 6. Gates

1. **Kernel gates, zero tolerance.**
   - Every wide-row twin equals its m1 twin per row: random, absorption and edge-code data, w = 1..5.
   - The prefill attention gate extended to w = 2..5 at ring-wrap, compressed-block and index-source boundaries (V5).
2. **Rollback gate.** Speculative spans with forced rejection after every row index 0..w−1 must give session state (all tensors, all layers) byte-identical to the stepwise run at the same accepted position.
3. **Token-stream gate.**
   - Spec on vs off must be byte-identical, greedy and seeded sampling (t = 1, p = 0.95), on gen16, W2 (128), a 2K-context continuation and a 16K-context continuation.
   - Draft sources: prompt lookup; an *oracle* draft from the reference stream (full acceptance); and a *corrupted* oracle (rejection at every row index).
4. **S1 gate with speculation on.** C1, gen16 and W2 with their frozen digests and tokens. With a fixed short prompt few drafts exist, so the oracle-draft run is the one that exercises the path.
5. **e2e.** Claude Code 6/6 with speculation on. Report decode tok/s, acceptance and invalid-row truncations.

## 7. Split

**V3 (decode runtime, integration):**
- the VERIFY link frame;
- drafting and the accept loop in the replica;
- the verify-span mode of the driver: cache admission, resident-only speculative rows, the invalid mask, the LM head and sampler per row;
- wide-row decode twins (FP8, FP4 union, gemvx LM head and wo_a);
- all gates.

**V5 (attention and Indexer per row):**
- the M-row attention at w ≤ 5, mid-session;
- small-M cost and, if needed, a small-M schedule;
- row-local behaviour of invalid rows;
- the state audit and journal of §4 (which tensors, which slots, save and restore).

**Other owners:**
- **V7:** a store call that acquires resident blocks only and never issues I/O (the existing `acquire(..., allow_io = false)` path, non-throwing).
- **V8:** the driver's verify mode hooks (its file); I write it with V8's review.
- **V11:** a speculation on/off switch in the serve env, and e2e reporting of acceptance.

**First GPU window (about 20 min, service stopped):**
- all-hit verify forward at w = 1, 3, 5 with the P0 path (M-row kernels), on v2f, at contexts 0, 16K and 64K;
- microbenchmarks of the FP8 GEMV and FP4 Expert at w = 1..5.

## 8. P1 design delta (2026-10-02, after the int11 vbench)

**Measured (P0, context 0, all-hit, both ranks within 0.1%).** C1 decode step 50.1 ms. M-row span through the prefill driver:

| w | 1 | 3 | 5 |
|---|---|---|---|
| span (ms) | 92.1 | 124.3 | 145.0 |

- The span costs about **+42 ms fixed** over the decode, then about 13 ms per extra row.
- At w = 5 the state equals five stepwise decode steps byte for byte.
- With V10's acceptance, P0 would be about 53 ms per token on drafted steps, against 50. It does not pay.

**Where the fixed cost can be.** Two candidates, not yet separated (the next window's nsys of vbench at context 0 does that):
1. **The driver's structure, ≈ 1 ms per layer.** Each layer has:
   - two host syncs: Router counts, and end-of-layer `synchronize()`. The GPU idles while the host launches the next layer's attention.
   - one store call per Expert (stream admission, a mutex);
   - release_layer;
   - span setup: Engram prefetch, begin_chunk, embed.
2. **Small-M kernel shapes.** V5 estimates 0.6–0.9 ms per layer on the attention side against 0.45 for the C1 node. On the FFN side, W4A8 per-Expert GEMMs run at M ≤ 5.

**Two ways to build P1.** Both keep row identity by construction, i.e. only kernels already gated as row-identical to the C1 decode.

| | X: w-row decode Plan | Y: decode-structured span executor |
|---|---|---|
| what | rank-local Plan capacity 8. Every tp2_local op gets a tokens ∈ 2..8 path (tokens = 1 unchanged); ModelRuntime run(w) | V8's driver in verify / small-span mode: span-only plan, one acquire_set per layer (v7j), no end-of-layer sync (release behind an event, lever 3a), V5/V6 entries as today |
| removes | driver structure (1) | driver structure (1) |
| kernel shapes (2) | needs row-identical multi-row kernels per op: new wide twins, or V5/V6 entries called from the Plugin | same kernels; the wide twins drop in per entry where nsys shows them slow |
| Package / Plan | V2: new Plan variant (capacity 8, workspaces, index_topk [8, 512]); new stages and activations; C1 decode then runs inside a capacity-8 Plan | none |
| C1 risk | every tp2_local op touched (tokens = 1 path kept, but contracts change) | none: the decode path is untouched |
| serves tiny prefill turns (lever 3) | yes for ≤ 8 rows, as state-only w-row steps (a 21-row turn = 3 forwards) | yes: it *is* the prefill path, at any row count |
| effort | large: Plan + Plugin (≈ 13 ops) + runtime + V2 rebuild | medium: driver mode (V8) + glue (V3) |

**Recommendation: Y first, X only if nsys shows the M-row kernels, not the driver, carry the fixed cost.** Even then, the cheaper move is to put the wide twins behind the V5/V6 entries; the Plan doesn't need to change.

**Work that is the same under X and Y,** started now, CPU only:
1. **Host side (V3, tp2_serving):**
   - prompt-lookup drafter: suffix n-gram, n = 5..2, most recent earlier occurrence, k ≤ 4, adaptive;
   - the VERIFY link opcode: values = [k, draft…];
   - the accept loop with per-row draws at positions p0 + j through the M7 sampler: Philox(seed, position), so it is invariant by construction;
   - per-rank invalid masks, exchanged on the LM-head all-gather;
   - V5 journal restore(accepted) per layer;
   - counters.
2. **LM head over w rows:** the storage twin with w x-rows and one weight read, the same per-row gemvx chain.
3. **Gates:**
   - row identity: w ∈ 1..8 against w C1 steps;
   - forced rejection after each row, against V5's journal;
   - token-stream on/off, greedy and seeded, with prompt-lookup, oracle and corrupted-oracle drafts;
   - S1 with speculation on.

**Lever-3 note.** Under Y, the small-span mode is lever 3 (a) for every tiny prefill turn. Turns of tens of rows pay the same ~42 ms fixed cost today, so whatever removes it for verify removes it for them.

### 8.1 Interfaces between the parts (Y), each buildable and gated on its own

Both ranks run the same calls with the same arguments, so the collective sequence is identical. Rank 0 decides; rank 1 replays the VERIFY command.

**(A) Small-span / verify mode of the driver (V8, `prefill_driver.{hpp,cpp}`; it is also lever 3a for tiny prefill turns).**
```cpp
struct SpanRequest final {
  std::uint64_t position;   // p0 = the session position
  std::size_t rows;         // w, 1..8
  bool verify;              // true: rows >= 1 are speculative (resident-only Experts, journal kept, no checkpoints)
};
struct SpanResult final {
  std::size_t valid_rows;   // this rank's first invalid row (w if none); row 0 is never invalid
  double milliseconds;
};
SpanResult PrefillDriver::run_span(const SpanRequest&, std::span<const std::int64_t> tokens);
void PrefillDriver::rollback_span(std::size_t accepted);  // verify only; 1 <= accepted <= w
```
- **Per layer:**
  - one Router;
  - per-Expert row lists of the span;
  - one `ExpertStorePort::acquire_layer(layer, keys, required)`, with keys = this rank's touched owned Experts, row 0's first, i.e. v7j `acquire_set(keys, required)`. A non-null pointer is a pinned block valid until release.
- **Invalid rows:** a row j ≥ 1 with an owned route at nullptr is invalid from this layer on. That's rank-local and sticky. Its routes are dropped before the Expert launches.
- **Sync and release:** no end-of-layer synchronize. The layer's lease is released behind an event recorded after combine (lever 3a).
- **Journal:** the V5 attention call of a verify span sets `journal` / `journal_bytes` (v5c; driver-owned buffer, `mirage_v41_prefill_journal_bytes(layer, w)` per layer).
- **Engram token cache:** the driver also saves the w entries `state.engram.token_cache[p0 .. p0 + w)`.
- **`rollback_span(e)`:** `mirage_v41_prefill_journal_restore(args_L, e)` for every layer, restore of the Engram token-cache entries ≥ p0 + e, then `set_position(p0 + e)`.
- **After a non-verify span** (a tiny prefill turn): nothing is kept beyond the normal state; the position is p0 + w.
- **Gates (V8):**
  - small-span prefill equals the stepwise decode: `--prefill-gate` cases with N ≤ 8 and odd p0;
  - forced rejection: run_span(verify) with rows marked invalid by a test hook, then rollback_span(e) for every e, must leave the state digest equal to e stepwise steps.

**(B) Final rows and LM head over w rows.**
- **V5 entry**, `prefill_v41.hpp`: `mirage_v41_prefill_final_rows(prefill, hc [w][4][5120], pre_mix [w][4], norm_weight, out_bf16 [w][5120], w, stream)`. The decode final_norm node per row: glue `hc_pre`, then `rmsnorm`, both cubins row-invariant.
- **V3 entry**, `decode_gemvx_v41.h`: `mirage_v41_lm_head_bf16_rows(x [w][5120], w_bf16, logits, ld_logits, rows, w, stream)`. It reads the weights once, with the same Tx 16 / V 1 chain per row as `mirage_v41_lm_head_bf16`. w = 1 is the existing kernel, unchanged.
- **Gate (V3):** row identity against w calls of the m1 twin, and against the cuBLAS FP32 reference.

**(C) Logits, masks and acceptance (V3, glue in `prefill_bindings.cpp` plus `tp2_serving/speculation.hpp`):**
- The LM head writes each rank's vocab half per row. **One** FP32 all-gather of [w][64640 + 1] per rank: the extra word is the rank's `valid_rows`. Both ranks read J = min(valid_rows) from it.
- The M7 sampler draws t_j from row j at position p0 + j for j < J.
- `accepted_rows(inputs, drawn, J, stop)` → e.
- `rollback_span(e)`. The engine emits t_0 .. t_{e−1}; the next input is t_{e−1}.
- **Gate:** token-stream identity, on against off, greedy and seeded:
  - prompt lookup;
  - an oracle draft (all accepted);
  - a corrupted oracle (rejection at every row index);
  - a forced-invalid hook (truncation).

**(D) Drafter and the VERIFY command (V3, `tp2_serving`):**
- `PromptLookup` with nmin 2, nmax 5, k 4: an incremental n-gram index, truncation in O(1), stale entries rejected by comparison. **Done:** `speculation.hpp`, plus `tests/speculation_test.cpp` checking it against a direct scan (72,000 checks).
- **Where it lives (v3s6):** inside `tp2_serving`'s `ReplicaSlotModel` and `SessionReplica`; **the SessionEngine is unchanged**.
  - On a one-token step whose history has a draft, the slot model runs one verify forward and returns t_0.
  - The engine's next `run()` calls, while they feed exactly the accepted drafted inputs, are answered from that verify with no forward.
  - Any other call (a different token, a new request, truncate, reset, fork, select, a model command, close) first commits the rows served so far. Rows the engine never consumed (a stop token, the token budget) are dropped.
  - So the engine's history and the state always agree, and the engine sees exactly the sequential tokens.
- **Link:**
  - `session_verify` (512): values = [w, d_0 .. d_{w−1}, (last drawn token), (3 sampling words)]; the rows stay provisional.
  - `session_commit` (1024): values = [e, t_0 .. t_{e−1}]. Rank 1 checks e against its own acceptance bound and the drawn tokens against its own.
- **Checkpoints:** a checkpoint wanted at the verify position is taken first. Rows are capped at the slot capacity and at the next checkpoint boundary, so checkpoints land where sequential steps put them.
- **Switches** (both ranks, fail closed): `MIRAGE_V41_SPECULATE=0|1` (default 0; off means the decode path is byte-identical to today), `MIRAGE_V41_SPEC_K` (default 3, 1..7), `MIRAGE_V41_SPEC_NMIN` (default 2, 1..5; nmax 5). Defaults follow V10 §14.6: nmin 2, k = 3.
- **Toy gate** (`session_replica_test`, local ASan/UBSan run): token streams and final histories are identical, speculation on against off, greedy and sampled, with and without forced truncation. The test covers requests, a continuation, a rollback with replay, a fork and a slot switch; both ranks replay everything, and forwards drop (146 → 72 to 125).
