# DeepSeek-V4.1-Flash-1017: the DSpark drafter and DSpark verify on TP4 (design, M8, 2026-10-21)

Status: design, inventory, layout and a CPU-checked reference. Nothing native is built or measured.
Parent plan: `docs/plans/deepseek-v41-tp4-dspark.md` (§3 TP4 layout, §3.1 colsplit4, §6 DSpark).
Speculation contract: `docs/plans/deepseek-v41-speculative-decode.md` (§1 contract, §4 journal, §6 gates,
§8.1 interfaces). Source of the semantics: the official 1017 `inference/model.py` (sha256 `e5decd76…`),
`DSparkBlock`, `DSparkAttention`, `DSparkMarkovHead`, `DSparkConfidenceHead`, `Transformer.forward`
(`main_hidden`) and `Transformer.forward_spec`.

Code:
- `src/mirage/adapters/deepseek_v41_dspark.py`: inventory, TP-N shards, per-rank bytes, per-step cost
  model (`python -m mirage.adapters.deepseek_v41_dspark <checkpoint> [--headers]`).
- `runtime/experiments/deepseek_v41/official_reference/dspark_reference.py`: the reference drafter,
  the recorder and the agreement gate.

## 1. What the drafter computes

Notation: B = 5 (`dspark_block_size`), W = 128 (`window_size`), d = 5,120, V = 129,280.

**Input from the target.** For every target row at position q (prefill, one-row decode or verify row):
`main_hidden[q] = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39))`, [3 d] BF16, where `h_L` is the
hc stream ([4, d] BF16) at the *attention input* of layer L (after the previous layer, before layer L's
`hc_mixes`); `mean_hc` is `h.mean(dim=2)` in BF16. In TP4 the hc stream is replicated, so every rank has
these rows locally; no transfer.

**Drafter state per slot.** Per drafter layer s ∈ {0, 1, 2} (layer ids 40–42): a ring `kv_s` of W rows of
[512] holding `main_kv` (BF16 values after the FP8 act_quant round trip), plus the position held by each
ring slot. Nothing else: the block rows' own KV is never cached.

**Window update (`append_main`) for positions q ∈ [start, start + n).**
```
main_x[q]   = main_norm(main_proj(main_hidden[q]))              # stage 0 weights, FP8 GEMM
main_kv_s[q] = act_quant(rope(kv_norm_s(wkv_s(main_x[q])), q))  # per drafter layer s
kv_s[q mod W] = main_kv_s[q]
```
`main_x` is used only here: the drafter sees the target only through this window. Only the last
min(n, W) rows of an append can ever be read, so only they are computed (prefill: ≤ 128 rows).

**Draft step (`draft(t)`) at anchor P (the last appended position).**
1. Block ids `[t, noise, noise, noise, noise]` (noise = 128,799) at positions P+1 .. P+5; x = the target's
   embedding of the ids, expanded to 4 hc copies; identity pre-mix.
2. Three `DSparkBlock`s: mHC (`hc_mixes`/`hc_pre`/`hc_post`), attention, MoE.
   Attention per block row: q from `wq_a → q_norm → wq_b` (64 heads × 512, RoPE at the row's position),
   keys/values = the valid window entries (positions max(0, P−127) .. P) plus the five block rows'
   `act_quant(rope(kv_norm(wkv(x))))`. **Non-causal inside the block:** every row sees all five rows.
   Then the inverse RoPE, `wo_a` (8 groups), `wo_b`.
   MoE: `Gate` over 128 experts (`sqrtsoftplus`, selection bias, top-3, normalized, ×1.5; `bias_vl` is
   never used: drafts are text), the routed FP4 experts plus the FP8 shared expert, SwiGLU limit 10.
3. Head: `hc_pre` with the last pre-mix, `mtp.2.norm`, the **target's** `head` (FP32 math) over the five
   rows → logits [5, V].
4. Five **sequential** Markov steps, i = 0..4: `bias_i = markov.head(markov.embed(tok_i))` (rank 256,
   FP32 logits over V), `logits_i += bias_i`, `tok_{i+1} = sample(logits_i)`, with tok_0 = t. Draft
   d_{i+1} = tok_{i+1} is the guess for position P+2+i.
5. Confidence: `c_i = proj_fp32(cat(x_i, markov.embed(tok_i)))` per row (x before the norm), a logit.

Official decode (`forward_spec(t, main_hidden[P], P)`) is exactly "append row P, then draft(t)". The
official prefill (`start_pos = 0`) is "append rows 0 .. n−1" and returns nothing.

## 2. The multi-token update rule

The official decode handles one position per call. After a verify at p0 with w = 1 + k rows keeps
e rows (1 ≤ e ≤ w; Mirage's `commit(kept)`), the rule is:

1. **Window:** `append_main(main_hidden[p0 .. p0+e−1], p0)`: each committed position q writes
   `kv_s[q mod W]` from **its own** row's `main_hidden[q]`, with RoPE at q. Rows e .. w−1 are never
   written (their main_hidden belongs to rejected inputs).
2. **Anchor:** P = p0 + e − 1.
3. **Next block:** ids `[t_{e−1}, noise × 4]` at positions P+1 .. P+5 = p0+e .. p0+e+4, where t_{e−1} is
   the token the target drew at the last kept row (the next input). Drafts d'_1..d'_5 are guesses for
   positions p0+e+1 .. p0+e+5.
4. **Next verify:** w' = 1 + k' rows at positions p0+e .. p0+e+k' with inputs `[t_{e−1}, d'_1 .. d'_k']`.

A one-row decode step is the case e = 1 (one row appended). Prefill is the same rule with start = 0
(or start = the turn's first position for a continuation turn).

**Why this equals sequential DSpark.** The window after the update depends only on the committed
(position, main_hidden) pairs, which are the ones sequential decoding produces (verify rows are
row-identical to one-row decode). The block attends to the window and to its own rows only; no state
of an intermediate block survives. So e single-step official calls and one e-row update leave the same
window and produce the same last draft. `test_multi_row_update_equals_single_row_updates` checks this
bit for bit for e = 1..6 (CPU-override), and `test_matches_official_forward_spec` checks the single step
against the unmodified official `forward_spec`, including ring wrap (prefill 13 > W = 8 in the tiny model).

**Truncation and gaps.** `truncate(L)` (session truncate, a rollback below the committed position,
prefix reuse) keeps the ring entries of positions < L that are still in the ring and marks the rest
invalid; invalid slots enter the attention index list as −1 (the official `sparse_attn` skips them).
Drafts are then worse until 128 new positions are appended; outputs are unaffected.

## 3. TP4 layout (rank r ∈ 0..3)

Inventory (index sha256 `74b0686a…`): **2,401 `mtp.*` tensors, 7,932,874,632 B**, in shards 44–46 of 48:

| Component | Bytes | Tensors per stage |
| --- | ---: | --- |
| Routed experts (3 × 128, MXFP4 I8 + UE8M0/32) | 7,219,445,760 | w1/w3 [2,304, 2,560] + [2,304, 160], w2 [5,120, 1,152] + [5,120, 72] |
| Attention (FP8 + UE8M0 32×32) | 380,229,120 | sink, wq_a, q_norm, wq_b, wkv, kv_norm, wo_a, wo_b |
| Markov head (stage 2) | 132,382,720 | embed, head [129,280, 256] BF16 |
| Shared expert (FP8) | 106,272,000 | w1/w2/w3 |
| main_proj + main_norm (stage 0) | 78,730,240 | main_proj [5,120, 15,360] FP8 |
| mHC | 11,797,128 | hc_{attn,ffn}_{fn [24, 20,480], base, scale} F32 |
| Router | 3,935,232 | gate.weight [128, 5,120] BF16, bias, bias_vl (unused) |
| Norms, confidence | 82,432 | attn/ffn norms, stage-2 norm; confidence proj [1, 5,376] BF16 |

Shared with the target (no drafter bytes): `embed.weight` and `head.weight` (1,323,827,200 B each,
the target's vocab quarters). The three `gate.bias_vl` tensors are inventoried and never read.

| Tensor | Placement | Rank r holds | Why |
| --- | --- | --- | --- |
| attn_sink, wq_b | heads | 16 heads (wq_b rows [8,192 r, +8,192)) | official ColumnParallel, as target |
| wo_a | groups | 2 groups (rows [2,048 r, +2,048)) | as target |
| wo_b | K | columns [2,048 r, +2,048); R4 FP32 | as target |
| wq_a, q_norm, wkv, kv_norm, norms, mHC, router | replicated | all | as target; inputs replicated |
| routed experts | colsplit4 | W1/W3 rows 5/5/4/4 tiles ([0,640) [640,1280) [1280,1792) [1792,2304)), W2 rows [1,280 r, +1,280) | target §3.1 over 128 experts |
| shared expert | four ways | W1/W3 576 rows, W2 1,280 rows (32-row blocks) | target SHARED_SPLIT, fused into the gathers |
| main_proj | output rows | [1,280 r, +1,280) + one BF16 all-gather of [e, 5,120] | 19.7 MB instead of 78.6 MB read per step; each output keeps its full-K dot product |
| main_norm | replicated | all | needs the whole row (after the gather) |
| markov.embed | **replicated** (66 MB) | all | 5 single-row reads per step; a vocab split would add a collective inside each of the 5 sequential steps |
| markov.head | vocab quarter | rows [32,320 r, +32,320) | 16.5 MB instead of 66 MB per sequential step; the step's exchange is the argmax gather it needs anyway |
| confidence proj | replicated | all | 10.7 KB; inputs replicated |
| embed / head | target shards | vocab quarters | official sharing |

**Resident bytes per rank (source MXFP4 expert format):** ranks 0/1 **2,199,094,920 B**, ranks 2/3
**1,931,708,040 B** (experts 1,938.6 / 1,671.2 MB; attention 115.7 MB; Markov 82.7 MB; shared 26.6 MB;
main_proj 19.7 MB; mHC 11.8 MB; router 3.9 MB). One routed expert per rank: 5,048,320 B (ranks 0/1),
4,352,000 B (ranks 2/3), full 18,800,640 B. If M2 stores drafter experts in the NVFP4 colsplit layout
(16-element E4M3 scales + 2 scalars per projection), add ~6% (full block 19,910,656 B).

## 4. Per-step cost on TP4

`draft_step_cost()` in the adapter; rank 0, greedy, worst-case expert union U = 15 per stage (5 rows ×
top-3, all distinct):

| Read per rank per draft step | MB |
| --- | ---: |
| Target LM head quarter, 5 rows, one pass | 331.0 |
| Routed experts, 3 stages × U × 5.05 MB | 227.2 (U = 9: 136.3) |
| Attention (3 stages) | 115.7 |
| Markov head quarter × 5 sequential steps (+ 5 embed rows) | 82.7 |
| Shared expert quarters | 26.6 |
| main_proj rows | 19.7 |
| mHC, router, norms, confidence, embed row | 15.8 |
| **Total** | **818.7** (U = 9: 727.8) |

At the measured 230–250 GB/s: ≈ 3.0–3.6 ms of reads. Ranks 2/3 read 787 MB (U = 15).

**Collectives per draft step: 16** (latencies from plan §1):

| Collective | Bytes per rank | Calls | ≈ µs |
| --- | ---: | ---: | ---: |
| embedding row of t (R4 BF16, one non-zero) | 10,240 | 1 | 28 |
| main_proj rows → main_norm (all-gather) | 2,560 × e | 1 | 23 |
| wo_b partials (R4 FP32: all-gather + ordered fold) | 102,400 | 3 | 3 × 55 |
| colsplit SwiGLU activations + shared (BF16, padded to 640 + 576) | 12,160 | 3 | 3 × 27 |
| colsplit output columns + shared | 25,600 | 3 | 3 × 31 |
| Markov step: (max value, index) all-gather | 8 | 5 (sequential) | 5 × 22 |
| **Total** | | **16** | **≈ 500** |

The five Markov steps are a serial chain: each is a 16.5 MB GEMV over the rank's vocab quarter, a local
argmax and an 8-byte all-gather (≈ 70 + 22 µs), ≈ 0.45 ms in all. Coupled sampling (§5.7) adds M7b's
candidate exchange to each sampled step (one 8,256-byte block gather, + one 8-byte slot gather at
top_p = 1) instead of a full FP32 logits gather.

**Estimate:** ≈ 4–5 ms per draft step including ~0.5 ms collectives and launch overhead (CUDA graph per
(e, k) shape), against T-A's ≤ 34 ms one-row target step. Levers, in order: a drafter-only FP8 twin of the
LM head quarter (331 → 166 MB; drafts are not bit-gated, the reference stacks measured 1.4 → 0.7 ms);
fusing the embed-row R4 into the main_proj gather; capping U by skipping rows past the confidence cap.

## 5. Verify integration

### 5.1 Step sequence (one slot, both ranks in lockstep)

```
commit(e) of the previous verify (or a one-row step: e = 1)
  → drafter.append_main(main_hidden rows 0..e−1 of that forward, p0)       # window update
  → drafter.draft(t_{e−1})                                                # 5 drafts + 5 confidences
  → k = confidence_k(c, 0.1, k_max = min(5, rows the replica allows − 1))
  → k = 0: one-row decode of t_{e−1}; k ≥ 1: verify [t_{e−1}, d_1..d_k] at p0' = p0 + e (w = 1 + k ≤ 6)
  → accept by position-keyed draws, commit, repeat
```
- The target forward (verify span or one-row decode) must **export main_hidden for every row** it runs:
  w × 15,360 BF16 (≤ 184 KB) kept on device until the commit. Prefill spans export their last ≤ 128 rows.
- The drafter runs on all four ranks (it is TP4-sharded). Its inputs (committed rows, t_{e−1}) and its
  arithmetic are rank-identical (R4 everywhere), so all ranks get the same drafts and the same k. Rank 0
  still sends the drafts in VERIFY; followers check them against their own (a mismatch is a fault).
- Lockstep: followers must know when to run the drafter. Proposal: a `session_draft` flag on the step,
  VERIFY and COMMIT frames ("run the draft step after this state update"), set by rank 0 when DSpark is
  on for the slot and the request continues. No new frame.

### 5.2 Accept rule and output invariance

Unchanged from the speculation contract: row j at p0 + j holds input d_j; t_j is drawn by the M7 sampler
(Philox4x32-10, key = seed, counter = absolute position) from row j's logits; accept while
t_j = d_{j+1} (`accepted_rows`), stop on the first mismatch, invalid row, stop token or budget. Emitted
tokens are t_0 .. t_{e−1}, exactly the sequential ones. The drafter only chooses d_j, so its arithmetic is
free; **verify rows must stay row-identical to one-row decode** (spec doc §1).

### 5.3 Rollback and journals

- **Target:** the existing per-forward journal (ring slots and compressor tails of rows ≥ e, Engram
  token-cache entries) and `rollback_span(e)`, unchanged.
- **Drafter: no journal.** It is written only at commit, with committed rows; rejected rows never touch
  it. Its state per slot is 3 × 128 × 512 BF16 = **393,216 B** (or 202,752 B as FP8 + UE8M0 scales:
  the values are already FP8 round-tripped) plus the slot→position map.
- **Session operations:** truncate → `truncate(L)` (§2); fork → copy the 393 KB; slot switch → nothing
  (state is per slot); checkpoint/prefix restore → store the drafter state with each session checkpoint
  (393 KB) or restore it as all-invalid (drafts degrade for ≤ 128 tokens, outputs unchanged).

### 5.4 Choosing k and the fallback

- Survival of the prefix of length j: `a_j = ∏_{i<j} sigmoid(c_i)` (the paper's confidence head is a
  sigmoid of a linear projection over `[h_k ; W_1[x_{k-1}]]`, calibrated per position by Sequential
  Temperature Scaling at training time; the serve applies the sigmoid only). c_i belongs to draft d_{i+1}.
- **k rule (updated 2026-10-22 from arXiv 2607.05147 §scheduler, SGLang's production rule):** at batch
  size 1 choose k ∈ 0..5 maximising the expected tokens per unit time
  `(1 + Σ_{j≤k} a_j) / T(k)`, where T(0) is the plain decode step time and T(k) the verify-step time at
  k + 1 rows (drafter step + verify span + protocol), **self-measured** by the serve as an EMA per k from
  the step trace (seeded from the W0/W1 phase split: T(0) ≈ 30 ms, T(k) ≈ T_verify(k+1 rows) + T_draft).
  The former `∏ ≥ 0.1` cap stays only as a sanity bound (never draft below it). Reference implementation:
  DeepSeek's DeepInfer (`csrc/engine/mtp_varlen.hpp`, `MTPVarlen::schedule`): a measured decode-time curve
  per row count, a median-tracked slope correction, candidate tokens ranked by cumulative confidence,
  the row budget maximising expected tokens / step time; confidence = `sigmoid(clamp(logit / T, ±60))`
  with T = 1.0 per position by default (`DEEPINFER_DFLASH_CONFIDENCE_HEAD_TEMPERATURE`), max 5 drafts
  (`DEEPINFER_USE_NEXTN_DECODE`). Then the replica's caps:
  `max_verify_rows` (6), slot capacity, next checkpoint boundary.
- k = 0 → the normal one-row decode (no verify), which still appends its row to the drafter.
- The C′ controller (`adaptive_spec.hpp`) keeps its fault-gate role; its EMA k is replaced by the
  confidence cap (its `observe(accepted, drafted, draft_hit)` stays for reporting).
- Sampled requests: greedy drafts by default (correct, lower acceptance); **coupled drafts** (V2, §5.7,
  `MIRAGE_V41_DSPARK_COUPLED=1`): the M7 sampler applied to the drafter's logits with the request's
  sampling words at the draft's own position, so the drafter's and target's draws share the same Philox
  uniform.

### 5.5 Feature bits and frames

- Resident bank hello: `speculate` (16) already gates VERIFY/COMMIT. Add **`dspark` (32)**: the rank
  holds the drafter package and runs draft steps on `session_draft`. Both must be advertised by all
  four ranks; otherwise DSpark is off for the session (fail closed, no mixed sessions).
- VERIFY values: `[w, d_0 .. d_{w−1}, (last drawn), (sampling)]` as today; COMMIT `[e, t_0 .. t_{e−1}]`.

### 5.6 Early draft steps (M14, `MIRAGE_V41_FOLLOWER_AHEAD=1`, default 0)

Without it, followers start the draft step only when rank 0's COMMIT arrives (0.3–1 ms command hop on
the ring), and rank 0 waits for them in the drafter's first collective (6.4 ms in service vs 5.2 ms in
replay). With it, **every rank** (rank 0 included) runs the draft step right after a DSpark VERIFY over
the verify's `bound` accepted rows (anchor `p0 + bound − 1`, token `t_{bound−1}`, main_hidden rows
0 .. bound−1 of the verify's export); all ranks leave the verify's last collective together, so the
drafter's collectives start in step. The target's state is untouched (its COMMIT stays rank 0's):
`bound` is rank-identical (same drawn tokens, span head's all-gathered usable rows, shared rule), so
the collectives pair on every rank.

- Wait cases: everything rank 0 does that a follower cannot predict (frontend cancel, EOS / budget stop,
  session switch with or without carry, truncate / fork / reset, sampling change, close) resolves the
  pending verify first, so the next non-HEALTH frame after a VERIFY is always its COMMIT; the
  unpredictable part is `e ≤ bound` only. VERIFY (k is rank 0's), RUN (followers already draft
  immediately after the step) and joint banks are unchanged.
- Undo: before the early step each rank saves what it overwrites (drafter slot map + the ring rows at
  slots `(p0 .. p0 + bound − 1) mod W`; `DsparkDrafter::save_rows`). COMMIT with `e = bound`: the early
  drafts are the slot's. `e < bound`: COMMIT carries **`session_redraft` (16)**; every rank restores the
  saved rows (exactly the pre-step state) and runs the draft step over the `e` kept rows, as without the
  flag. Followers check the flag against their own decision before any collective.
- Bank feature **`draft_ahead` (64)** (requires `dspark`); the hello must match on all ranks (a mixed
  session would unbalance the drafter's collectives), else negotiate fails closed.
- Nothing protocol-visible changes: positions, steps (close proof), digests, emitted tokens; T(k)
  keeps its parts (verify + commit; the draft step is timed on its own). Counters: `early_drafts`,
  `redrafts` in the `[v41-speculation]` line.

### 5.7 Coupled drafts for sampled requests (V2, `MIRAGE_V41_DSPARK_COUPLED=1`, default 0)

A sampled request's draft d_{i+1} (position P + 2 + i) is drawn with the request's sampling rule over the
drafter's biased logits of row i, with the Philox uniform of that absolute position: the **target's own
sampler definition** (`backends/deepseek_v4_ffn/.../sampler.hpp`), so when the drafter's distribution
equals the target's at that position the two draws coincide. The drafted token feeds the next step's
Markov bias (the chain is the coupled one). Output invariance is unchanged: acceptance is still equality
with the target's draw (§5.2). Greedy requests keep the argmax chain byte for byte.

- **Exchange (cheapest exact one):** M7b's TP candidate exchange, reused unchanged
  (`mirage_deepseek_v4_sample_tp_local/merge/scan/finish`, `mirage_token_sampler`). Per sampled Markov
  step on every rank: the local kernel also stores this rank's biased quarter (`markov_local_values`,
  same pair/embed bits) → the 8-byte pair gather (it IS M7b's all-reduced local-argmax header) → the
  greedy select (fallback token) → header + device SamplerParams (`markov_sample_prepare`, position
  P + 2 + i) → `tp_local` (keys, ≤ 1,024 listed candidates + exact rest mass) → one block gather
  (8,256 B per rank) → `tp_merge` → [`tp_scan` + 8-byte slot gather + `tp_finish`, only when top_p ≥ 1,
  the only case with an owner-scan decision; host rule on the request's words, so every rank runs the
  same collectives] → `markov_sample_finish`. Resolved and owner-scan draws are **exactly** the
  target sampler's full-vocab draw from the same logits (glue test); the full-exchange fallback (a
  nucleus reaching below the listed prefix: flat distributions with top_p < 1) keeps the greedy token
  instead of the 517 KB per-step gather M11 removed (drafts are not bit-gated). +2 collectives per
  sampled step (+3 at top_p = 1), ≈ +0.2–0.3 ms per draft step; greedy steps unchanged.
- **Scratch:** the Plan's Markov workspace (4,352 B) is pinned, so the exchange uses an instance-owned
  ≈ 0.55 MB device scratch allocated by the plugin's `create` when the env is set (no Plan / package
  change, no re-bind). One per instance: draft steps are serialized on the serve thread.
- **Sampling channel:** `ActivationInput::dspark_sampling` (shared with the serve). The drafter bridge
  writes the request's words (v4_sampler's decoding) right before `draft_step` and resets to greedy
  right after (RAII); `markov.i` reads it at launch (the draft step is not graph-captured). A sampled
  launch on an instance without the scratch fails closed.
- **Words on every rank (wire unchanged):** `ReplicaDraftRequest::sampling` carries the words of the
  frame that drew the anchor token: rank 0's `step()` argument / the follower's RUN words; a VERIFY's
  words are kept in the pending verify for the COMMIT's draft step, M14's early step and its redraft.
  `want == false` (prefill pieces) never carries words. Bank feature **`dspark_coupled` (128)**
  (requires dspark + sampling), set from `ReplicaHooks::draft_coupled`: a mixed configuration fails the
  hello (a coupled Markov step runs other collectives). Followers still check rank 0's VERIFY drafts.
  Counter: `coupled_drafts=` in the `[v41-speculation]` line; ready line `V4.1 DSpark: ... coupled=1`.
- **Measurement:** `MIRAGE_V41_DSPARK_REPLAY_SAMPLING=<T>,<top_p>,<top_k>,<seed>` replays a trace with
  coupled drafts (outputs `<stem>.coupled.native-rank<r>.*`); on an M1 trace recorded from a request
  sampled with the same parameters and seed, its `accepted_k5` is that request's coupled acceptance
  exactly (without the variable: greedy drafts against the same sampled stream). The offline model
  `tp4/dspark_coupled_estimate.py` (the M1 traces are greedy and carry no target logits: the target is
  modelled) predicts on code (T = 1, top_p = 0.95) accepted drafts at k = 5 2.27 → 2.46 (greedy request
  2.51), prose 1.19 → 1.24 (1.35); T = 0.6: code 2.45 → 2.53, prose 1.31 → 1.34.

## 6. Gates

1. **Drafter agreement (this module's gate):** the native TP4 drafter against
   `dspark_reference.py record` on the same recorded trace (tokens + main_hidden from the target), greedy:
   **≥ 99% equal draft tokens** over all anchors and all five rows (`dspark_reference.py compare`); report
   row-0 agreement and the confidence max-abs difference too. Drafts are not bit-gated.
2. **Speculation on/off token identity:** spec doc §6 gates 1–5 with DSpark drafts (greedy and seeded
   t = 1, p = 0.95; gen16, W2, 2K and 16K continuations), plus the oracle and corrupted-oracle drafts and
   forced rejection at every row index (rollback gate, drafter state compared too after truncate).
3. **Reporting:** tokens per verify, k distribution, first-draft hit rate, fraction of one-row
   fallbacks, draft-step ms, verify ms and tok/s (code and prose prompts; the reference stacks report
   ~2.0–2.3 tokens/step prose, ~3.7–3.9 code at k = 5 with the 0.1 cap). `dspark_reference.summarize`
   gives the offline numbers from a trace.

## 7. Running the reference

CPU (tests, CPU-override):
```
DEEPSEEK_V41_OFFICIAL=<dir with the 1017 inference/> PYTHONPATH=src:<torch deps> \
  python3 -m pytest -q runtime/experiments/deepseek_v41/official_reference/test_dspark_reference.py \
  tests/test_deepseek_v41_dspark.py
```
GPU (main session, one GB10, official TileLang kernels, source-verified 1017; ≈ 12 GB: drafter 7.9 GB,
embed 1.3 GB, FP32 head 2.6 GB; reads only the `mtp.*`, `embed.weight` and `head.weight` payloads):
```
cd runtime/experiments/deepseek_v41/official_reference
python3 dspark_reference.py record --official <dir with inference/ of 1017> \
  --checkpoint <1017 checkpoint dir> --trace trace.pt --output drafts.pt --device cuda
python3 dspark_reference.py compare drafts.pt native_drafts.pt
```
`trace.pt` = `{"tokens": int64 [N+1], "main_hidden": bf16 [N, 15,360], "prefill": L}`.

## 8. Open questions

- **M1:** a trace producer: tokens and per-row `main_hidden` from the world-4 reference (the official
  `Transformer.forward` already returns it) for a code prompt and a prose prompt.
  *M1 built (branch `dspark/m1-trace`, runbook `deepseek-v41-dspark-m1-trace.md`):* the serve's M6
  export is the producer. `MIRAGE_V41_MAIN_HIDDEN_TRACE=<dir>` (rank 0) appends one fixed record per
  committed position (slot, position, fed token, produced token, run begin, kind, bf16 [15360]) from
  `replica_hooks`' step (session output 3), prefill (`PrefillResult::main_hidden`, last ≤ 128 rows) and
  verify/commit (`SpanResult::main_hidden`, committed rows); `official_reference/main_hidden_trace.py`
  converts one request's sequence to `trace.pt` (zeros below the exported tail: the recorder keeps only the
  last 128 rows). Host steps (enable, prompts, convert, record) are the integrator's; not yet run.
- **M2:** drafter package scope `dspark`: expert format (source MXFP4 vs NVFP4 colsplit4 blocks), the
  main_proj row split, the Markov head vocab split, the replicated Markov embedding; whether `wo_a` is kept
  FP8 or folded BF16 (+8.4 MB per rank).
  *Decided (M2, `deepseek_v41_dspark_package.py`, `build_package.py --phase tp4-dspark`):* experts in the
  source MXFP4 colsplit4 slot format (the target's `derive_tp4_expert_packages`, keys `(40 + stage, expert)`,
  384 blocks of 5,050,368 B); every other tensor a byte-exact Resident view in the target's Resident Package
  format with the §3 placements (`main_proj` rows, `markov.head` rows, `markov.embed` replicated); `wo_a`
  stays FP8 + UE8M0 (no dtype change in the package; a fold, if wanted, is a kernel-side decision).
  `model/dspark/plan-stub.json` lists the Resident operands in pack order and is the Plan contract for M3.
- **M3a (the drafter rank Plan, `deepseek_v41_dspark_plan.py`, `compile_deepseek_v41_dspark_rank_plan`).**
  *Decided:* one Plan execution = one draft step for one slot (`forward_spec` under the §2 rule), 26 nodes:
  `window.main_proj` → `window.append` → `embedding` → per layer 40..42 `attention`, `ffn_prepare`, `router`,
  `experts`, `ffn_finish` → `draft_norm` → `lm_head` → `markov.0..4` → `finish`; schema 2 outputs
  `output.dspark.drafts` i64 [5], `output.dspark.confidence` f32 [5]. **Positions:** no position buffer;
  `ResidentLaunchV1.position` = the anchor P (the last committed row, the official `start_pos`),
  `ResidentLaunchV1.tokens` = E = valid rows of `input.main_hidden` (capacity W = 128: prefill seeds its last
  ≤ 128 rows through the same step; decode/verify commits use E ≤ 6); row i is position P−E+1+i, ring slot
  q mod 128, `state.dspark.slot_position[s]` = q + 1 (0 = empty, so zero-initialized state is all-invalid);
  block rows at P+1..P+5. *M3c:* the ModelRuntime reads `tokens × top_k` route ids of a routed node and caps
  a step at the route buffers' rows, so every drafter domain declares `routed_domains[].rows = 5` (the
  fixed-rows domain mode, Plan schema 2 optional field): the Runtime routes 5 × 3 ids and launches the
  Expert node (and the store's Window) with `tokens = 5` whatever E is, and bounds a step's `tokens` by the
  largest input capacity (W). **State:** `state.dspark.kv.{40,41,42}` BF16 [128, 512] + the slot map i64 [128]
  = 394,240 B per slot, session-state like the target's rings. **Operands:** M2's `plan-stub.json` list in
  pack order as an exact prefix, then the two shared target views (`resident.embed.weight.rank{r}` BF16,
  `resident.head.weight.rank{r}` FP32 — the target Plan's descriptors): the Plan validator closes node
  operands over the list, so they cannot be omitted. **Routed domains:** layers 40..42, experts 0..127,
  top-3, owned whole, `deepseek_v41.fp4_routed_expert.colsplit4.v1` / `fp4-e2m1-ue8m0-group32-v1` (M2's
  pool binds by kernel id). **Markov:** five nodes (step index from the node id, as the target's layer
  ids): each ends in the 8-byte gather anyway, and the token/embed chain is validator-checked; the biased
  logits are not written back (greedy v1). **Confidence** recomputes `hc_pre` from the last block output
  (`final_norm.v1` does not expose the pre-norm row) and packs the five tokens into `drafts`.
  *New kernel contracts (M3b; `kernel_contracts(geo, rank)`):* `deepseek_v41.dspark_embedding.tp4_local.v1`,
  `dspark_main_proj.tp4_local.v1` (1,280 output rows + BF16 all-gather + main_norm), `dspark_window_append.v1`
  (three rings + slot map, no outputs), `dspark_attention.tp4_local.v1` (the target's 17 window-attention
  operands; valid slots + 5 non-causal rows; R4 wo_b), `router_sqrtsoftplus_top3.v1` (128/top-3, ×1.5),
  `dspark_markov_step.tp4_local.v1`, `dspark_confidence.v1`. *Reused target kernels must additionally admit*
  (`REUSED_KERNEL_NEEDS`): capacity 5 (= buffer rows = `launch.tokens`; `supported_capacity` admitted 1/2/16),
  node ids `layer.40..42.*` (`ffn_layer` admitted < 40), top-3 route buffers, the six shared-expert operands
  as this rank's row quarters read at offset 0, the TP4 head batched over 5 rows. Workspace bytes are
  explicit per kernel (plugin formulas at the drafter's rows; provisional until M3b pins them).
  *Open items (1)–(3) of the original note are closed by M3c below.*
- **M3c (the drafter ModelRuntime in the serve; branch `dspark/m3c-runtime`).** *Decided:*
  - **Shared operands.** A Model Package root may declare `shared_operands: [view ids]`: Plan operands another
    Package of the same process serves. `verify_model_package` (Python) and `project_model_plan` /
    `activate_model_package` (native) exclude them from the Resident closure and require one
    `SharedOperandBinding` per declared view (same dtype/shape/strides/bytes, never also a Resident view,
    every binding used). `ModelRuntime::export_operand(view_id)` hands a view on with the owner of its bytes;
    `ResidentOperandSpec.shared` / `ActivatedModel.shared_operands` carry it; the drafter binds
    `resident.{embed,head}.weight.rank{r}` from the TARGET runtime of the same rank
    (`dspark::shared_operands_from_target`). The Plan is untouched (its digest ignores the root).
  - **Package.** `build_package.py --phase tp4-dspark-adopt` writes `<stage>/dspark/model/` beside M2's
    `model/dspark/`: `plan.json` (M3a compiled against the source; operands must be the stub's pack order +
    exactly `shared_target_views`), M2's Resident index with `plan_sha256`/`identity` re-pointed (views and
    `build_contract_sha256` unchanged), hard links to the resident and expert packs, `model.index.json`
    with `shared_operands`; `--phase tp4-dspark-bind --ceiling <bytes>` writes `binding.json` (every file
    hashed) and `activation.json` (1 session, the Plan's positions, pool `dspark-routed` = 384 slots
    prewarmed, demand 15, io-uring depth 384, retained-FD). Module `deepseek_v41_dspark_activation.py`.
  - **Row contract.** M3a's: `launch.tokens` = E for every node; the routed domains declare `rows = 5`
    (above), so M3b's kernels (host-side E from `tokens`) and M5's reserve pin (no new buffer, no new
    workspace) stand. The plugin admits capacity 5 for the reused glue and runs its 5 buffer rows whatever
    `tokens` is (`dspark_glue_node`: `supported_capacity`, `launch_shape` with 1 ≤ E ≤ 128, the local-mode
    one-token rule, small workspace formulas, `ffn_layer` < 43, `output_count == 0` with null `outputs`);
    the TP4 head at 5 rows runs one `cublasGemmEx(T, N, 32320, 5, 5120)` into a temporary `[4, 5, 32320]`
    layout of the logits buffer, the in-place all-gather, one copy into the cuBLAS region (free after the
    GEMM) and four 2D copies back into the logits rows (workspace unchanged at 32 MiB + 5·5120·4; the
    one-row path is byte-for-byte unchanged).
  - **Runtime API** (`serve/dspark_drafter.hpp`): `activate_drafter({activation.json, rank, shared, bank_states,
    bank_budget}, registry, platform, experts, resident)` = `activate_model_package` with a conversation bank
    of one drafter state per resident target slot (394,240 B each); `DsparkDrafter(runtime, DeviceCopy)` opens
    the one session, derives the geometry from the Plan's ports (by buffer id: `ModelSession::input_id/
    output_id`), and offers `bind(slot)`, `draft_step({P, t, E rows of main_hidden (device or host, strided)})
    → drafts[5] + confidence[5]` (sets the session position to P, runs tokens = 5; the position is the anchor,
    not a history), `recover()` after a failure (the slot's state is zeroed = all-invalid), and the state
    operations the Plan cannot express: `truncate(slot, L)` (slot-map entries of positions ≥ L → 0, pure host
    arithmetic in `dspark_window.hpp`), `clear`, `fork(from, to)` (rings + map, device-to-device),
    `checkpoint(slot)` / `restore(slot, bytes)`, `slot_map(slot)`. `DeviceCopy` is the serve's CUDA driver
    (`cuMemcpy*`, DtoD fenced by `cuCtxSynchronize`) or memcpy in the CPU tests.
  - **Serve switch.** `MIRAGE_V41_DSPARK=1` (unset/0: the serve is unchanged) + `MIRAGE_V41_DSPARK_ACTIVATION=
    <stage>/dspark/activation.json` + `MIRAGE_V41_DSPARK_BANK_BYTES`; world 4 only; activated after the target
    (and its Windows) and before the Rule H read, with the drafter image placed in device memory like the
    target's (`package_facts(activation).resident_bytes` budget). `Rank::drafter` is destroyed before the
    target runtime; `Rank::shutdown` resets it first.
  - **Tests.** `mirage_deepseek_v41_dspark_drafter_test` (CPU): the committed tiny Plan
    (`tests/fixtures/deepseek_v41_dspark/tiny_rank3_plan.json`, pinned to the compiler by
    `test_deepseek_v41_dspark_activation.py`) projected with the two views bound from a mock target runtime,
    run through the generic ModelRuntime with a mock kernel provider (integer lanes: drafts[i] = t + valid + i
    + 1, confidence[i] = valid + i/4 where valid = the window slots valid at P) and a mock Expert store (5 rows
    × top-3): steps, ring wrap, truncate/clear/fork/checkpoint/restore, failure → poisoned → recover, the
    unbanked case, the env switch. `mirage_model_package_plan_test` / `mirage_model_runtime_candidate_test`
    cover the shared-operand projection and binding; `test_model_package.py` the Python verifier.
  *What the OwnerStore / M9 must provide:* the drafter's `ExpertStoreFactory`. Today's `OwnerStore`
  hard-codes the target (384 experts, top-6, `layer_id < 40` tables, 15,360 Windows) and its constructor
  rejects the drafter's domains; the serve therefore passes a factory that refuses (before any allocation).
  M9 needs an owner store over the drafter pool with: `prepare_windows()` for the three domains
  `layer.{40,41,42}.routed` (128 blocks each, top-3; `window_of_layer_`/`selected_domains_` sized ≥ 43 or
  keyed by domain), `try_dispatch_resident` at `launch.tokens == 5` (today `!= 1` falls back to the host
  path) through the multi-row colsplit4 Window (M3b-moe), the host path's route arrays at 5 × 3, the
  colsplit4 launch with the six shared-expert operands as this rank's quarters at offset 0 (M3b-moe's
  `validate_node` admits capacity 5 / 128 / top-3), no lookahead, no route log. Step sequencing: draft steps
  run on the serve thread, strictly serialized with the target's steps (both runtimes share the NCCL
  communicator; the drafter's collectives are 16 per step), never from the speculator thread; the serve binds
  `drafter.bind(slot)` with the target's `bind_state(slot)`, calls `truncate` on session truncate/rollback,
  `fork`/`checkpoint`/`restore` with the target's, and `draft_step` after each commit with the committed
  `MainHiddenView` rows.
  *Open:* (a) resolved by M3b-glue: `create_resident` skips the one-capacity rule for `dspark_kind` nodes,
  so the reused glue (capacity 5 throughout) and the drafter kernels share one FFN plugin instance; (b) a
  second `create()` of the FFN plugin for the drafter (cubin reloads, `mirage_v41_sparse_attention_prepare()`
  twice) is untested on the GPU; (c) the drafter's bank budget and `cuda_uma_ceiling_bytes` are M5's terms
  (`--ceiling`, `MIRAGE_V41_DSPARK_BANK_BYTES`); (d) M3b-moe's colsplit4 Window admits ≤ 8 rows at top-3,
  so the remaining GPU gate for the drafter's routed nodes is the owner store over its pool (M9, above);
  (e) graph replay (`prepare_device_graph`) is one-token only and does not apply to the drafter step; (f)
  the fixed-rows domain mode (`routed_domains[].rows`) is new generic Runtime surface: the Expert node and
  the Window see `tokens = rows`, every other node the step's `tokens` (= E), and a step's `tokens` is
  bounded by the largest input capacity — the Plugins own any tighter bound (M3b's `tokens ≤ 128`).
- **M9a (drafter execution in the serve; branch `dspark/m9a-drafter-exec`, runbook
  `deepseek-v41-dspark-m9a-drafter-exec.md`).** *Done in code:* the OwnerStore generalized to the drafter's
  domain shape (layers 40..42 / 128 / top-3 / fixed rows 5; `try_dispatch_resident` at `tokens == 5` through
  the M3b-moe multi-row Window; the host route path refuses drafter domains; the target's one-token path
  unchanged), the drafter's pool prewarm + three Windows + footprint log at rank start, `{rank}` in
  `MIRAGE_V41_DSPARK_ACTIVATION`, the replay/record mode (`MIRAGE_V41_DSPARK_REPLAY` + `_OUT`: the recorder's
  step sequence on all four ranks, flat drafts files -> `dspark_replay.py import` -> `dspark_reference.py
  compare`), `DraftStepTiming` for the step cost, host adoption with `--plan` for the hosts without the
  official source. *Generic Runtime fix:* a fixed-rows domain is no longer bounded by its pool's
  `workspace.max_tokens` (M2's pools declare 1): the Runtime and the loader size its routes by the route
  buffers (the M3c design's "the Plugins own the bound"); the M3c CPU test now runs over a `max_tokens` 1
  contract. *Open until the GPU window:* the measured footprint vs the M5 reserve, the agreement numbers,
  the step cost (runbook §5).
- **M6/M9:** main_hidden export from verify, decode and prefill rows (last 128); the `session_draft`
  flag and the `dspark` feature bit; drafter state in session checkpoints.
  *M6 done (branch `dspark/m6-main-hidden`):* kernel `deepseek_v41.main_hidden.tp4_local.v1`
  (`runtime/backends/deepseek_v41_ffn/cuda/main_hidden_v41.cu`, C ABI `mirage_v41_main_hidden_mean`):
  per element `bf16_rn(((((0 + a0) + a1) + a2) + a3) * 0.25f)` in FP32 with explicit `add.rn`/`mul.rn`/
  `cvt.rn.bf16` PTX, the order torch's CUDA `mean(dim=2)` uses for a BF16 [.., 4, 5120] tensor (MeanOps,
  acc_t float, one thread per output, vt0 accumulators combined in index order, factor 1/4 exact). Decode:
  the TP4 rank Plan gets node `main_hidden` (inputs `activation.layer.{36,37,38}.output` = the attention
  inputs of layers 37/38/39, distinct buffers, no ping-pong) writing `output.main_hidden` bf16 [1, 15360]
  = session output 3 (`outputs` is the schema-2 named list: final_hidden, logits, greedy_token,
  main_hidden; TP2 Plans unchanged). The plan digest changes: the TP4 stage must be re-bound. Verify spans
  and prefill runs: `PrefillDriver` calls `ModelPort::export_main_hidden` right before layers 37/38/39's
  attention on the rows whose hc holds that layer's input ([span.window, span.end) ∩ the last ≤ 128 run
  rows; all w span rows) and reports `SpanResult::main_hidden` / `PrefillResult::main_hidden`
  (`MainHiddenView`: device pointer, rows, first_position, stride). The 128 × 15360 BF16 export (3.9 MB
  per rank) is `V41Model`'s, outside the `prefill_workspace` term (M5 books it). Open gate item: the
  reduction order is derived from torch's reduce-kernel configuration, not measured; the M1 trace
  comparison (`rows equal the reference's main_hidden`) is the gate. Not covered: the joint multi-bank
  decode driver (`joint_prepare` rows), and NaN payloads (`cvt.rn` canonical NaN vs c10's 0x7FC0).
- **M5 (memory, branch `dspark/m5-rebudget`):** *done in code; host procedure in
  `docs/plans/deepseek-v41-dspark-m5-rebind.md`.* Three resident banks, 44 demand slots (three verify-span
  Lease sets), `dspark_drafter_reserve` 2,368,809,576 B per rank derived by
  `deepseek_v41_dspark_plan.deepseek_v41_dspark_reserve_bytes` from this Plan (394,240 B of session state per
  slot × 3, the M2 pack and arena, the M6 export, 64 MiB margin) and pinned in the profile and both
  admissions. The drafter ModelRuntime must fit the reserve; M9 measures the real footprint (the margin is
  thin against CUDA graphs per (e, k) shape and the 16 collectives per draft step) and the cascade is repeated
  with a larger pin if it does not. The M6 Plan change re-points the target's Resident index
  (`build_package.py --phase tp4-reseal-resident`), as anticipated above for the drafter's own pack.
- **M9 / upstream:** the official confidence head returns a logit; the cap above assumes the reference
  stacks apply a sigmoid before `conf:0.1`. Confirm against SGLang's DSpark scheduler before tuning.
  *Settled (DeepInfer review, 2026-10-22):* `sigmoid(clamp(logit / T, ±60))`, T = 1.0; the k rule of §5.4.
- **M9b (speculation integration; branch `dspark/m9b-spec`).** *Done in code, host gates pending:*
  - **Wire** (`tp2_link.hpp`, `resident_protocol.hpp`): feature bit **`dspark` (32)**, set by a rank whose
    `ReplicaHooks` carry the four drafter hooks, requires `speculate`; a rank without it makes the hello
    differ (the pair fails at negotiation: no mixed sessions). Flag **`session_draft` (8)** on RUN / PREFILL /
    COMMIT = "every rank runs the draft step over the rows this frame committed once its state update is
    done", on VERIFY = "the inputs d_1 .. d_{w−1} are the drafter's: every follower checks them against its
    own and fails closed". The flag is admitted only on those four opcodes of a bank with the bit; an old
    bank hello (no bit 32) refuses flagged frames and otherwise behaves exactly as before. No new frame.
  - **Hooks** (`session_replica.hpp`): `draft({slot, anchor, token, rows, want}) → {count, drafts[8],
    confidence[8]}` (`want`: the token the target drew at the anchor = the next input and drafts are wanted;
    else the token fed at the anchor as a stand-in and only the window update matters), `draft_truncate(slot,
    position)`, `draft_fork(from, to, position)`, `draft_clear(slot)`; all four or none, need verify/commit
    and a resident bank. The replica names committed rows only; the serve's `dspark_bridge.hpp` maps them to
    the last export it was told about (session output 3 after a step, `PrefillResult::main_hidden` after a
    prefill piece, `SpanResult::main_hidden` rows 0 .. kept−1 after a commit), fails closed when the committed
    rows are not the exported ones, fences with `cuCtxSynchronize`, binds the slot and calls `draft_step`.
  - **Sequencing**: rank 0 flags every RUN / PREFILL / COMMIT once `enable_dspark()` ran (after `negotiate()`,
    before the warm-up, so the drafter's lazy allocations land before the ready line); both ranks run
    `hooks.draft` after the state update (anchor = position − 1, E = 1 / the piece's rows / kept). Drafts are
    kept per slot while its position stays anchor + 1 (any state change of the slot drops them). Drafter
    state operations are paired with reset / truncate / fork whenever the bit is negotiated (also with the
    lookup drafter selected: the window then just stays empty). A truncate keeps the ring rows below the
    restored position (no drafter checkpoints: the window is incomplete for ≤ 128 tokens after a rollback,
    outputs unaffected). Rows ≥ accepted never reach the drafter (the commit's draft step uses `kept`).
  - **k rule** (`DsparkSchedule`, `adaptive_spec.hpp`, rank 0 only): k ∈ 0..5 maximising
    (1 + Σ_{j≤k} a_j) / T(k); T(k) = EMA of the measured verify + commit wall at k + 1 rows (k = 0: the plain
    step) + the draft step's EMA, seeded 30/60/66/72/79/85 ms + 5 ms, unobserved k scaled from the nearest
    observed one by the seeds' ratio; `∏ ≥ 0.1` as the sanity bound; candidates cut at the first negative
    draft; then the replica's caps (`max_verify_rows`, slot capacity, next checkpoint boundary). k = 0 → the
    ordinary step (still drafting). Followers never recompute k (T is rank-local wall time): they check the
    draft tokens rank 0 sent. Counters (`[v41-speculation]` every 64 verifies and the close line): DSpark
    verifies, committed tokens per verify, k histogram, agreement per draft position (tested until the first
    mismatch), T(k), draft ms.
  - **Switches**: speculation stays off by default; `MIRAGE_V41_SPECULATE=1` with `MIRAGE_V41_DSPARK=1`
    speculates with DSpark drafts (`MIRAGE_V41_DRAFTER` defaults to `dspark` then, `lookup` keeps the
    prompt-lookup drafter for A/B; `dspark` without the drafter fails closed); `MIRAGE_V41_DSPARK_K` (1..5,
    default 5) caps k. `MIRAGE_V41_SPEC_K` stays the lookup drafter's depth.
  - **Not done / open**: the prefill tail could feed a verify of the first generated token directly (today:
    window update, then an ordinary step that drafts); `want == false` draft steps run the full block (an
    append-only drafter entry would save ~4 ms per prefill piece: M9a); `session_chunk` is never flagged (the
    TP4 serve uses layer-major prefill; a chunked serve would leave window holes); `MIRAGE_V41_DSPARK=1`
    with speculation off drops the drafter hooks (no bit 32, no state pairing: the drafter is just loaded)
    and refuses `MIRAGE_V41_JOINT_ROWS > 0` (joint steps bypass the hooks that note the exports). Checked:
    `ModelSession::run` returns only after the step's completion event (`complete(slot)` records and waits),
    so `draft_step`'s host copy of the drafts is ordered after the drafter's non-blocking stream; the target's
    export is fenced by the bridge before the draft step. The real-stack gates (spec on/off token identity
    greedy + seeded, rollback gate, cancel_continue, tokens/verify) are the integrator's GPU window, after
    M9a's OwnerStore makes `activate_drafter` succeed.
- **M9c (concurrency; branch `dspark/m9c-concurrency`).** *Done in code + CPU gates; live A/B pending.*
  - **Root cause of the interleaved collapse** (1.13 tokens/verify live, 1.04 in the CPU replay): the replica
    has one pending verify, and every call that concerns another slot committed it with only the rows served
    so far (`select()` → `resolve()`, and `ReplicaSlotModel::set_sampling()` → `resolve()`, which the engine
    calls on every cursor switch). The cursor frontend advances requests round-robin, one token each, and
    with run-ahead the verify is even started by the run-ahead step, so at the switch exactly one row (t_0)
    had been served: kept = 1 whatever k was. Drafter, bridge and per-slot window state were correct (their
    exports are consumed by the commit before the switch; the window per slot is a bank state).
  - **Fix (carry)**: on a switch the verify's slot keeps every row its request will consume: row j ≥ 1 if
    j < bound, j < `remaining` and none of t_0 .. t_{j−1} is an EOS, from the engine's new
    `SlotModel::set_stop_rule(eos_ids, remaining)` (before every run that wants a token, the run-ahead
    feed included; state-only runs get none). Those rows are committed (the
    COMMIT frame is unchanged; followers replay it as before) and the unserved ones are served later by
    `take_pending` without a forward. Rows a request leaves unconsumed (cancel) settle when the engine
    diverges: restore the best checkpoint ≤ the consumed position and replay the slot's fed tokens
    (`ReplicaSlotModel` keeps them), the engine's own rollback contract. Joint banks never carry.
    `MIRAGE_V41_SPEC_CARRY=0` restores the old behaviour (rank 0 only).
  - **Policy**: under round-robin each request's rate is 1 / (Σ of every request's time per token), so the
    per-request k rule is also optimal while interleaved (batching rows of several requests in one forward
    would change that: joint decode, not available with DSpark). `MIRAGE_V41_DSPARK_CONCURRENT_K` (0..5,
    default 5 = no cap) caps k while another slot did token work within the last 8 events (0: plain steps,
    draft steps continue so the window stays complete). An append-only window update needs a separate
    drafter Plan entry (the Plan has one execution: block + head + chain), still open.
  - **k rule**: an unobserved verify k is estimated from the nearest observed verify k (never from T(0):
    T(1) was 2 × T(0) after a tie went to k = 0, so k = 1 never ran); T(0) times only the plain steps the
    rule chose (not the first step after a prefill or a slot without drafts). Followers report their own
    T(k)/draft walls in the periodic `[v41-speculation]` line (T(0) stays the seed there), plus
    `carries / carried_rows / settles / concurrent_caps`.
  - **Engine (exp15b follow-up)**: a request that ends after an unconsumed run-ahead step (cancel after the
    yield) left the model one position past the committed history; a continuation keeping the whole history
    then ran one position late (silent wrong output, speculation on or off; reproduced in the CPU test). The
    slot is now marked and the next request truncates to its kept prefix (its `reused` is the restored
    length then). Gate: cancel_continue.
  - **Costs to watch**: a settle replays from the best checkpoint at or below the consumed position (with
    interval 8192 usually the turn checkpoint: up to the whole generated turn, uncancellable, on the next
    request's TTFT); it happens only after a cancel with carried rows plus a continuation keeping the whole
    history. `dspark_kept` counts carried rows a settle later drops (`settles` is the correction).
- **J1 (joint verify across banks; branch `perf/j1-joint-tp4`).** *Done in code + CPU gates; 4-rank runs pending.*
  - **Assessment of the TP2-era joint path** (`MIRAGE_V41_JOINT_ROWS`, `JointDecodeDriver`, cursor_v4
    `advance_joint`): plain decode of one row per bank in one forward through the prefill kernels — one
    V5 attention call per bank per layer (rows = 1, each re-reading the attention weights), the Lease-set
    Expert path (not the M10 Windows), one shared head. Off at TP4 because `joint_rows_configuration`
    refuses it with speculation on (DSpark refuses `JOINT_ROWS > 0`), `--joint-decode-gate` still requires
    four banks (M5: three), and cursor_v4 disables run-ahead and M9c carry. At TP4 it would cost ~2 x 15 ms
    attention + ~13 ms Window/head + ~10 ms glue ≈ 50-55 ms for 2 tokens (≈ 19 + 19 tok/s): below DSpark +
    carry's 22 + 22. Dominated; not revived.
  - **Joint verify (this stage)**: the replica (not the frontend) runs, for the slot whose step needs a
    forward, ONE verify span over its DSpark rows and every other concurrently decoding slot's (passengers:
    a live request with token work in the last `concurrent_window` events, drafts at its position anchored
    on the token it feeds next, budget left). Per bank k by the throughput rule capped at 8 / banks - 1 rows
    (k ≤ 3 for 2 banks, ≤ 1 for 3). Every bank keeps the accepted rows its request consumes (reach) and the
    rows are carried (M9c `take_pending`), so the engine and frontend are unchanged (cursor_v3, run-ahead).
    Wire: bank frames JOINT_VERIFY / JOINT_COMMIT (feature bit `joint_verify` = 256, needs dspark; the hello
    must agree), followers check every bank's drafts and acceptance bound; the draft steps of every bank run
    at the JOINT_COMMIT (M14's early step stays for single verifies). Model: `JointVerifyDriver` (embed, per
    layer the Engram rows, the main_hidden export, each bank's V5 attention on its own state with its own
    journal set, then the w-row Window FFN of all rows, one span head), `PrefillSession::joint_span /
    joint_span_commit` (per-bank journal restore, token-cache restore, positions); the bridge serves each
    bank's draft step from its rows of the span export. No kernel changes.
  - **Exactness**: each bank's rows are bit-identical to a single-bank verify span of the same rows: its
    attention runs with that span's arguments (state, position, rows; only the compact row offset differs),
    and every other kernel is row-independent (Router rows, the multi-row Window — the M3b-moe gate's
    per-row bit identity for w ∈ {1..8} —, finish, export, the BF16 head rows kernel: per-row FMA order
    independent of the row count T ≥ 2); each row is drawn with its bank's sampling parameters at its
    absolute position; acceptance and carry are the single-slot rules. CPU gate: interleaved joint sessions equal the
    plain run's token streams, histories and drafter windows on every rank (greedy/sampled, run-ahead,
    truncating, world 4 with M14, cancel + continue). The 4-rank identity run is the GPU gate.
  - **Switch**: `MIRAGE_V41_JOINT_VERIFY=2|3` on every rank (default 0 = unchanged; needs SPECULATE=1 +
    DSPARK=1, the span Windows, JOINT_ROWS=0, no MAIN_HIDDEN_TRACE). Ready log: `V4.1 J1 joint verify:
    banks=N`, `v41_joint_verify_memory ... extra_device_bytes=` (one V5 journal set per extra bank); the
    speculation summary adds `joint_verifies / joint_banks / joint_rows / joint_passenger_kept / joint_ms`.
  - **Projection** (T(k) 38.9/47.8/53.0/55.4/69.6/64.3 ms incl. ~6 ms draft; span attention ~15 ms per bank,
    fixed; Window at Σw = 8 independent rows ≈ 1.0 ms/layer): 2 sessions, k ≤ 3 each: ≈ 49 (w=4 verify) +
    16 (union to w=8) + 15 (second bank's attention) + 2 (head/Engram) + 12 (two draft steps) ≈ 94 ms per
    joint step for ~2.8 tokens per bank ⇒ ≈ 30 tok/s per session, ≈ 60 aggregate (today 22 + 22). Three
    sessions with banks = 2 ≈ 20 each (≈ 60 aggregate; today 13 each); banks = 3 (k ≤ 1) ≈ 17 each.
    One session: unchanged (no passenger).
  - **Costs to watch**: every passenger holds carried rows, so a cancel + whole-history continuation on that
    slot settles (replay from the best checkpoint ≤ consumed) — `settles` counts it. The per-bank attention
    (one V5 launch set per bank per layer) is the remaining structural cost: a multi-bank attention launch
    (per-row KV/position) would remove ~15 ms per extra bank; joint draft steps would save ~5 ms; a k rule
    over T_joint(Σw) instead of each bank's own T(k).
- **J2 (multi-bank span attention; branch `perf/j2-multibank-attention`).** *Done in code + GPU/CPU gates; 4-rank run pending.*
  - `mirage_v41_prefill_attention_banks` (prefill_v41.hpp) runs a joint span's layer as one call. mHC, wkv, q_a,
    q_b, wo_a, wo_b and the compressor projections run once over the concatenated rows, with one WO-B all-reduce
    (the P1 gather above 8 rows). Each bank keeps its own journal, ring assembly and commit, RoPE positions,
    compressor state, Indexer (keys, owner runs, prefix rule, lists gather) and sparse attention.
    `JointModelPort::joint_span_attention_banks` is used by `JointVerifyDriver` when the port offers it.
  - Exactness: every bank's rows, state, journal and restore are bit-identical to its single-bank call.
    Gate: `v41_prefill_attention_test --multibank`, one GPU plus four Loop4 TP4 ranks, totals 2..16 rows
    (3007/0). The quick subset also runs under `--components`. `--verify` disables `--components`, so it does
    not run this gate.
  - Bench, rank 0, 2 banks x 4 rows, 40-layer mix, prefix regime: 29.3 -> 16.6 ms. Predicted joint_ms 90 -> ~76
    (also one fewer FP32 all-reduce per layer) and ~27 tok/s per session (was 23.5).
  - Switch: on by default with joint verify. `MIRAGE_V41_JOINT_ATTENTION_BANKS=0` restores J1's per-bank calls.
    The value must be the same on every rank, because it changes the collective sequence. Each rank logs
    `V4.1 J2 joint attention: rank=r banks_call=1`. No extra device memory: the workspace lives in the phase
    region and is checked at start.
  - Not done: index_q and the lists gather are still per bank at index sources (8 layers, long context). Row
    cap above 8 is not worth it: 12-16 rows cost ~+115 us/layer in attention (the few-row kernels fall back),
    and the Window is bounded at w <= 8 at ~55-60 us/row. Against that, the cap costs only ~0.35 tokens per bank.
