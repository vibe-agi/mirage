# D2: verify spans of 16 rows (max_span_rows 8 -> 16)

Branch `perf/d2-span16` (from `perf/d1-drafter`). Design, dependency map, memory,
T(k) plan and fail-closed checks for raising the verify span from 8 to 16 rows so the
suffix extension (D1, `serve/suffix_drafter.hpp`) can draft up to 15 tokens.

## Why

D1's live-trace study (44 agentic replays, measured DSpark as the baseline): extending
DSpark's 5 accepted drafts with an agreeing suffix continuation gives, against measured
DSpark, all / edit / tool / text:

| extension cap | tokens per verify (all) | all | edit | tool | text |
|---|---|---|---|---|---|
| 7 drafts (8 rows, D1 as merged) | 3.99 -> 4.15 | +2.7 % | +5.7 % | +0.9 % | +0.9 % |
| 10 drafts (11 rows) | 4.37 | +5.9 % | +13.2 % | +1.3 % | +1.3 % |
| 15 drafts (16 rows) | 4.69 | +10.1 % | +23.6 % | +1.6 % | +0.3 % |

assuming T(k) = 64.8 ms + 4.5 ms per row beyond 6 rows (the measured slope of rows 3..6;
at 3.0 / 6.0 ms per row the 16-row figure is +12.5 % / +7.8 %). The extra rows are accepted
at ~91 %, so each pays at the break-even of ~0.31 tokens per 4.5 ms row. Edit turns
(copies of Read output into Edit old_string, rewrites of known code) reach 6.45 tokens per
verify at 16 rows; tool and text turns gain almost nothing. The attention few-row twins
cap at 8 rows today (see below), so until A1b extends them the slope for rows 9..16 is the
generic paths' and may be steeper: measure before adopting the table.

## The constant and everything that depends on it

The row count is pinned in three places that must agree (add a static_assert chain):

| constant | where | now |
|---|---|---|
| `max_span_rows` | `runtime/experiments/deepseek_v41/serve/prefill_driver.hpp:505` | 8 |
| `MIRAGE_V41_PREFILL_SPAN_ROWS` | `runtime/backends/deepseek_v41_ffn/cuda/prefill_ffn_v41.cuh:64` (static_assert equal in `prefill_bindings.cpp:25`) | 8 |
| `kernels::max_rows` | `runtime/backends/deepseek_v41_ffn/cuda/mxfp4_colsplit_v41.cuh:155` (the colsplit4 rows Window) | 8 |

plus the host-side draft bound `tp2_serving::max_draft_rows` (`session_replica.hpp:73`, 8)
and `DsparkSchedule::max_k` (`adaptive_spec.hpp`, 7 since D1).

### A. Host, serve (mine; flips with the constant, mostly automatic)

- `prefill_driver.hpp:622` `span_row_end_[max_span_rows]`; `prefill_driver.cpp:83, 376` (span ids
  reserve, `w <= max_span_rows` check). Lines 799/817 (spans cut at `max_span_rows`) are the test
  probe's `ProbeMode::span` / `::verify` branches and `prefill_bindings.cpp:2097` is the verify
  bench (`MIRAGE_V41_VERIFY_BENCH_SPAN`): the production prefill path (`driver.run`) does not read
  the constant, and the few-row twins' `<= 8` caps are literals in the CUDA files. **Scope: the
  flip changes verify spans only; prefill and TTFT are untouched.**
- `prefill_bindings.hpp:185` `exports[max_span_rows]` (main_hidden per bank); `prefill_bindings.cpp`:
  710 (Engram joint bytes `2*max_span_rows*6336 <= sub_chunk_rows*engram_raw_bytes`: 4096 rows,
  holds), 735/1213/1260/1277/1299/2444/2465 (row checks), 1430 (`cap = max_span_rows`),
  1597/1603 (journal per layer sized at `max_span_rows`, token-cache save), 1623..1632 (span Window
  scratch per row), 1647 (few-row attention workspace check for rows 1..max_span_rows, fail at
  start), 1656 (J2 banks workspace check), 1778/2543 (`JointSpanBank[max_span_rows]`), 2097
  (`w > max_span_rows` skips span mode), 1195 (`rows.size() <= MIRAGE_V41_PREFILL_SPAN_ROWS`).
- `joint_decode_driver.{hpp,cpp}`: arrays `widths[max_span_rows+1]`, `ids_/keys_/blocks_[max_span_rows*6]`,
  `tokens_/banks_[max_span_rows]`, `sample_joint_head` result; checks at cpp:14-15 (`sub_chunk_rows
  >= max_span_rows`), 29 (`max_banks <= max_span_rows`), 54, 110.
- `v41_serve.cpp`: 960 (Window request `tokens <= max_span_rows`), 1435-1445 (the `.m10span` nodes
  are DERIVED AT RUNTIME from the capacity-1 Plan node with `rows = max_span_rows`: no Plan or
  stage re-bind), 2448 (`hooks.max_verify_rows = max_span_rows`), 2499-2506 (joint verify arrays and
  the fail-closed total), 2963-2964/3000/3083 (joint decode arrays, sampling bytes log).
- `span_head.hpp:66` documents `rows <= 8`: the BF16 few-row head twin (V1) is `decode_gemvx_v41.cu`
  with `tokens 2..8` (lines 75, 114; a 9-row span cannot chunk into 8 + 1). First cut: rows > 8
  take the batched cuBLAS FP32 head (the `MIRAGE_V41_SPAN_HEAD_BF16=0` path, ~3.5 ms, argmax-verified
  in W1), so the T(k) probe's head term is known; a chunked twin is a later optimisation gated by
  `MIRAGE_V41_SPAN_HEAD_COMPARE=1` (argmax must not differ).
- `suffix_drafter.hpp`: `SuffixConfig::k_max` 7 -> 15, `step_ms` 8 -> 16 entries, `SuffixStats::kPositions`
  8 -> 16 (derive from `max_draft_rows`).
- `speculation_policy.hpp`: DSPARK_K / CONCURRENT_K / FIXED_K ranges 7 -> 15.

### B. Host, tp2_serving protocol (V4's module; coordinate). **Hard prerequisite of the flip**: with
A + C at 16 and B at 8 the serve either refuses to start (`SuffixLayer` throws when `k_max >
max_draft_rows - 1`) or the follower rejects the first > 8-row VERIFY; both fail closed, but such a
candidate measures nothing. The flip is ONE atomic merge across A, B and C.

- `session_replica.hpp:73` `max_draft_rows` 8 -> 16 (ReplicaDraft, Drafts arrays; `draft step returned
  too many rows` check at 1556). `joint_bank_limit = 8` is the bank COUNT, unchanged.
- `adaptive_spec.hpp`: `DsparkSchedule::max_k` 7 -> 15, `step_seed_ms` 16 entries, `k_max`,
  `concurrent_k` defaults; the k-hist/agree arrays in session_replica size from `max_k`.
- `resident_protocol.hpp`: THREE literals -> `resident_protocol::max_verify_rows` (= 16): line 338
  (VERIFY frame rows), 144 (one joint bank's rows) and 157 (`total <= 8`, the joint verify's rows
  summed over its banks; missed by a `rows <=` grep; without it the serve accepts two 8-row banks
  and every follower refuses the frame). v41_serve static_asserts `prefill::max_span_rows <=
  resident_protocol::max_verify_rows` and `max_draft_rows + 1 >= max_span_rows`. Line 85
  `max_joint_rows <= 8` is joint DECODE (another feature): unchanged. Every rank runs one binary;
  a mixed pair fails closed at the first > 8-row VERIFY (the follower's require), which is the
  intended behaviour.
- Joint verifies change shape: `joint_bank()` caps each bank at `max_verify_rows / banks` = 8 rows
  at JOINT_VERIFY=2 (was 4), so the suffix extension now fires on concurrent requests too and the
  J2 banks attention call sees up to 16 rows. D1's statement that extension never fires under
  JOINT_VERIFY=2 is false at D2. For the first single-stream measurement pin the joint shape to
  D1's with `MIRAGE_V41_DSPARK_CONCURRENT_K=3` (k <= 3 while requests interleave), and add the
  concurrency identity probes (`/home/null/v2-identity/joint_identity_probe.py`,
  `concurrent_probe.py`, `joint_context_probe.py`) to the atomic build's gate list.
- `session_replica_test.cpp`: k histograms already size from `max_k` (D1 test fix).

### C. FFN CUDA, colsplit4 rows Window (mine, GPU gate needed)

- `mxfp4_colsplit_v41.cuh:155` `max_rows` 8 -> 16: `RowsRoute`, `rows_workspace_bytes(w, k) <= w * 91,392`
  (`static_assert(rows_layout_sound())` at `.cu:756` bounds every `w <= max_rows`: a 16-row layout
  that does not fit FAILS THE BUILD, the right place), `.cu:656` `kMaxEntries = max_rows * kMaxK`
  (48 -> 96; the plan kernel's smem arrays `sorted/first/masks[kMaxEntries]` and `tid < kMaxEntries`
  with 256 threads: fits), `RowInfo row[max_rows]`, 1358 (`rows_unpack` bound).
- `mxfp4_colsplit4_plugin.cpp`: 88-90 timing tables, the `SharedSplit` table (now built by
  `shared_split_default()` for any `max_rows`), 279 capacity admission: `supported_capacity` is
  `1 <= capacity <= kMaxTokens` with `kMaxTokens = 16` (line 27), so the runtime-derived 16-row
  `.m10span` node is admitted exactly and anything beyond 16 is refused at start; 766 `rows >
  max_rows` quarter fallback, 835.
  **Deployment coupling:** `parse_shared_split` (224-249) demands exactly `max_rows - 1` values, so
  the production `MIRAGE_V41_COLSPLIT4_SHARED_SPLIT=256,128,0,0,0,0,0` would be REFUSED at 16 rows and
  the serve would silently run the even quarter on every multi-row step (the M13 incident class).
  This branch generalises the parser first: 7..`max_rows - 1` values, the remaining rows take the
  last value (0 continues the measured trend: ranks 0/1 take no shared rows at w >= 6). The start
  log line prints the whole table.
- `prefill_ffn_v41.cu`: `kSpanRows` arrays (events, batches, staging, experts; 1938-1939, 2613-2716)
  and `kHostWords` size from the define: automatic. The per-expert rows GEMM already has a 16-row
  shape (`launch_rows`: `rows <= 16` branch at 1849).
- Gates: `mxfp4_colsplit4_test --rows` for w in {9..16} x k in {3,6} (every row bit-equal to the EP2
  reference), `mirage_deepseek_v41_colsplit4_bench` at w = 9..16 (the T(k) FFN term), one-token path
  byte-for-byte unchanged.

### D. Attention CUDA (A1b; not touched here)

Few-row twins cap at 8 rows and fall back to the generic paths above it (slower, same bits):
`prefill_gemv_rows_v41.cu` (file header), `prefill_gemvx_v41.cu:679, 915`, `prefill_wo_v41.cu:107, 170`
(wo_a staged rows), `prefill_indexer_v41.cu:553` (L1 fused shares, `owned_here <= 8`), the M10-2
sparse split twin. Journals are fine (`kMirageV41JournalMaxRows = 128`, `prefill_attention_v41.cu`),
and the attention/banks workspace at 16 rows is bounded by the start-time checks against the
phase region (fail closed). A1b's bench to w = 16 gives the attention term of T(k); extending the
twins past 8 rows is their call and sets the real slope.

### E. Engram (V4's `prefill_engram_v41.cpp`; not touched)

The V3 split twin is admitted only at `rows <= max_span_rows` and <= 8 inside the kernel file
(`prefill_bindings.cpp:781-800`); above it the replicated gate runs (same branch on every rank:
same collectives), ~+1 ms per span. Raising the kernel's cap is V4's; not needed for correctness.

## Shared constants (exact names; the atomic A + B + C merge uses these)

| name | value | file | class |
|---|---|---|---|
| `mirage::experiments::deepseek_v41::serve::max_span_rows` | 16 | `serve/prefill_driver.hpp` | A |
| `MIRAGE_V41_PREFILL_SPAN_ROWS` | 16 | `backends/deepseek_v41_ffn/cuda/prefill_ffn_v41.cuh` | C |
| `kernels::max_rows` | 16 | `backends/deepseek_v41_ffn/cuda/mxfp4_colsplit_v41.cuh` | C |
| `SpanHeadLayout::max_rows` | 16 | `serve/span_head_layout.hpp` (the head's gather staging and logits; `run()` refuses more rows: a 4th copy, static_assert-tied in `prefill_bindings.cpp`) | A |
| `mirage::tp2_serving::max_draft_rows` | 16 | `modules/tp2_serving/session_replica.hpp` | B |
| `mirage::tp2_serving::resident_protocol::max_verify_rows` | 16 (new) | `modules/tp2_serving/resident_protocol.hpp` (replaces the literal 8 of the VERIFY frame and the joint bank rows) | B |
| `mirage::tp2_serving::DsparkSchedule::max_k` | 15 | `modules/tp2_serving/adaptive_spec.hpp`; `DsparkScheduleConfig::k_max`, `concurrent_k` 15; `step_seed_ms` 16 entries {30, 60, 66, 72, 79, 85, 91, 97, 103, 109, 115, 121, 127, 133, 139, 145} | B |
| `SuffixConfig::k_max` | `max_draft_rows - 1` | `serve/suffix_drafter.hpp`; `SuffixStats::kPositions = max_draft_rows`; `step_ms` 16 entries (rows 9..16 assumed +4.5 ms/row until measured) | A |

`v41_serve.cpp` static_asserts: `max_span_rows <= resident_protocol::max_verify_rows`,
`max_draft_rows + 1 >= max_span_rows`, `DsparkSchedule::max_k + 1 >= max_span_rows`;
`session_replica.hpp` (B): `DsparkSchedule::max_k + 1 <= max_draft_rows`. Env ranges
`MIRAGE_V41_DSPARK_K` / `_CONCURRENT_K` / `_FIXED_K` bound by `DsparkSchedule::max_k`.

## Memory per rank (device, GB10 unified: counts against MemAvailable / Rule H)

| item | formula | 8 -> 16 rows |
|---|---|---|
| verify journals, per set | per layer `journal_layout`: kv r x 1 KB + compressed (r/2+1) x 1.25 KB + tails 8 KB + projections r x 4 KB (kv_source ratio-2 layers worst) | ~55 -> ~102 KB per layer, 40 layers: +1.9 MB per set; 2 sets at JOINT_VERIFY=2: **+3.7 MB** |
| span Window scratch | r x (384 x 4 + 6 x 4 + 6 x 4 + 5120 x 4 + 5120 x 2 + 91,392) = r x 123,696 B | **+1.0 MB** |
| span head (`SpanHeadLayout::max_rows`, a 4th copy of the constant, 8 -> 16) | logits r x 129,280 x 4 + gather staging world x r x stride x 4 (+ BF16 final rows r x 10 KB) | **+8.3 MB** |
| token-cache save, exports, joint arrays | r x 8 B, 128-row main_hidden already | ~0 |
| attention / banks few-row workspace | inside the fixed phase region (sized for 4096-row chunks); checked at start | 0 (or fail at start) |
| host: ReplicaDraft / Drafts / k tables | 16-entry arrays | ~0 |

Total about **+13 MB per rank**, against the followers' 2.3-2.8 GiB headroom above the Rule H
floor: no memory plan needed. No Plan, stage, package or Expert-arena change. The span Window's
rows workspace (16 x 91,392 = 1.46 MB) is its own allocation (`span_scratch_`, line 1631), not an
Expert-arena slot (5,050,368 B), so demand_slots stay at 44.

## T(k) for rows 9..16: measurement plan

1. Kernel terms (bc70, gpu.lock): `colsplit4_bench` w = 9..16 (FFN), A1b's attention bench to
   w = 16 (through the main session), Engram replicated gate at 16 rows (`v41_span_v1_bench`).
   Sum + head + glue = the predicted T(k).
2. In service, exact outputs (4 ranks, one window ~45 min): a probe switch
   `MIRAGE_V41_DSPARK_PAD_ROWS=<k>` (name grepped: no collision) in `SuffixLayer::merge` (every
   rank, token-only, so the followers' drafts_match holds): pad the drafts to k with a fixed valid
   token id, with `MIRAGE_V41_DSPARK_FIXED_K=<k>`. Wrong drafts are rejected by the exact verify,
   outputs stay byte-identical (compare.py against `rec-ref-39eab2c.jsonl`), and `T_ms[k]` in the
   `[v41-speculation]` line is the in-service step time at k + 1 rows. One replay set per k in
   {7, 9, 11, 13, 15}: 5 x 44 requests at ~8 min each = ~40 min plus restarts; the EMA needs ~50
   observations per k. Not a production configuration (throughput drops during the probe).
3. Write the measured curve into `SuffixConfig::step_ms` and `DsparkScheduleConfig::step_seed_ms`
   (16 entries); re-run D1's extension estimate (`drafter_study/extension.py`) with the real slope
   before deciding the default cap (`SuffixConfig::k_max`; 15 only if the rows 9..16 slope stays
   <= ~5 ms per row, else the cap that maximises the measured gain).

## Fail-closed checks (existing + new)

Existing: single-stream verify `rows <= hooks_.max_verify_rows` (session_replica.hpp:652), the
follower's `values[0] <= max_verify_rows` (1138), the serve's "J1 joint verify rows exceed the span"
(v41_serve.cpp:2505: total of all banks <= max_span_rows), `joint_bank()` caps each bank at
`max_verify_rows / banks` rows before the k rule (789), `prefill.span` `rows <= max_span_rows`
(prefill_bindings.cpp:1213), `draft step returned too many rows` (1556), colsplit4 node capacity and
workspace (plugin 279-281), the start-time workspace checks (1647, 1656), `rows_layout_sound()`.
New: the static_assert chain `max_span_rows == MIRAGE_V41_PREFILL_SPAN_ROWS == kernels::max_rows`,
`max_draft_rows + 1 >= max_span_rows`, `max_span_rows <= tp2_serving::max_verify_rows_wire`; the
shared-split parser refuses tables longer than `max_rows - 1` and prints the padded table; a joint
verify with one 4-row bank and one extended bank cannot exceed the max because each bank is capped
at `max_verify_rows / banks` first (at JOINT_VERIFY=2: 8 rows per bank, k <= 7 per bank), and the
serve re-checks the total.

## Branch state and merge recipe

`perf/d2-span16`: `bd7ceff` = classes A + C (the flip, static_asserts, the rows test at
w = 9..16), `17a5f29` = a class-B MIRROR with the shared names/values above (DROP AT MERGE:
V4b's `perf/d2-protocol` is authoritative), `8d04449` = the T(k) probe switch + the bridge
clamp (independent of B). Atomic merge = `bd7ceff` + cherry-pick `8d04449` + V4b's B commit(s);
history is never rewritten, so the mirror commit is skipped, not rebased away.

The probe: `MIRAGE_V41_DSPARK_PAD_ROWS=<k>` (0..15, 0 = off, needs `MIRAGE_V41_DSPARK_SUFFIX=1|2`)
pads every want-draft reply to exactly k drafts with the drawn token on every rank, so the
followers' draft check holds and the exact verify rejects the padding; with
`MIRAGE_V41_DSPARK_FIXED_K=<k>` the serve's `T_ms[k]` is the step time at k + 1 rows. The start
log prints `pad_rows=<k> (T(k) PROBE, not production)`.

## GPU gate findings (bc70, 2026-10-26)

Run 1 found one product defect and two test-harness limits, all fixed in `1b5741e` (the atomic
build must carry it; `5749d52` alone compiles and is wrong above 64 pairs):

- `rows_prepare` ran as one CTA of 64 threads with one thread per (row, slot) pair, so at
  16 rows x top-6 (96 pairs) the pairs 64..95 were never written into the plan and their masks
  never zeroed: illegal memory accesses from w = 11 at k = 6 (66 pairs; k = 3 at 16 rows = 48
  pairs ran). Now `kPrepareThreads = kMaxEntries` rounded up to a warp (64 at 8 rows: unchanged;
  96 at 16), static_assert-bounded. The compile-time asserts caught the RowPlan size, not this.
- The colsplit4 rows test's harness sized ids / weights / workspace / partial / shared for 8 rows
  (overran at w = 9: "invalid argument" on 3 of 4 ranks); now `mx::max_rows`.
- The prefill_driver_test toy (`Shape::window{8}`) compared a 16-row span's main_hidden export
  against a reference truncated to its window; `run_span` exports every row
  (`prefill_driver.cpp:438`), only the run path bounds by W (= main_hidden_rows = 128 in V4.1).

Run 2 (with `1b5741e`) then exposed the real product limit, fixed in `dd74c84`: the rows GEMVs
(`rows_up_gemv`, `rows_down_gemv`, `fp8_rows_gemv`) compute one row per lane group (8 per warp)
and fed zeros for the `mma.sync.m16n8k32` second row set, so rows 8..15 of a span were never
computed (every row with index >= 8 differed from the EP2 reference; rows 0..7 bit-equal). Not
fail-closed in service: a garbage row's drawn token can coincide with the draft and commit a
corrupt KV row. The fix uses the MMA's native shape: `kHi` instantiations (rows > `kRowSet` = 8)
feed row g+8's fragments as a1/a3 with its own activation scales and take d2/d3; the union's
weights are read once for all 16 rows (a two-pass fix would have re-read the union: ~+35 ms per
16-row step by the bench). `kHi = false` is textually the pre-D2 code. `static_assert(max_rows <=
kMmaRows)` ties the span rows to what the MMA carries. Also: the plugin test's "capacity 16
refused on a max_tokens 1 pool" encoded the old limit (16 is admitted by design: Windows run from
their own workspace up to `kernels::max_rows`; 17 is refused).

Run 3 (fix): `--rows` PASS (every row vs the EP2 reference, w in {1,2,3,4,5,6,8,9,11,12,15,16} x k
in {3,6}, 5 cases each, 4 ranks), `--decode` PASS (the one-token path), `prefill_driver_test all`
PASS, bench rows 1..8 within noise of run 2 (rank 0: 229.2 / 299.8 / 429.2 / 557.3 / 679.5 vs
228.9 / 302.6 / 430.9 / 559.2 / 679.8 us per layer).

FFN T(k) term (`colsplit4_bench`, us per layer, no gathers, k = 6, rank 0 / rank 2, run 3 with
all 16 rows computed): rows 1: 229.2 / 208.8; 2: 299.8 / 271.3; 4: 429.2 / 379.7; 6: 557.3 /
485.7; 8: 679.5 / 594.4; 9: 740.4 / 643.1; 10: 801.1 / 697.2; 11: 862.3 / 742.3; 12: 925.2 /
803.7; 13: 989.1 / 850.9; 14: 1042.9 / 908.9; 15: 1120.3 / 962.2; 16: 1175.9 / 1015.8. Slope rows
8 -> 16: 62 us/layer/row on rank 0 (53 on rank 2) = ~2.5 ms per row per step for the FFN alone
(up 228 GB/s, down 222: bandwidth on the union; the 16-row MMA adds no time). k = 3 (drafter
geometry): 5: 259.9, 8: 330.5, 12: 416.2, 16: 503.7. With A1b's attention term (~0.6 ms/row) the
step slope is ~3.1 ms/row: extension estimates become all +3.1 % at 7 drafts, +5.8 % at 9, +8.1 %
at 11, +10.3 % at 13, +12.3 % at 15 (edit turns ~2x these).

## Rollout order

1. This branch: design + the shared-split parser generalisation (host C++, behaviour unchanged at
   8 rows; compile check `mirage_deepseek_v41_ffn_plugin` on bc70 under build.lock).
2. Constant flip in one commit (A + C + the three constants + static_asserts), B through the main
   session with V4 (protocol literals -> constant, `max_draft_rows`, `max_k`).
3. GPU gates (bc70): `mx_rows` at w = 9..16, `prefill_driver_test` span cases, colsplit4 bench;
   CPU gates: tp2_serving, speculation_policy, suffix_drafter, engine/cursor tests.
4. 4-rank window: start-time checks, `MIRAGE_V41_SPAN_HEAD_COMPARE=1` at 16 rows (argmax 0),
   T(k) probe per step 2 above, identity (harness, the 44-replay compare), then the table + cap.
5. Depth-rule features (top-2 reduce in the greedy Markov reduce + a Plan output + drafter-pack
   reseal + a feature dump window; expected +1-2 %) stay ranked after this.
