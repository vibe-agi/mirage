# T2 fuse GPU gate + T3.1 verify-bench — 2026-10-17

Hosts: `spark-2a59` / `spark-33bb`. Live generation
`2b8a38b1ef69…` stopped (`supervisor.pause` set; `confirmed_stopped`).
Binary tree: `latest-5801937e18c3-rank{0,1}` with fused
`nvfp4_project_gathered` workspace clear. Stage: colsplit2.

## T2 — projection fuse GPU gates

| Rank | Test | Result |
| --- | --- | --- |
| 0 | `mirage_deepseek_v41_nvfp4_ffn_test` | PASS |
| 0 | `mirage_deepseek_v41_nvfp4_colsplit_prefill_test` | PASS |
| 0 | same + `MIRAGE_V41_NVFP4_STAGE_W2=1` | PASS |
| 1 | same three | PASS |

Bit-exact kernel gates green. Fuse is admissible for a later generation
promote (Task 6 still human-gated). No HTTP delta claimed here.

## T3.1 — `MIRAGE_V41_VERIFY_BENCH` (context 0, all-hit)

Harness: `--prefill-gate` + `MIRAGE_V41_VERIFY_BENCH=0/1,3,5/5` +
`MIRAGE_V41_VERIFY_BENCH_SPAN=1`, run `VBENCH04`, both ranks
`v41_verify_bench_result=PASS`, state matches stepwise at w=5.

Median ms (rank 0; rank 1 within ~0.5 ms):

| Metric | w=1 | w=3 | w=5 |
| --- | ---: | ---: | ---: |
| decode step (C1) | 44.5 | 44.5 | 44.5 |
| layer-major span | 81.3 | 114.2 | 138.3 |
| small-span (non-verify) | 81.5 | 115.4 | 141.4 |
| **verify span** | **80.2** | **115.9** | **142.9** |

Fixed overhead vs one C1 step: ≈ **+36 ms** at w=1; ≈ **+16 ms per extra row**.

### Does speculation pay at these costs?

Using design V10 acceptance (draft on ~37% of steps, ~2.79 accepted tokens per
verify at k=4):

- wall = `0.63×44.5 + 0.37×142.9 ≈ 80.9 ms`
- tokens = `0.63 + 0.37×2.79 ≈ 1.66`
- → **≈ 48.7 ms/token** vs sequential **44.5** → **~0.91× (slower)**

Break-even verify cost at that acceptance: **V ≲ 124 ms** (need ~−19 ms /
~13% on w=5). Or need mean accepted tokens per verify **≳ 3.2** at current V.

**Verdict:** P0/Y-as-built still **does not pay** on this NVFP4 colsplit2 stack.
Keep `MIRAGE_V41_SPECULATE=0`. Next speed work: cut the ~36 ms fixed verify
overhead (host drains / small-M twins) before any live enable.

Raw logs: `/home/null/claude-perf-20261011/prof/runVBENCH04-r{0,1}.log`.

## T3.1b — nsys attribution + M=1 twins (same day)

In-container nsys (`prof_launch --nsys`, run `VBENCHNSYS2`, w=1): span wall
~90 ms is **one continuous GPU segment** (gaps &lt; 2 ms). Host structure
(fence / `route_async`) is not the fixed cost. Per-span vs one C1 decode
segment on the same capture:

| Bucket | Decode (~46 ms) | Span (~90 ms) |
| --- | ---: | ---: |
| NCCL AllGather | ~3 ms (n≈81, ~40 µs) | ~15–20 ms (n≈89, ~169 µs) |
| Attention FP8 (`fp8_gemv_m1` vs `fp8_gemm_small`) | ~16 ms | ~15 ms |
| TMA / gemvx `tile_kernel` | — | ~12 ms |
| NVFP4 FFN | ~13 ms `batch_grouped` | ~14 ms `grouped_mma` |

**Landed (bit-exact, `state_matches_stepwise=yes`):**

1. `fp8_gemm_rows` rows==1 → `mirage_deepseek_v41_fp8_gemv_m1` (opt-out
   `MIRAGE_V41_PREFILL_FP8_GEMV_M1=0`). A/B ~−7 ms on noisy w=1.
2. BF16 `gemvx` rows==1 prefer `gemvx_fast` over TMA (force TMA with
   `MIRAGE_V41_PREFILL_GEMVX_TMA=1`).

Side trees: `m1-span-20261017-rank{0,1}`. Rebench trail (`verify_span_ms_median`):

| Metric | V04 | V13 | V21 | V26 | A27 | **A28** | A30 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 decode | 44.5 | 42.0 | 42.2 | 42.0 | 42.2 | **42.3** | 42.8 |
| verify w=1 | 80.2 | **59.6** | 62.6 | 63.3 | — | **59.7** | 58.4 |
| verify w=3 | 115.9 | **99.5** | 101.4 | 92.5 | — | **86.2** | 86.2 |
| verify w=5 | 142.9 | 128.6 | **123.9** | **123.1** | 123.5 | **112.2** | 112.6 |

(A28 = defer small-span finite host-sync; A30 = shared-on-main `one_stream`, noise-flat vs A28.)

Earlier trail (abbrev):

| Metric | V04 | V06 | V07 | V09 | V11 | V13 | V19 | V21 | V22 | V23 | V24 | V25 | V26 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 decode | 44.5 | 43.1 | 43.6 | 42.1 | 42.6 | 42.0 | 42.1 | 42.2 | 42.5 | 42.4 | 42.3 | 42.0 | 42.0 |
| verify w=1 | 80.2 | 75.0 | **70.3** | 70.1 | 64.3 | **59.6** | 61.3 | 62.6 | 61.2 | 64.3 | 65.3 | 62.7 | 63.3 |
| verify w=3 | 115.9 | 114.0 | 117.9 | 117.9 | 103.2 | **99.5** | 101.2 | 101.4 | 99.8 | 97.3 | **94.8** | 93.8 | 92.5 |
| verify w=5 | 142.9 | 141.5 | 146.3 | 146.2 | 132.3 | 128.6 | 127.9 | **123.9** | 125.5 | 127.2 | 124.3 | 125.7 | **123.1** |

- V06: M=1 `fp8_gemv_m1` + BF16 `gemvx_fast`
- V07: WO-A `rows==1` → `mirage_v41_wo_a_fp8` (`MIRAGE_V41_PREFILL_WO_A_FP8=0` opt-out)
- V09: FFN staging AG = ups → one `side_gather` → downs (plugin path; verify unused)
- V11: prefill_ffn colsplit rows≤8 → decode `nvfp4_colsplit_m1_up/down`
  (`MIRAGE_V41_PREFILL_SPAN_M1=0` opt-out)
- V12: side-stream AG∩up pipeline — **regressed** w=5 to 140 (kept opt-in
  `MIRAGE_V41_PREFILL_SPAN_AG_PIPELINE=1`)
- V13: `ffn_gather` honors stream; span M1 uses grouped `side_gather_fp32`
  when `MIRAGE_V41_SHARED_SPLIT=1` (verify path finally)
- V17: expert-union `SPAN_MX=1` — bit-exact but **regresses** w=5 to 145
  (default off; see below)
- V19: BF16 `gemvx` prefer `gemvx_fast` for **rows≤8** (was rows==1 only);
  force TMA with `MIRAGE_V41_PREFILL_GEMVX_TMA=1`
- V21: fused `nvfp4_colsplit_span_up` (tokens×routes one grid);
  default on (`MIRAGE_V41_PREFILL_SPAN_UP=0` opt-out) — w=5 **123.9**
- V22: fused `nvfp4_colsplit_span_down` — bit-exact PASS but w=5 **125.5**
  (no win vs V21); keep opt-in `MIRAGE_V41_PREFILL_SPAN_DOWN=1`
- V23: WO-A rows≤8 via per-row `wo_a_fp8`+pack — PASS but w=5 **127.2**;
  reverted (M>1 stays on TMA `gemvx_fp8`)
- V24: `mirage_v41_wo_a_fp8_rows` (shared W across tokens, chunk-major, no
  pack) — PASS; w=5 **124.3** (~flat vs V21), w=3 **94.8**; default on
  (`MIRAGE_V41_PREFILL_WO_A_FP8=0` opt-out)
- V25: fused FFN staging AG (pack→one AG→unpack) — PASS but w=5 **125.7**;
  keep opt-in `MIRAGE_V41_PREFILL_SPAN_AG_FUSED=1`
- V26: prefill WO-B default BF16 AR (C1 / `sum_bf16_pair` twin; drop
  widen→FP32 AR→narrow); `attention_gather`/`attention_reduce` honor stream.
  Opt out: `MIRAGE_V41_PREFILL_WO_B_FP32=1`. Cross-layer attention AG fuse
  abandoned (list AG tiny; WO-B AR residual-ordered per layer).
  Rebenches (verify w=5): **118.4 / 123.1 / 123.1** (median **123.1**);
  FP32 A/B one-shot **122.1** (within noise). C1 **42.0–42.7**.
  `state_matches_stepwise=yes`; `v41_verify_bench_result=PASS`.
  Gap to C1≈42 break-even (~117) still **~6 ms**. True M>1 via host
  expert-union is SPAN_MX (already no-win); in-kernel shared-W beyond MX
  not pursued this cut.

Fixed overhead w=1: ~36 → ~18 ms. Break-even verify w=5 ≲ 124 ms: gap **~4.6 ms**
after V13 (non-span `v41_verify_bench` w=5 median 124.9 / min 123.9).
`state_matches_stepwise=yes`; V13 `v41_verify_bench_result=PASS`.

### TRACE attribution (VBENCHTRACE, `MIRAGE_V41_PREFILL_TRACE=1`)

One traced `run_span_verify` vs `layer_major` after the timed reps (serialized
phases; compare deltas, not absolute walls):

| Phase | run_span_verify | layer_major | Δ |
| --- | ---: | ---: | ---: |
| wall | 131.9 | 127.4 | **+4.5** |
| expert | 64.0 | 64.0 | ~0 |
| attention | 40.1 | 38.7 | +1.4 |
| combine | 15.7 | 16.5 | −0.8 |
| **decode (`span_head`)** | **4.0** | **0** | **+4.0** |

Untraced medians same run: verify **129.2** vs layer-major **124.8** (+4.4).
The span↔LM gap is almost entirely the mandatory w-row LM head (+ gather);
FFN expert time already matches. Fair LM+1-token-head ≈ 124.8+~3.3 ≈ verify.
With C1 now **~42 ms**, acceptance break-even tightens to V ≲ **~117 ms**
(need ~−12 ms absolute on w=5, not the old −4.6 vs C=44.5).

Host/set-release overlap with LM head tried (VBENCH14/15): bit-exact PASS but
**regressed** w=5 to ~130–132 ms — reverted. Raw: `runVBENCHTRACE-r0.log`,
`runVBENCH1{4,5}-r0.log`.

**Status:** FFN SPAN AG cheap wins exhausted; WO-B BF16 (V26) bit-exact with
w=5 median ~123 (gap ~6 ms to ~117). Host expert-union M>1 is SPAN_MX (no
win). Cross-layer attention AG fuse not viable.

**VBENCHA27 TRACE (V26 stack, `PREFILL_TRACE=1`):** verify untraced **123.5**;
traced `run_span_verify` **124.8** vs `layer_major` **118.5**. Phases (verify):
expert 62.1 / attention 33.7 / combine 17.5 / route 3.8 / engram 3.1 /
span_head(decode) **4.0**.

**VBENCHA28 (finite deferral on small spans):** skip per-layer host sync in
`partial()` when `rows <= kSpanRows` unless `MIRAGE_V41_NVFP4_SYNC_FINITE=1`.
Untraced verify w=5 **112.2** (was 123.5); w=3 **86.2**; w=1 **59.7**; C1
**42.3**; `state_matches_stepwise=yes`; result=PASS. Phase A break-even
(≲117) **met** with ~5 ms headroom.

**VBENCHA29 TRACE (post-A28):** untraced-style verify under TRACE ≈ **118.7**;
buckets: expert **62.9**, attention **34.0**, combine **13.5** (was 17.5),
route 3.7, engram 3.0, span_head **4.0**. Finite deferral cut ~4 ms from
combine; residual combine is shared Expert + finish.

**VBENCHA30 (shared Expert on caller stream when `one_stream`):** verify w=5
**112.6** (vs A28 **112.2**, within noise); C1 **42.8**; stepwise yes; PASS.
Kept as schedule hygiene (matches `one_stream` contract); not a wall win.

**VBENCHA31 (skip finish `side_done` wait when `one_stream`):** verify w=5
**112.7** (noise vs A28). Combine schedule hygiene exhausted at ~112–113.

**SPECB0/1 (generate):** bit-identical 64-token greedy; warm_decode ≈ **41.5**
both; generate mode never enters SessionReplica verify (no `verifies=`).

**SPECS0/1 (serve-session, Phase B):** SPECULATE=0 vs 1, k=5, nmin=1 —
48-token greedy **bit-identical** (digest `432087d60daf3967`);
`verifies=11 rows=66 kept=11 usable=11 draft_hits=2`; on-path
`successful_steps=39` (proof=52). Fix: allow `session_health` during
provisional VERIFY so peer_memory after verify does not fail-stop.
Phase B identity gate **PASS**. Production default remains SPECULATE=0.

**VBENCHA32 (fused expert-grouped `span_up_mx`, `SPAN_MX=1`):** replaces
serial per-expert `project_gathered` with one quantize/MMA/swiglu grid over
unique experts (shared W, device route_weights, no host sync). Untraced
verify w=5 **103.6** (A28 **112.2**, ≈−8.6 ms); w=3 **83.4**; w=1 **56.9**;
C1 **42.5**; `state_matches_stepwise=yes`; result=PASS. Default on
(`MIRAGE_V41_PREFILL_SPAN_MX=0` opt-out). Raw: `runVBENCHA32-r{0,1}.log`.

**VBENCHA33 TRACE (post-A32, MX default on):** untraced-style verify under
TRACE ≈ **107.0**; C1 **42.2**; stepwise yes; PASS. Buckets
(`run_span_verify` / layer_major wall **106.8**): expert **52.6** (A29
**62.9**), attention **33.0**, combine **12.9**, route 3.8, engram 3.7,
decode/span_head in first traced span **4.1**. Expert cut matches A32 wall.
Raw: `runVBENCHA33-r{0,1}.log`.

**SPECA accept table (post span-M1 skip rows 2..4):** SPECULATE=0 k=5
baseline digest `432087d60daf3967`; SPECULATE=1 for k∈{1,3,5} all
identical, `verifies=11 draft_hits=2 kept=11`. Fused span M1 kept for
decode rows=1 and w≥5; rows 2..4 use wave path in serve (fixes k=1/3
`route_poll`). Raw: `/tmp/m1_spec_accept_table.json`.

**VBENCHA34b (post accept-table fix):** verify w=5 **105.4**; C1 **41.7**;
`state_matches_stepwise=yes`; PASS. Raw: `runVBENCHA34b-r{0,1}.log`.

**ATTN probe (w=5×3, post-A34):** baseline verify **103.9** / C1 **42.8**;
`WO_A_FP8=0` → **109.5** (default still pays); `WO_B_FP32=1` → **105.4**
(BF16 AR still better). Safe attention env knobs exhausted; further attn
cut needs nsys/Phase C overlap, not another WO flip.

**VBENCHNSYSC1 (Phase C nsys, post-ATTN):** verify w=5×3 PASS —
`span_ms_median=102.863`, `decode_step_ms_median=44.94`,
`state_matches_stepwise=yes`. Kernel share (session): `span_mx_grouped`
13.9%, `batch_grouped` 13.8%, AllGather 9.1%, `fp8_gemm_small` 8.2%.
Densest 200 ms verify window: busy≈96%, AG mostly already overlapped
(`solo_frac≈0.22`). No new independent overlap edge; prior `SPAN_AG_*`
remain opt-in-only. Raw: `prof/out/VBENCHNSYSC1-r0-nsys.nsys-rep`,
`runVBENCHNSYSC1-r0.log`, `VBENCHNSYSC1-summary.json`.

**VBENCHCPLAT (noise check, no nsys):** verify w=5×3 PASS —
`span_ms_median=101.516` / C1 **42.2** / stepwise yes. Within noise of
A32 (103.6) / A34b (105.4) / ATTN (103.9) / NSYSC1 (102.9). Raw:
`runVBENCHCPLAT-r{0,1}.log`.

**VBENCHATTR0/1 (post-plateau attribution):** untraced w=5 **100.9** / C1
**42.2** PASS. TRACE buckets (`run_span_verify` / `layer_major`): attention
**~33.8 / 32.6**, expert **~53.5 / 53.0**, combine **~17.0 / 15.5**.
Around verify `span_mx`: **no** `fp8_gemv_m1` — already on `fp8_gemm_small`
(+ `rows_gemm`); session gemv is decode/other. Raw: `runVBENCHATTR{0,1}-r0.log`.

**VBENCHA35 (FoldRows=8 `fp8_gemm_small` for rows≤8):** bit-exact PASS —
span **99.6** / C1 **42.6**. Δ vs ATTR0 ≈ **−1.3 ms** (< 3 ms gate) →
**reverted**. Post-revert smoke `VBENCHREVERT` **101.9** / C1 **42.9**.

**VBENCHESPANDOWN (re-probe `SPAN_DOWN=1` on MX stack):** bit-exact PASS —
verify_span **101.7** vs BASE **104.2** (Δ ≈ **−2.6 ms**, < 3 ms gate).
Keep opt-in only. Raw: `runVBENCHEBASE-r0.log`, `runVBENCHESPANDOWN-r0.log`.

**VBENCHEDOWNMX (expert-grouped `span_down_mx`, default with SPAN_MX):**
mirrors `span_up_mx` for W2 — unique experts share one grouped MMA; combine
keeps A-then-B `__fadd_rn`. Same binary A/B:
`SPAN_DOWN_MX=0` verify_span **104.2** / C1 **42.6**; default on
verify_span **95.5** / C1 **42.2** (Δ ≈ **−8.7 ms**); stepwise yes; PASS.
Opt out: `MIRAGE_V41_PREFILL_SPAN_DOWN_MX=0`. Raw:
`runVBENCHEDOWNMX{0,1}-r0.log`.

**VBENCHATTR95 (post-DOWNMX attribution):** untraced verify_span **97.2** /
C1 **42.7** PASS. TRACE (`run_span_verify` / `layer_major`): attention
**~32.9 / 31.9**, expert **~46.2 / 45.4**, combine **~11.0 / 12.7**, route
~3.8, engram ~3.2. Expert cut matches DOWNMX (~53→46); combine also down
(~17→11). Residual order: expert (span_mx up) > attn > combine. Raw:
`runVBENCHATTR95{A,B}-r0.log`.

**VBENCHNSYS95 (post-DOWNMX nsys):** verify_span **96.7** / C1 **42.1** PASS.
Session kernel share (top): `span_mx_grouped` (up) **15.5%**,
`fp8_gemm_small` **9.1%**, `span_mx_grouped_down` **8.9%**, AllGather
**7.6%**, `batch_grouped<true>` **5.0%** (decode/shared; down path no longer
dominates). `batch_grouped<false>` dropped to **2.8%** (was ~13.8% pre-DOWNMX).
Next ≥3 ms hyp: micro-opt `span_mx_grouped` up, or attn `fp8_gemm_small`
(beyond reverted FoldRows). Raw: `prof/out/VBENCHNSYS95-r0-nsys.nsys-rep`,
`VBENCHNSYS95-summary.json`.

**VBENCHMXUP (`span_mx_grouped` up Steps 16→32 / Stages=2):** hypothesis:
K-chunk 5120/64=80 → 3 syncs vs 5, smem ~121 KiB. TP2 **launch-failed**
(`unspecified launch failure`). Root cause: GB10
`MaxSharedMemoryPerBlockOptin=101376`; Stages=2×Steps=32 needs 123904.
Post-revert `VBENCHMXREV`: verify_span **96.6** PASS.

**VBENCHMXUP2 (Steps=32 / Stages=1, smem ~61 KiB, drain-then-load):**
bit-exact PASS — verify_span **94.8** / C1 **41.9** vs MXREV **96.6**
(Δ ≈ **−1.8 ms**, < 3 ms gate). **Reverted** specialization; kept SM121
smem ceiling assert + Stages==1-safe pipeline in `grouped_mma_body`.
3-chunk with Stages=2 impossible on this device (needs Steps≥27 →
smem≥104 KiB > 101376). Raw: `runVBENCHMXUP-r0.log`,
`runVBENCHMXREV-r0.log`, `runVBENCHMXUP2-r0.log`.

**VBENCHN64 (`fp8_gemm_small` kSmallN 32→64, Stages 3→2):** NSYS95 shapes
all divisible by 64 (gridX 16/40/64/160/512). Hyp: half CTAs cut A reload.
Bit-exact PASS — verify_span **99.3** vs ~96.6 (**+2.7 ms**, regress) →
**reverted**. Wider tile + shallower prefetch lost. Raw: `runVBENCHN64-r0.log`.

**VBENCHDN20 (`span_mx_grouped_down` Steps 16→20 / Stages=2):** K=2304 →
2 chunks vs 3; smem ~76 KiB. Bit-exact PASS — verify_span **95.3** vs ~96.6
(Δ ≈ **−1.3 ms**, < 3 ms) → **reverted**. Raw: `runVBENCHDN20-r0.log`.
Compute micro-opts on mx up/down + attn FoldRows/N-widen are under gate;
next ≥3 ms needs a different class (AG / multi-Spark / new nsys hyp).

Action-order plan:
`docs/superpowers/plans/2026-10-18-v41-speculate-action-order.md`.
**Plateau:** Phase A/B gates + accept table PASS; Phase C exhausted on
nsys evidence; VBENCH deltas within noise. Goal loop cancelled. Next
(non-goal-loop): multi-Spark ring world>2 when ready.

### Speculation acceptance profile (SAP, 2026-10-18)

Serve-session spike (`/tmp/run_spec_accept_profile.py`, build
`m1-span-20261017`, k=5 nmin=1, 64 greedy tokens). SPECULATE=0 vs 1;
token digests identical on every class.

| Class | Prompt toks | verifies | draft_hits | hit_rate | usable/verify | kept/verify |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| rep (fox×40) | 400 | 63 | 63 | **1.00** | **1.0** | 1.0 |
| code (fib+assert×20) | 217 | 63 | 63 | **1.00** | **1.0** | 1.0 |
| chat (short Q&A) | 35 | 40 | 30 | **0.75** | **1.0** | 1.0 |

`rows = verifies × 6` (full width scheduled) but `usable == verifies` →
only row 0 survives miss-aware resident-only truncation. Prompt-lookup
drafts are strong on repetitive/code; **multi-token accept never opens**.
Raw: `prof/runSAP_{rep,code,chat}_{OFF,ON}-r*.log`,
`/tmp/spec_accept_profile.json`.

**Fix probe — `MIRAGE_V41_SPEC_FAULT=all` (existing env):** demand-page
speculative-row expert misses. Same digests; acceptance opens:

| Class | verifies | draft_hits | kept/verify | usable/verify |
| --- | ---: | ---: | ---: | ---: |
| rep | 11 | 11 | **5.73** | **6.0** |
| code | 11 | 11 | **5.73** | **6.0** |
| chat | 15 | 8 | **2.67** | **6.0** |

Timed wall (request→done, includes prefill; 64 new tokens, k=5):

| Class | SPEC=0 ms/tok | SPEC=1+FAULT=all | wall speedup | digest |
| --- | ---: | ---: | ---: | --- |
| rep | 113.9 | **84.6** | **1.35×** | identical |
| chat | 147.1 | 149.9 | **0.98×** (no win) | identical |

FAULT=all opens multi-token accept, but **pays only when drafts
repeat** (rep/code); short chat pays paging more than it saves.
Raw: `prof/runSAPF_*`, `SAPT*_chat_*`, `/tmp/spec_timed_fault_all*.json`.
**C′ stable slice (host-gated, uncommitted, default-off):** `MIRAGE_V41_SPEC_ADAPT=1`
with SPECULATE=1 — EMA accept adapts draft `k`; cold `row0` discovers via
4× draft-hit → 3-verify `FAULT=all` probe; measured EMA keeps/demotes.
Failed/clipped probes expire; k=1 promotion is reachable; automatic all checks
both controller k and actual verify width. Explicit `MIRAGE_V41_SPEC_FAULT`
locks fault; FAULT_MAX also works in automatic mode, including zero.
SPECULATE and SPEC_ADAPT both default to 0.
Host: `mirage_tp2_speculation_test` + `speculation_policy_test` PASS
(2026-10-18, `-Wall -Wextra -Wpedantic -Werror`, ASan/UBSan). Twelve guarded
two-rank resident/legacy cases check tokens, histories, counters, observations,
locks and partial commits; six explicit width cases cover clipping. No new
in-scope implementation defect remained in the re-audit.
Plan: `docs/superpowers/plans/2026-10-18-v41-adaptive-spec-stable.md`.
[Review, exact host commands and Spark A/B recipe](2026-10-18-v41-adaptive-spec-review.md)
also identify two existing out-of-scope resident prerequisites (startup
admission and health during pending VERIFY); a file-list-only export omitting
them is not shippable. Both were preserved without edits.
**Spark SAPA (2026-10-18, side trees):** rebuilt `m1-span-20261017` serve
(sha256 `5dba00eb…`, both ranks identical) with adapt+world headers synced into
the pinned `$B/latest-5801937e18c3-source` ops tree; one-pass OFF→FIXED→ADAPT ×
rep/chat (64 max-new). Digests match **within** each class:

| Class | OFF ms/tok | FIXED=all | ADAPT | digest |
| --- | ---: | ---: | ---: | --- |
| rep | 115.27 | **86.3 (1.34×)** | **95.07 (1.21×)** | `1eabd693d9ad0a43` |
| chat | 15.79 | 15.7 | 15.83 | `7e9d8ddf71418634` |

Rep ADAPT: start `spec_fault=row0 spec_k_now=2` → close
`adapt_k=5 adapt_ema_accept≈5.64 adapt_fault=all`
(`verifies=15 usable=63 draft_hits=15`). FIXED still best on rep; ADAPT pays
probe overhead vs FIXED but beats OFF; chat flat (no regress). Raw:
`$PROF/runSAPA_*` (and the harness JSON next to it). Probe thresholds still
tuning; second-rep order swap not yet run. Prod defaults remain off.
`$B` / `$PROF` are the host ops roots from
`runtime/experiments/deepseek_v41/nvfp4/ops/README.md` — not committed as
absolute home paths.

### Multi-Spark ring readiness (R0 config)

Plan: `docs/superpowers/plans/2026-10-18-v41-multi-spark-ring.md`.
**Topology:** even world only (2, 4, …); odd out of scope.
**R0 landed:** `MIRAGE_V41_TP_WORLD` / `MIRAGE_V41_TP_RANK` (`tp_world.hpp`);
Python `DEEPSEEK_V41_TP_WORLD` (or same MIRAGE env); Collectives →
activation → `PrefillConfig.world`; class-A gates use `rank < world` and
fail closed if world≠2 until R1/R2. Class-B pair layouts unchanged
(colsplit2, span staging, SessionLink 0↔1, manifest `world_size==2`).
Physical world=4 blocked (2/4 Sparks usable).

### Expert-union probe (VBENCH16/17, `MIRAGE_V41_PREFILL_SPAN_MX=1`)

MX_STATS on verify spans: `identical_groups=0`, `weight_reuse_frac≈0.26`.
Identical-set fast path never hits; expert-union is the only reuse lever.

Implementation (opt-in): unique experts across the span → contiguous /
`nvfp4_project_gathered` W1/W3 into temps past the projection scratch →
`nvfp4_row_weighted_swiglu` → scatter into existing per-token staging →
unchanged AG + `m1_down`. Temps must not sit in `batch_space` (early builds
NaN'd at partial's finite check: `V6 partial failed: invalid argument`).

| Metric | V13/V18 (M1) | V17 (MX) |
| --- | ---: | ---: |
| verify w=1 | ~60–67 | 61.8 |
| verify w=3 | ~100–105 | 115.7 |
| verify w=5 | **128.6 / 129.8** | **145.3** |
| `state_matches_stepwise` | yes | yes |

Host-serial `project_gathered` MX (V17) bit-exact but **regressed** vs fat
`m1_up`. **VBENCHA32** lands the real M>1 path: one grid over unique experts
with shared W (`nvfp4_colsplit_span_up_mx`) — w=5 **103.6**, default on.

Raw: `runVBENCHNSYS2-r0.log`, `runVBENCH0{6,7,8,9}-r0.log`, `runVBENCH1{1,2,3}-r0.log`,
`runVBENCHTRACE-r0.log`, `runVBENCH1{4,5,6,7,8,9,0,1}-r0.log`.

## Ops state after measurement

- `supervisor.pause` present
- generation stopped; service not restarted (machines reserved for experiments)
- experiment binaries under `m1-span-20261017-rank{0,1}` (not promoted)
