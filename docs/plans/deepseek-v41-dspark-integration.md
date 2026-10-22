# DeepSeek-V4.1-Flash-1017 on four Sparks: DSpark speculative decoding to 50 tok/s (integration plan, 2026-10-22)

Target set by the user: 50 tok/s single-stream decode on the TP4 deployment (33.0 tok/s today after the
autoresearch loop, `docs/reports/2026-10-22-autoresearch-tp4-decode.md`). Exact single-token decode is
bandwidth-bound at ~38 tok/s on GB10 (26.5 ms of weight reads per token at ~232 GB/s), so the remaining
factor is tokens per forward: the official DSpark drafter shipped in the 1017 checkpoint (`mtp.*`, 7.93 GB;
2.2 GB per rank at TP4). Reference stacks report 3.7–3.9 accepted tokens per verify on code and ~2.1 on
prose with k ≤ 5 and the 0.1 confidence cap; two-Spark vLLM/SGLang setups reach 60–67 tok/s on code.
Expectation here: **50+ tok/s on code, ~40 on prose.**

Designs this plan builds on (unchanged unless stated): `deepseek-v41-dspark-drafter.md` (drafter
semantics, TP4 layout, cost model, multi-row update rule, gates), `deepseek-v41-speculative-decode.md`
(output-invariance contract, verify span, journal, acceptance), `deepseek-v41-tp4-dspark.md` §6.

## 0. Two decisions the user owns

1. **LM head over verify rows.** Per-row FP32 cuBLAS (today's exact-order call) costs 2.7 ms per row:
   w = 6 adds 16 ms per verify and caps speculation near 40 tok/s. One FP32 `cublasGemmEx` over the w rows
   reads the 662 MB quarter once (~2.8 ms) but sums in a different order, so verify-row logits differ from
   sequential decode in the last bits (tokens differ only on exact argmax ties); DeepSeek's own DSpark
   serving computes verify logits batched. **Recommended: batched.** The drafter's own head over its five
   block rows is batched regardless (drafts are not bit-gated).
2. **Memory for the drafter.** Rank 0 keeps 0.8 GiB of Rule H headroom; the drafter needs 2.2 GB per rank.
   The lever is the four resident 1M-position conversation banks (12.6 GiB): **3 banks** frees 3.2 GiB
   (main session + one subagent + one spare), 2 banks frees 6.3 GiB (a second parallel session queues).
   Context length stays 1M. **Recommended: 3.**

## 1. How the drafter runs inside Mirage

The drafter is **a second Mirage model package and ModelRuntime per rank**, not new serve-side code paths:

- **Package `dspark`** (M2): a rank Plan of 3 `DSparkBlock`s + `main_proj/main_norm` + `mtp.2.norm` +
  Markov head + confidence head, cut from `mtp.*` with the target's TP4 conventions (plan drafter.md §3:
  heads/groups/K splits, colsplit4 experts over 128, shared expert four ways, `main_proj` output rows,
  `markov.head` vocab quarter, `markov.embed` replicated). Its Expert pool holds 3 × 128 colsplit4 blocks
  in the target's slot format (5,050,368 B): the **same `deepseek_v41.fp4_routed_expert.colsplit4.v1`
  kernel, Windows and store** serve it (routes: 5 rows × top-3 ≤ 15 per stage). Resident views for the
  rest (≈ 260 MB/rank). `embed.weight` / `head.weight` are the target's quarters (shared operands).
- **Kernels** (M3): attention over the 128-position window + 5 non-causal block rows (64 heads × 512,
  RoPE, `wo_a` groups, `wo_b` K-split + R4 FP32 fold) — a new resident kernel family
  `deepseek_v41.dspark_attention.tp4_local.v1` derived from the target's window attention twins; mHC and
  norms reuse the target glue; MoE = the colsplit4 Window at tokens = 5 (capacity 16 exists); the Markov
  head = 5 sequential `[1, 256] × [256, 32,320]` BF16 GEMVs + local argmax + 8-byte all-gather (greedy)
  or FP32 logits gather (coupled sampling); confidence = one tiny FP32 dot per row.
- **Target export** (M6): every target row (decode, verify span, prefill ≤ 128 last rows) writes
  `main_hidden[q] = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39))` BF16 [15,360] into a per-slot
  device buffer; the drafter's `append_main` reads it at commit. hc stream is replicated at TP4 (no
  transfer).
- **Step sequencing** (M9, serve): per plan drafter.md §5.1. All four ranks run the drafter (inputs and
  arithmetic rank-identical), so drafts need no transfer; rank 0's VERIFY frame carries them as today and
  followers check. A `session_draft` flag on step/VERIFY/COMMIT frames tells followers when to run the
  draft step; feature bit `dspark` (32) in the bank hello, fail closed. k = largest k ≤ 5 with
  ∏ sigmoid(c_i) ≥ 0.1, then the replica's caps (`max_verify_rows` 8 → w ≤ 6).
- **Verify** (exists): `prefill.span(inputs, verify=true)` through the layer-major driver (span rows ≥ 1
  resident-only, journal, `rollback_span(e)`), per-row sampler draws at absolute positions, exact rollback.
  Changes needed: the batched head (decision 1), and the verify span's expert/attention kernels at tiny
  M where they are slow (measure first: W0 below).

## 2. Memory and admission (M5)

Re-derive the four rank profiles and re-bind the stages: `RESIDENT_STATES` 4 → 3 (or 2), a
`dspark_drafter_reserve` term = the drafter package's bytes per rank + its Expert arena (3 × 128 ×
5,050,368 = 1.94 GB, no stream ring) + runtime scratch, pinned in `tp_profile.py`, `tp4_admission.py`,
`tp_group_target.cpp`, the two `equal(...)` checks in `v41_serve.cpp`; the same cascade as the exp7
`demand_slots` change (snapshots first). Rank 0 must stay ≥ 16 GiB MemAvailable after warm-up with the
drafter loaded.

*Decided and coded (M5, branch `dspark/m5-rebudget`; runbook `deepseek-v41-dspark-m5-rebind.md`):* 3 banks;
`DEMAND_SLOTS` 44 (= 1 + 40 Windows + 3 verify-span sets: `span_sets()` = free − 1); `dspark_drafter_reserve`
= **2,368,809,576 B on every rank** (`deepseek_v41_dspark_reserve_bytes`: M2 pack device image 263.2 MB +
384-block arena 1,939.3 MB + page table + the drafter ModelRuntime's bank at 3 slots 95.2 MB + the M6
`main_hidden` export 3.9 MB + 64 MiB margin; rank-identical because the arena is slot-padded and every dense
view is an even quarter), pinned as `TP4_DSPARK_RESERVE_BYTES` / `tp4::dspark_reserve_bytes` and required by
both admissions together with `resident_states` = 3. Rule H ledger: rank 0 headroom 3.40 → 4.42 GB, ranks 1–3
5.47 → 6.49 GB (+1.02 GB each: one bank frees 3.39 GB); projected rank-0 MemAvailable ≈ 16 GiB + 1.8 GB after
warm-up (calibrated on today's 0.8 GiB), 2 banks would give ≈ +5.2 GB. The `equal(...)` checks in
`pipeline_environment` are the TP2×PP2 pipeline's and stay at 4; the TP4 check is `tp4::resident_states`. The
M6 Plan change forces a Resident index reseal (`build_package.py --phase tp4-reseal-resident`, no payload
reads) and a new frozen Build plan; the stages are re-bound as copies so the deployed ones stay intact for
rollback.

## 3. Work breakdown

| id | work | depends on | gate |
|---|---|---|---|
| W0 | prompt-lookup speculation at TP4 under the cursor protocol (plumbing: verify span, journal, cancel, `take_pending` with run-ahead) | – | output identity, cancel_continue; measured verify-step cost split |
| W1 | batched FP32 head for verify rows (`span_head` M = w) | decision 1 | greedy token identity vs sequential on the harness prompts; logits max-abs report |
| M1 | trace producer: tokens + per-row `main_hidden` from the target (world-4 reference or the serve's export) for a code and a prose prompt | M6 or the reference | – |
| M2 | `dspark` package: adapter + build phases (`tp4-dspark-*`), per-rank resident views, 384-block colsplit4 expert pack, index/binding | – | byte audit vs `deepseek_v41_dspark.py` inventory; blocks equal the reference cut |
| M3 | drafter kernels + plan nodes (attention/mHC/MoE/Markov/confidence), the drafter ModelRuntime | M2 | ≥ 99 % draft agreement vs `dspark_reference.py record` on the M1 trace |
| M5 | memory re-budget, 3 banks, drafter reserve, re-bind, re-admit | decision 2 | Rule H after warm-up ≥ 16 GiB on every rank |
| M6 | `main_hidden` export from decode / verify / prefill rows | – | rows equal the reference's `main_hidden` on the M1 trace |
| M9 | serve: draft step sequencing, `session_draft`, k from confidence, feature bit, drafter state in truncate/fork/checkpoints. *M9a:* the drafter's OwnerStore / activation; *M9b (`dspark/m9b-spec`, coded):* frames, hooks, replica sequencing, k rule, `dspark_bridge.hpp` (drafter.md §8 "M9b") | M3, M6, W1 | spec on/off token identity (greedy + seeded), rollback gate, cancel_continue, tokens/verify report |
| M9a | drafter execution: OwnerStore over the drafter pool, Windows, activation, replay/record gate, step cost, host adoption (`deepseek-v41-dspark-m9a-drafter-exec.md`) | M3c, M5, M2 packages shipped | ≥ 99 % draft agreement (replay vs recorder); footprint ≤ reserve; rank 0 ≥ 16 GiB after warm-up |
| M10 | verify-span speed at tiny M (expert kernels at w rows via the Window, attention twins) | W0 numbers | kernel gates (row identity), harness |

*M10-1 (branch `dspark/m10-verify-span`):* the span's FFN runs through the decode's prepared Windows: the
Router on the device, the multi-row colsplit4 Window launch (every block pinned: no Lease set, no miss, no
fence, no host wait), V6's finish over the Window's rows. The OwnerStore admits, per target layer, a span node
of `max_span_rows` rows next to the capacity-1 Expert node (`ResidentExpertWindow::launch` admits any
validated node of its domain); `MIRAGE_V41_SPAN_WINDOWS=0` restores the set path and the pre-M10 activation.
Rows ≥ 1 can no longer be resident-only: `span_sets` / `SpecFault` only matter with the switch off.

Parallelizable now: M2 (Python), M6 (plugin + driver), M1 (needs a GPU slot: the reference recorder uses
~12 GB on one Spark with the service stopped on that host). Serial on the integrator: W0, M5, W1, M9,
gates, measurements. Every mutation goes through the autoresearch harness (`redeploy.sh build|tests|gates|
release`, `harness.py measure`) and gets a knowledge.md entry.

## 4. Risks

Integration surprises like the exp15 cancel incident (protocol-visible state changes must be probed with
cancel + continuation); tiny-M kernels in the verify span (the layer-major prefill path was built for large
M); drafter memory on rank 0; the drafter's attention over a ring window at TP4 (new kernel family, the
agreement gate is statistical); the service is down for stretches during re-binds and deploys.
