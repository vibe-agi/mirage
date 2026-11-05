# Optimization round (2026-10-27): every stage, measured first

Mandate (user, 2026-10-27): drive the optimization of each stage; outline the to-dos, then oversee execution.
Constraints that hold throughout: output bits never change (every change gated byte-identical against the
references: private 44 replays + harness on the patched production weights, public suite for official weights);
production is the patched 4-Spark service the user now uses daily, so GPU windows are announced, short and end with
a verified restore; profiling only on bench containers or announced windows; one change per keep/discard decision.

- **Prefill exactness.** KV and states written during prefill feed every later token, so a prefill change must keep each
  element's arithmetic order. Eligible: overlap, scheduling, transport (RDMA for prefill-size gathers), launch
  shape, kernels that keep the reduction order. A GEMM re-tiling is eligible only if it keeps the accumulation order
  (the twins/G2 gates reject the rest). Prefill changes always get the **full** private gate (44 replays + 16K/50K
  context + concurrency), never the reduced one.
- **Profiling boundary.** In-serve trace switches (STEP_TIMING, PREFILL_COLLECTIVE_TRACE, span/window traces) on any
  deployment; ncu/nsys only on bench containers (user approval 2026-10-26), not on rank containers.
- **Windows.** The user uses the 4-Spark service daily: GPU windows only in an agreed slot, always ending with a
  verified restore. Offline analysis and agents need no window.
- **Keep thresholds.** Decode ≥ 1 % (same-binary A/B), TTFT ≥ 3 % at 20K and 50K cold, paged sizes ≥ 5 %.
- **Round end.** When M0 is done and every to-do has a keep/discard (or is deferred with its reason), or after
  three consecutive discards per stage; a closing report then states what is left and why.

## Where we stand

| Stage | Today | Bound | Notes |
| --- | --- | --- | --- |
| 4-Spark decode | 65.6 / code 76 tok/s (official), 67 (patched) | DRAM wall on verify spans | kernel/collective levers 1–2 % each; acceptance is the big lever |
| 4-Spark cold prefill | ~2,200 tok/s (19K: 8.5 s; 50K: 23.4 s) | unknown (≈ 10–15 TFLOPS/GPU: far from compute) | last push 10-26 (P1/P2); never profiled since |
| Agentic turn TTFT | prefix reuse; incremental prefill of new tool output | mixed prefill + decode scheduling | not measured as a distribution |
| 2-Spark decode | 5.6 tok/s | NVMe misses, TCP collective, no lookahead | old lossy NVFP4 TP2 did ~22 |
| 1-Spark decode | 2.75 tok/s | NVMe misses (9 % pool) | |
| 1/2-Spark prefill | one-layer stream ring | NVMe, no overlap | ~13 s of reads per 40-layer chunk (A4 estimate) |
| 8-Spark | functional only | no hardware | speculation refused on stages |

## To-dos (order = priority; each row ends in a measured keep/discard)

| ID | Stage | To-do | Needs | Gate / metric |
| --- | --- | --- | --- | --- |
| M0a | all | **Offline first**: TTFT distribution of the 44 replays from existing recordings (rec-*.jsonl events, reused positions in rank-0 logs); mine the 10-12 prefill profile report and the 10-26 P1/P2 traces | none | numbers below |
| M0 | all | **Baseline + profile (window)** for what M0a cannot answer: per-phase time of 4-Spark cold prefill at 4K/20K/50K (attention+indexer, experts, dense, collectives, host gaps); agentic TTFT distribution over the 44 replays (cached vs new tokens); 2-Spark decode/prefill breakdown (hit rate, miss MB, collective ms, stall ms) | 1 window (~1.5 h) | numbers in this doc; ranks the levers below |
| P1 | 4-Spark prefill | the top 1–2 measured levers (candidates: expert GEMM tiling for prefill rows, collective/compute overlap and the RDMA path for prefill-size gathers, attention/indexer kernels at 50K, scheduling gaps) | agents offline + windows | TTFT 20K/50K; byte-identical |
| P2 | agentic TTFT | prefix-reuse hit rate, chunk size under contention, cancel/continue paths (from M0's replay distribution) | — | median/p90 TTFT on the 44 replays |
| S1 | 1/2 Sparks | paged pool: lookahead prefetch of next-layer experts (the TP4 lookahead routers, unverified at world 4), LFU + prefill-LFU defaults, two-layer stream ring for prefill | agent offline + window | 2-Spark decode/TTFT; reduced gate |
| S2 | 1/2 Sparks | same-host collective over shared memory (CUDA IPC / host shm) instead of TCP for co-located ranks | agent offline + window | collective ms/step; reduced gate |
| S3 | 1/2 Sparks | speculation on paged ranks (span experts via the Lease-set path) | after S1/S2 | 2-Spark decode |
| S4 | 1/2 Sparks | stream-ordered co-located collective: no host wait per collective (window 6: the host-blocking calls are the token) | agent offline + window | 2-Spark / 1-Spark decode vs socket; reduced gate |
| D1 | 4-Spark decode | (last; needs an overnight slot, else deferred) drafter fine-tune pilot on the W2 data (177 cuts + hold-out; trainer on the D4 branch; user-approved scope) → held-out acceptance → ship only if acceptance rises | long GPU windows (training) | replay decode, harness; byte-identical (drafter is outside the output contract) |
| E1 | 8 Sparks | speculation across pipeline stages (A6) | — | functional only (no hardware) |
| O1 | ops | small product debts found on the way (source upload every rerun, build-package import closure, …) | — | tests |

Execution model: offline agents per module in worktrees (no host access), the main session integrates, builds on the
build machine in windows, gates, and decides. Results and decisions are appended below as they land.

## Log
- **M0a (offline, 2026-10-27).** Cold TTFT over the 44 replays (patched weights, 4 Sparks, m4-overlay run; each
  request a fresh session, so cold prefill of a real Claude CLI prompt): 0–8K tokens median 3.44 s (1,449 tok/s),
  8–16K 5.82 s (2,005), 16–32K 11.63 s (2,398), 32–64K 15.00 s (2,414); overall median TTFT 11.5 s, max 16.8 s at
  39.8K. The shape is chunk-quantized (prefill chunk 4,096): 2.4K → 1.98 s, 4.4–6.9K → a 3.5 s plateau, then
  ≈ +1.2–1.5 s per further ~4K; a 40-token prompt → 0.33 s. Per 4K chunk ≈ 1.4 s against a ≈ 0.33 s floor for
  streaming one rank's 77.6 GB of Experts once → the time is not Expert bandwidth: M0 must split it into attention /
  indexer, Expert compute, dense, collectives and gaps, and measure the first-chunk setup.
- **Baseline probe (production, patched, 2026-10-27; gates/prefill_probe.py).** Cold synthetic prompts: 2.1K 1.41 s,
  4.2K 2.01 s, 8.4K 3.41 s, 16.8K 6.37 s, 34.8K 13.13 s, 55.5K 20.30 s (1,520 → 2,736 tok/s). Follow-up turn in the
  same session (+753 tokens, prefix reused): 0.77–0.87 s at every context size, against 0.33 s for a 40-token cold
  prompt → ≈ 0.45 s per-turn overhead on the path agentic turns take most. Real Claude CLI prompts prefill slower than
  synthetic ones of the same size (4.8K replay 3.4 s vs 4.2K synthetic 2.0 s): find what real requests add (tool and
  system blocks, templating, Engram lookups on real text).
- **M0 window (2026-10-27, production weights; data: docs/reports/data/2026-10-27-m0-*).** Phase trace (serializing)
  gave the same TTFT as without it → prefill phases already run back to back. Cold prefill shares (ranks agree):
  attention (incl. its gathers) 47–54 %, Experts (incl. gathers) 27–37 %, combine 9–10 %, Engram 3–5 %, route 3 %;
  0.36–0.38 ms/row at 16–33K rows. Collectives (non-serializing trace) ≈ 29–31 % of wall: at 16.8K rows 1.92 s of
  6.26 s (gather_attention 16.3 GB/1.06 s, gather_ffn 11.9 GB/0.77 s, ≈ 15 GB/s, NCCL), not overlapped with compute.
  Follow-up turn (752 rows): 0.71 s, Experts 54 % ≈ one read of the rank's 77.6 GB of Experts (≈ 0.33 s floor) →
  near its floor except attention 0.25 s and collectives 0.14 s. Real prompts cost ≈ 1.3× per row of synthetic ones
  at the same size, spread over all phases. Lever ranking: (a) prefill collectives: RDMA gather path + overlap by
  sub-chunk pipelining (≤ 30 %); (b) attention/indexer kernels at long context (ncu on a bench container);
  (c) why real prompts cost more per row (per-layer traces, routing spread).
- **M0 (c) explained (offline, per-layer traces).** Real vs synthetic per row: Experts 216 vs 159 µs (×1.36),
  attention 277 vs 218 (×1.27), combine ×1.26, Engram ×1.05. Layers 0–19 cost the same; layers 20–39 cost ×2.0–2.8
  (attention and Experts) on real text. Synthetic code is repetitive (few distinct Experts per deep layer, narrow
  indexer candidates); real Claude CLI text spreads over many Experts and candidate blocks. Workload, not a defect →
  **the prefill benchmark is the real replays** (btool-17 4.8K, btool-19 27K, edit-00 38K; cold TTFT 3.07 / 11.06 /
  15.02 s at M0) plus the probe's follow-up turn; synthetic sizes only as a secondary curve.

- **S2 (2026-10-27, offline, branch `opt/s2-shm-collective`):** `MIRAGE_V41_COLLECTIVE=shm` is built. Ranks on one
  host exchange rounds through POSIX shared memory, and only host leaders use TCP (one frame per direction and
  round). The bits, chunking and fold are A3's; `socket` is unchanged and stays the A/B control. CPU tests use four
  forked processes on five host plans: R4 bit-equal to `r4_fold`, exact gathers and broadcasts, and every fault
  failing all ranks within seconds. Host-only per-call latency at 16 KB: socket 0.69 ms, shm M = 1 8 µs, shm M = 2
  0.39 ms (both hosts on one machine). Containers need `--ipc=host`. Design, numbers and the window plan (M = 1 and
  M = 2 A/B with `MIRAGE_V41_COLLECTIVE_STATS`, reduced gate) are in tp-world-n.md §5. Keep/discard decided in the
  window.
- **Window 6 (2026-10-27, 2 Sparks, official weights, same binary 1c422d59; reduced gate 13/13 byte-identical in
  every arm).** a: A4 defaults 5.64 tok/s; b: S1 defaults (lookahead prefetch + LFU) 5.19 (−8 %, **discard**: the
  lookahead was ready in 1,287 of 10,240 layers, absent in 7,946, so it mostly added waits); d: A4 paging + S2 shm
  4.79 (−15 %, **discard as default**). What 2-Spark decode really is: decode hit rate is already 0.92–0.94 (pool 40 %)
  and paging stalls are ≈ 16–27 ms of a ≈ 178 ms token; the shm stats show ≈ 1.4 ms per collective (download ≈ 0.34
  waiting for the GPU + D2H, exchange ≈ 1.0 waiting for peers + the cross-host hop, upload/fold ≈ 0.07) × ≈ 120–160
  collectives per token ≈ the whole token. The cost is the HOST-BLOCKING collective (GPU idle per collective, two
  processes time-slicing one GPU), not the bytes. New to-do **S4**: a stream-ordered co-located collective (device-side
  flags between processes, or the co-located ranks in one process on shared streams). S1/S2 code stays opt-in;
  defaults reverted to A4 (lookahead off, LRU). Launcher fixes found: restart with no persistent unit, shm as a
  virtual-rank topology (22895e6).
- **P1a (offline, 2026-10-27; branch opt/p1a-prefill-collectives; docs/reports/2026-10-27-p1a-prefill-collectives.md).**
  Lever (a) implemented behind switches, defaults unchanged: `MIRAGE_V41_PREFILL_RDMA_GATHER=1` (a second, bulk RDMA
  ring for every gather > 1 MiB per rank: chunked, slots/2 in flight, split relay = 1.5 n per directed link) and
  `MIRAGE_V41_PREFILL_SUBCHUNKS=N` (spans cut at 4096/N; at world 4 each span's WO-B gather + FFN-side tail run on a
  second stream while the next span computes). The narrower-format lever is already exhausted (BF16 / E4M3 parts).
  Host tests (simulated ring, SPMD routing, plan / driver under the cut, a happens-before model of the deferral)
  pass; compile-checked offline. Expected: 16.8K 6.3 s → ≈ 4.8–5.2 s, 50K 20.3 s → ≈ 15.5–17 s. Window plan in the
  report (probe gate bulk ≥ 1.5× NCCL at 10–40 MB first; A/B arms I / J bulk / K +N=2 / L +N=4 on the real replays
  btool-17 / btool-19 / edit-00 plus the probe; decide J first).
- **P1b (offline, 2026-10-27; docs/plans/2026-10-27-p1b-attention-bench.md).** Prefill attention bench
  `mirage_deepseek_v41_prefill_attention_test --bench-attention` (one TP4 rank, one layer, realistic Indexer
  selections: uniform / local / drift / recorded, emulated lists gather, per-stage times + launch census + FLOP/byte
  floors, digest) and an opt-in serve dump of the Indexer's lists / candidates (`MIRAGE_V41_INDEXER_DUMP`, off by
  default). The 10-26 `--bench-prefill` under-measures the sparse gather (no-op gather → 3/4 of the rows read no KV).
  Model: at 50K the ratio-1 KV (53 MB) is 2× L2, so spread lists make `sparse_rows` a DRAM gather in layers 20–39
  (the likely real-text ×2.5); eligible fixes: KV prefetch / split-phase loads in `sparse_rows`, multi-tile CTAs in
  the candidate scorer, re-tiled dense scorer with fused selection, WO-A FP32-chain tiling. Needs a window (build,
  matrix, ncu; recorded mode needs an approved serve restart with the dump).
- **Window 7 (2026-10-27/28, 4 Sparks, patched production weights; data docs/reports/data/2026-10-27-w7/).** P1a
  lever 1 (bulk RDMA ring for > 1 MiB gathers): 28–29 GB/s vs NCCL 17 (1.7×, probe digests equal); cold TTFT
  btool-17 3.06 → 2.78 s, btool-19 11.04 → 9.78, edit-00 15.02 → 13.34, 16.8K 6.38 → 5.64, 55.5K 20.33 → 17.93
  (−9..−12 %); 44-replay TTFT median 11.21 → 10.48 s, p90 15.52 → 13.70; decode +0.8 % (3 runs); full private gate
  PASS → **KEEP, DEPLOYED 2026-10-28** (serve 08bee508, MIRAGE_V41_PREFILL_RDMA_GATHER=1; snapshot rel-p1a-20261028;
  rollback rel-abfbb67-20261027). Post-deploy: harness 67.35 all guards, 16.8K 5.63 s, 55.5K 17.90 s, needle TTFT
  5.93 s. Lever 2 (sub-chunk overlap; startup bug fixed d435b90): ≤ 1.5 % over J → **discard**. P1b bench/ncu:
  WO-A FP32 chains 5.56 vs 2.22 ms floor in every layer (one CTA/SM, 62 KB smem; ≈ 134 ms per 4K chunk) → **next
  kernel change**; ratio-2 compressor same kind (6.7 vs 1.39); sparse_rows at 49K L2-bound with spread lists (second);
  candidate scorer L2-bandwidth bound; fp8 GEMM tiles tensor pipe 26 %. Selection spread explains real-text cost only
  at ≥ 32K positions; at replay sizes the extra cost is Experts and routing.
- **S4 (offline, 2026-10-27; branch `opt/s4-stream-collective`; design, tests, gain model and window plan in
  tp-world-n.md §6).** `MIRAGE_V41_COLLECTIVE=stream` (launcher `COLLECTIVE=stream`, `--ipc=host`) is built.
  - *What it does.* It keeps S2's plan, segments, bootstrap and frames, but no call waits on the host. Each round is
    enqueued on the caller's stream:
    1. a slot-reuse wait;
    2. a publish kernel, then an `arrived` stream write;
    3. GPU front-end waits (`cuStreamBatchMemOp` GEQ) on the co-located peers' words, plus the host leader's word when
       there are several hosts;
    4. a consume kernel that checks every part's record and the abort words, then folds with `r4_fold.hpp`'s element
       functions in rank order;
    5. a `consumed` write.

    The segments are registered with `DEVICEMAP`, so no CUDA IPC is needed. At M = 2, the leader's monitor thread
    proxies the TCP hop asynchronously.
  - *Failures.* Every failure sets the abort word and releases all waits. Released consume kernels trap, so no rank
    ever writes output for a failed round.
  - *Option (a)*, all ranks of a host in one process, is estimated at 2–3 weeks. It is a follow-up only if the window
    shows context switching dominates and MPS is unavailable.
  - *Tests.* The host tests (four forked processes, emulated streams, five plans) pass with `-Werror` and ASan/UBSan:
    the bits, back-pressure over 25 ring wraps on two streams, and failures (shape mismatch from each rank, abort,
    death, stall), with no output ever written. S2 and A3 pass unchanged. The CUDA side compiles with nvcc 13
    `-Werror` for `sm_121`, and the serve passes `-fsyntax-only`.
  - *Estimate.* M = 2 should reach ≈ 9–17 tok/s (central ≈ 12, about 2× socket). One host drain per layer stays,
    because the paged decode is host-routed. The window decides.
  - *Window.* Step 0 runs `mirage_tp2_stream_collective_gpu_test`: probe, cross-context ping-pong, collective
    correctness, a socket/shm/stream bench, and kill. It is the go/no-go before the serve's 1-Spark and 2-Spark A/B
    against socket.
- **KV track (user request 2026-10-28: one user, ≤ 4 concurrent requests). KV0 survey (docs/plans/2026-10-28-kv-cache.md
  on opt/kv0-cache; journal aggregates 10-21..10-28, 5,787 user requests, 93 active hours):** 145.4 M rows prefilled
  (23.6 h), **82 % avoidable** (≈ 18.2 h); contexts up to 1,016,730 tokens; 187 of 189 requests with TTFT > 60 s were
  avoidable misses (≥ 100K: p50 341 s, max 601 s). Causes: history diverging deep inside the bank (12.6 h, suspected
  frontend assistant-turn FIFO of 512 → re-tokenized turns), same-session side requests taking the main bank while
  another bank was idle (5.1 h), sparse/lost checkpoints (≈ 4.8 h; hints marked after the replay; banks 1–2 keep 4).
  Banks are not the bottleneck (3 × 1M; occupancy 24 % mean, concurrency ≥ 4 for 15 s total). 17 prefills ≥ 300K cut
  at exactly 600 s (cause to find). **Priority: this track first** — KV1 (frontend turn store + bank choice + 600 s)
  and KV2 (checkpoint hints + 8–12 geometric checkpoints per bank) in progress; KV3 (NVMe spill of used prefix) and
  KV4 (cross-session prefix fork) after measurement.
- **Window 8 (2026-10-28):** S4 stream-ordered collective: go/no-go GO (DEVICEMAP on tmpfs + memop waits released
  across contexts on GB10); 1 Spark 2.74 → 3.415 tok/s (+24.6 %, all cases +22–26 %) → **KEEP, default for 1 machine
  (with CUDA_MODULE_LOADING=EAGER)**; 2 Sparks +1.9 % (within run-to-run noise; cross-host hop ≈ 0.7 ms) → socket
  stays the default. Fault check PASS. Open: 2-Spark socket 5.64 (w6) → 5.2 (w8), unexplained; S2 leaves stale
  /dev/shm segments.
- **Window 9 (2026-10-28): KV1 (frontend turn store + bank choice + stream progress) and KV2 (checkpoint hints before
  replay, 10 checkpoints per bank, +70 MiB/rank) DEPLOYED** — full private gate PASS (44/44), rollback probe on a 334K
  conversation: restores at 6.4K/3.8K/22.6K below divergences of 4K/40K/150K; continuations byte-identical to truly
  cold runs; snapshot rel-kv-20261028 (rollback procedure in docs/reports/data/2026-10-28-w9/). K1 (tile-2 WO-A +
  compressor): gates byte-exact; WO-A not faster (spills at 255 regs), compressor ×1.88; TTFT −0.5..−0.9 % → **discard**.
  KV1's splice_missed/evicted fields now in production logs: re-measure the avoidable-miss share after a week of use
  before KV3 (NVMe spill) / KV4 (cross-session prefix fork).
- **D1 prep (offline, 2026-10-27, branch `opt/d1-finetune`).** The fine-tune pilot is packaged for one window on
  bc70 (`tp4/d1_finetune.sh all`, ~2.5 h incl. a 90 min training budget): W2 converter finished (compact traces,
  hold-out guard, sha256 manifest), batched hold-out eval with the ship rule (sampled tokens/verify ≥ +3 % and no
  greedy drop), export to a patched checkpoint source the unchanged H8 build packages (`h8_bc70.sh FT_PATCH=`; same
  sizes, so the H8 reserve). Runbook, hyperparameters and risks: `2026-10-27-d1-drafter-finetune.md`. No GPU step has
  run yet.
- **Window 10 (2026-10-28): D1 drafter fine-tune pilot** — ran end to end on bc70 (train 2,961 steps / 59 min; the
  hold-out guard kept 103 of 176 traces, ≈ 47K anchors vs the plan's 0.5M). Hold-out tokens/verify (capped): sampled
  3.9536 → 3.9639 (+0.26 %, SE ±0.015), greedy 4.3509 → 4.3346 (−0.38 %) → **do not ship**. Converter fixes merged
  (21aead3 pairing, 8ce879b chunked-prefill rows, 320e26f epochs). A future attempt needs ~10× the data or a different
  objective.

## Round close (2026-10-28)

| ID | Decision | Effect |
| --- | --- | --- |
| M0a/M0 | done | prefill profile; real replays are the benchmark |
| P1a lever 1 (prefill bulk RDMA ring) | **deployed** | cold TTFT −9..−12 %; decode unchanged |
| P1a lever 2 (sub-chunk overlap) | discarded | ≤ 1.5 % |
| P1b (attention bench + ncu) | done | measurement tooling; targets ranked |
| K1 (WO-A / compressor tile 2) | discarded | byte-exact; < 1 % TTFT (WO-A spills) |
| KV1 (frontend turn store, bank choice, stream progress) | **deployed** | targets 82 % avoidable-miss share; re-measure from logs |
| KV2 (checkpoint hints + 10 per bank) | **deployed** | restores land near the divergence |
| S1 / S2 (paged prefetch, shm collective) | discarded as defaults | −8 % / −15 % on 2 Sparks |
| S4 (stream-ordered collective) | **default on 1 machine** | +24.6 % on 1 Spark; noise on 2 |
| D1 (drafter fine-tune) | do not ship | no measurable acceptance change |
| P2 | folded into KV | |
| S3, E1, KV3, KV4 | deferred | S3/E1 need new design (and E1 hardware); KV3/KV4 after a week of KV1 logs |

Open findings: 2-Spark socket decode 5.64 (w6) → ~5.2 (w8) unexplained; stale /dev/shm segments from S2; WO-A needs a
register-lean design to beat its 2.5× floor; the ratio-2 compressor tile 2 is ×1.88 on its own (worth folding into a
later prefill kernel change).

## Follow-up round (2026-11-04)

Autoresearch decode round on the free cluster: 9 experiments, one kept (R1, the PDL-aware RDMA decode gather,
+1.9 % harness, release gate PASS); host tuning, policy temperature, router PDL, gather-spin L2 prefetch, draft-step
CUDA graphs and the compressor geometry measured and discarded. Record, data and next levers:
`docs/reports/2026-11-04-tp4-release.md`.
