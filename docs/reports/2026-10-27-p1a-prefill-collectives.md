# P1a: prefill collectives — RDMA bulk gather and deferred attention tails

Branch `opt/p1a-prefill-collectives` (from main 3b1c97a). Round plan item P1 (lever (a) of M0: "prefill
collectives: RDMA gather path + overlap by sub-chunk pipelining (≤ 30 %)"). Offline work only: no host access, no
GPU run. Everything is behind switches whose defaults keep today's behaviour byte for byte; the GPU window below
decides keep or discard.

## The problem (M0, 2026-10-27, 4 Sparks, TP4, production)

Cold prefill spends ≈ 30 % of wall time in collectives that run alone on the stream: at 16,839 rows 1.92 s of
6.26 s — `gather_attention` 275 calls / 16.3 GB / 1.06 s (the WO-B BF16 partials, ≈ 40 MB per rank per 4,096-row
span, plus the S5 top-k lists), `gather_ffn` 311 calls / 11.9 GB / 0.77 s (the colsplit wave parts and the BF16
branch parts), `reduce_bf16` 0.05 s, `broadcast` 0.03 s. Every one of them is ≥ 1 MiB per rank, so all go to NCCL
(the C1 ring takes ≤ 1 MiB), whose production settings are tuned for decode latency (2 channels, 1 MiB buffers):
≈ 15 GB/s of gathered output, about a quarter of what two 200 Gb/s ports could carry.

Already exhausted before this branch (lever 3, "narrower format"): every prefill gather already carries the
narrowest exact bytes — WO-B gathers BF16 partials (P1, not FP32), the waves gather E4M3 + scale parts
(`MIRAGE_V41_PREFILL_PARTS_FP8`, default on), the FFN output gathers the BF16 branch (`..._BRANCH_GATHER`, default
on), Engram rows use a broadcast. Nothing cheaper of that kind is left; the remaining levers are transport and
overlap.

## Lever 1: the RDMA bulk ring (`MIRAGE_V41_PREFILL_RDMA_GATHER=1`, default 0)

A second ring next to C1's decode ring (`runtime/modules/tp2_serving/rdma_gather.cu`, class `BulkRing`), on its own
queue pairs, registered rings and pinned proxy thread. `SpmdCollective` routes by per-rank payload: ≤ the decode
slot (`MIRAGE_V41_RDMA_GATHER_MAX_KB`, 1 MiB) → the decode ring as today; above → the bulk ring instead of NCCL
(`all_gather_fp32` and the R4 chunks of `ordered_reduce`, i.e. also the 8 MiB chunks of the embedding's BF16 R4).
The choice depends on the size alone, so every rank routes every call the same way.

- **Chunks through slots, pipelined.** A gather of B bytes per rank is ⌈B / C⌉ sequences of ≤ C bytes (C =
  `_CHUNK_KB`, default 2 MiB). The issue order (`bulk_schedule`) stages up to W = slots / 2 chunks ahead of the
  oldest uncollected one: stage(0..W-1), then collect(k), stage(k+W), … The stage copy of chunk k+1, the wire time
  of chunk k, its relays and the collect copy of chunk k−1 overlap. The stage kernel is the decode ring's; the
  collect kernel reads its sequence as `*seq − lag` (no host counter, graph-capturable like C1).
- **Slot reuse stays C1's argument** with W ≤ slots/2: a rank re-stages a slot only after its collect of
  q + slots − W, which needs every peer's stage of that sequence, which follows the peer's collect of
  q + slots − 2W ≥ q — so every receive and every relay of q is complete. The host simulation below catches the
  violation when W = slots (negative control).
- **Split relay** (`_SPLIT`, default 1). C1 relays each diagonal's whole slot through one neighbour, so two of the
  four cables carry 2n per direction and two carry n. The bulk ring sends origin o's first half to its diagonal via
  next[o] and the second half via prev[o]: every directed link carries exactly 1.5 n per sequence (the lower bound
  for a 4-ring all-gather: 3n must enter each rank over 2 links). For a bandwidth-bound gather that is 3/4 of the
  single relay's time on the busiest cable. Each half is split over both PCIe functions as in C1. Relays re-post
  received bytes unchanged at the same slot offsets.
- **Bits.** The gathered output is byte-identical to NCCL's all-gather (copies only; the fold is the caller's R4
  as before). Exact by construction; the probe compares digests across NCCL / ring / bulk.
- **Fail closed** as C1: completion errors, an unexpected origin / lane, a lane skipping a sequence, a byte count
  differing from this rank's staged count, no delivery within `_TIMEOUT_S` → abort word, `gather()` false, the
  watchdog reports "RDMA bulk gather: …". The hello word carries the bulk setting in bits 56..63 (a rank with
  another setting refuses at the handshake); the bulk ring bootstraps after the decode ring (rounds 3, 4) and
  requires it.
- **Cost.** Pinned host memory slots × C × (1 + world) = 80 MiB at the defaults (printed in the Rule H line as
  part of `rdma_pinned=`); one more busy-polling core (default the second-to-last CPU; the decode proxy keeps the
  last).
- **Proxy logic is testable.** The proxy's decisions live in `rdma_bulk_proxy.hpp` (pure C++, no verbs);
  `rdma_gather.cu` turns its posts into `ibv_post_send` and feeds it the completions. The host test drives the
  same object over a simulated four-rank ring.

Switches (every rank the same): `MIRAGE_V41_PREFILL_RDMA_GATHER` (0/1), `_CHUNK_KB` (64..16384, 2048), `_SLOTS`
(4..64, 8), `_DEVICES` (1..2, 2), `_SPLIT` (0/1, 1), `_CPU`, `_TIMEOUT_S` (300). Needs a serve built with
`-DMIRAGE_BUILD_RDMA_GATHER=ON` and `MIRAGE_V41_RDMA_GATHER=1` (both are production).

Note: despite the name the switch is not prefill-only — any gather above 1 MiB per rank moves, which includes the
16-row verify span's LM-head gather (≈ 2 MB) and the joint-verify heads. Probably neutral to better (one chunk, the
split relay), but the A/B must record decode tok/s too.

## Lever 2: deferred attention tails (`MIRAGE_V41_PREFILL_SUBCHUNKS=N`, default 1)

N ∈ {1, 2, 4, 8}. N ≥ 2 cuts the attention spans at sub_chunk_rows / N (4,096 / N rows) and, at world 4 on a
full-model rank, overlaps each span's WO-B gather and FFN-side tail with the next span's attention:

- `mirage_v41_prefill_attention` with the new `args.defer` (V5, `MirageV41AttentionDefer`: a second stream, two
  events, a buffer) runs steps (1)–(8) and WO-A / WO-B as before on the prefill stream, except that WO-B's GEMM
  writes this rank's partials straight into the buffer's rank slot of the [4][rows][5120] staging (wo()'s
  `defer_gather`: the GEMM of the gather path only). It then copies the span's attention mixes (pre/post/comb)
  into the buffer, **commits the window ring on the prefill stream** (the next span's step (4) copies the ring),
  records `ready` and returns. On the tail stream: wait `ready`, the in-place gather + R4 fold (`wo_gather_fold`:
  wo()'s own calls), hc_post / the FFN-side mHC / ffn_input (the unchanged tail code, now a lambda taking its
  scratch and stream), record `done`. Before writing the buffer again the next call waits for `done`.
- The bindings (`prefill_bindings.cpp`, `V41Model`): every ModelPort entry except `attention()` first joins a
  pending tail (`cuStreamWaitEvent(stream, done)`, no host wait); `synchronize()` too. So the layer's FFN (route),
  Engram, checkpoints, exports, decode and every span-mode call see a completed tail. The tail buffer lives in the
  prefill workspace right behind the attention scratch (`ChunkLayout::defer`, Rule H; the attention call then gets
  only the attention scratch as its workspace).
- One GPU-side collective order (`CollectiveOrder`, shared by the driver's and the FFN's `HookCollective`): while
  a tail is in flight, a collective on the prefill stream waits for the tail's gather (NCCL on one communicator
  from two unordered streams can deadlock; the RDMA rings order themselves anyway). Active only between a deferring
  call and its join, so verify spans, decode and the FFN's own side-stream gathers are untouched.
- Eligible calls only (`mirage_v41_prefill_attention_can_defer`): world 4, single bank, full rows, no journal, the
  BF16 partial-gather path on, the whole span in one gather (`wo_gather_rows == 0`, production), the call's workspace
  inside the attention scratch. Anything else joins first and runs as today. The banks call refuses a defer.
- **Bits.** The same kernels with the same arguments on the same bytes; only scratch addresses and the stream
  differ. The span cut itself is row-exact (spans already split at checkpoints; the S3 gate's layer/ced modes and
  the toy driver tests cover any cut). N = 1: no stream, no events, no order object, identical layout, identical
  calls.
- **Workspace.** The span scratch is per span row (≈ 390 KB/row): N = 2 frees ≈ 0.8 GB of attention scratch and
  needs a 109 MB tail buffer; the phase region is then the FFN's, and the prefill workspace drops from 3.970 GB to
  3.429 GB per rank (plan test).

What is overlapped: per layer, the WO-B gather (+ fold + tail) of span k with span k+1's attention up to its WO-B
GEMM. Not overlapped: the last span of each layer (the FFN joins), the FFN's own gathers (only lever 1 helps them),
and at the 8 index-source layers the next span's S5 list gather waits for the pending tail's gather.

### Scoped out on purpose: FFN gather overlap

The task named the FFN gathers for sub-chunk overlap too. Not done here: each colsplit wave's parts gather sits
between that wave's up GEMM and its down GEMM, and the next wave's up GEMM writes the same parts staging, so
overlap needs double-buffered wave staging inside `prefill_ffn_v41.cu` (the V6 wave scheduler, its ring slots and
the side-stream combines) — a separate, larger change with its own exactness gates. Lever 1 already moves the FFN's
transport (0.77 s at 16.8K) to the bulk ring; FFN overlap is the follow-up if the A/B shows the FFN gathers still
matter after J.

## Tests (offline, this branch)

Host, docker gcc:13 (`-Wall -Wextra -Wpedantic -Werror`, ASan + UBSan where noted), all PASS:
- `mirage_tp2_rdma_bulk_test` (new, ASan/UBSan): routes (split and single relay vs the plan), link balance (1.5 n
  everywhere with the split, 2 n busiest without), pieces and device parts tile every sequence; `bulk_schedule`;
  the proxy over a simulated four-rank ring (one FIFO per queue pair, random delivery order across pairs, the NIC
  reading the source only at delivery, the GPU's stage/collect waits): 40 seeds × {1, 2 devices} × {split, single}
  × 6 gathers of 16 B .. 4 KB at 256 B chunks — every rank's output byte-exact, no slot overwritten before its
  consumer read it, no deadlock; negative control: window = slots is caught overwriting a slot; window = slots/2
  clean over 100 seeds; proxy refusals (skipped sequence, wrong lane, own origin).
- `mirage_tp2_spmd_bulk_test` (new, ASan/UBSan): SpmdCollective at world 4 over localhost TCP with recording rings:
  bootstrap order (decode ring, then bulk ring on its own device count), routing (4 KiB and exactly 1 MiB → decode
  ring, 1 MiB + 4 and 25 MB → bulk, R4 8 MiB chunks → bulk, the 20-byte tail → decode ring, nothing → NCCL), hello
  disagreement refused, bulk without the decode ring refused, the env parser.
- Existing `mirage_tp2_rdma_plan_test`, `mirage_tp2_spmd_lifecycle_test`, `mirage_tp2_n_rank_test`: PASS
  (SpmdCollective changed).
- `mirage_deepseek_v41_prefill_plan_test` (+ `test_subchunks`, ASan/UBSan): for production-like requests (16,839,
  4,239, 752 follow-up, 32,768 state-only, a continuation with checkpoints), CED on and off, N = 2/4/8: every layer
  computes the same rows in the same class, FFN row sets, checkpoint captures, Expert policy and full row-layers are
  N = 1's; spans ascend, are disjoint, fit the cut; the layout places the tail buffer behind the attention scratch
  inside the phase region, V5's carve fits the bound, the workspace does not grow.
- `mirage_deepseek_v41_prefill_driver_test subchunks` (new group): 4 requests × cuts M, M/2, M/4 (one with lever 1
  on) at world 2 and world 4 equal the stepwise reference byte for byte (state, checkpoints, logits, next tokens,
  layer-major and CED, ranks agree, collective sequences equal across ranks).
- `mirage_deepseek_v41_deferred_tail_model_test` (new, ASan/UBSan): the deferral's stream/event protocol (the ops
  V5 issues, the bindings' join, the CollectiveOrder window) as a happens-before model over two layers × 1/2/4 spans:
  no data race, every collective after the previously issued one, 200 random executions leave the sequential
  program's state; negative controls caught: ring commit on the tail stream, WO-B without waiting for the previous
  tail, no CollectiveOrder, no join before the FFN.

Compile checks (local CUDA 13 container, x86, `-arch=sm_90`, verbs/OpenSSL/cubin headers stubbed for syntax only):
`rdma_gather.cu` (with `-Werror`), `prefill_attention_v41.cu`, `prefill_wo_v41.cu`, `rdma_gather_probe.cu`,
`v41_prefill_attention_test.cu` compile; `prefill_bindings.cpp` and `v41_serve.cpp` pass `g++ -fsyntax-only
-Werror`. The real build (aarch64, sm_121, the image's toolchain) is the window's first step.

Not tested offline (needs the GPU / the ring): the CUDA deferral itself (GPU gate `--tp4-defer` below), the bulk
ring on the NICs (probe below), performance.

## Expected effect

At 16.8K rows (M0: 6.26 s, collectives 1.92 s):
- **Lever 1** — bandwidth estimate: with the split relay the busiest link carries 1.5 n per chunk, so the gathered
  output rate is ≈ 2.7 × the per-link rate. C1's 1 MiB DEVICES=2 point (168 µs p50 incl. a full store-and-forward
  relay) implies ≈ 13.5 GB/s per link; line rate is 25 GB/s. → 35–55 GB/s of gathered output vs NCCL's 15
  (2.3–3.6×). Collectives 1.92 s → ≈ 0.6–0.85 s: **TTFT −1.1 to −1.3 s (−17 to −21 %)**; 50K (20.3 s): ≈ −3.5 s.
  Follow-up turn (752 rows, collectives 0.14 s): ≈ −0.08 s of 0.71 s.
- **Lever 2** on top (N = 2: 2,048-row spans, ~8 spans per layer at 16.8K): hides most of the remaining attention
  gathers (≈ 0.35–0.45 s after lever 1, minus the last span of each layer and the index-source stalls):
  **≈ −0.2 to −0.3 s more**; less for 4K prompts (2 spans per layer). Without lever 1 (NCCL) the hideable part is
  larger (≈ 0.6–0.8 s) but NCCL's kernels then compete with compute for SMs; measure. Smaller spans cost some GEMM
  efficiency and launches — the A/B decides between N = 2 and 4.
- Combined target: 16.8K 6.3 s → ≈ 4.8–5.2 s; 50K 20.3 s → ≈ 15.5–17 s. Above the round's keep threshold
  (TTFT ≥ 3 % at 20K and 50K cold) if lever 1 reaches even 1.5× NCCL.

## Risks

- Bulk ring on hardware: first run of the split relay and of multi-chunk pipelining on the NICs (the logic is
  simulated, the verbs layer is C1's). The probe's digests across modes are the first check.
- The per-link rate on GB10 may be host-memory or PCIe bound rather than wire bound (C1 saw ~13.5 GB/s per link at
  1 MiB); the stage and collect copies through mapped host memory (C1: the coherent L2 path) cost DRAM bandwidth
  while prefill computes (with lever 2 they overlap compute).
- One more busy-polling core; 80 MiB pinned (Rule H's collectives term; `_CHUNK_KB=1024` halves it).
- Size-based routing moves decode-side gathers > 1 MiB (16-row verify heads) to the bulk ring.
- Deferral: the CUDA path is unrun; `--tp4-defer` is its first execution. Stream concurrency could expose a hazard
  the model does not encode (a kernel reading something not listed). The S3 gate and the full private gate decide.
- N ≥ 2 changes the span size for everything, including the compute: GEMM tile efficiency at 1–2K rows and more
  launches might eat part of the overlap win.

## GPU window plan (for the main session)

Downtime: the probe, the gates and the A/B need the service stopped on all four hosts — ≈ 60–75 min. Rollback at
any point: restart the production service unchanged (env unset = today's paths; the new binary is not deployed
until a keep).

0. **Build precheck** (service stopped, `mirage-build-env`, one `-k` build): main's build.sh with
   `-DMIRAGE_BUILD_RDMA_GATHER=ON` and c1/build.sh's verbs mounts. Targets: `mirage_deepseek_v41_serve`,
   `mirage_tp4_rdma_gather_probe`, `mirage_deepseek_v41_prefill_attention_test`, and the host tests
   `mirage_tp2_rdma_bulk_test mirage_tp2_spmd_bulk_test mirage_tp2_rdma_plan_test mirage_tp2_n_rank_test
   mirage_tp2_spmd_lifecycle_test mirage_deepseek_v41_prefill_plan_test mirage_deepseek_v41_prefill_driver_test
   mirage_deepseek_v41_deferred_tail_model_test`; `ctest -R 'rdma_bulk|spmd_bulk|rdma_plan|n_rank|spmd_lifecycle|
   prefill_plan|prefill_driver_test_subchunks|deferred_tail_model'`.
1. **Kernel gates, one GPU** (bc70): `mirage_deepseek_v41_prefill_attention_test --tp4-defer` (default p0
   300/2045/16380, spans 3 × 16 (span-twin kernels, the qkv-split gather inside a deferring call), 3 × 100 (whole
   tail), 3 × 512 (the P2 chunked tail, F > 256)): every line 0 bad bytes, "every span deferred". The mixed case
   (a deferring span followed by a non-deferring one: layer-20 project/window-only spans, the join path) is covered
   by step 3's `ced` mode, not by this gate. Regressions of the touched code (wo() got the `defer_gather` flag, the tail became a lambda):
   `--wo-gather`, `--tp4-wo-b-gather`, `--tp4-qkv-split`, `--quick` (components + layers).
2. **Probe, four hosts** (`rdma_probe_4host.sh dist`, then):
   `MODES="nccl bulk ncclwide" OPS=gather_inplace,reduce_bf16 SIZES=1048576,2097152,4194304,10485760,20971520,41943040
   GRAPH=0 ROUNDS=50 rdma_probe_4host.sh run OUT1`, then bulk arms `BULK_CHUNK_KB=1024` / `4096` and `BULK_SPLIT=0`
   (`MODES=bulk`); `rdma_probe_table.py OUTn`. Pass: digests equal across ranks and modes. Expected `out_gbs`:
   nccl ≈ 15, bulk ≥ 30 at ≥ 10 MB (2 MB: one chunk, ≈ C1's 1 MiB point). **Gate for lever 1:** bulk ≥ 1.5× NCCL at
   10–40 MB, else discard lever 1 (record the numbers). `ncclwide` (8 channels, 4 MiB buffers) is information only:
   an env-only alternative if the bulk ring disappoints (it would need a separate communicator for prefill).
3. **S3 prefill gate** (`--prefill-gate`, four ranks, `MIRAGE_V41_PREFILL_GATE_MODES=scalar,layer,ced`, default
   cases): arms (a) `MIRAGE_V41_PREFILL_RDMA_GATHER=1`, (b) (a) + `MIRAGE_V41_PREFILL_SUBCHUNKS=2`, (c) (a) +
   `SUBCHUNKS=4`. PASS required; the start-up log must show the `RDMA bulk gather rank …` line and, for (b)/(c),
   `v41_prefill_subchunks … deferred_tail=1`.
4. **Serve A/B**, production weights, same binary, `MIRAGE_V41_PREFILL_COLLECTIVE_TRACE=1` on every arm:
   - I: today's env; J: + `MIRAGE_V41_PREFILL_RDMA_GATHER=1`; K: J + `MIRAGE_V41_PREFILL_SUBCHUNKS=2`;
     L: J + `SUBCHUNKS=4`; optional M: `SUBCHUNKS=2` without the bulk ring (NCCL).
   - Each: the real replays that are the round's prefill benchmark (M0 (c): btool-17 4.8K, btool-19 27K, edit-00
     38K; cold TTFT 3.07 / 11.06 / 15.02 s at M0), `gates/prefill_probe.py --sizes 4000,16000,50000` (cold + the
     follow-up turn; secondary curve), and the harness decode tok/s (decode gathers > 1 MiB moved in J).
   - Check the start-up lines: Rule H `rdma_pinned=` ≈ +80 MiB vs I and within `declared`; if the Rule H check
     fails, rerun with `MIRAGE_V41_PREFILL_RDMA_GATHER_CHUNK_KB=1024`.
   - Expected: 16K I 6.3 s → J ≈ 5.0–5.3 s → K ≈ 4.8–5.1 s; 50K 20.3 s → J ≈ 16.5–17.5 s → K ≈ 16–17 s;
     follow-up J −0.05 to −0.1 s; `v41_prefill_collectives` gather ms drop 2–3.5× in J.
   - **Decide J first.** If J lands the keep (≥ 3 % at 20K/50K, decode ≥ −1 %), K/L are optional; run them only
     if the window has time, and keep N ≥ 2 only on its own ≥ 3 % over J.
5. **Exactness for the kept arm**: the full private gate (44 replays + 16K/50K context + concurrency), the harness
   output identity, and the public suite on the official weights if those are affected — prefill changes always
   take the full gate.

Deploy (after a keep, separate approval per AGENTS.md): add the kept env to tp4.conf `EXTRA_RANK_ENV` on every
rank; rollback = remove it (same binary) or the previous serve.

## Files

- `runtime/modules/tp2_serving/rdma_gather_plan.hpp` (bulk routes, link bytes, chunk schedule),
  `rdma_bulk_proxy.hpp` (new: the proxy logic), `rdma_gather.hpp` (bulk config, env, agreement bits),
  `rdma_gather.cu` (`BulkRing`, `bulk_collect_kernel`, NIC helpers factored out of `Ring` unchanged),
  `spmd_collective.hpp` (routing, bootstrap rounds 3–4, abort/failure), tests `rdma_bulk_test.cpp`,
  `spmd_bulk_test.cpp`, CMake.
- `runtime/backends/deepseek_v41_ffn/cuda/prefill_v41.hpp` (`MirageV41AttentionDefer`, `args.defer`,
  `..._defer_bytes`, `..._can_defer`), `prefill_attention_v41.cu` (deferred path, tail lambda),
  `prefill_wo_v41.cu` / `prefill_internal_v41.hpp` (`defer_gather`, `wo_gather_fold`, `wo_gather_path`),
  `tests/v41_prefill_attention_test.cu` (`--tp4-defer`).
- `runtime/experiments/deepseek_v41/serve/prefill_bindings.cpp` (switch, tail stream, joins, `CollectiveOrder`),
  `prefill_plan.{hpp,cpp}` (`deferred_tail`, `ChunkLayout::defer`, `deferred_tail_bytes`), `v41_serve.cpp` (bulk
  ring construction), tests `prefill_plan_test.cpp`, `prefill_driver_test.cpp` (group `subchunks`),
  `deferred_tail_model_test.cpp`, CMake.
- `runtime/experiments/deepseek_v41/ring/rdma_gather_probe.cu` (bulk mode, `gather_inplace`, `out_gbs`),
  `rdma_probe_4host.sh` (modes `bulk`, `ncclwide`), `rdma_probe_table.py` (all modes, GB/s).
