# C1: decode-size collectives over RDMA (TP4 DSpark, four Sparks)

Branch `perf/c1-rdma-gather` (from `tp4/integration` 737fc08). Goal: replace the
NCCL all-gather under every R4 all-reduce (and `all_gather_fp32`) with a one-hop
RoCE RDMA gather for decode-size payloads, bit-identical by construction (the
fold is untouched), as a step towards 100 tok/s single-stream.

## Why

At world 4 every all-reduce is `ncclAllGather` into a staging buffer followed by
the rank-ordered R4 fold (`r4_fold.hpp`). The live span traces (coordinator,
2026-10-26, rank 0, rows = 4) put the per-span collective cost at 4.9 ms of a
46 ms step: 40 FP32 R4 all-reduces at ~71 us each (WO-B, rows x 5120 FP32 per
rank), 3 BF16 all-reduces at ~550 us (embedding/Engram, dominated by rank skew),
3-4.5 attention gathers; 6.5 ms at rows = 6. NCCL also has a ~1 % tail of
0.5-0.7 ms per collective and is slow inside replayed CUDA graphs on this stack
(exp9: -45 %), so the layers are not graph-captured.

sudoingX/dgx-spark-deepseek-v41 (Apache-2.0), adapting TensorFold's one-hop
RDMA gather, measured 14.6 us per decode all-reduce inside a CUDA graph against
NCCL's 36 us on two Sparks.

## Design (`runtime/modules/tp2_serving/rdma_gather{.hpp,.cu,_plan.hpp}`)

- Staging kernel: copies this rank's bytes into a slot of registered host memory
  (`posix_memalign` + `mlock` + `cudaHostRegister(Mapped|Portable)`; the GPU
  reaches it over the coherent L2 path), publishes the size and rings a
  doorbell (one system fence a block, as NCCL's proxy FIFO), then copies the
  own slice to the output while the writes are on the wire.
- Pinned CPU proxy thread: on the doorbell RDMA-writes the slot with immediate
  into each neighbour's receive slot for this rank (one RC queue pair per cable
  and PCIe function); on a receive completion publishes the per-(slot, origin)
  sequence flag; counts own send completions to free the send slot.
- Collecting kernel: waits for every other origin's flag (abort word checked
  every 1024 spins), copies the slots out in rank order (four loads in flight a
  thread) into `[world][n]`: the R4 staging for a reduce (then the unchanged
  fold), or the caller's output for `all_gather_fp32`.
- Diagonal delivery (world 4, pairs 0-2 and 1-3 have no cable): proxy relay.
  The neighbour's proxy re-posts the received slot, unchanged, to the rank
  across the ring; the immediate carries the origin in its top 4 bits (28-bit
  sequence, extended per (origin, device)). Origin at an even position on the
  cycle is relayed by its `next`, odd by its `prev`: every rank relays exactly
  one origin and every directed link carries two slots per gather. The relay is
  posted once every device delivered the part and the relaying rank has staged
  the same sequence (so it knows the byte count; a mismatch fails closed). Not
  IP forwarding: that exists only for 0<->2 (33bb) and would put the kernel on
  the data path. Not a ring reduce-scatter: the fold order stays.
- Slot reuse (slots = 8, min 2) is safe with the relay: A's write of q + slots
  into relay R's slot can only follow A's collect(q + slots - 1), which needs
  target C's bytes for that sequence, hence C's collect(q + slots - 2) >=
  collect(q), i.e. C has the relayed q and R's NIC finished reading the slot.
  Calls on different streams are serialized in call order by an event.
- Topology from host configuration: every rank enumerates its IPv4 RoCE v2 GIDs
  (`ibv_query_gid_ex`; index 3 on two ports, 5 on the others), rank 0 gathers the
  table over the collective's authenticated star links, every rank computes the
  same plan (`plan_ring`: a shared /24 is a cable; 10.10.12/13 r0-r1, 23/24
  r1-r2, 34/35 r2-r3, 14/15 r3-r0; the plain function before the P2 function)
  and the plan digest tags the queue-pair exchange. Round 0 addresses, round 1
  queue pairs (to RTS), round 2 barrier, then the proxies start.
- All ranks agree: the hello header's position carries the agreement word
  (on/off, MAX_KB, slots, devices); a mismatch fails the handshake by name.
- Fail closed: a failed completion, an unexpected origin/queue pair, a byte-count
  mismatch, no progress for `TIMEOUT_S`, or `abort()` set the abort word (every
  GPU wait gives up), `gather()` returns false from then on (the hooks fail like
  an NCCL error) and the watchdog reports "RDMA gather: <why>".
- Kept out on purpose (sudoingX measured and dropped them): NIC-written flag
  mode, L2 discard, ring all-gather, the napping proxy.

Attribution: `third_party/NOTICE.tensorfold-rdma-gather` (TensorFold Apache-2.0,
MIT for pre-0.6.0 parts; sudoingX Apache-2.0).

## Switches (every rank the same; default off)

`MIRAGE_V41_RDMA_GATHER=1`; `MIRAGE_V41_RDMA_GATHER_MAX_KB` (1024: larger
per-rank payloads stay on NCCL; the choice depends on the element count alone),
`_SLOTS` (8), `_DEVICES` (1 or 2 PCIe functions per cable), `_CPU` (proxy core;
default the last), `_TIMEOUT_S` (60). Rings: slots x MAX_KB x (1 + world) pinned
host bytes per rank (40 MiB at the defaults), printed in the Rule H line as
`rdma_pinned=`; the live slack is ~1.4 GB.

## Build

`-DMIRAGE_BUILD_RDMA_GATHER=ON` (library `mirage_tp2_rdma_gather`, needs
libibverbs headers and the unversioned .so; targets linking it define
`MIRAGE_HAVE_RDMA_GATHER`). The image c5cfdf9f11e4 has neither:
`/home/null/tp4-agents/c1/build.sh` on spark-bc70 is main's build.sh plus the
option and host mounts of `/usr/include/{infiniband,rdma}`,
`libibverbs.so{,.1,.1.14.50.0}` and `libnl-3.so.200`, `libnl-route-3.so.200`
(ld refuses `libibverbs.so` without its DT_NEEDED libraries). The rank
containers already mount the runtime libraries and the uverbs devices.

## Probe (phase 1)

`mirage_tp4_rdma_gather_probe` (`runtime/experiments/deepseek_v41/ring/`): the
production `SpmdCollective` and bootstrap over the real star links; ops
`gather` (`all_gather_fp32`), `reduce_fp32`, `reduce_bf16` (ring or NCCL
all-gather + fold); per-rank payloads 10/20/80/120/320/1024 KB; eager
host-synchronized p50/p99/max us and back-to-back mean us; 32 calls captured in
one CUDA graph; FNV digests of the outputs compared across ranks (the close
proof) and across the NCCL and RDMA runs. Driver `rdma_probe_4host.sh dist|run`
(gpu.lock on 2a59, 33bb, bc70, c4e4 in order; containers `c1-probe-rN`),
table `rdma_probe_table.py`.

### Results (2026-10-26, service stopped, rank 0; every digest equal across ranks and modes)

Per-rank payload bytes; us. eager = host-synchronized single call (p50 / p99),
mean = back-to-back GPU time per call; graph = 32 calls in one CUDA graph, per
call. One PCIe function per cable (DEVICES=1). `reduce_bf16` is within 1 us of
`reduce_fp32` at every size (the same bytes on the wire).

| op | bytes | NCCL p50 | p99 | mean | RDMA p50 | p99 | mean | graph NCCL -> RDMA |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| gather | 10 K | 32.3 | 580 | 26.0 | 20.4 | 22.4 | 17.4 | 54.0 -> 15.4 |
| gather | 20 K | 35.2 | 406 | 30.7 | 24.4 | 61.9 | 20.4 | 55.3 -> 18.9 |
| gather | 40 K | 52.7 | 180 | 45.3 | 29.0 | 38.1 | 26.0 | 64.0 -> 24.4 |
| gather | 60 K | 58.0 | 502 | 55.2 | 34.3 | 42.5 | 32.5 | 79.0 -> 30.8 |
| gather | 80 K | 52.0 | 376 | 50.8 | 43.4 | 64.7 | 38.2 | 76.0 -> 36.8 |
| gather | 90 K | 51.9 | 164 | 49.6 | 48.4 | 84.1 | 42.0 | 70.8 -> 39.2 |
| gather | 120 K | 60.2 | 321 | 57.5 | 53.3 | 91.3 | 50.9 | 79.0 -> 48.3 |
| gather | 160 K | 67.2 | 294 | 65.3 | 66.4 | 84.1 | 64.6 | 89.0 -> 60.6 |
| gather | 240 K | 93.0 | 508 | 91.3 | 86.9 | 91.6 | 83.3 | 114.1 -> 81.3 |
| gather | 320 K | 115.8 | 234 | 113.7 | 105.9 | 111.2 | 103.0 | 135.6 -> 100.6 |
| gather | 758 K | 210.7 | 562 | 209.4 | 215.2 | 309.0 | 218.2 | 235.3 -> 209.8 |
| gather | 1 M | 270.7 | 630 | 270.2 | 280.1 | 335.2 | 281.6 | 298.2 -> 275.2 |
| reduce_fp32 | 10 K | 31.7 | 157 | 26.9 | 22.5 | 28.7 | 19.5 | capture refused (both) |
| reduce_fp32 | 20 K | 36.8 | 43.9 | 32.1 | 26.6 | 50.4 | 22.6 | |
| reduce_fp32 | 40 K | 48.3 | 417 | 44.1 | 30.7 | 43.0 | 28.2 | |
| reduce_fp32 | 60 K | 59.3 | 72.5 | 57.0 | 37.8 | 50.0 | 34.6 | |
| reduce_fp32 | 80 K | 55.2 | 276 | 52.0 | 46.0 | 56.4 | 41.2 | |
| reduce_fp32 | 90 K | 54.3 | 59.4 | 53.1 | 48.7 | 67.5 | 44.5 | |
| reduce_fp32 | 120 K | 61.4 | 71.5 | 59.9 | 56.3 | 74.7 | 54.3 | |
| reduce_fp32 | 160 K | 68.6 | 83.0 | 67.5 | 68.6 | 105.4 | 68.0 | |
| reduce_fp32 | 240 K | 95.2 | 140 | 94.5 | 89.1 | 95.2 | 87.4 | |
| reduce_fp32 | 320 K | 118.8 | 139 | 116.5 | 109.5 | 144.3 | 106.9 | |
| reduce_fp32 | 758 K | 215.0 | 233 | 211.7 | 219.1 | 348.1 | 220.9 | |
| reduce_fp32 | 1 M | 274.4 | 297 | 276.6 | 286.4 | 507.6 | 293.6 | |

Reading: the NCCL p99 tail (157-630 us, the known ~1 % wake-up tail) is gone
(RDMA p99 22-110 us below 320 K). Floors: 20 us eager / 15 us in a graph against
NCCL's 32 / 54; the two-hop relay costs ~5 us over sudoingX's two-node 14.6 us.
With one function per cable the eager win shrinks from 1.6x at 10-60 K to
~1.07x at 240-320 K and turns into a 2-3 % loss at 758 K-1 M (two slots per
directed link, own + relayed, on one 100G function); in a graph the RDMA gather
wins at every size. The reduce path refused capture in both modes before the
capture-aware `acquire()` (external event nodes; see phase 3).

Round 3, DEVICES=2 (both PCIe functions of every cable; the slot split in
16-byte units over the two queue pairs, the relay forwarding each part on the
same function). RDMA only (NCCL as above); same digests.

| bytes | RDMA p50 | p99 | mean | graph | vs NCCL eager p50 | vs NCCL graph |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 K | 19.5 | 29.5 | 16.3 | 14.4 | 1.66x | 3.75x |
| 20 K | 21.9 | 27.6 | 19.7 | 17.7 | 1.61x | 3.12x |
| 80 K | 33.5 | 58.0 | 30.0 | 27.8 | 1.55x | 2.73x |
| 120 K | 39.2 | 53.6 | 35.5 | 33.6 | 1.54x | 2.35x |
| 160 K | 46.2 | 59.4 | 42.0 | 40.5 | 1.45x | 2.20x |
| 320 K | 66.1 | 87.5 | 62.9 | 61.8 | 1.75x | 2.19x |
| 758 K | 129.9 | 178.0 | 127.5 | 124.7 | 1.62x | 1.89x |
| 1 M | 168.0 | 230.2 | 175.2 | 175.6 | 1.61x | 1.70x |

(`reduce_fp32` with DEVICES=2: 21.7 / 24.6 / 35.8 / 42.0 / 52.1 / 69.2 / 134.2 /
169.7 us p50 at the same sizes.) Both functions win at every size, so the
defaults are DEVICES=2 and MAX_KB=1024; with one function MAX_KB=512 is the
eager crossover. The LM-head gather (126 / 505 / 758 KB at 1 / 4 / 6 rows) stays
on the ring at the default; any smaller MAX_KB moves it between paths by k,
deterministically per call.

### Rounds 4-5: the capture-aware fold, the defaults, the per-layer graph

After c50ef17 (`acquire()`/`fold()` and the ring's ordering event as external
event nodes inside a capture) the R4 reduce captures in both modes; digests of
the captured reduces equal the eager ones. RDMA with the serve defaults
(DEVICES=2), NCCL as before; rank 0; us per call.

| op | bytes | NCCL eager p50 / p99 | NCCL graph | RDMA eager p50 / p99 | RDMA graph |
| --- | ---: | ---: | ---: | ---: | ---: |
| gather | 10 K | 34.5 / 171 | 47.4 | 19.4 / 22.4 | 16.9 |
| gather | 20 K | 41.8 / 443 | 51.1 | 22.1 / 28.1 | 18.5 |
| gather | 80 K | 52.2 / 410 | 77.2 | 32.9 / 43.7 | 29.7 |
| gather | 120 K | 58.8 / 280 | 87.8 | 40.7 / 55.2 | 35.2 |
| gather | 320 K | 115.8 / 270 | 137.3 | 65.6 / 91.6 | 63.0 |
| gather | 1 M | 270.6 / 620 | 287.6 | 162.9 / 230 | 167.1 |
| reduce_fp32 | 10 K | 32.7 / 388 | 52.6 | 22.5 / 25.6 | 18.4 |
| reduce_fp32 | 20 K | 38.9 / 158 | 53.4 | 24.6 / 35.8 | 20.7 |
| reduce_fp32 | 80 K | 55.2 / 189 | 78.3 | 35.7 / 44.0 | 31.6 |
| reduce_fp32 | 120 K | 61.5 / 179 | 96.7 | 43.9 / 54.3 | 37.7 |
| reduce_fp32 | 320 K | 119.7 / 464 | 157.6 | 68.7 / 84.7 | 67.2 |
| reduce_fp32 | 1 M | 275.9 / 358 | 325.6 | 172.4 / 227 | 175.2 |

(`reduce_bf16` within 1-2 us of `reduce_fp32` everywhere.)

Per-layer graph bench (`--ops layer`): 12 kernels of 4 us busy time each, one
WO-B R4 reduce of `bytes` after the sixth, one 10 KB Window gather at the end;
40 layers back to back eager, or one layer captured once and replayed 40
times. `layer_nocoll`: the same without collectives.

| bytes | NCCL eager | NCCL graph | RDMA eager | RDMA graph | no collectives eager / graph |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 K | 129.4 | 799.2 | 109.0 | 92.2 | 73.7 / 55.3 |
| 20 K | 137.8 | 811.9 | 111.6 | 94.4 | |
| 80 K | 155.7 | 884.7 | 122.1 | 103.8 | |
| 120 K | 163.1 | 917.1 | 128.7 | 110.8 | |
| 320 K | 222.9 | 918.9 | 158.9 | 140.7 | |
| 1 M | 381.8 | 1282.4 | 255.8 | 239.1 | |

Reading: NCCL inside a replayed graph costs +670..900 us per layer here (two
collectives), which reproduces exp9's -45 % (the cause inside NCCL's graph
launch path remains an inference); the ring inside
the same graph costs nothing extra and the graph recovers 17-18 us of launch
idle per layer (the 12 launches' gaps: 73.7 -> 55.3 without collectives). The
eager ring saves 20-34 us per layer against eager NCCL at decode sizes (two
collectives). The serve's host idle per layer (knowledge.md: ~55 us incl.
route drains and per-layer syncs) is more than this synthetic's 18 us, so the
graph figure is a lower bound.

## Gates

- Host (image on bc70, 2026-10-26): `mirage_tp2_rdma_plan_test` (new),
  `mirage_tp2_spmd_lifecycle_test`, `mirage_tp2_n_rank_test` (world-4
  bootstrap, proofs, fail-stop), `mirage_tp2_serving_test`,
  `mirage_tp2_memory_protocol_test`: PASS.
- GPU: `mirage_deepseek_v41_mxfp4_colsplit4_test --rows`: PASS (bc70, the
  1f7dff3 build; the test does not link r4_fold.cu, so the later event change
  does not touch it). Probe digests: 30 (op, size) groups over rounds 1-3,
  NCCL and RDMA, eager and graph, one and two functions: all equal.
- Live: the autoresearch harness's output identity after the main session's
  deploy (rank-order fold bits are NCCL's by construction; this gate proves the
  serve wiring).

## Deploy (main session)

- Binary: a serve built with `-DMIRAGE_BUILD_RDMA_GATHER=ON`. Main's
  `build.sh` does not set it and mounts no verbs headers/libraries: either add
  the option plus the mounts of `c1/build.sh` (`/usr/include/infiniband`,
  `/usr/include/rdma`, `libibverbs.so{,.1,.1.14.50.0}`, `libnl-3.so.200`,
  `libnl-route-3.so.200`) or release `SERVE_PATH=/home/null/tp4-agents/c1/out/
  native/experiments/deepseek_v41/layer0_ffn/mirage_deepseek_v41_serve`
  (branch ee08ae1). A serve without the library fails closed at start when the
  switch is set ("needs a serve built with MIRAGE_BUILD_RDMA_GATHER=ON").
- Switch: `MIRAGE_V41_RDMA_GATHER=1` in tp4.conf `EXTRA_RANK_ENV` (every rank;
  the hello refuses a mix). Defaults otherwise (DEVICES=2, MAX_KB=1024, SLOTS=8,
  proxy on the last CPU, 300 s progress timeout). The start-up log prints
  `RDMA gather rank r of 4: ... link to rank ..: rocep1s0fX(gid ..), roceP2p1s0fX(..)
  ...; relays rank a to rank b` and `rdma_pinned=41943040` in the Rule H line.
- Rollback: unset the switch on every rank (the same binary runs NCCL alone;
  the hello word is 0). No stage, target or model change.
- Degraded cabling: the default DEVICES=2 needs both PCIe functions of every
  cable up (`plan_ring` refuses a cable with one pair: fail closed at start,
  "a cable has fewer device pairs than requested"); with a P2 function down,
  set `MIRAGE_V41_RDMA_GATHER_DEVICES=1` on every rank (it is in the
  agreement word; `_CPU` and `_TIMEOUT_S` are not and may differ per rank).
- The built serve in `c1/out` is from ee08ae1; the two later commits
  (1b25198 driver/table, a50f16e docs) change no binary.
- Code default stays off; flipping it (one line in
  `rdma_gather_config_from_env`) is a follow-up once the live identity run
  passes.

## Phases and predicted T(k)

Per-call deltas (eager p50, NCCL -> RDMA with two functions): 10 K -15 us,
20 K -14..-20, 80 K -19, 120 K -18, 160 K -21, 320 K -50, 758 K -81, 1 M -103,
plus ~2-4 us per call of NCCL tail (1 % at 157-630 us). Per span of r rows the
ring carries: 40 WO-B R4 reduces (r x 20 KB; r >= 9: the P1 BF16 gather, r x
10 KB), the routed Window gathers (per-row `all_gather_fp32` at
`v41_serve.cpp:1215`: 40 x r calls of 10 KB, unless the side communicator
groups them), the LM-head gather (r x 126 KB), the embedding and Engram BF16
reduces, the drafter's small gathers.

- Phase 1 (done): the probe above.
- Phase 2 (this branch, eager, under `ordered_reduce` + `all_gather_fp32`):
  T(1 row) 37.3 -> ~36.0 ms (-1.3), T(4 rows) 57.5 -> ~54.2 (-3.3), T(6 rows)
  66.9 -> ~62.3 (-4.6), i.e. -3.5 % .. -7 %; about +5 % tok/s at today's
  tokens per verify. The routed-gather term (40 x r calls) is the largest and
  the least certain: the live span trace lists reduce_fp32 = 40 and
  reduce_bf16 = 3 calls per span but not the Window gathers (they are timed
  by the OwnerStore's `collective_timing_`, `MIRAGE_V41_COLLECTIVE_TIMING=1`);
  if the rows are grouped, that term is ~0.7 ms instead of 2-3 ms. Measured
  live by the main session's A/B (arm I NCCL, arm J the switch on).
- Phase 3 (one CUDA graph per layer kind with the ring's stage + collect
  kernels inside; the capture-aware staging events of c50ef17 are the
  prerequisite, the probe's `layer` op the first measurement): graph-mode
  collectives are 17-38 us (10-120 K) against 19-44 eager, and the layer's
  host launch idle goes: 17-18 us per layer in the synthetic (a lower bound;
  knowledge.md counts ~55 us per layer in the serve incl. route drains and
  syncs). Prediction: -1.5 .. -3 ms per step on top of phase 2 (T(1) ~33-34
  ms). The exp9 Window-graph code (`MIRAGE_V41_WINDOW_GRAPH`) is no longer in
  the serve, so this is new code: capture the FFN side of a layer (the
  Window's kernels + the routed gather(s) + the WO-B reduce's gather and fold)
  on one stream per graph with the same call sequence on every rank; NCCL
  must stay outside every graph (+670..900 us per layer inside one here).
