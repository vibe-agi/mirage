# A4: paged routed-Expert pool for TP4 ranks (design, 2026-10-27)

Module A4 of `docs/plans/2026-10-27-tp-world-n.md`. Goal: a TP4 rank whose routed-Expert pool cannot hold all
15,360 colsplit4 blocks (5,050,368 B each, 77.6 GB per rank) still serves, with output bits identical to the
fully resident 4-Spark service; misses are read from the rank's Expert pack. Needed by the (2,1) and (1,1)
topologies (A3: 2 or 4 virtual TP4 ranks per host).

## Decision

**A paged pool runs the host-routed decode path that already exists; the device-routed Windows stay exactly as
they are for full residency.** No kernel, Plugin or PackageRuntime change.

Why not a mutable Window table (option a) or Window-plus-fallback (b): a miss can only be known once the layer's
Router ids are on the host, i.e. after the stream has drained up to the Router. That drain is exactly what
`ModelRuntime::emit_nodes` does before `ExpertStorePort::dispatch_routed`, and `OwnerStore::dispatch_routed`
already does everything a paged Window would: `local_.acquire` (cache admission: hits pinned, misses read from
the pack in one I/O batch, LRU or decayed-LFU eviction), then `launch_mxfp4_colsplit4` with each route's
`device_block`. Once the drain is paid, the Window's only advantage (no host route read) is gone, and the mutable
table would add an ABI extension, a pinned-table upload per layer and a CUDA build risk for nothing. (a) would win
only near a 100 % hit rate, where the full-residency profile is the right answer anyway. (c) (hot set + layer
streaming) reads 384 blocks per layer per token, far worse than demand reads for decode.

Bits: the host-routed entry (`up` / `down`, ordered `(expert, ordinal)`, fused shared Expert) and the Window
(`up_routed` / `down_routed`) are each tested bit-equal to the EP2 reference row
(`v41_mxfp4_colsplit4_test.cu --decode` and `--rows`), so a paged rank computes the same partials as a Window
rank. Collectives: for one token both run the same two in-place all-gathers (`staging_words(true)`,
`output_words(true)`), so a paged rank interoperates with Window ranks in one group (the one-rank test below).
Only *where* the block bytes come from changes.

Full residency stays byte- and performance-identical: the default profile derives the same bytes as before (the
P = 1 goldens pass unchanged); the serve prepares the Windows exactly as before whenever the admitted profile is
full; production's wire connection identity is unchanged.

## What changed

| Piece | File | Change |
| --- | --- | --- |
| Profile | `src/mirage/adapters/deepseek_v41_tp_profile.py` | `derive_tp4_rank_profile(..., expert_residency="paged", expert_slots=N, prewarm_blocks=P)`: `maximum_slots = N + 384` caps Rule H; slots = Rule H's count (must be < 15,360); pool `slots`, `prewarm_blocks` (default all slots), `queue_depth = slots + 384`, `expert_arena_bytes`, `slot_count`, `full_expert_residency: false`. The A4 inputs are recorded in `derivation_inputs` only when paged. Default `"full"` unchanged. |
| Admission (native) | `serve/tp_group_target.cpp/.hpp` | `expert_residency(profile)`: full (15,360) or paged (384 .. 15,359); every geometry check uses that slot count; prewarm `== 15,360` (full) or `<= slots` (paged); `TpGroupRankBudget.full_expert_residency`, `.prewarm_blocks`. |
| Admission (mirror) | `src/mirage/adapters/deepseek_v41_tp4_admission.py` | the same, line for line. |
| Serve | `serve/v41_serve.cpp` (call sites + one `OwnerStore` hook) | keeps the admitted budget in `Rank::group_budget`; prewarm check = admitted prewarm; no Windows when paged (log line); DSpark refused when paged; span-set reservation; paged-rank environment check before NCCL; effective span mode folded into the wire connection; the paging line (`OwnerStore::complete_step`, paged ranks only). |
| Serve policy | `serve/paged_experts.hpp` (new, host-only) | `expected_prewarm`, `refusal` (environment), `reserved_demand_slots`, `report_steps` / `paging_line`, `span_mode_connection`. |
| Launcher | `tp4/tp4.sh` | the preflight's "all 15,360 blocks" check skips paged profiles. |
| Tool | `tp4/paged_stage.py` (new) | `apply` / `restore`: switch a deployed rank stage to a paged profile in place (three documents, snapshot, atomic replace) and back. |

### Verify spans, DSpark, joint verify

A paged rank has no Windows, so it has no span Windows: verify spans take the Lease-set path
(`PrefillDriver::span_ffn`, `MIRAGE_V41_SPAN_WINDOWS=0`), which was built for misses (row 0 required, later rows
resident-only and truncated by `SpecFault`, the pre-M10 path; prefill colsplit4 rows are bit-equal to the decode
reference row, contract R). Every rank of a group must run the same span mode (Window gathers vs the Lease-set
collectives), so:

- a paged rank refuses to start unless `MIRAGE_V41_SPAN_WINDOWS=0` is set (explicitly, meant for every rank);
- with span Windows effectively off (`MIRAGE_V41_SPAN_WINDOWS=0` or `MIRAGE_V41_TP4_WINDOWS=0`) a rank folds
  `"lease-set-spans"` into its wire connection identity (`paged_experts::span_mode_connection`), so a group whose
  ranks disagree fails at connect instead of hanging at the first span; production (both on) keeps its identity;
- `MIRAGE_V41_JOINT_VERIFY` must stay unset/0 on every rank: joint verify needs span Windows and the bindings
  fail closed without them (prefill_bindings.cpp:731);
- the span sets keep production's three live Lease sets (`reserved_demand_slots` = 40 for a paged rank, which
  holds no Windows; otherwise 43 sets x up to 96 pinned blocks could pin a small cache);
- DSpark (drafter Windows, span Windows, joint verify) is refused on a paged rank. Route for A6/A3: the drafter's
  own pool is small (384 blocks) and stays fully resident; its verify would use the Lease-set spans.

### Prefill

Code unchanged: `PackageStore` over the pool with stream admission into the ring. Layers whose super-chunk has
enough rows are prefetched whole (384 blocks, 1.94 GB), the others read their routed set on demand
(`MIRAGE_V41_PREFILL_OVERLAP=1` launches arrivals as they land; bits do not depend on the order). Throughput is
not production's: the ring is `stream_slots = 384` = exactly one colsplit4 layer (it was two layers of owned
Experts under EP2), so a prefetched layer L+1 cannot take ring slots until layer L's are released after its
combine: reads and compute of consecutive prefetched layers serialize (no deadlock). Expect ~0.3 s of reads per
prefetched layer per super-chunk (1.94 GB at 6 GB/s), i.e. ~13 s per 40-layer super-chunk, minus cache hits.
Lever: a two-layer ring (`stream_slots = 768`), a profile and admission change (both pin 384 today).

### Readahead and eviction (existing knobs, measure-free defaults)

| Knob | Default | Note |
| --- | --- | --- |
| `MIRAGE_V41_EVICT=lru\|lfu` | lfu on a paged pool (S1), unset elsewhere | V10: decayed LFU -7 % misses at no read cost. A full pool never evicts; its switch is read as before. |
| `MIRAGE_V41_LFU_HALF_LIFE` | 128 tokens | |
| `MIRAGE_V41_PREFILL_LFU` | 1 on a paged pool (S1), 0 elsewhere | with `lfu`: prefill hits count toward decode residency (V7m: -6 % decode, -17 % prefill misses). |
| `MIRAGE_V41_SPEC_CHUNKS` | 1 | speculative reads in parts behind demand. |
| prewarm (`paged_stage.py --prewarm-blocks`) | all slots | key order (layer-major) unless an activation `prewarm_profile` is given; LRU/LFU reshapes it. |
| `MIRAGE_V41_PAGED_REPORT_STEPS` | 256 | paged ranks only: one `[v41-paged-experts]` line per that many steps (decode lookups, hits, misses, hit rate, miss MB, stall ms/step; prefill lookups, streamed MB, stall); 0: off. |
| lookahead | on for a paged pool (S1) | `MIRAGE_V41_PAGED_LOOKAHEAD` etc., see S1 below; a full pool keeps `lookahead_enabled = false`. |

### NVMe reads and expected throughput

One source: the rank's Expert pack (`experts/rank<r>/` mounted per `mounts.json`), read by the activation's
io_uring O_DIRECT engine (retained fds) into the write-combined Arena (the same Arena type production uses).
A miss costs 5,050,368 B, ~0.84 ms at 6 GB/s; a decode token touches 40 x 6 = 240 blocks per rank, read layer by
layer (<= 6 per batch, so latency-bound below full drive bandwidth). Per rank and token:
`t_miss ≈ 240 · (1 − h) · 0.84 ms` on top of the host-path decode (production measured the Windows at +1.7 % over
it, exp 7). h = 0.9 → ~20 ms, h = 0.7 → ~60 ms, h = 0 → ~200 ms (~5 tok/s). The group runs at the slowest rank.
On one Spark (A3, 4 virtual ranks) the four ranks route identically per token and share one drive: their misses
add up (x 4/m); the ranks' caches are separate (4 x 77.6 GB > 128 GB).

## Tests (local, done)

- Python (`PYTHONPATH=src`, 2026-10-26, this branch): `tests/test_deepseek_v41_tp_profile.py` (paged derivation,
  Rule H bound, malformed requests), `tests/test_deepseek_v41_tp4_admission.py` (paged stage admits; seven forged
  paged documents and a forged partial full pool rejected), `tests/test_deepseek_v41_tp4_paged_stage.py` (apply /
  restore change only the three documents: every other file's bytes, inode, mtime and ctime unchanged), plus
  `test_deepseek_v41_tp4_{audit,budget,build,cluster,experts,layer_range,overlay,p1_golden,plan,rederive,resident}`,
  `test_deepseek_v41_dspark_plan` and `test_deepseek_v41_pipeline_profile`: 219 passed, 2 skipped.
- gcc 13.5 (docker `gcc:13`) `-Wall -Wextra -Wpedantic -Werror` + ASan/UBSan: `tp_group_target_test` (a paged rank
  2 admits beside full ranks; one-layer pool without prewarm; eight A4 rejections, each for its own reason) and
  `paged_experts_test`. `v41_serve.cpp` `-fsyntax-only -Wall -Wextra -Wpedantic -Werror` against the CUDA 13.4 /
  NCCL 2.32 wheel headers (no nvcc, no link). Not built: any CUDA TU, the serve binary.

## GPU window test plan (spark-bc70 build; production stopped)

Build (one `-k` build in mirage-build-env, service stopped): `mirage_deepseek_v41_serve` (the release `serve`), `mirage_deepseek_v41_tp_group_target_test`,
`mirage_deepseek_v41_paged_experts_test` (run both), and for regression `mirage_deepseek_v41_mxfp4_colsplit4_test --decode
--rows --quick` (proves host entry == Window == reference on this build).

1. Baseline A/B (no new stage): all four ranks full, `EXTRA_RANK_ENV=(MIRAGE_V41_SPAN_WINDOWS=0)` and once more
   with `MIRAGE_V41_TP4_WINDOWS=0` on rank 2 only: harness identity + 5 replays byte-equal; decode tok/s. This
   isolates the host-path cost at 100 % hits and proves mixed host/Window ranks.
2. Paged rank 2 at 50 %: `PYTHONPATH=src paged_stage.py apply <rank2 stage> <snapshot dir> --expert-slots 7680`
   (in place: only tp4-profile.json, memory-budget.json and activation.json change; binding.json stays valid
   because no model file is touched; never copy or hard-link the stage, a link moves the pinned ctime);
   `tp4_target.py --stage s0 --stage s1 --stage s2 --stage s3 --serve <new serve> --output <release>/target.json`;
   `EXTRA_RANK_ENV=(MIRAGE_V41_SPAN_WINDOWS=0 MIRAGE_V41_DSPARK=0)` (and no `MIRAGE_V41_JOINT_VERIFY`). Expect
   "paged Expert pool: 7680 of 15360 blocks cached" and `[v41-paged-experts]` lines on rank 2.
3. Same at 25 %: `paged_stage.py restore`, then `apply ... --expert-slots 3840`; then
   `MIRAGE_V41_EVICT=lfu MIRAGE_V41_PREFILL_LFU=1`.
4. Optional: `--prewarm-blocks 0` (cold start) to measure warm-up.
5. `paged_stage.py restore <rank2 stage> <snapshot dir>`, the previous target.json, production env.

Measure per run: reduced gate (harness 1 run: identity, tool call, needle; 5 of the 44 replays byte-equal to
`rec-ref-39eab2c`; health); decode tok/s (harness, code prompt and long prompt); rank 2's `[v41-paged-experts]`
lines (hit rate, miss MB, stall ms per step; set `MIRAGE_V41_PAGED_REPORT_STEPS` to the run's token count for one
line per run) and its prewarm time (activation log); 16K-prompt prefill tok/s separately (the one-layer ring
serializes prefetched layers, see Prefill); MemAvailable on bc70. Rollback: `paged_stage.py restore` (the snapshot
holds the three original documents with SHA256SUMS) and the previous target.json; nothing else changed.

## Risks

- **Host-path bit-rot**: `MIRAGE_V41_TP4_WINDOWS=0` has not been the production path since exp 7 (2026-10-22);
  later features were developed on the Windows. Step 1 of the window plan checks it first.
- **Span Lease-set path at world 4** (pre-M10) is likewise unexercised recently; spans only run with speculation,
  which a paged rank refuses, but the full ranks of a mixed group run with span Windows off too.
- **Lookahead**: S1 (below) wires it for paged ranks; before S1 decode misses were not prefetched.
- **NVMe contention**: rank 0's Engram row service reads the same class of drive; on one Spark (A3) four ranks
  share one drive.
- **Merges**: A2 also edits `v41_serve.cpp` and `tp_group_target.cpp`; A4's edits there are call sites and one
  helper (`expert_residency`). The layer-range stage profile (A1, P = 2) still requires full residency (39 GB per
  rank fits); paging a stage profile is a follow-up if ever needed.

## S1: decode prefetch, eviction default and the two-layer ring (2026-10-27)

To-do S1 of `docs/plans/2026-10-27-optimization-round.md`. Everything below is gated on a paged pool
(`full_expert_residency: false`); a full pool (the 4-Spark production) runs exactly the code it ran before:
`lookahead_enabled = false`, no Planner, the eviction switches read as given, the one-layer ring hard-coded in
admission, and the P = 1 profile bytes unchanged (P = 1 goldens pass).

Bits: speculation and eviction only decide which blocks are already in device memory when a layer's real Router
ids arrive. The routes, the bytes bound to them (`bindings_[i].device_block` of the acquired Lease) and the
colsplit4 launch are the real Router's; the lookahead Routers are hints and never reach a launch.

### Decode prefetch (`serve/paged_prefetch.hpp`, `OwnerStore`)

- The resident Plugin's lookahead Routers (plugin.cpp `launch_lookahead`: the Routers of L+1 and L+2 applied to
  layer L's Router input on a side stream, top-6 each) run on a paged rank. They approximate the next layers'
  routes (the real input of L+1 is L's output), so they are only prefetch hints. At world 4 the Router node
  (`layer.<L>.router`, full 384 x 5120 weight, replicated input) is the one TP2 has, so the Plugin needs no change;
  what was unverified is behaviour, which the window measures with the agreement counters below.
- `paged_prefetch::Planner` (one thread: the store's speculator thread) turns each layer's hints into an ordered
  candidate list: lookahead L+1 (first k by score), optionally the previous step's routes at L+1, then lookahead
  L+2; de-duplicated; when L's lookahead is late, the L+2 guesses made at L-1 stand in for L+1.
  `PackageRuntime::speculate(keys, cap)` starts at most `cap` reads per layer (skips resident and in-flight
  blocks; ring slots or free cache slots only, never an eviction; a queued guess becomes demand when its layer is
  demanded, one whose layer passed is dropped unread). Bounded by cap per layer, the ring (FIFO recycling of
  landed, unpinned blocks; the current layer's blocks are pinned by its Lease) and a 64-entry request queue.
- Posted after the layer's `acquire` (as the TP2 lookahead): the I/O thread submits speculative reads beside
  in-flight demand reads (expert_store.cpp `io_loop`), so posting earlier would make them share the drive with the
  layer's own misses.
- Previous-step hints are off by default: the previous token's blocks are the most recently used and still
  resident, so this source starts almost no useful reads (simulator, below).
- Agreement: when layer L's real routes arrive, the Planner scores what each source guessed for L. A
  `[v41-paged-prefetch]` line follows every `[v41-paged-experts]` line: recall of lookahead / previous / union, how
  often the lookahead was ready / stood in / absent, and the pool's `spec issued/used/promoted/cancelled/wasted`.
  This is the world-4 verification of the lookahead Routers.
- Cost: the side-stream GEMVs read 2 x 3.9 MB of Router weights per layer and token (~1.2 ms/token of DRAM time
  per rank at both depths; `MIRAGE_V41_LOOKAHEAD_DEPTHS=1` halves it); < 1 MB device scratch inside the UMA ceiling.

| Switch (paged ranks only) | Default | |
| --- | --- | --- |
| `MIRAGE_V41_PAGED_LOOKAHEAD` | 1 | lookahead Router hints (0: the Routers are not created) |
| `MIRAGE_V41_PAGED_PREVIOUS` | 0 | previous-step hints for L+1 (planned on the decode thread when the lookahead is off) |
| `MIRAGE_V41_PAGED_PREFETCH_CAP` | 4 | reads started per layer, 0..24 (0: no prefetch) |
| `MIRAGE_V41_PAGED_PREFETCH_K` | 6 | lookahead ids per depth, 1..6 |
| `MIRAGE_V41_PAGED_LOOKAHEAD_WAIT_US` | 1000 | longest poll for a layer's lookahead (a newer layer ends it) |
| `MIRAGE_V41_EVICT` / `MIRAGE_V41_PREFILL_LFU` | lfu / 1 | explicit values win |

Malformed values fail before NCCL. tp4.sh's `MIRAGE_V41_LOOKAHEAD=0` (the TP2 switch) does not affect paged ranks.

### Eviction default

Paged pools default to decayed LFU with prefill hits scored (`MIRAGE_V41_EVICT=lfu MIRAGE_V41_PREFILL_LFU=1`). The
only real-trace evidence is V10 (LFU -7 % decode misses, TP2 owner cache at 63 %) and V7m (prefill LFU 1: -6 %
decode, -17 % prefill misses). The toy trace below disagrees at a 9 % pool (LFU loses to LRU when routing is
recency-dominated with flat popularity), so the 1-Spark window A/B decides; the default is one switch.

### Two-layer ring (profile, admission)

`derive_tp4_rank_profile(..., stream_layers=2)` (paged only; recorded in `derivation_inputs` only when 2, so A4/A3
profiles keep their bytes) gives the pool 768 stream slots: the budget's `stream_slots` and `maximum_slots`, Rule H's
`expert_streaming_ring` term, the pool, the I/O queue depth and the totals. Rule H takes the extra ring out of the
cache (2 Sparks: 6,143 -> 5,759 slots per rank; 1 Spark: 1,410 -> 1,026, -27 %). `prefill_plan.cpp` already emits
`prefetch(L+1)` before layer L, so a 768 ring lets a whole-layer prefetched pass of L+1 stream in while L computes;
on-demand passes (< `prefetch_min_rows`) gain nothing. Admission (native and Python mirror): a paged P = 1 profile
admits 384 or 768, a full one only 384, a stage 0 or 384 (unchanged). Tool: `paged_stage.py apply|host-plan|apply-host
--stream-layers 2`. The default stays 1.

### Simulator (`routing_profile/paged_tp4_sim.py`)

One paged rank (TP4 ranks route identically), cache S + ring R, layer-major prewarm, LRU / decayed LFU (+ prefill
LFU), speculation as above, `prefetch_eval.SharedNvme` (V7h-calibrated shared drive) with k ranks per drive (one
logical miss = k reads of 5,050,368 B, 0.84 ms each), prefill passes from kind-3 records (one-layer ring serial,
two-layer ring overlapped for prefetched passes). Predictors: none, previous, lookahead (the official Routers on the
logged Router inputs), both, oracle.

**No route log exists in the repo**, so only the toy trace (`--synthetic`: a random Router over drifting inputs plus
kind-3 records; 400 decode steps, compute 1 ms per layer) has run. Its numbers exercise the model; they are not a
forecast:

| Toy trace | 2 Sparks (S 6,143, 2 ranks/drive) | 1 Spark (S 1,410, 4 ranks/drive) |
| --- | --- | --- |
| LRU, no prefetch | h 0.60, stall 161 ms/token | h 0.31, stall 560 |
| LFU + prefill LFU, no prefetch | h 0.59, 166 | h 0.21, 637 |
| + previous, cap 4 | h 0.62, 171 (wasted reads) | h 0.29, 683 |
| + lookahead, cap 4 | h 0.92, 132 | h 0.75, 593 |
| + oracle, cap 4 | h 0.99, 128 | h 0.85, 598 |
| LRU + lookahead + previous, cap 4 | h 0.92, 127 | h 0.81, 519 |
| two-layer ring (S - 384), LFU, lookahead + previous cap 4 | h 0.91, 137; prefill 82 -> 63 s | h 0.72, 618; prefill 226 -> 187 s |

What holds independently of the trace: on a drive-bound rank prefetch hides reads behind compute, it does not remove
them. The saving per token is bounded by min(non-I/O time, stall) times the share of misses guessed in time; even
the oracle only removes about the 40 ms of compute here. Hit rate rises a lot (misses become ring hits), stall much
less. Fewer bytes (eviction, cache size) are the other half.

Expected on the real service, from the measured totals and V10's prior (lookahead covers ~half of the misses), with
C = non-I/O ms/token and X = stall ms/token (the paging line gives X; C = token time - X):
- 2 Sparks (178 ms/token): if C ~ 50-70 ms, saving ~0.5-0.8 x C = 25-55 ms -> 6.5-7.9 tok/s (+15-40 %); LFU a few
  ms more if V10's -7 % holds.
- 1 Spark (364 ms/token, 3.4 ms per logical miss): C ~ 70-100 ms -> 3.0-3.4 tok/s (+10-25 %).
- Prefill on 2 Sparks with the two-layer ring: a prefetched pass goes from reads + compute to max(reads, compute),
  ~1.0 -> 0.65 s per layer of a 16K super-chunk (-35 %), for ~6 % of the decode cache.

What to record (routing does not depend on residency, so any deployment's rank 0 gives a paged rank's trace):
`MIRAGE_V41_ROUTE_LOG=<dir> MIRAGE_V41_ROUTER_INPUT_LOG=1` on rank 0 (forces the host-routed path, +1.7 %: window
only) during the harness and a few agentic replays (decode-heavy and long-prompt turns). Then
`paged_tp4_sim.py --log <dir> --checkpoint <1017 safetensors dir> --index <model.safetensors.index.json>
--topology 2spark|1spark --attn-ms/--ffn-ms <measured C / 80> --out sim.json` prices every arm on real routes and
picks cap, eviction and ring per topology.

### Tests (local, done)

- gcc 13.5 (docker `gcc:13`), `-Wall -Wextra -Wpedantic -Werror`, ASan/UBSan: `paged_prefetch_test` (switches,
  eviction defaults, candidate order / de-duplication / bounds, stand-in, agreement tallies, the line),
  `tp_group_target_test` (+ S1: a paged 768 ring admits beside full 384 ranks; full 768, paged 1152 / 0 and ring
  mismatches in pool / I/O queue / profile are rejected, each for its own reason), `paged_experts_test`.
  `v41_serve.cpp` `-fsyntax-only -Werror` against the CUDA 13 / NCCL wheel headers (a negative control fails as
  expected). Not built: any CUDA TU, the serve binary.
- Python: `tests/test_deepseek_v41_tp4_paged_ring.py` (new) with the TP4 profile / admission / stage / virtual-rank /
  P = 1 golden / package / layer-range / pipeline-profile / rederive / budget suites: 167 passed.
  `routing_profile/test_paged_tp4_sim.py`: 7 passed (needs numpy).

### GPU window plan (S1)

Build as in the A4 plan (one `-k` build, service stopped), plus `mirage_deepseek_v41_paged_prefetch_test`. Every arm:
`EXTRA_RANK_ENV=(MIRAGE_V41_SPAN_WINDOWS=0 MIRAGE_V41_DSPARK=0 MIRAGE_V41_PAGED_REPORT_STEPS=<run tokens>)`, reduced
gate (harness identity / tool call / needle, 5 replays byte-equal to the reference, health), harness decode tok/s
(code and long prompt), 16K-prompt TTFT, the rank logs' `[v41-paged-experts]` and `[v41-paged-prefetch]` lines,
MemAvailable.

0. (Optional, in a 4-Spark production window) record the route log above; run the simulator offline.
1. 2 Sparks (A3 `apply-host`, stream_layers 1), A4 baseline arm: `MIRAGE_V41_PAGED_LOOKAHEAD=0 MIRAGE_V41_EVICT=lru
   MIRAGE_V41_PREFILL_LFU=0` -> expect today's 5.6 tok/s; note X and C.
2. Same stages, defaults (lookahead, cap 4, lfu + prefill LFU): expect lookahead recall > 0.4, spec used / issued
   > 0.6, stall down 25-55 ms, 6.5-7.9 tok/s. Then with `MIRAGE_V41_EVICT=lru MIRAGE_V41_PREFILL_LFU=0` (eviction
   A/B), `MIRAGE_V41_PAGED_PREFETCH_CAP=8`, and `MIRAGE_V41_SPEC_CHUNKS=4` if wasted reads exceed 30 %.
3. 2 Sparks, `restore` + `apply-host --stream-layers 2`: 16K TTFT down (expect -20-35 % on prefetched chunks), decode
   within 1-3 % of step 2.
4. 1 Spark (four ranks): steps 1-2 (expect 2.75 -> 3.0-3.4 tok/s), the eviction A/B (the toy trace favours LRU at
   9 %), and stream_layers 2 only if its TTFT gain outweighs the decode loss.
5. Restore: `paged_stage.py restore` per rank, then the 4-Spark production as before with its target.json.

Keep threshold (round doc): paged sizes >= 5 %. Without a rebuild, `MIRAGE_V41_PAGED_LOOKAHEAD=0
MIRAGE_V41_EVICT=lru MIRAGE_V41_PREFILL_LFU=0` and stream_layers 1 restore A4's behaviour exactly.
