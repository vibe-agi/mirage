# DeepSeek-V4.1 1017 on four Sparks: TP4 rebuild and DSpark speculation (plan, 2026-10-21)

Decision (user, 2026-10-21): stay on Mirage. Rebuild the model packages for a four-way tensor-parallel
layout and add the checkpoint's DSpark drafter. No SGLang deployment.

Checkpoint: `deepseek-ai/DeepSeek-V4.1-Flash-1017` @ `1bae0e1088993b9b82de08f59de5be5a34e42170`, official and
unmodified. Copies verified against the mirror's published sha256 (LFS) and git blob ids (83/83 files,
510,311,045,295 bytes): spark-33bb `~/mirage-v41-1017-adoption-20261018/official-1017-1bae0e108899`,
spark-bc70 and spark-c4e4 `~/models/DeepSeek-V4.1-Flash-1017`. Manifest: `~/dsv41-sglang/official-1017-manifest.json`
(sha256 `a834158b…`).

## 0. Why, and the targets

Today: TP2×PP2 (`adaptive32k-20261021-v1`), 57 ms/token warm on the B+ tree benchmark (17.5 tok/s HTTP). The
two-host TP2 service was 19.1. The pipeline adds capacity, not speed: the two stages run one after the other.

Per decode token each TP2 rank reads ~7.9 GB (dense halves ~4.45, replicated ~1.2, routed ~2.26). TP4 halves the
split and routed parts: ~4.5 GB per rank, ~20 ms at the measured 230–250 GB/s, plus ~9 ms of fixed per-step
work and ~4.5 ms of collectives (§1).

| Milestone | What | Target (warm, B+ tree prompt, HTTP) |
| --- | --- | --- |
| T-A | TP4 one-row decode and TP4 prefill, serving through the existing frontend | ≤ 34 ms/token, ≥ 28 tok/s |
| T-B | T-A + DSpark verify spans | code ≥ 45 tok/s, prose ≥ 30 tok/s |

Contracts that stay:
- **Speculation never changes an output byte** (`docs/plans/deepseek-v41-speculative-decode.md` §1). The drafter's
  own arithmetic is free; only verify rows must equal one-row decode rows.
- **TP4 arithmetic is defined, not emergent**: the official `inference/model.py` at `world_size=4`, every reduction
  in the rank-ordered fold R4 (§1), plus Mirage's declared R-idx substitution (design §3.7). R-own is no longer a substitution: the 1017 `Indexer.forward` publishes each owner's own index keys, so official 1017 decode already reads its own keys (M1 finding).
- **Contract R**: a prefill row equals the C1 decode step at that position.
- **Rule H**: MemAvailable ≥ 16 GiB per host; no allocation after activation.
- Two-host TP2 remains buildable as world 2; its frozen digests are the regression gate for every generalized op.

## 1. Ring collectives (measured 2026-10-21)

NCCL 2.30.7 at `73cf1122` with FujitsuPolycom/sparkring's `nccl-2.30.7-dual-pci-domain.patch` (git blob
`f4853e84…`, read in full: a `NCCL_SWITCHLESS_RING_ONLY` switch that skips Tree/PAT transport setup, four
published listener GIDs, PCI-root-preserving fallback, route diagnostics). Built in the native build image
(CUDA 13.0.1, sm_121): `libnccl.so.2.30.7` sha256 `4950b760…`. Probe: `runtime/experiments/deepseek_v41/ring/nccl_ring_probe.cu`,
four ranks in ring order 0 spark-2a59, 1 spark-33bb, 2 spark-bc70, 3 spark-c4e4 (cabling A-B-C-D), 4 channels,
`NCCL_PROTO=^LL128`, `NCCL_IB_SUBNET_AWARE_ROUTING=1`, bootstrap over `wlP9s9`, the production service running.

| µs per call (mean of 300 back-to-back) | 4 KB | 20 KB | 40 KB | 60 KB | 120 KB | 256 KB | 1 MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 all-reduce (NCCL ring) | 30.7 | 39.3 | 41.9 | 46.4 | 59.8 | 81.8 | 151 |
| BF16 all-reduce (bytes = FP32 size) | 27.9 | 33.5 | 39.0 | 43.7 | 42.7 | 55.2 | 93.3 |
| all-gather (bytes per rank) | 22.0 | 29.2 | 37.5 | 47.4 | 54.7 | 86.3 | 262 |
| all-gather + ordered fold ("R4") | 24.4 | 31.4 | 40.1 | 49.9 | 58.8 | 89.1 | 268 |

- Every result was bitwise identical on all four ranks. Each rank chose, per peer, the port on the shared
  cable and its own IPv4 RoCE v2 GID (index 3 on spark-2a59 port 0, index 5 elsewhere).
- Only the first PCIe function of each port carried traffic (the listener still advertises two GIDs: one
  candidate GID is link-local). Irrelevant at decode sizes; revisit for prefill.
- ~1% of calls take 0.5–0.7 ms (p99 at 4 KB and 60 KB). To investigate before T-A timing (proxy thread
  wake-up, CPU placement, the running service).
- TP2 neighbour pair for comparison: 26.4 µs at 40 KB.

**R4 (the TP4 reduction).** For partials x0..x3 on ranks 0..3: `fl(fl(fl(x0 + x1) + x2) + x3)` in the reduced
dtype (BF16 sums add in FP32 and round after every add, as NCCL does). Implemented as all-gather + a local ordered
fold: deterministic, independent of NCCL's channel/protocol choices, and the fastest option at decode sizes. At
world 2 R4 is `x0 + x1`, today's arithmetic.

## 2. Rank map and control plane

| TP rank | Host | Role |
| --- | --- | --- |
| 0 | spark-2a59 | frontend, tokenizer, Engram tables (already on its NVMe), session leader |
| 1 | spark-33bb | follower |
| 2 | spark-bc70 | follower, not adjacent to rank 0 |
| 3 | spark-c4e4 | follower |

- NCCL bootstrap (init only) runs over Wi-Fi (`wlP9s9`); data over the ring.
- SessionLink today is one peer (0↔1). TP4 needs rank 0 → {1, 2, 3}. Rank 2 has no cable to rank 0, and the
  Wi-Fi path is 4–64 ms with jitter, so it cannot carry per-step control.
- **Decision: a star SessionLink over TCP on the ring, with rank 2 reached through one forwarding neighbour.**
  Needs root once per host: a /24 route to the far subnets via the neighbour and an iptables FORWARD accept
  between ring interfaces (Docker set `ip_forward=1` and FORWARD DROP). The user offered sudo for this. Until
  then a privileged host-network container can install the same (non-persistent) rules.

## 3. TP4 layout (official `world_size=4`, rank r ∈ 0..3)

| Op | TP2 today | TP4 | Collective |
| --- | --- | --- | --- |
| Embedding (129,280) | vocab halves | vocab quarters [32,320 r, +32,320) | R4 BF16 (exact: one non-zero) |
| Engram rows (layers 1, 14) | rank 0 reads, shares BF16 (+0 rule) | unchanged: rank 0 reads, broadcast | broadcast |
| wq_a, wkv, compressors, indexer wk, router, hc fn, Engram wkv | replicated | replicated | — |
| wq_b | 32 heads per rank | 16 heads per rank | — |
| indexer wq_b, weights_proj (8 index sources) | decode: 16 local heads; prefill S5 holds all 32 | decode: 8 local heads; prefill holds all 32 (query split by 4) | index score R4 BF16 |
| wo_a | 4 groups per rank (FP8 storage) | 2 groups per rank | — |
| wo_b | K half | K quarter [2,048 r, +2,048) | R4 FP32, then BF16 |
| Routed experts (384, top-6) | colsplit2 (W1/W3 rows [1,152 r, +1,152), W2 rows [2,560 r, +2,560)); sums A/B | **colsplit4**, §3.1 | 2 all-gathers per layer |
| Shared expert | `SHARED_SPLIT=1`: exact column split + side gather | same, four ways (W1/W3 576 rows, W2 1,280 rows; 32-blocks) | fused into the routed gathers |
| LM head (BF16 storage, FP32 math) | vocab halves | vocab quarters | FP32 all-gather 129 KB/rank |
| KV, index keys, compressor state, mHC | replicated | replicated | — |

### 3.1 colsplit4

The colsplit2 argument (`docs/superpowers/plans/2026-10-12-v41-expert-column-split.md`) needs every rank's rows to be
whole 128-row tiles. 2,304 / 4 = 576 is 4.5 tiles, so W1/W3 split by tiles **5/5/4/4**:
rows [0, 640), [640, 1,280), [1,280, 1,792), [1,792, 2,304). W2 output rows are [1,280 r, +1,280) (10 tiles).

- Each rank computes all six routed experts for its rows: perfect balance except the 5-vs-4-tile skew (the
  slowest rank reads 5.35 MB (5.10 MiB) per expert against a 4.98 MB mean, +7%; EP4 whole-expert ownership would wait on
  E[max] ≈ 2.6 experts against a mean of 1.5).
- The BF16 SwiGLU activations are all-gathered (padded to 640 rows) **before** W2 quantization, so every rank
  quantizes the full 2,304-element row exactly as today.
- Per output column a rank keeps four group sums G_g, the official EP4 partials: sequential `__fadd_rn` over
  routes with expert in [96 g, 96 g + 96), ascending (expert id, ordinal). The routed output is R4(G_0..G_3),
  computed locally (no collective); the columns are then all-gathered.
- **Served format (decision 2026-10-21): the official MXFP4 experts** (`fp4-e2m1-ue8m0-group32-v1`, official
  W4A8 arithmetic), cut by piece copies from the official checkpoint tensors (no requantization, no NVFP4
  conversion: no NVFP4 1017 blocks exist and converting would change numerics). Kernel id
  `deepseek_v41.fp4_routed_expert.colsplit4.v1`, layout `mirage.mxfp4.sm121.colsplit4.v1`, uniform slot
  5,050,368 B (payload 5,048,320 B on ranks 0/1, 4,352,000 B on ranks 2/3). The NVFP4 colsplit4 code exists but
  is not served.

### 3.2 The world-4 LM head (decision 2026-10-21)

No gemvx twin reproduces cuBLAS at the 32,320-row quarter: torch's `F.linear` on GB10 runs cuBLAS gemv algo 13
option 75, which cuBLAS selects only with a ≥ 32 MiB workspace (a 4 MiB workspace selects option 11), and no
candidate chain/slice order matched option 75 (probe `v41_lm_head_order_probe`, plus an extended per-lane search).
So the world-4 plan holds the official ParallelHead's FP32 quarter (BF16 rows widened exactly, +331 MB per rank),
and the decode node and the span head call `cublasGemmEx(T, N, 32320, 1, 5120, FP32, pedantic)` with a 32 MiB
workspace, one row at a time (verify rows equal one-row decode by construction). Cost: one FP32 quarter read per
row (~2.7 ms at 250 GB/s instead of ~1.3 ms for BF16), which matters for DSpark verify spans; deriving option 75's
order and replacing the call by a w-row twin is the follow-up before T-B.

## 4. Memory per rank (Rule H)

Computed by the TP4 profile (`deepseek_v41_tp_profile.py`) and recomputed by the serve's admission:

| Term | GB |
| --- | ---: |
| MemTotal (per host, 127.6 GiB) | 130.66 |
| MemAvailable floor (8 GiB OS + 8 GiB reserve) + external baseline (rank 0: 3, ranks 1–3: 2) | 17.18 + 3 / 2 |
| Routed experts: 15,360 resident blocks + a 384-slot stream ring (kept: the native store write-combines the Arena only for a streaming pool) | 79.51 |
| Resident image (dense, attention, FP32 LM head quarter, embed quarter, literals) | ≈ 4.97 |
| Four resident 1M state banks | ≈ 13.5 |
| CUDA, NCCL, R4 staging (4 × 8 MiB), workspaces | ≈ 2–4 |
| **Headroom above the floor** | **≈ 3.5 (rank 0), ≈ 5.6 (ranks 1–3)** |

Everything is resident: no Expert paging, prewarm loads all blocks at start. The DSpark drafter (≈ 2.3 GB per
rank) does not fit rank 0 as configured; T-B needs a smaller state bank (fewer or shorter resident banks) or a
smaller drafter share on rank 0.

## 5. References and gates

- **M1 reference:** extend `runtime/experiments/deepseek_v41/official_reference/` (`tp2.py` → world-N) to emulate
  the official model at world 4 on one host: per-rank shards, R4 reductions, the TP4 index head-sum order (8 local
  heads per rank, then R4), R-idx and R-own. It must reproduce today's TP2 frozen oracles at world 2.
- **Gates (0 mismatches unless stated):**
  - G1 per-layer state and output equality of native TP4 decode against M1 at p ∈ {0, 1, 513, 1,026, 16,392};
  - G2 contract R for TP4 (layer-major prefill rows == decode rows), N ∈ {300, 3,000, 20,000};
  - G3 16 greedy tokens and their logits equal M1;
  - G4 TP2 regression: the existing frozen TP2 digests with the generalized code at world 2;
  - G5 report only: TP4 vs TP2 token agreement, first divergence, logprob gaps;
  - G6 Rule H at activation and under a 64K prompt; timing on the B+ tree prompt (cold, warm), 18K and 64K
    prompts.

## 6. DSpark (T-B)

From `inference/model.py` (`DSparkBlock`, `forward_spec`): three blocks `mtp.0–2` (layer ids 40–42, window-only
attention, `compress_ratios[40..42] = 0`), MoE 128 experts top-3 plus shared, mHC.
- Input: `main_x = main_norm(main_proj(cat(mean_hc(h) at the attention input of layers 37, 38, 39)))`.
  The verify forward produces it for every row.
- Draft block: `[t, noise×4]` (noise id 128,799) at positions p+1..p+5; each block row attends to the 128-entry
  main-KV window and to all five block rows.
- Head: the target's LM head over five rows, then for i in 0..4 a Markov bias from the previous token
  (`markov_head`: embed/head of rank 256) and a sample; a confidence head (FP32, 5,376 → 1) per row.
- Layout: TP4 like the target (heads, wo_a groups, LM head and embed shared, experts colsplit4 over 128).
- Verify: w = 1 + k ≤ 6 rows through a decode-structured span executor (design Y, spec doc §8) with wide-row
  twins, a rollback journal, and k chosen per step from the confidence head (the reference's `conf:0.1` cap).
- Gates: the speculative-decode doc's §6 gates, plus drafter agreement with the official `forward_spec`
  (≥ 99% greedy draft-token agreement on recorded hidden states; drafts are not bit-gated).

## 7. Modules

| ID | Module | Main files | Depends on | Gate |
| --- | --- | --- | --- | --- |
| M1 | World-N official reference | `official_reference/{tp2.py → tpn.py, reference.py, indexer_order.py, frozen_oracles.py}` | — | world 2 reproduces the frozen oracles; world 4 traces for G1–G3 |
| M2 | TP4 rank packages | `src/mirage/adapters/deepseek_v41_{plan,resident,nvfp4_colsplit,budget,pipeline_profile}.py`, `full_target_build/`, `nvfp4/colsplit.py` | — | Python tests; resident bytes equal the official world-4 shards; colsplit4 pieces equal the full blocks |
| M3 | Native attention, embedding, Engram, LM head at TP-N | `backends/deepseek_v41_ffn/src/plugin.cpp`, `cuda/tp2_local.cu`, attention/index kernels | M1 | G1 attention side; G4 |
| M4 | Native FFN: colsplit4 + shared split, decode and prefill | `cuda/prefill_ffn_v41.cu`, `nvfp4_colsplit*`, `nvfp4_projection.cu`, plugin FFN | M1 | G1 FFN side, G2, G4 |
| M5 | Collectives and control plane | `tp2_serving/{spmd_collective,loopback_collective,tp2_link,session_replica,resident_protocol}.hpp`, `tp_world.hpp` | — | N-rank loopback tests; R4 kernel tests; star SessionLink tests |
| M6 | Prefill driver and span executor at TP-N | `serve/{prefill_bindings,prefill_driver,span_head,prefill_plan}.*` | M3, M4, M5 | G2 |
| M7 | Serve, manifests, Rule H, launch | `serve/{v41_serve.cpp,target_manifest.cpp,resident_*}`, activation/profile code, operator scripts | M2, M5 | four-host bring-up, G6 |
| M8 | DSpark reference and drafter package | `official_reference/` (forward_spec), M2's adapters (`mtp.*`) | M1, M2 | drafter agreement fixtures |
| M9 | DSpark native drafter and verify integration | new drafter kernels, `tp2_serving/speculation.hpp`, `session_replica.hpp`, span executor | M6, M8 | spec-doc §6 gates, T-B timing |
| M0 | Integration (main session) | ring setup, NCCL in the build image, builds, GPU windows, deployment | all | G1–G6 |

Order: M1, M2, M3, M4, M5 start together; M6 and M7 as their inputs land; T-A integration; then M8/M9.
Deployment of any candidate goes to the user first with the checks, the expected downtime and the rollback
(AGENTS.md). The running TP2×PP2 service and its rollbacks stay intact until a TP4 candidate is accepted.
