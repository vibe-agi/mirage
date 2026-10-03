# DeepSeek-V4.1-Flash on Mirage: design and parallel plan for "Claude Code usable"

Date: 2026-09-30.

**Target.** Claude Code runs against DeepSeek-V4.1-Flash (revision `dba1be0a…`), served by Mirage on two hosts:
- Head and Worker are GB10 (sm_121), MemTotal 127,600,752 kB each (130.66 GB = 121.7 GiB).
- Each has one NVMe.
- They are linked by 200G RoCE.
- No backward compatibility is required.

**Evidence used.**
- The pinned official files `inference/{model.py, config.json}` and `encoding/encoding.py`, read from the Head's copy.
- `docs/plans/deepseek-v41-flash-bringup.md`.
- Scratchpad files: `v41_phaseB_design.md`, `v41b-report.md`, `v41_plan.md`, `HANDOFF-0331.md`.
- The V4-0731 plan documents and the code.
- The V4.1 report tree is git-ignored in the local clone, so I read it on the Head.
- The Worker was unreachable while I wrote this. Its asset list comes from the 2026-09-28 survey: owner-1 Expert pack 135 GiB, layer-14 Engram shard 95 GiB.

## 0. Decisions

| # | Decision | What it replaces |
|---|---|---|
| D1 | **SPMD TP2/EP2.** Use exactly the official `world_size=2` layout. Head = rank 0 and runs routed Experts 0–191 of every layer. Worker = rank 1 and runs Experts 192–383. This is the same arithmetic the central Plugin emulates today, so the existing frozen C1 outputs can gate the port. | The Head running both ranks; ClusterStore / OwnerExecutor / route_wire (per-layer TCP owner RPC) |
| D2 | **Contract R for V4.1.** Prefill row i must equal Mirage's C1 decode step at that position, bit for bit. C1 decode is gated against the official stepwise TP2 reference. There are two declared substitutions. **R-idx**: a pinned Indexer score kernel shared by decode and prefill. **R-own**: layers 2/8/14 score against their own index keys at every position (the official stepwise decode reads layer 20's keys of the previous step at even p, which changes selection only for even p ≥ 1,026 and would chain encoder rows to decoder layer 20 across positions). | The aligned-C16 contract, C2/C16 Plans, `glue_c16.cu` |
| D3 | **Layer-major prefill** over super-chunks of up to 32,768 rows. Each layer's owned Experts are read once per super-chunk. Attention runs in sub-chunks of up to 4,096 rows. Exact decoder-cone skipping ("CED", §3.4) comes in phase 2. | A full-model pass per chunk; C16 buckets |
| D4 | **Owner-local Expert store on each host.** io_uring reads, an LRU cache plus a scan-resistant streaming ring, prewarm from a routing profile, and a slot count derived from the memory budget. Early-Router prefetch comes in phase 2. | 4,096 slots, pread, LRU, prefetch never called |
| D5 | **Serving reuses the V4-0731 stack**: protocol v2 SlotModel, SessionEngine, splice, M7 sampler, M8 exact rollback with shared-prefix checkpoints, and the aux slot. It is given a V4.1 model card. | The protocol-v1 V4.1 frontend and the 512-position guard |
| D6 | **Memory Rule H** (§3.2). Every run keeps MemAvailable ≥ 16 GiB. The peak budget is checked at activation and fails closed. Nothing is allocated at request time in proportion to context length. A watchdog enforces it at runtime. | Hand-set ceilings (the Worker went down during a 1M V4-0731 prefill) |

## 1. V4.1 compared with V4-0731

### 1.1 Architecture (from the official config and model.py)

| | V4-0731 | V4.1 |
|---|---|---|
| Layers | 43 | 40: layers 0–19 act as an "encoder" and 20–39 as a "decoder". Plus 3 DSpark draft layers (128 Experts, top-3) and a vision encoder (ViT) that we don't use. |
| hidden / routed I / q_lora | 4096 / 2048 / 1024 | 5120 / 2304 / 1280 |
| Heads | 64 × 512 (RoPE 64), one KV head, o_groups 8 × o_lora 1024 | Same |
| Attention layer types | 0–1 window only. 2–42 alternate between ratio 4 (overlapping compressor plus its own 64×128 Indexer, which has its own compressor and a Hadamard rotation) and ratio 128 (attends to all compressed rows, up to 8,320 at 1M). | 0–1 window only; 2–19 ratio 2; 20–39 ratio 1. KV sources are layers 2, 8, 14 and 20; each publishes compressed KV and index keys to the layers that follow it. Index sources are 2, 8, 14, 20, 24, 28, 32 and 36 (32×128 heads, no own compressor, no rotation). The other 30 layers reuse. Layer 20 selects candidates: for each query it keeps the top 2,048 blocks of 8 positions, and always keeps the newest partial block. Layers 24/28/32/36 score only inside those candidates. |
| KV rows per query | 128 + 512 (ratio 4), or 128 + N/128 (ratio 128) | At most 128 + 512 = 640 in every layer |
| Q | Per-head RMS rescale | None |
| KV numerics | Window: FP8-simulated on the non-RoPE dims (block 64). Compressed rows: BF16. | Window: FP8-simulated over the whole vector (block 32). Compressed: FP4-simulated (E2M1, groups of 16, E4M3 scales). Index q/k: FP4-simulated (groups of 32). |
| Residual stream | HC ×4. Coefficients are applied in the same sublayer. A final `hc_head` collapses the copies. | mHC ×4. Each sublayer computes coefficients, but its pre-mix is applied by the *next* sublayer (attention uses the previous FFN's). The final collapse uses the last pre-mix; there is no `hc_head`. |
| Engram | None | At layers 1 and 14: 24 rows per token (n-grams of size 2–4 × 8 heads). Each row is 264 B (256 FP8 + 8 UE8M0). Tables have 384,006,168 and 384,016,682 rows. wkv is FP8 6144→25600 (157 MB per layer). The gate is sigmoid(signed sqrt(normalized dot product)) and feeds all 4 copies. Hashes depend only on token IDs. |
| MoE | 256 routed + 1 shared, top-6, sqrt-softplus + bias, ×1.5. Layers 0–2 use hash routing. | 384 routed + 1 shared, top-6, sqrt-softplus + bias (`bias_vl` for image tokens), ×1.5, SwiGLU clamp 10. No hash-routed layers. |
| Routed arithmetic | B12X W4A16 (Mirage's provider, split-K stripes) | Official W4A8: activations quantized to FP8 in 1×32 blocks; FP4 widened to FP8; for each 32-wide K block a zero-accumulator QMMA, then `t=sa·C`, `acc=FFMA(sb,t,acc)` in K order. **Row-invariant**: running rows one at a time (M=1) gives byte-identical results to running M=2..16 together, as measured on GB10. |
| Dense FP8 | 128×128 weight blocks | 32×32 weight blocks, 1×32 activation blocks, UE8M0 scales |
| Positions | 1,048,576: YaRN ×16 over 65,536, β 32/1, compressed-KV θ 160,000; window layers use θ 10,000 | Same |
| eps | 1e-6 | RMSNorm 1e-20; hc 1e-6 |
| Encoding / tokenizer | `encoding_dsv4.py`; tokenizer `8f9f37ca…` | `encoding.py`: DSML tags with a leading space; numeric effort 1–100 (low/medium/high = 50/75/100, default high); `<｜System｜>` allowed mid-conversation; `latest_reminder`. Tokenizer `c90dfa01…`. |

### 1.2 Bytes

| Category | V4-0731 | V4.1 | Where V4.1 lives in the target |
|---|---:|---:|---|
| One routed Expert | 13.37 MB | 18,800,640 B | One 18.8 MB arena slot |
| Routed library | 147 GB | 40×384 → **288.8 GB** | NVMe; each host holds its owner half, 144.4 GB (7,680 blocks) |
| Routed bytes per token | 3.45 GB, all resident | 240 × 18.8 MB = 4.51 GB | About 2.26 GB per host |
| Engram tables | — | **202.8 GB** | NVMe. In P1 both tables stay on the Head (they are already bound there). |
| Dense + attention + shared + router + HC + compressor/indexer + embed + LM head | ~10 GB (TP halves resident) | 12.55 GB central. This includes wo_a in BF16 (2.68 GB), LM head in FP32 (2.65 GB), embed (1.32 GB) and Engram wkv (0.31 GB). My byte model reproduces the 12.55 GB. | **About 7.5 GB per rank** |
| State per token (BF16) | 6.9 KB per rank (6.75 GiB at 1M) | **3.2 KB per rank** (0.42 GB at 128K; 3.37 GB at 1M) | Replicated on both ranks |

### 1.3 Official TP2 layout and collectives

This comes from `ParallelEmbedding`, `Column/RowParallelLinear`, `Indexer`, `MoE` and `ParallelHead` in model.py.

| Op | Split | Collective |
|---|---|---|
| Embedding | Vocab halves, masked rows | BF16 all-reduce (value + 0) |
| Engram table | Row halves | BF16 all-reduce. Note that value + 0 turns −0 into +0; Mirage must normalize the same way when it broadcasts values instead. |
| wq_a, wkv, compressors, indexer wk, router, shared Expert, HC fn, Engram wkv | Replicated | None |
| wq_b, indexer wq_b / weights_proj, wo_a | Column split (32 heads, 16 index heads, 4 groups per rank) | None |
| index_score (sum over 16 local heads) | Partial per rank | **BF16** all-reduce |
| wo_b | Row split | **FP32** all-reduce of the BF16 partials, then BF16 |
| Routed Experts | EP: rank r owns IDs [192r, 192r+192). y is FP32, accumulated in ascending ID. | FP32 all-reduce, then + shared (BF16), then BF16 |
| LM head | Vocab halves, FP32 | FP32 all-gather |

### 1.4 What carries over from V4-0731

| Class | Components |
|---|---|
| **Direct reuse** | `session_backend_service.{hpp,cpp}` (SlotModel, protocol v2, SessionEngine). Rust `engine.rs`, `splice.rs`, `session_backend.rs`, `protocol.rs`, and `v4_service.rs` once parameterized. The M7 sampler (same 129,280 vocab, same vocab-split FP32 LM head). M8's generic state views and `set_position`, plus the TRUNCATE/CHECKPOINT/SELECT link opcodes. `SpmdCollective` and `SessionLink` from `layer0_ffn_model_runtime.cpp` (extract them, don't fork). PackageRuntime, the arena, the io_uring engine, `derive-activation-io` and its queue-depth rule. V4.1's own decode kernels: FP8 M=1 twin, FP4 M=1 twin including owner subsets, the parallel top-6 Router, CSA2/mHC AOT cubins, Engram hash/row/gate, `reindex.cu`. The `gate.sh` pattern and the M9 end-to-end and bench harnesses. |
| **Reusable with new shapes or semantics** | R-idx scorer `indexer_score.cu`: 16 local heads, ratios 1 and 2, candidate masks; the head-sum and tie rules must be re-derived. Multi-CTA top-k `long_context.cu`: k=512 over up to 1M, and k=2,048 over block maxima. YaRN table builder (same parameters; latent rotated at position j·ratio). M-query sparse attention (up to 640 rows). The M3 prefill layer skeleton (`prefill_layer.cu`, `prefill_attention.cu`, `prefill_compressor_indexer.cu`): ratio 2 without overlap, ratio 1 is norm(wkv). HC fusion becomes mHC (5120 wide, shifted pre-mix). `prefill_fp8_gemm.cu` needs a 32×32-block twin. The M4 grouping skeleton (`group_routes`, tile lists, ordered combine) becomes a W4A8 grouped GEMM. `official_reference/` (`reference.py`, `indexer_order.py`, `probe_row_invariance.py`) gets ported. `v4_session_state.hpp` gets a V4.1 layout. `arena_replay.py`, `project_io.py`. |
| **Not reusable** | The B12X routed twin (`prefill_ffn.cu`, `b12x_glue.cu`). Hash routing. V4's Indexer compressor and Hadamard rotation. The overlapping ratio-4 compressor. The ratio-128 all-rows path. The Q head norm. `hc_head`. |
| **Delete after S1 (no compatibility)** | Central two-rank execution in `deepseek_v41_ffn/src/plugin.cpp`. `dual_node/{cluster_store,owner_executor,route_wire,owner_worker_main}.*`. C2/C16/aligned-C16 Plans. The modes in `full_target_build/native_main.cpp`. The protocol-v1 frontend `deepseek_v41.rs` and `backend.rs`. The 512 guard. |

## 2. V4.1 on Mirage today

| Area | Measured state | Limit |
|---|---|---|
| Numerics | All 40 layers are bit-exact with the official TP2 oracle at position 0 and over 16 generated tokens. Fixed-input C16 chains pass up to 512, and p513 passes. | Tied to the aligned-C16 contract. There is a known Router tie at position 460. The official reference drifted under NCCL LL128 and was frozen with it disabled. |
| Context | The Package allocates 4,096 positions; the service guard is 512. | For 1M we still need: a variable-width Indexer, the layer-20 candidate cut beyond 2,048 blocks, long KV addressing, and a 1M RoPE Package. The 268 MB 1M RoPE table has been proven offline. |
| Prefill | Warm 496-token prompt: 51.7 s (9.6 tok/s). After grouping rows that share an Expert (M ≤ 16) and adding state-only skip: 18.68 s (26.6 tok/s), dual-node. | Still per-route M=1 AOT launches. A 1M prompt would take about 11 hours. |
| Decode | Central Head, Resident on device, FP8+FP4 twins: **92.5 ms per token all-hit** (10.8 tok/s). Workload W2 with misses: mean 204 ms, median 183 ms, last 32 steps ~167 ms. Fitted cost: 110–120 ms plus ~2.0 ms per missed Expert (~9.4 GB/s). FP32 LM head takes 11.5 ms and o_lora 11.5 ms. | The Head runs both TP ranks; the Worker only runs its owned Experts. |
| Paging | 4,096-slot arena (77.0 GB) of mapped host memory per node, LRU, pread. The io_uring admission rule is fixed (queue_depth ≥ min(slots, 65,536)). 97% of W2 misses are first-touch. | io_uring is projected to save 13.6 ms per step. A perfect one-layer-ahead prefetch would bring 201–207 ms/step down to 144–148. |
| Dual-node | Static 192/192 ownership over TCP/HMAC per layer. Owner FP4 twin at 1/3/6 routes: 107/264/509 µs (AOT: 319/948/1,894 µs). Dual C16 gate is bit-exact. | Projected dual-node io_uring: 176–186 ms/step. Transport costs 0.25–0.5 ms per layer. |
| Service | Protocol v1, Anthropic only, one session. A tool round trip from a Mac passed. | A 299-token tool turn takes 76 s warm. |

For comparison, the V4-0731 stack on the same hardware (TP2, fully resident):
- Decode ~30 tok/s (~27 tok/s after a 128K prompt).
- TTFT: 2K 1.30 s, 8K 4.96 s, 32K 20.6 s, 128K 95 s (chunk 2048). With 4,096-row chunks, prefill reaches 1,836–1,925 tok/s.
- Real Claude Code and Codex bug-fix sessions passed. The first request was 14,860 tokens with TTFT 17.0 s; later turns took 4–13 s.

## 3. Target design

### 3.1 Step dataflow (identical on both ranks; rank 0 serves, rank 1 follows over SessionLink)

```
embed(vocab half) -AR_bf16-> h[4 copies]
for L in 0..39:
  mixes = hc_mixes(h)          # replicated FP32; applies the previous sublayer's pre-mix
  L in {1,14}: Engram rows fetched at request/step start -> exchanged as BF16 (+0-normalized) -> gate into h
  x = attn_norm(hc_pre(h, pre_prev))
  q (32 local heads); kv, compressor, index-K (replicated)
  index score over c (16 local heads) -AR_bf16-> top-512 and candidates (replicated, identical)
  sparse_attn(local heads) -> wo_a (4 local groups) -> wo_b partial -AR_fp32-> bf16 -> hc_post
  router (replicated -> identical routes) -> local Experts only (acquire misses) -> y_r FP32 in ascending id
  -AR_fp32-> + shared (replicated) -> bf16 -> hc_post
final collapse (last pre-mix) -> norm -> LM head (vocab half, FP32) -AG_fp32-> M7 sampler -> token
```

That is about 92 collectives per token (≈ 2.3 ms at ~25 µs each). No route exchange is needed, because both ranks compute the same routes. Pin `NCCL_PROTO=Simple` for both the service and the references. NCCL sums two ranks as a+b, which is commutative and therefore exact.

### 3.2 Memory per host and Rule H

| Term | Head | Worker | Notes |
|---|---:|---:|---|
| MemTotal | 130.66 GB | 130.66 (to verify) | `/proc/meminfo` |
| **OS floor, never allocated** | 17.18 GB (16 GiB) | 17.18 | Rule H |
| External baseline X_ext | ≤ 3.0 | ≤ 2.0 | Measured after dropcache (includes the Rust service on the Head) |
| CUDA context, cuBLAS 32 MiB, NCCL/RDMA, pinned staging, heaps | 2.0 | 2.0 | |
| Resident, rank-local | 7.5 | 7.5 | 6.9 with FP8 wo_a (exact in-kernel dequant); 6.2 with a BF16-stored LM head as well |
| RoPE tables | 0.3 | 0.3 | The 1M literal is 268 MB |
| Session state: main 131,072 + aux 32,768 + ≤ 12 checkpoints × 5.3 MB | 0.6 | 0.6 | Main slot at 1M: 3.5 |
| Prefill workspace: HC stream 32,768 × 40 KB = 1.34; y FP32 0.67; FFN inputs 0.17; 4,096-row sub-chunk ~1.6; Indexer tiles ≤ 0.35 | 4.2 | 4.2 | O(1) in context |
| Engram row cache + staging | 1.1 | 1.1 | |
| Expert streaming ring: 144 slots, two layers' cold sets | 2.7 | 2.7 | |
| **Expert cache (derived)** | 92.1 GB ≈ **4,900 slots (64%)** | 93.1 GB ≈ 4,950 | Slots = ⌊remainder / 18,800,640⌋ |

**Rule H (hard, per host, applies to every run including V4-0731):**

- **H1 — static budget.** At activation, check: R + A + Σ_slots S(max_positions) + K·C_ckpt + W(max super-chunk, max sub-chunk, max context) + E + G + B_cuda ≤ MemTotal − 16 GiB − X_ext. The Expert arena A is the only free variable. The Loader and `mirage size-activation` compute it; a violation fails closed.
- **H2 — no allocation after activation.** Request paths never call `cuMemAlloc`, `cuMemHostAlloc`, or `malloc` above 1 MiB. Gates assert this with allocation counters.
- **H3 — workspace is O(1) in context.** Anything proportional to context is tiled with a declared cap:
  - Indexer score tile [≤ 1,024 rows × ≤ 65,536 cols] FP32 ≤ 256 MiB;
  - block maxima ≤ 64 MiB;
  - fixed top-k scratch.
  M3 already caps score blocks at 64 MiB; keep doing that. The only O(context) memory is session state, reserved at max_positions.
- **H4 — runtime watchdog** (backend thread, 4 Hz, reading MemAvailable):
  - below 16 GiB: refuse new work (HTTP 529/503 with retry-after);
  - below 12 GiB: cancel the running request at the next step boundary;
  - below 8 GiB: clean two-rank abort, before the kernel's OOM handling can take sshd down (which is how the Worker became unreachable).
- **H5 — operations.**
  - Drop page cache and compact memory before every start.
  - Run containers with `--memory=MemTotal−16GiB`. The cgroup counts pinned/mlocked pages but may not count UMA driver allocations, so H1 is the primary guard.
  - No Package builds or other whole-model jobs during a run.
  - Module GPU gates start only if MemAvailable ≥ 16 GiB plus their own footprint.
- **H6 — V4-0731 audit.** At idle, the 1M service already used 99 GB with ~22 GB available. That is less than 6 GB above the floor, so the 16,384-row chunk arena (5.25 GiB at p131072) or any buffer that grows with position crosses it. The same rule and caps apply there.
- **Startup.** Prewarm (~92 GB pinned plus ~8 s of NVMe reads) must run asynchronously after NCCL init. `SpmdCollective` currently has a hard-coded 300 s activation deadline; make it configurable.

### 3.3 Expert store (generic PackageRuntime, one per host)

- **Pools.** The Head uses the owner-0 view of its existing full pack; the arena admits only IDs 0–191 and filters before any read. The Worker uses its existing owner-1 pack. Nothing is repacked.
- **I/O settings.** `io-uring-direct`, queue_depth ≥ slots, `register_files`, no fixed buffers (a 92 GB arena is over the 1 GiB limit), `seccomp=unconfined`. The arena stays in mapped host memory; the FP4 twin already reads mapped slots at 228–244 GB/s.
- **Admission.**
  - Decode misses go into the LRU cache.
  - Prefill-streamed Experts go only into the streaming ring. This is scan resistance: a full-layer scan of 7,680 blocks through ~4,900 slots would thrash a plain LRU.
  - At startup, prewarm in popularity order from the V10 profile.
- **Prefill schedule.**
  - When a layer has ≥ 256 rows, it touches ≥ 98% of Experts, since f(n) = 1 − (1 − 6/384)^n. In that case prefetch the whole cold owned set of layer L+1 while layer L computes.
  - Below 256 rows, fetch on demand after the Router, or from the predictor in P2.
- **Decode.** Each rank reads the Router IDs (pinned, host-mapped) and acquires its own misses as one io_uring batch.
  - P2 adds an early-Router predictor: layer L+1's router applied to layer L's FFN input, prefetching the top 8–10.
  - The ceiling for this is the v41b perfect-prefetch bound: 144–148 vs 201–207 ms/step.
- **API additions.** Non-blocking `prefetch(keys)` with its own completions; `acquire_set(keys)` that waits only for its own keys; ring slots; counters for hits, misses, bytes and stall time.

### 3.4 Prefill: layer-major, with CED in phase 2

- **Super-chunk and sub-chunk loop.** For a super-chunk of up to 32,768 rows, loop over layers. Within each layer:
  - Run attention over sub-chunks of up to 4,096 rows in row order. The Indexer for sub-chunk j sees the index keys of all earlier rows.
  - Then run the FFN over all rows **Expert by Expert**. Each owned Expert is applied to all of its rows, and y is accumulated per row in ascending Expert ID, which is the official order.
  - So each layer's Experts are read once per super-chunk. A 15K prompt is one pass.
- **Checkpoints.** Sub-chunks also split at checkpoint positions C. After layer L has processed rows < C, snapshot ring L and its tails in the M8 layout. Checkpoints therefore cost no extra Expert passes. This matters because chunk-major prefill with checkpoint-aligned chunks would pay a cold pass per chunk (~2.2–4.4 s each).
- **Last token and Engram.** The last prompt token runs as a normal decode step (the V4-0731 rule). Engram hashes and row reads for the whole prompt are issued at request start.
- **CED is exact.** Decoder layers 21–39 have no cross-token state except their 128-row window rings. Their indexers don't own keys, and layer 20 is the only KV/index source among the decoder layers and reads its own input. So for a target position T, decoder layer d needs outputs only for rows [T − 127·(39−d), T]:
  - that is 2,414 rows at layer 20 and 128 at layer 38 — **24,150 row-layers per cone**, versus 20·N for the full pass;
  - layer 20 also computes KV and index keys for **all** rows, projection only;
  - rows needed = the union of cones for {final T, each checkpoint C};
  - the decoder runs as one layer-major pass over that union, with ring snapshots at each C.
- **CED savings.** Compute drops from 600K to ~324K row-layers at N = 15K (−46%), and by −49% at 128K.
- **What CED does not do.** It does **not** reduce Expert I/O, because every decoder layer with ≥ 256 cone rows still touches almost every Expert. It does nothing for short later turns.
- **Gate.** Layer-major prefill, with CED off and on, must equal scalar stepwise decode in states, logits and the next 16 tokens.

### 3.5 Decode

- **P1.** Host-driven per-layer launches, as in today's V4.1 path, with one host sync per layer for miss handling.
- **P2.**
  - Per-layer CUDA graph segments (attention+router, then Experts+combine), using `DevicePageEntry` slot addresses. The host only steps in on a miss.
  - FP8-stored wo_a and a BF16-stored LM head, both exact and saving 1.33 GB per token.
  - The predictor from §3.3.
- **P3.** DSpark speculative decoding.

### 3.6 Attention and long context

- **State per rank:**
  - window rings 40 × [128, 512] BF16 (5.2 MB);
  - ratio-2 sources 2/8/14: KV [N/2, 512] and index K [N/2, 128];
  - layer 20: KV [N, 512] and index K [N, 128];
  - ratio-2 compressor tails, kv/score [2, 512] FP32 ×3.
  The long arrays are append-only, so truncation is just `set_position`. A checkpoint is rings plus tails, about 5.3 MB.
- **Indexer:**
  - R-idx pinned MMA scorer (c-invariant), then relu, then × weights × 2^-6 (softmax_scale·n_heads^-0.5).
  - The head-sum tree and top-k tie order are the official functions of c. **Re-derive them for 16 local heads**: in V4-0731 the head-sum tree changed with c, and top-k ties used a bitonic order for k ≤ 32 and ascending index for k > 32.
  - Then a BF16 all-reduce and per-query top-512 sorted by position.
  - Layer 20: block amax over 8 positions, pin the newest block, top-2,048 blocks, giving the candidate mask.
  - Layers 24/28/32/36 score only candidate positions (≤ 16,384). This is exact because non-candidates are −inf.
- **Sparse attention:** at most 640 rows per query. Gate the frozen CSA2 cubin for slot-order invariance rather than trusting the docstring; V4-0731 had to switch to oldest-first window order.
- **RoPE:** same YaRN builder as V4-0731. Latents are rotated at position j·ratio; window layers use θ 10,000.
- **Decode cost versus context** (index-key scans plus [c]-sized BF16 all-reduces): +1.5 ms/token at 64K, +3 ms at 128K, +12 ms at 1M.

### 3.7 Numerics contract R (V4.1)

| Op (C1 decode instance) | Prefill M-row approach |
|---|---|
| TileLang FP8 GEMMs (wq_a, wq_b, wkv, wo_b, shared, indexer wq_b, Engram wkv); act_quant 1×32; fp4_act_quant | Row-invariant. Use the frozen cubins with runtime M, or schedule-only twins. |
| Routed FP4 W4A8 | Row-invariant. A grouped M-row GEMM with the same per-element chain, then an ordered FP32 combine. |
| sparse_attn, RoPE/inverse RoPE, window quant, Router top-6, Engram hash/rows/dequant | Per-row or per-query kernels. Check order invariance for sparse_attn. |
| Torch reductions at L=1: RMSNorm over 5120/1280/512, mHC mean-square over 20,480, Engram gate | Run the decode kernel on each row (it already matches torch's M=1 tree). |
| cuBLAS M=1 instances: Router FP32 384×5120; HC FP32 24×20480; compressor ratio-2 FP32 wkv/wgate; ratio-1 BF16 wkv; indexer wk and weights_proj BF16; wo_a BF16 einsum | **Twins that reproduce the M=1 order.** First probe whether a strided-batched m=1 call reproduces the bits cheaply; otherwise use the V4-0731 M3/M4/M1b method. |
| Indexer score einsum, which changes with c | **R-idx substitution**, used in decode too |
| Shared `index_k` read at even p by the ratio-2 owners 2/8/14 | **R-own substitution**: each owner reads its own keys, in decode and prefill |
| Compressor pooling, index masks | Decode-branch semantics applied per row/group |
| LM head FP32 | Only the last row, which runs through decode |

### 3.8 Serving

- **Frontend.** `mirage-model-server` with `v4_service.rs` parameterized by a model card:
  - encoder: new `dsv41.rs`, a port of `encoding.py`. Fixtures are generated by running the official `encoding.py` on the Head's CPU over the M9 transcripts.
  - tokenizer `c90dfa01…`, EOS 1, BOS 0;
  - V4.1 DSML tag spelling and effort map.
  - Delete the v1 frontend.
- **Backend.** New harness `deepseek_v41/serve/v41_serve.cpp --serve-session`. Its `backend_ready` reports:
  - `slots [max_positions, S, S, S]`: the main slot is the Plan's capacity (1,048,576 on the 1M Plan), then
    `MIRAGE_V41_SIDE_SLOTS` (3) side slots of `MIRAGE_V41_AUX_POSITIONS` = S (131,072) for subagents and side
    requests (V11e; was one 32,768-position auxiliary slot)
  - `rollback exact`
  - `prefill_chunk 32768`
  - `sampling true`
  - `rollback_points true`
  M8 shared-prefix points (end of system/tools, end of first user message) become checkpoint positions and therefore CED cones.
- **Context windows (v11h).** The main conversation's window is the main slot; a subagent's is its side slot.
  Claude Code has one window setting for both (`CLAUDE_CODE_MAX_CONTEXT_TOKENS`, honored for a non-Claude model
  name; default 200,000), so the service enforces the side window: a request carrying `x-claude-code-agent-id`
  whose prompt plus an output reserve, min(`max_tokens`, `MIRAGE_SIDE_OUTPUT_RESERVE` = 8,192), exceeds the side
  slot is refused before prefill with Anthropic's 400 `invalid_request_error` "prompt is too long: N tokens >
  122880 maximum", and a smaller one has its `max_tokens` clamped to the side slot. Claude Code compacts the
  subagent in response (a reactive compaction request with the subagent's id, run in its side slot) and the
  subagent continues from the summary. Main-thread and side requests keep the main window. `/healthz` reports
  `side_window_policy` / `side_window`; clients advertise the main window only when it is present.
  - Rejected alternatives: running an oversized subagent in the main slot (what the service did before: it
    evicts the main conversation, which then recomputes its whole history, up to 1M tokens), and larger side slots
    (3.2 KB/token/rank: 0.86 GB per 256K side slot, 3.4 GB per 1M side slot plus 1 GiB swap scratch, taken from
    the Expert cache; still needs the refusal as the backstop).
  - Cost per compaction: the refused request (tokenized only), the summarization request (it reuses only the
    system/tools block: ~92K tokens re-prefilled at the side window, about 1 min on TP2, plus the summary's
    decode), then the compacted conversation's first turn.
  - Known limit: a `fork` subagent inherits the main conversation; once that exceeds ~122K tokens, its first
    request is refused and Claude Code compacts the fork's copy.
- **Claude Code environment** (as in V4-0731):
  - `CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576` (the served `max_positions`: the main slot)
  - `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`
  - gateway hint headers enabled (routes aux traffic to the aux slot)
  - long timeouts
  - **`MIRAGE_REASONING_EFFORT_CAP=low` (V4.1 effort 50).** At ~12 tok/s, thinking tokens dominate each turn. V12 will A/B thinking against chat mode.

## 4. Performance budget

### 4.1 Decode, per token per host on the critical path

| Item | P1 | P2 |
|---|---:|---:|
| Dense TP half: 40 × 127.9 MB (P2: 40 × 111.1 MB with FP8 wo_a) | 5.12 GB | 4.44 GB |
| LM head half: FP32 (P2: BF16 storage, FP32 accumulate) | 1.32 | 0.66 |
| Engram wkv + compressors + indexers | 0.40 | 0.40 |
| Routed on the slower owner: E[max(k, 6−k)] = 3.94 × 18.8 MB × 40 | 2.96 | 2.96 |
| KV / index reads at 16K | 0.05 | 0.05 |
| Time at 173 GB/s (what V4.1 central effectively reaches: ~16 GB in 92.5 ms) | 57 ms | 49 ms |
| Collectives, miss checks, launches | +4 | +2 |
| **All-hit** | **61 ms (16.4 tok/s)** | **51 ms (19.6 tok/s)** |

Misses: each host handles 120 routes per token × (1 − h), at 1.6 ms each (io_uring, batch ≥ 2, 11.2–12 GB/s as measured):

| Hit rate h | Misses per host | P1 added | P1 tok/s | P2 (half hidden) | P2 tok/s |
|---|---:|---:|---:|---:|---:|
| 0.75 | 30 | +48 ms | 9.2 | +24 | 13.3 |
| 0.85 | 18 | +29 | **11.1** | +14 | **15.4** |
| 0.92 | 9.6 | +15 | 13.1 | +8 | 16.9 |

At 64K, add ~1.5 ms: P1 at h=0.85 becomes 10.9 tok/s. The real hit rate on agent traffic is **unmeasured**. W2's 81% (4,096 central slots) is a short-context replay.

### 4.2 First request: ~15K tokens, warm service, cold session, with a checkpoint near 12.8K

Assumptions:
- **Compute:** 16 µs per row-layer on TP2 (20 µs in parentheses). V4-0731 measured 12.1–14.6 µs at 283M MACs; V4.1 is 377M MACs.
- **Cold I/O per layer per host:** (1 − 4,900/7,680) × 192 × 18.8 MB ÷ 11.7 GB/s ≈ 69 × 1.6 ms ≈ **111 ms**. A full 40-layer pass is **4.4 s**; half is 2.2 s.

| Phase | P1 (CED off) | P2 (CED on) |
|---|---:|---:|
| Engram reads (360K rows per table), issued at t0 | ≤ 0.2 s stall | Same |
| Encoder 0–19: 240 ms per layer, larger than 111 ms of I/O, so compute-bound | 4.8 s (6.0) | 4.8 s (6.0) |
| Decoder 20–39 | 4.8 s (6.0) | Cone union ≈ 44K row-layers = 0.7 s compute, but I/O-bound at **2.2 s** |
| Last token as a decode step + first sample | 0.1 | 0.1 |
| **TTFT** | **≈ 9.9 s (12.3)** | **≈ 7.4 s (8.6)** |

### 4.3 Later turns, prefix reused, n new tokens

The cold I/O floor per host is f(n) × (1 − cached) × 144.4 GB ÷ 11.7 GB/s. CED does not change it.

| n | f(n) | Compute (40·n·16 µs) | Cold I/O (worst case; with session locality at 25% cold) | TTFT |
|---:|---:|---:|---:|---:|
| 20 | 0.27 | 13 ms | 1.2 s (0.8) | 0.9–1.3 s |
| 50 | 0.55 | 32 ms | 2.4 s (1.7) | 1.8–2.5 s |
| 300 | 0.99 | 0.19 s | 4.4 s (3.1) | 3.2–4.6 s |
| 2,000 | 1.00 | 1.3 s | 4.4 s (3.1) | 3.2–4.6 s |
| 8,000 (a large file read) | 1.00 | 5.1 s, I/O hidden | — | ≈ 5.2 s (≈ 4.8 s with CED) |

A 128K cold prompt: P1 ≈ 84 s, P2 ≈ 45 s (the Indexer's O(N²) term adds ~1 s). V4-0731 took 95 s.

### 4.4 Proposed meaning of "usable"

| ID | Metric | Floor | Goal | What limits it | Can the hardware meet it? |
|---|---|---|---|---|---|
| U1 | Decode p50 in real Claude Code sessions, 16–64K context | ≥ 10 tok/s | ≥ 15 | Hit rate h and how much I/O is hidden; ceiling is 16–20 tok/s all-hit | **Measured (V10, slice 1, 512-token windows):** h = 0.974 at 4,840 slots per owner, about 14 tok/s in P1. The floor needs h ≥ ~0.89, not 0.80: each layer waits for the slower rank, so a step pays roughly the sum of both ranks' misses. Re-measure at 16–64K context. |
| U2 | TTFT, first request of ~15K tokens | ≤ 15 s | ≤ 8 s | Compute; layer-major streaming hides the I/O | P1 ≈ 10–12 s; P2 ≈ 7.5–8.6 s |
| U3 | TTFT, later turn with ≤ 2K new tokens | ≤ 6 s | ≤ 4 s | The NVMe floor for one cold full pass | 3.2–4.6 s |
| U4 | Context | 128K | 1M | Candidate/Indexer machinery; memory is only 3.2 KB/token | P1 128K; P2 1M |
| U5 | Stability | MemAvailable ≥ 16 GiB always; 0 desyncs; cc-bugfix and a 20-turn session pass | — | Rule H | — |
| U6 | Numerics | Strict layer gates against the official stepwise reference; prefill rows equal decode rows | — | Contract R | — |

### 4.5 Measured status (2026-10-01, real TP2, Head GPU clock fixed)

Claude Code 2.1.283 on the TP2 service (128K Plan, margin activations: Head 4,525 + Worker 4,572 Expert cache slots):

| Metric | Measured | Floor / goal |
|---|---|---|
| cc-bugfix session (Read, Read, Edit, Bash; tests pass) | 83.5 s total | — |
| TTFT, first request (14,880 tokens) | 17.6 s (prefill 1,066 tok/s) | ≤ 15 s / ≤ 8 s |
| TTFT, later turns with 45–126 new tokens | 3.0–4.8 s | ≤ 6 s / ≤ 4 s |
| TTFT, later turn with ~600 new tokens (tool result) | 9.3 s | ≤ 6 s |
| Decode (server side) | 10.6–13.8 tok/s | ≥ 10 / ≥ 15 |
| All-hit decode step (V3 profile at full clock) | ~59–60 ms | ≤ 65 ms |
| MemAvailable during the session | ≥ 18.1 GiB | ≥ 16 GiB |

Numerics: S1 (C1 frozen bits, generation16, W2) and S3 (layer-major and CED prefill == scalar decode, N up to 3,000 incl.
continuation) pass bit-exactly on real TP2. A DGX Spark EC clock latch (GPU stuck at 507 MHz after an abnormal power
event; fixed only by a cold power cycle with the adapter unplugged) had halved throughput until it was cleared.
Open: the ~2.6 GiB per-rank allocation after activation (margin activations until fixed), 1M serving (S5 query-split
Indexer in progress), decode optimizations (v3e), more side slots for subagents, batched concurrency (later).

## 5. Modules and schedule

### 5.1 Modules for parallel subagents

All gates require exactly 0 mismatches unless marked otherwise.

| ID | Module | Main files | Depends on | Gate | Hosts | Start |
|---|---|---|---|---|---|---|
| V1 | **Official V4.1 reference and oracles** | New `runtime/experiments/deepseek_v41/official_reference/`, ported from `deepseek_v4/official_reference/`. Provides: TP2 emulated stepwise on one GPU, state injection at long positions, `--indexer-score-lib`, V4.1 head-sum/top-k/candidate tie rules, and a cone-equivalence harness. | — | Reproduces the frozen position-0, generation16 and p513 oracles byte for byte | Head GPU, ≤ 16 GB | Now |
| V2 | **Rank-local Package** | `src/mirage/adapters/deepseek_v41_{plan,resident}.py`, `full_target_build/{plan_build,build_package}.py`, `dual_node/export_pool_activation.py` | D1 | Python tests. Resident bytes equal the official rank shards. No Expert or Engram rebuild. Positions 65,536, 131,072 and 1,048,576. Workspace declarations follow Rule H. | CPU on the Head; copy to the Worker later | Now |
| V3 | **TP2 decode runtime** | `backends/deepseek_v41_ffn/src/plugin.cpp` (rank-local mode). New `runtime/modules/tp2_serving/` (extracted SpmdCollective, SessionLink, serve loop). New `deepseek_v41/serve/v41_serve.cpp`. | V2 | TP2 C1 matches the frozen central outputs: position-0 official bits, generation16, W2 digest `92eecee1` with greedy 18524. All-hit ms/token. V4-0731 `gate.sh` and `m8b_gate` still pass after extraction. | Both hosts; functional tests on the Head with a loopback collective | Code now |
| V4 | **Long-context decode** | New `cuda/{indexer_score_v41,candidates_v41,long_context_v41}.cu`, RoPE/YaRN tables, state layout | V1 | Strict single-GPU layer oracles at p ∈ {1,026; 16,392; 65,540; 131,000; 1,048,000} for layers 2, 3, 20, 21, 24. Tie-stress tests. H3 caps. | Head GPU | Now |
| V5 | **Prefill attention side, M-row** | `cuda/prefill_{mhc,attention,compressor,indexer,sparse,wo}_v41.cu` | V1, V4 | M-row output equals M decode steps (outputs and states) for layers {0, 1, 2, 3, 14, 20, 21, 24}, at p0 ∈ {0; 1,000; 20,000} and M ∈ {1, 17, 256, 4,096}. Report µs per row-layer. | Head GPU | Now |
| V6 | **Prefill FFN side, M-row** | `cuda/prefill_ffn_v41.cu` (router twin, W4A8 grouped GEMM, ordered combine, shared) | V1 | Equals the per-row decode FFN for 0–6 local routes, both owners, ≥ 1e8 values. Throughput at 2K/8K/32K rows. | Head GPU | Now |
| V7 | **Expert store v2** | `runtime/src/{package_runtime,arena,io_uring_direct_engine}.cpp`, `include/mirage/package_runtime.hpp`, `model_package_loader.cpp`, `src/mirage/{activation_io,cache_sizing}.py` | D4, D6 | CPU tests: LRU, ring, scan resistance, prefetch accounting, budget derivation, no allocation after activation. On the Head's real pack: a scan of 7,680 blocks leaves the cache untouched, at ≥ 11 GB/s. | Head | Now |
| V8 | **Layer-major prefill driver and CED planner** | `deepseek_v41/serve/{prefill_plan,prefill_driver}.{hpp,cpp}` | V3, V5, V6, V7 | Host tests for the planner (cones, unions, checkpoint splits). On TP2, CED off and on both equal scalar stepwise (states, logits, 16 tokens) for N ∈ {300; 3,000; 20,000} with checkpoints. | Planner on CPU; GPU gate on both hosts | Now |
| V9 | **Engram service** | `backends/deepseek_v41_ffn/src/engram_rows.cpp` (reuses the native hash) | V2 | Matches the official `ParallelEngramEmbedding` TP2 semantics (−0 → +0) on 1e5 real hash IDs. Request-start prefetch works. IOPS measured under concurrent Expert streaming. | Head | Now |
| V10 | **Routing profile, hot set, predictor** | Trace tools and `dual_node/arena_replay.py` | Current central binary | Deliver a decision note: popularity from ≥ 200 × 512-token Claude-Code-like windows; replayed h against slots per owner; early-Router predictor precision and recall at top 6/8/10. | Exclusive Head window, ~1 h | Now |
| V11 | **Serving** | `services/deepseek_v41_agent/src/{dsv41.rs, model_card.rs, v4_service.rs, main.rs}`. Delete `deepseek_v41.rs` and `backend.rs`. M8 V4.1 checkpoint layout. | V3 SlotModel | Official encoding fixtures byte-exact. V4.1 DSML stream parser works with the real tokenizer. Rust tests pass. Claude Code 2.1.283 works against the mock backend. | CPU | Now |
| V12 | **End-to-end and bench** | M9 scripts adapted for V4.1 | V11 | One-command runs. Watchdog log. TTFT at 2K/8K/15K/32K/128K. Later-turn n = 20/300/2,000. Decode at 16K and 64K. A 20-turn scripted session. | Mock first | Now |

### 5.2 Integration stages (main session, M0)

| Stage | Content | Gate / exit |
|---|---|---|
| S0 (Worker down) | V1, V4–V7 and V9–V12 on the Head. V2 builds both rank Packages on the Head. | Module gates |
| S1 | V2 + V3: TP2 decode at ≤ 512 positions | Frozen C1 outputs bit-exact; all-hit ≤ 65 ms/token |
| S2 | + V4, V7, V9 | V1 oracles hold at sampled long positions in the TP2 run; W2-style decode with misses; H1/H4 verified |
| S3 | + V5, V6, V8 with CED off | Chunked equals scalar; 15K TTFT ≤ 12 s |
| S4 | + V11, V12 | cc-bugfix and 20-turn session; U1–U5 → **usable (P1)** |
| S5 | CED, predictor, FP8 wo_a / BF16 LM head, graph segments, 1M | Same gates plus P2 performance |

### 5.3 GPU and host scheduling

- **Whole-model V4.1 TP2 runs** (~110 GB per host):
  - exclusive on both hosts;
  - never alongside the V4-0731 TP2 service (93–99 GB per host);
  - never during Package builds;
  - always after dropcache and compaction.
  Keep the existing `gpu-reserved` and lock protocol.
- **Module GPU gates:** one GPU, footprint ≤ 16 GB, at most 5 minutes per lock, and only when MemAvailable ≥ 16 GiB plus the footprint. Agents never drop caches.
- **V10 traces** need an exclusive window on the Head.
- **When the Worker comes back,** before S1: check dmesg for OOM traces, confirm MemAvailable, and confirm the owner-1 pack and layer-14 shard are intact.

## 6. Risks and the minimal path

| Risk | Effect | Mitigation / early signal |
|---|---|---|
| Agent-traffic hit rate h below ~0.89 (V10 measured 0.974 on 512-token windows) | P1 decode under 10 tok/s | V10 replay in week 1; the predictor; freeing 1.3 GB (≈ 70 more slots); the effort cap |
| cuBLAS M=1 kernels for the new shapes | Twins take longer to build | Probe strided-batched m=1 first; otherwise the V4-0731 method |
| Indexer tie and tree rules depend on c (16 heads; k = 512 and 2,048) | Long-context mismatches | V1 derives the rules from torch sources plus GB10 probes; exhaustive tie tests |
| Host memory exhaustion (the Worker incident) | Losing a host | Rule H1–H6 |
| NVMe below 11 GB/s with Engram random reads mixed in | Higher U3 | V7/V9 measure under concurrent load; move the layer-14 table to the Worker in P2 |
| NCCL LL128 drift; 300 s activation deadline | Rank divergence; failed starts | Pin Simple; asynchronous prewarm and a configurable deadline |
| Compute at 20 µs instead of 16 µs per row-layer | TTFT +25% | Still within the floors (12.3 s and 8.6 s) |
| Worker availability | S1 and later blocked | Fallbacks F1 and F2 below |

**Minimal path to "usable" (P1).** This is the critical path: V2 → V3 → V4 → V5/V6 → V8 (CED off) → V11.
- V2 + V3 + V4 up to 128K.
- The layer-20 candidate cut is **required**: Claude Code's first prompt is ~15K and later turns pass 16,384 positions, so a shorter context is not a real shortcut.
- V5 + V6.
- V7 with io_uring, ring, LRU and prewarm, but no predictor.
- V8 with CED off.
- V9 with both tables on the Head.
- V11.
- No DSpark, CUDA graphs, CED or predictor.
- Projected result: decode 9–13 tok/s depending on h, 15K TTFT 10–12 s, later turns 3–5 s.

**Fallbacks:**
- **F1 — the TP2 port slips.** Keep central execution on the Head plus the existing dual-node owners, and add long context and layer-major prefill. Decode ≈ 92.5 − 11 (the LM head/wo_a trims) + 10–20 (RPC) + misses ≈ 7–10 tok/s. That is demo quality, below U1.
- **F2 — the Worker stays down.** Run Head-only, serving all 15,360 Experts from one NVMe with ~32% cached. A full pass costs ≈ 17 s of I/O and decode runs ~4–5 tok/s. Useful for development only.

**P2 option: column-split routed Experts (removes the EP2 load imbalance; miss stalls stop adding across ranks).**
- **Cause.** Each rank owns half of every layer's Experts and runs the routes it owns: n0 + n1 = 6 per token with n0 ~ Binomial(6, ½), so every layer waits for max(n0, n1) routes; E|n0 − n1| = 1.875 routes.
- **Measured cost** (V3, full-clock real-TP2 profile, 2026-10-01):
  - the routed FP32 all-reduce averages 151 µs per layer on both ranks, against 55 µs for the balanced BF16 all-reduces of the attention output;
  - that is about 4 ms per decode step of the lighter rank waiting;
  - the routed FP4 stage itself is 14.2 ms per step.
- **Option.** Each rank holds half the output columns of every Expert (the same bytes per rank):
  - w1/w3 split on N (1,152 of 2,304 columns per rank), then an all-gather of the intermediate;
  - w2 split on N (2,560 of 5,120 columns), then per column the rank-0 and rank-1 ordered FP32 sums exactly as today (each rank now sees every route of its columns);
  - an all-gather of the output replaces the FP32 all-reduce.
- **Arithmetic.** Every add keeps the official order, and both all-gathers are exact.
- **Expected gain, load balance.** About −4.5 ms of imbalance minus about 2 ms for 40 more small collectives: net about −2.5 ms per step.
- **Expected gain, misses.**
  - Today a real decode token costs the all-hit step plus the miss stalls of **both** ranks. The ranks miss in different layers, and a miss on either rank holds both at that layer's all-reduce.
  - V3's fit over the int5 e2e (45 requests, 2026-10-01): ms/token = 59.4 + 0.84 × (stall_r0 + stall_r1), rms residual 0.42 ms. The sum is about 18 ms per token: 7.1 misses at a median 2.5 ms each.
  - V7's split of a served miss (store counters, int5): about 2.2 ms with the 18.8 MB read in flight plus about 0.3 ms of store path. The read takes 1.7–1.8 ms back to back and longer when misses arrive far apart; the idle-state wake-up behind that is being measured (V7/V3).
  - With column split, a miss means both ranks read their 9.4 MB halves of the same Expert in parallel, so the stalls stop adding. At the same hit rate (each rank caches twice as many halves), the transfer part halves: about −6 ms per token at today's miss rate.
  - The store path and any wake-up penalty per miss do not shrink.
- **Cost.** Package layout (V2), an Expert store and cache of half-Experts (V7), Plugin dispatch and its gates (V4, V3). Not for P1.