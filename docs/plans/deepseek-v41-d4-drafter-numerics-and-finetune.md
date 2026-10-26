# D4: cheaper drafter numerics, and a fine-tuning feasibility plan

Scope (user-approved): change the DSpark **drafter**, never the target. Drafts are not bit-gated: the
verify keeps a draft only when it equals the target's own token (coupled sampling for sampled
requests), so any drafter change moves acceptance and speed, never the output. Every candidate still
passes the usual output-identity gates, which confirm that claim on the live stack.

Sources: `docs/plans/deepseek-v41-dspark-drafter.md` (§1 step, §3 bytes, §4 cost), the M12 head plan,
`drafter_study/sim.py` (live T(k)), `docs/reports/2026-10-11-v41-performance-headroom.md` (GB10
ceilings) and `docs/plans/deepseek-v4-0731-prefill-ffn.md` (125 TFLOPS BF16 HMMA, measured).

## Part 1: cheaper numerics

### 1.1 Where the ~5.2 ms draft step goes (rank 0, per step)

| Part | Bytes read / rank | Format today | ms (at the measured rate) |
| --- | ---: | --- | ---: |
| Head, vocab quarter, 5 rows, one pass (M12) | 331 MB | BF16 | ~1.66 (199 GB/s, M12) |
| Routed experts, 3 stages × U experts | 136–227 MB | **MXFP4 + UE8M0/32 already** | ~0.6–1.0 |
| Attention, 3 stages | 116 MB | FP8 + UE8M0 32×32 | ~0.5 |
| Markov head quarter, 5 **serial** steps | 83 MB (16.5 per step) | BF16 | ~0.45 incl. 5 × 22 µs gathers |
| Shared expert, main_proj, mHC, router, norms | ~62 MB | FP8 / BF16 | ~0.3 |
| 16 collectives, launches | — | — | ~0.5 |

The routed experts are **already FP4**, so "lower-precision drafter experts" has nothing left to
give. The levers, ranked by milliseconds:

| Candidate | Saving / step | Changes drafts? |
| --- | ---: | --- |
| H8: head FP8 E4M3, UE8M0 scale per 1×128 (331 → 167 MB) | ~0.83 ms | yes (near-tie argmax flips) |
| H4: head NVFP4 (E2M1, E4M3/16 + FP32 global) or MXFP4 (331 → 88–93 MB) | ~1.2 ms | yes, larger risk |
| M8: Markov head FP8 1×128 UE8M0 (83 → 41 MB over the 5 serial steps) | ~0.21 ms | yes |
| R: skip MoE for block rows past the confidence cap (U 15 → ~9) | ~0.3–0.4 ms | yes: the block attention is non-causal, so dropped rows change every row |
| F: fold the embed-row R4 into the main_proj gather (one collective fewer) | ~0.03 ms | no |

### 1.2 The gate is tight: measure before building

The candidate pays only if (lost tokens per verify) / (tokens per verify) < (saving) / (cycle). With
~2.6 tokens/verify and a ~44 ms cycle, H8's 0.83 ms buys **1.9 %**: tokens per verify may drop
from 2.60 to at most 2.55. H4 buys 2.7 %, M8 0.5 %. A few near-tie flips could eat that, so acceptance
is measured first, and the kernel, package and re-ship (an M12-sized deployment) come only after a
pass.

**Measurement (committed, 3224559 + this commit):**

- `official_reference/draft_numerics.py` fake-quantizes a weight in each candidate format, per TP4
  vocab quarter (a 128-row block never straddles two ranks). The values are exactly representable in
  the parameter's dtype, so the reference computes with the values a native kernel would read.
  `dspark_reference.py record --head-numerics/--markov-numerics` applies it after load.
- `dspark_reference.py paired base.pt cand.pt trace.pt --saving-ms S --cycle-ms C` reports, on the
  same anchors: per-row draft agreement, the paired change of accepted drafts (k = 5 and under the
  confidence cap) with its standard error, and the break-even verdict. A paired comparison resolves
  the gate on the existing 2 × 256-anchor M1 traces: only anchors where the head flips differ.
  Example: 2 % of anchors moving by ±1 gives an SE of ≈ 0.006 tokens, against a 0.05 gate.
- `drafter_study/d4_numerics.sh` (staged on bc70 at `/home/null/tp4-agents/d1/d4/`) records the
  baseline and the variants H8 (row and 128×128 blocks), H4 (NVFP4, MXFP4), M8 and H8+M8 on the
  code and prose traces, then prints every paired verdict.

**Window 1 (CPU only, bc70, service down, ~1 h).** The recorder environment is CPU torch
(`/home/null/pyenv-cpu`, kernel stub, ~1.4 s per anchor). There are 14 recordings of 256 anchors
(~6 min each, 5 threads, 4 at a time, ~12 GB RAM each), and each reads ~9 GB of checkpoint tensors.
It needs no GPU and no gpu.lock, but it must not run while bc70 serves. Command:
`bash /home/null/tp4-agents/d1/d4/d4_numerics.sh` (refuses if a mirage-tp4 container is up).
Output: `/home/null/tp4-agents/d1/d4/out/paired.txt`.

**Then, only for a variant that pays on both traces:**

1. Native FP8 head kernel `deepseek_v41.dspark_lm_head.tp4_local_fp8.v1`: E4M3 × UE8M0/128, 5 rows,
   FP32 accumulate. It reuses M11's few-row FP8 path and has a CPU contract test against
   `draft_numerics.fake_quantize`.
2. Plan builder: two views (values + scales) in place of the BF16 head view, plus kernel contract and
   fixture updates (`tests/fixtures/deepseek_v41_dspark/tiny_rank3_plan.json`). The drafter reserve
   shrinks by ~164 MB per rank.
3. Package derivation: quantize the four BF16 head quarters deterministically (same code as the
   emulation, byte-identical across ranks), record sha256s, and re-ship through the M12 flow
   (`m12_ship.sh`/`m12_host.sh` pattern: new tree, stage re-bind, rollback = pointer flip). Only the
   head views are new artifacts; the rest keeps its acceptance record.
4. Gates: native replay `accepted_k5`/`first_hit` within the paired prediction, rank identity
   (`dspark_replay.py check`), `step_ms` −0.8; live, tokens/verify on the 44 replays plus the usual
   output identity (harness digests, 44-replay compare, sampled, concurrency, tool calls).

Not pursued: lower-precision experts (already FP4). R (row skipping) needs its own emulation of the
shortened block before it is worth building.

## Part 2: fine-tuning the drafter on our traffic (feasibility plan only)

### 2.1 What it could buy

Per-position agreement a translated through the live T(k) table (`sim.py`, k ≤ 5 = the block size,
best fixed k):

| a | tokens/verify (k = 5) | tok/s, one stream |
| ---: | ---: | ---: |
| 0.78 (today, code-like) | 3.52 | 54.3 |
| 0.82 | 3.87 | 59.7 |
| 0.85 (goal) | 4.15 | 64.1 (+18 %) |

The real mix (prose is ~0.64 first-hit) gains less in absolute terms. The +18 % is the ceiling if
the whole workload moved from 0.78 to 0.85. Whether fine-tuning reaches 0.85 is the open question.
DeepSeek already trained this drafter at scale, so domain adaptation may give less, and the pilot
measures it.

### 2.2 Data: the path already exists

`MIRAGE_V41_MAIN_HIDDEN_TRACE` (M1, `serve/main_hidden_trace.hpp`) writes one record per committed
position: slot, position, fed token, produced token, kind, and the BF16 main_hidden row [15,360],
30,768 B. Decode and verify-span rows are all exported; a prefill run exports its last ≤ 128 rows,
which is exactly the drafter's window. `main_hidden_trace.py convert` turns a sequence into the
recorder's `trace.pt`. Those are the training tensors: the window comes from main_hidden, the block
inputs are tokens, and the labels are the next 5 tokens.

- **Labels must be the target's own tokens** (self-distillation). Positions the target generated are
  exact labels for greedy requests and unbiased CE samples for sampled ones (coupled acceptance wants
  the mode). Prompt text written by others (user text, tool output) is not a target prediction. Use
  it for the window only, or in a down-weighted second phase.
- **Rate:** fresh labels cost target decode time. At ~60 tok/s aggregate, 1 M generated positions take
  ~4.6 h and 5 M ~23 h. A multiplier: multi-turn sessions whose earlier assistant turns came from this
  target can be **re-fed as prefill** with the prefill chunk set to 128, so every run's tail is the
  whole run and every row is exported. That costs prefill time (≫ decode rate), not decode.
- **Volume:** 30.8 KB per position, so 1 M positions = 31 GB and 5 M = 154 GB. 2a59 has 3.1 TB free.
  Trace mode fails the rank on a write error and is not for production, so collection runs are
  dedicated windows.
- **Prompts:** the user's own Claude CLI sessions (drafter_study's transcript tooling), replayed against
  the target. The **44 replays are held out** for evaluation and never trained on, together with a
  held-out slice of recent sessions.

### 2.3 Training on 4 × GB10 (service down)

- **Trainable set:** attention (~380 M), shared expert (106 M), main_proj (79 M), Markov embed/head
  (66 M), router, norms and confidence: ~0.65 B. **Frozen:** the 3 × 128 routed experts (13.6 B,
  MXFP4: no requantization, bytes and acceptance record unchanged) and the shared embed/head.
- **Memory per GB10:** frozen experts dequantized to BF16 ~27 GB, embed + head 2.6 GB, trainable with
  Adam ~0.65 B × 18 B ≈ 12 GB, plus activations. That fits one 128 GB node, so training is 4-way data
  parallel over the RoCE ring (a ~1.3 GB BF16 gradient all-reduce per step).
- **Compute:** per anchor (5 block rows × ~1.5 B active incl. the head, forward + backward ≈ 3×)
  ≈ 45 GFLOP. At ~35 TFLOPS achieved per GB10 (28 % of the measured 125 TFLOPS BF16 peak),
  1 M anchors ≈ 5–6 min per epoch on four nodes. **Compute is not the bottleneck; label generation
  is.**
- **Objectives:**
  - CE on each block row's target token, with the Markov chain fed the true previous token plus
    scheduled sampling from its own argmax (the exposure bias of the serial chain).
  - An acceptance-length term (the prefix-product Σ_j Π_{i<j} p_i(y_i), i.e. the "LK"-style
    objective; to confirm which exact definition you mean).
  - EAGLE-3-style training-time unrolling of the block over the drafter's own drafts.
  - KL to the original drafter on a general-text slice against forgetting.
  - Then a short refit of the confidence head (BCE on "row i accepted | prefix accepted"), because the
    k rule reads its survival product.
- **Quantization-aware:** the trainable weights ship as FP8 (attention/shared/main_proj UE8M0
  formats), so they are fake-quantized in the forward pass (draft_numerics) with STE.

### 2.4 Steps and gates

1. **Dependency first:** a CUDA PyTorch for aarch64 sm_121 on the Sparks. None found so far: bc70
   has `pyenv-cpu` (torch 2.14.1+cpu) and no torch image; the other hosts are unchecked. It needs an NGC-class container that
   supports GB10, plus NCCL over the ring. A one-window smoke test covers autograd, a BF16 matmul
   rate check and a 4-node all-reduce.
2. Pilot collection: ~0.5 M generated positions (~2.5 h) plus the 44 replays' traces as the held-out
   set.
3. Pilot training (~1 h incl. eval). Gate: paired held-out acceptance (`dspark_reference.py paired`
   on the replays' traces, native replay `accepted_k5`) up by a margin worth a re-ship. Then a
   learning curve over 0.1/0.25/0.5 M decides whether 3–5 M positions are worth collecting.
4. Ship as M12 did (new drafter views, byte-identical across ranks, rank-identity replay check, stage
   re-bind, rollback = pointer flip). Live gates: tokens/verify on the 44 replays plus output identity.

### 2.5 Risks

- **Gain:** may fall short of 0.85. The base drafter is already strong, and coding traffic is partly
  copy-heavy (the suffix drafter covers that). The pilot learning curve decides.
- **Overfitting and drift** to one repo or style: hold-outs by session and by date, the KL anchor and
  periodic retraining.
- **Train/serve mismatch:** train on main_hidden rows from the serve's own TP4 kernels (what the trace
  holds) and fake-quantize the FP8 weights. The frozen FP4 experts avoid requantization error.
- **Confidence miscalibration:** higher agreement with a stale confidence head under-uses k. Refit it.
- **Rank identity:** one canonical weight file, deterministic sharding, and the replay check across
  ranks.
- **Operations:** collection and training need service-down windows (hours). Trace mode is a
  fail-closed debug path, and disk usage is ~31 GB per M positions.
- **Tooling gap:** no GPU torch on the hosts yet (step 1), and the CPU recorder is slow (~1.4 s per
  anchor), so evaluation at scale should use the native replay mode (`MIRAGE_V41_DSPARK_REPLAY`,
  ~5 ms per anchor).
