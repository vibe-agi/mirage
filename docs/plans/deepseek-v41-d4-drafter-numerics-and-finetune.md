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

A candidate pays on a workload when its loss of tokens per verify stays below tau × saving / cycle.
Measured inputs (A1c arm aS):
- rank-0 T(rows 1..8) = 35.2, 39.2, 43.1, 49.3, 52.3, 55.7, 56.5, 60.4 ms;
- draft step 5.1–5.3 ms;
- tokens/verify: harness ~2.55, the 44 agentic replays ~3.6–3.8 (the workload that matters).

The mean cycles assume k = 3 for the harness (T(4) + 5.2 = 54.5 ms) and k = 5 for the replays
(T(6) + 5.2 = 60.9 ms); measured mean cycles replace them when known (`WORKLOADS=`). Allowed loss
of tokens per verify:

| Candidate (saving) | harness (2.55, 54.5 ms) | replays (3.7, 60.9 ms) |
| --- | ---: | ---: |
| H8 (0.83 ms) | 0.039 | 0.050 |
| H4 (1.2 ms) | 0.056 | 0.073 |
| M8 (0.21 ms) | 0.010 | 0.013 |

A few near-tie flips could eat that, so acceptance is measured first, and the kernel, package and
re-ship (an M12-sized deployment) come only after a pass on both workloads.

**Measurement (committed, 3224559 + this commit):**

- `official_reference/draft_numerics.py` fake-quantizes a weight in each candidate format, per TP4
  vocab quarter (a 128-row block never straddles two ranks). The values are exactly representable in
  the parameter's dtype, so the reference computes with the values a native kernel would read.
  `dspark_reference.py record --head-numerics/--markov-numerics` applies it after load.
- `dspark_reference.py paired base.pt cand.pt trace.pt --saving-ms S [--t-ms … --draft-ms …
  --workload name:tau:cycle …]` reports, on the same anchors: per-row draft agreement, the paired
  change of accepted drafts (k = 5 and under the confidence cap) with its standard error, the
  trace's own tokens/ms under the measured T(rows) table, and a per-workload verdict (`pays`, and
  `pays_2se` with the loss raised by two standard errors). A paired comparison resolves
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

**Window 1 result (2026-10-27, bc70, CPU reference, 2 × 256 anchors, `out/paired.txt` sha256
ee1f5b1b…2670).** The baselines reproduce the 2026-10-22 recordings exactly (prose 2.3477 / first-hit
0.6367).

| Variant | Trace | Loss of tokens/verify (capped) ± SE | Anchors differing | Trace tokens/ms | Harness | Replays (2 SE) |
| --- | --- | ---: | ---: | ---: | --- | --- |
| H8 1×128 UE8M0 | code | +0.023 ± 0.012 | 4 | +0.8 % | pays | pays (pays) |
| H8 1×128 UE8M0 | prose | −0.004 ± 0.010 | 4 | +1.8 % | pays | pays (pays) |
| H8 128×128 FP32 | code | −0.004 ± 0.018 | 6 | +1.6 % | pays | pays (pays) |
| H8 128×128 FP32 | prose | +0.012 ± 0.013 | 8 | +1.1 % | pays | pays (pays) |
| H4 NVFP4 | code | +0.063 ± 0.033 | 16 | +0.3 % | no | pays (no) |
| H4 MXFP4 | code | +0.055 ± 0.041 | 27 | +0.5 % | pays | pays (no) |
| M8 | code | +0.023 ± 0.025 | 6 | −0.3 % | no | no |
| H8 + M8 | code | +0.059 ± 0.025 | 8 | +0.2 % | no | pays (no) |

(Losses are positive when the candidate accepts fewer tokens. On prose, H4/M8/H8+M8 lose
≤ 0.027 tokens/verify.)

**Decision: build H8, the FP8 head.** Both scale layouts pass on both traces and both workloads,
even at two standard errors. The FP4 heads and the FP8 Markov head do not pass on the code trace,
which is closest to the agentic replays. Pick the scale layout by kernel reuse; the acceptance
difference between the two is within noise. Weight error (relative RMS): FP8 0.027, NVFP4 0.095,
MXFP4 0.118.

### 1.3 H8: the FP8 drafter head (built offline, branch `perf/d4-drafter-numerics`)

**Layout:** E4M3 values with one UE8M0 scale per 32 × 32 block (`fp8:32x32:ue8m0`). This is the
checkpoint's own FP8 convention and the layout the FP8 gemvx twins already read (wo_a). A vocab
quarter tiles exactly: 32,320 × 5,120 → 1,010 × 160 scales. Per rank it is 165,478,400 B values +
161,600 B scales, against 330,956,800 B of BF16. This exact layout sits between the two measured
FP8 variants (1×128 UE8M0, 128×128 FP32), which both passed; `d4_numerics.sh h8w32` measures it
directly in the next window.

**What is in place:**

| Piece | Where | Checked |
| --- | --- | --- |
| Deterministic quantizer (row-chunked; fails closed unless every widened value is exact in BF16, the kernel's fold) | `src/mirage/adapters/deepseek_v41_dspark_head_fp8.py` | CPU tests: every E4M3 code, RNE ties, scale bounds, bit-equal to the emulation (`tests/test_deepseek_v41_dspark_head_fp8.py`) |
| `mirage_v41_lm_head_fp8_rows`: 1..8 rows, one weight read, FP32 logits with `logits_ld`; wo_a's FP8 gemvx Tx 32 chain per row | `runtime/backends/deepseek_v41_ffn/cuda/decode_gemvx_v41.{cuh,cu}` | GPU gate `mirage_deepseek_v41_lm_head_fp8_rows_test` (bit-exact vs the single-row FP8 twin with FP32 output and vs tokens == 1, FP64 bound, drafter shape, rejected shapes; `--time` vs the M12 BF16 head): **not yet compiled or run** |
| Plugin kind `lm_head_fp8` (kernel `deepseek_v41.dspark_lm_head.tp4_local_fp8.v1`, two split views, contract, launch) | `plugin_dspark_{nodes,launch}_v41.inc`, `dspark_glue_v41.h` | compiles in the window build |
| `DsparkInventory.head_numerics` (bf16 default = M12, fp8): rank bytes, draft-step cost, package views (`resident.head.weight.rank{r}` fp8_e4m3 + `resident.head.scale.rank{r}` uint8), Plan node/contract/workspace/provider contract | `deepseek_v41_dspark{,_package,_plan}.py` | `tests/test_deepseek_v41_dspark_head_fp8_plan.py`; the BF16 Plan and package are unchanged (all dspark tests pass) |
| Reserve | — | the FP8 drafter's derived reserve is ~164 MB below the pinned M12 `TP4_DSPARK_RESERVE_BYTES`, so it binds with the same ceiling and the same bank bytes (44,686,450); **no target-stage re-bind** |
| CLI and ship | `build_package.py --dspark-head-numerics fp8`, `m9a_dspark_adopt_bc70.sh` (`HEAD_NUMERICS=fp8`: reserve ≤ the pin), `tp4/h8_bc70.sh`, `tp4/h8_host.sh` | syntax only |

**Window procedure (service down):**

1. **bc70** (CPU + disk, ~10 GB read per rank). With the H8 tree at `/home/null/tp4-agents/d1/src`:
   - run `bash runtime/experiments/deepseek_v41/tp4/h8_bc70.sh dspark 0 1 2 3 && … h8_bc70.sh src`;
   - it checks each rank's views before the head against the live M12 package byte for byte, the
     same Expert index, and the head source digest; then it compiles the H8 Plans and ships
     `rank$r-dspark-h8.tar` + `h8-src.tgz`.
2. **Every host:** copy that rank's tar and `h8-src.tgz` to `/home/null/tp4-dspark-h8/ship`, then
   run `h8_host.sh $r` (verify, unpack into the new tree `/home/null/tp4-dspark-h8`, adopt the bc70
   Plan, bind at the M12 ceiling).
3. **Serve:** build from a commit containing this branch (plugin + kernel) and run the GPU gate once
   (`mirage_deepseek_v41_lm_head_fp8_rows_test --time`).
4. **Native replay gate:**
   - set `MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark-h8/rank{rank}/dspark/activation.json`
     (bank bytes unchanged) and `MIRAGE_V41_DSPARK_REPLAY=…code/prose-trace.bin`;
   - expect `accepted_k5`/`first_hit` within the paired prediction of the code/prose M12 values,
     rank identity (`dspark_replay.py check`), and `step_ms` about −0.8.
5. **Live:** tokens/verify on the 44 replays and the harness, plus the usual output identity.

**Rollback:** point `MIRAGE_V41_DSPARK_ACTIVATION` back at the M12 activation. The M12 tree, the
target stages and the TP4 profile are not touched.

Not pursued: lower-precision experts (already FP4). R (row skipping) needs its own emulation of the
shortened block before it is worth building.

## Part 2: fine-tuning the drafter on our traffic (feasibility plan only)

### 2.1 What it could buy

Per-position agreement a (geometric model) translated through the measured cycle T(k + 1 rows) +
5.2 ms draft (A1c arm aS), k ≤ 5 = the block size, best fixed k:

| a | tokens/verify (k = 5) | tok/s, one stream |
| ---: | ---: | ---: |
| 0.78 (today, code-like) | 3.52 | 57.8 |
| 0.82 | 3.87 | 63.5 |
| 0.85 (goal) | 4.15 | 68.2 (+18 %) |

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
- **Objectives: LK losses** (Samarin et al., ICML 2026, arXiv 2602.23881; read in full).
  - **Definitions.** With acceptance α = Σ_x min(p(x), q(x)) = 1 − TV(p, q), the paper has two
    variants:
    - L_LK^α = −log α;
    - the hybrid L_LK^λ = λ·KL(p‖q) + (1 − λ)·TV(p, q), with λ = exp(−η·sg[α]) per draft position
      (η = 3 best).
  - **Aggregation.** Heads are aggregated with weight γ^(n−1), γ = 0.8.
  - **Their DeepSeek-V3 MTP result** (fine-tuned from the original weights, 1 epoch, 660 K prompts
    with target-generated responses, K = 7, T = 1):
    - original 3.09 → KL fine-tune 4.43 → LK 4.68 (+5.6 % over KL);
    - at T = 0, 3.20 → 4.79 → 4.83 (+0.8 %).
    - The big KL jump came from adapting a next-token MTP to multi-token drafting. Our DSpark block
      drafter is already multi-token, so expect the LK-sized part (single-digit %), not the jump.
  - **How it maps here.** It needs the target's **distribution** p, not just its token. For greedy
    requests p is a point mass, so L_LK^α reduces to the NLL of the target token: plain CE, nothing
    to gain. For sampled requests our acceptance is exact match under coupled sampling (the drafter
    draws with the target's sampling word), not the paper's p/q rejection rule; for a shared-noise
    coupling P(match) still rises as TV falls, so the hybrid L_LK^λ is the right direction there.
  - **Data consequence.** Store the target's top-k (e.g. 32) probabilities per position, which add
    ~256 B to each 30.8 KB trace record and need a trace-schema extension (the verify head already
    computes the logits). Teacher-forced re-prefill would need the head on every row in data mode.
  - **Recipe.** CE on each block row's target token, then hybrid LK on sampled-request positions
    (γ = 0.8 over the 5 rows). The Markov chain gets the true previous token plus scheduled sampling
    from its own draws (the serial chain's exposure bias). A KL anchor to the original drafter on a
    general slice guards against forgetting. Then a short refit of the confidence head (BCE on "row i
    accepted | prefix accepted"), because the k rule reads its survival product.
- **Quantization-aware:** the trainable weights ship as FP8 (attention/shared/main_proj UE8M0
  formats), so they are fake-quantized in the forward pass (draft_numerics) with STE.

### 2.4 Steps and gates

1. **Dependency first: CUDA PyTorch for aarch64 sm_121.**
   - **Today:** no host has any NGC, PyTorch or CUDA image (`docker images` on all four, 2026-10-26).
     bc70 has only `pyenv-cpu` (torch 2.14.1+cpu). Hosts: driver 580.178.04, GB10, compute
     capability 12.1, CUDA 13.0 toolchain.
   - **Candidate:** `nvcr.io/nvidia/pytorch:25.09-py3` (CUDA 13.0, matches the r580 driver, the tag
     community reports confirm on DGX Spark). Newer 26.0x tags (CUDA 13.1–13.3, PyTorch 2.13) rely on
     CUDA minor-version compatibility with r580. sm_121 runs sm_120 builds (binary-compatible).
   - **Not pulled yet.** The image is ~20 GB and the pull must happen in a window, on one host first.
   - **Smoke test (one window):** `torch.cuda.get_device_capability() == (12, 1)`, autograd, a BF16
     matmul rate against the measured 125 TFLOPS peak, and a 4-node NCCL all-reduce over the ring
     (the hosts' NCCL 2.30.7 setup).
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
