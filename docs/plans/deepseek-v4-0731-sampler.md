# DeepSeek-V4-Flash-0731 token sampler (M7, M7b)

Updated 2026-09-29. Module M7 of `deepseek-v4-0731-agent-serving.md`: temperature,
top-p and top-k sampling for the TP2 runtime, so agent CLIs can use the model card's
agent settings (temperature 1.0, top_p 0.95) instead of greedy-only decoding. No
commit/push.

## Status

| Piece | State |
| --- | --- |
| Device sampler (`src/sampler.cu`, `src/sampler_math.cuh`, `include/.../sampler.hpp`) | Exact definition below; graph-capturable; 28–38 µs per draw at V = 129,280 (GB10, graph-replayed, incl. the parameter upload) |
| TP2 | M7b candidate exchange: one 16 KB-per-rank all-gather of each rank's top candidates + exact rest summary, then an exact prefix merge (below); an 8-byte owner scan for top_p = 1; the M7 full exchange (258 KB-per-rank fp32 shard all-gather) only as a fallback. Only when a request samples; every rank takes the same path and draws the same token |
| Harness (`experiments/deepseek_v4/v4_sampler.hpp`, hooks in `layer0_ffn_model_runtime.cpp`) | `--serve-session` (both ranks; the control link carries the parameters) and `--generate` (`MIRAGE_V4_SAMPLE`) |
| Protocol v2 | Optional generic `sampling` object on `generate`, `backend_ready.sampling`, echo in `done` |
| Rust service | Anthropic `temperature`/`top_p`/`top_k`, Chat `temperature`/`top_p`/`seed`, Responses `temperature`/`top_p`; env defaults 1.0 / 0.95 |
| Gates | `mirage_deepseek_v4_sampler_test` (CTest), `mirage_session_backend_service_test`, Rust tests; TP2 smoke `scratchpad/m7-sample-tp2.sh` (main session) |

## Exact definition

Inputs: fp32 logits `x[0..V)`, parameters `T` (temperature), `top_p`, `top_k`, `seed`
(u64) and `position` (u64, absolute position of the drawn token = number of tokens
before it). All integer sums are exact, so any reduction order gives the same result.

0. Greedy: larger logit wins, equal logits keep the smaller id, NaN is never chosen,
   all-NaN gives id 0. `mode == 0` or `!(T > 0)` returns the greedy token (the
   runtime never launches the sampler for greedy requests).
1. `m` = the greedy logit. `m == -inf` returns the greedy token. `m == +inf`:
   `w_i = 1` for `x_i == +inf`, else 0.
2. Otherwise `inv = 1 / max(T, 1e-5)` (fp32; the official
   `logits / max(temperature, 1e-5)` is a multiply by the fp32 reciprocal in
   PyTorch), `s_i = (x_i - m) * inv` (fp32, RN) and `w_i = sampler_exp(s_i)`: a fixed
   fp32 sequence (k = rint(s·log2 e), two-constant Cody–Waite reduction, degree-6
   Horner polynomial with fused multiply-adds, times 2^k); `sampler_exp(0) == 1`,
   0 for NaN and `s <= -28`; relative error ≤ 2.2e-7 over (-28, 0]. NaN logits get
   `w = 0`; `w < 2^-40` is set to 0.
3. Mass `q_i = floor(w_i · 2^40)` (exact; the top token has `q = 2^40`).
4. Order: tokens with `w > 0` sorted by `w` descending (fp32 bits), ties by smaller id.
   `P` = their count, `C_n` = mass of the first `n`.
5. top-k: `K = top_k` if `0 < top_k < P`, else `P`; `Z = C_K`.
6. top-p: `p24 = floor(top_p · 2^24)` (`top_p >= 1` or NaN: 2^24, `<= 0`: 0),
   `tau = max(1, ceil(p24 · Z / 2^24))`; nucleus = the first `n` tokens with
   `n = min{n : C_n >= tau}` (so `n <= K`), `N = C_n`.
7. Draw: Philox4x32-10 (Random123 constants; key = seed lo/hi, counter =
   (position lo, position hi, 0, 0)); `R` = the four output words as one 128-bit
   number (first word most significant); `u = floor(R · N / 2^128)`.
8. Token: the nucleus member with the smallest id whose cumulative nucleus mass (in
   id order) exceeds `u`. P(token = i) = q_i / N, i.e. the fp32 softmax of the
   tempered logits restricted to the nucleus, up to the 2^-40 mass quantum (the test
   measures ≤ 1e-8 absolute against fp64 softmax).

Consequences: a request with a given seed is reproducible run to run and rank to
rank; a continued session draws what a fresh run of the same prompt draws (the draw
depends only on the logits, the parameters and the absolute position, and M1's
continuation contract makes the logits identical); top_p = 1 and top_k = 0 sample the
full tempered distribution (the official `sample()` with a different random stream);
top_k = 1 returns the greedy token whenever the maximum is unique.

## Design

- **Greedy path unchanged.** The model graph still ends in the greedy node; a
  greedy request never touches the sampler, launches nothing extra and runs no
  collective. The only change in the model graph is where the TP2 local-argmax
  LM head writes rank 0's vocab shard: 64 floats (256 B) into the logits buffer
  instead of at 0, so the 4-float local-argmax header at the buffer start no longer
  overwrites rank 0's logits for ids 0–3 (BOS/EOS among them). The same kernels run
  with the same arithmetic; the test checks that the GEMV twin and local-argmax bits
  are identical at both offsets. The node records the layout
  (`mirage_deepseek_v4_lm_head_layout`: full logits, or this rank's shard offset).
- **Sampling tail** (`TokenSampler`, harness side). After `ModelSession::run`
  returns (the model graph has completed), a sampled step replays one captured
  CUDA graph on the sampler's stream: pinned `SamplerParams` → device (memcpy node),
  the TP2 all-gather of both shards into a full-vocab buffer (NCCL, main
  communicator; skipped for replicated full logits), the sampler kernels, token →
  pinned host word. The host rewrites the pinned parameters only after the
  previous replay completed, so the upload is stream-ordered (no pageable H2D
  race). The graph is captured once per logits buffer and layout, never per
  request. `MIRAGE_V4_SAMPLER_EAGER=1` enqueues the same work without a graph;
  `MIRAGE_V4_SAMPLER=0` serves greedy only.
- **Kernels** (one memset node + five kernels of 48 blocks; the last block of each
  kernel, found by an atomic ticket, does the global step): argmax partials → greedy
  and `m`; per-token keys + level-1 histogram (count and mass per 1/16 octave of `w`,
  integer atomics) → boundary bucket of the first selection; gather of that bucket's
  tokens → bitonic sort in shared memory (≤ 4096) → exact boundary (after top-k:
  top-p in the same bucket, or the higher top-p bucket for a second gather); per-chunk
  nucleus mass → Philox draw and inverse CDF. Buckets holding more than 4096 tokens
  (flat distributions) are refined by one block with 10/9-bit sub-histograms and a
  rank by id among identical keys (correct, slower).
- **TP2 agreement.** Both ranks replay the same graph on bit-identical logits (NCCL
  copies bytes), so they draw the same token. Rank 0 sends the parameters in every
  sampled RUN frame (flag 4, three words), rank 1 decodes them, and the existing
  cross-check compares rank 0's previous token (greedy or sampled) with rank 1's.
  `--generate` runs end with the SPMD close proof over the generated tokens.

## Protocol v2 and service

Backend (`session_backend_service.{hpp,cpp}`, model-agnostic):
`generate` may carry `"sampling": {"temperature": T, "top_p": P, "top_k": K, "seed": S}`
(temperature required, in [0, 1000]; top_p in (0, 1], default 1; top_k default 0;
seed u64, default 0). `backend_ready` reports `"sampling": true|false`; a greedy-only
backend rejects non-greedy requests. `done` echoes `sampling` for sampled requests.
`SlotModel` gained `supports_sampling()` and `set_sampling(SamplingParams)` (defaults:
greedy only); the engine calls `set_sampling` at the start of every request.

Service (`mirage-model-server`, `deepseek-v4-0731` frontend): per request
temperature/top_p from the request (all three APIs), `top_k` (Anthropic; accepted as
an extension by Chat and Responses) and `seed` (Chat; extension elsewhere). Omitted
values: `MIRAGE_DEFAULT_TEMPERATURE` (default 1.0), `MIRAGE_DEFAULT_TOP_P` (0.95),
`MIRAGE_DEFAULT_TOP_K` (0) and `MIRAGE_DEFAULT_SEED` (default: a fresh seed per
request). Temperature 0 is greedy; `MIRAGE_FORCE_GREEDY=1` makes every request greedy.
Requests are only sent with `sampling` to a backend that advertises it; otherwise
they decode greedily (`stats.greedy_fallbacks`). `/healthz` shows `sampling`,
`stats.sampled` and `stats.sampling_mismatches` (echo differs from the request). The
request log line ends with `sampling=t=…/p=…/k=…/seed=…` or `sampling=greedy`.

## Tests and measurements

- `mirage_deepseek_v4_sampler_test` (GB10, Head, 2026-09-29): Philox KAT 3/3 and
  4,096 random blocks equal to cuRAND's `curand_Philox4x32_10`; `sampler_exp` device
  bits == host bits on 1,108,536 values; 1,551 exactness cases (V = 129,280 and
  1…20,000; normal/spiky/quantized logits, flat, near-flat, few levels, ±inf, NaN,
  ±3e38, T from 1e-9 to +inf, top_p from -1 to NaN, top_k from 0 to 2^32-1) with 0
  mismatches in token and in every trace field (P, Q, Z, tau, N, u, boundary, n),
  every selection path taken (top-k 680, top-k refined 110, top-p refined 184, id
  ranked 142, degenerate 2); TP2 rank agreement 40/40 (emulated all-gather of both
  local layouts); the harness `TokenSampler` (graph and eager, both emulated ranks and
  a single rank, 2 × 60 draws × 3) equal to the reference with ranks agreeing;
  statistics: 3 settings × 30,000 GPU draws, chi-square within bounds,
  |q/N − fp64 softmax| ≤ 1e-8; greedy unchanged 60/60 (mode 0 / T = 0 ==
  local-argmax + greedy_from_local, incl. ties across shards, NaN, all-NaN, all
  -inf) and identical GEMV/header bits with the 64-float shard shift.
- Draw cost (graph replay of params upload + kernels, V = 129,280; two runs): greedy
  mode 14.6 µs (the pipeline's launch floor; never used in serving), T 1.0 / top_p
  0.95 28.4–35.6 µs, top_p 1.0 33.0–34.9 µs, T 0.7 / top_k 50 / top_p 0.95
  36.3–37.7 µs, T 2.0 57.7–60.6 µs. `TokenSampler` host cost per draw (pinned params,
  graph launch, sync, token readback): 41.3 µs for a TP2 rank with a device-local
  emulated all-gather, 37.2 µs without; eager 55.9 / 47.0 µs. On TP2 the NCCL
  all-gather replaces the local copy (smoke: `sampler_mean_us`).
- C++ `mirage_session_backend_service_test`: sampling fields, validation, echo,
  greedy-only rejection, continued == fresh draws with a seed.
- Rust: 35 unit + 11 HTTP + 1 stdio tests (new: wire round trip incl. the C++ echo,
  mock record/echo/refuse, engine fallback/mismatch stats, protocol hints, HTTP
  defaults/overrides/rejections, stdio echo); opt-in C++ interop incl. a sampled
  request.
- TP2 (main session): `scratchpad/m7-sample-tp2.sh`.

## TP2 candidate exchange (M7b)

M7 measured `sampler_mean_us` ≈ 880–900 µs per sampled token on TP2 (p16 greedy
30.10 vs sampled 29.49 tok/s; p256 30.03 vs 29.37), while the same draw with a
device-local exchange costs 41 µs on one GPU: the difference is the NCCL all-gather
of the two 258,560-byte fp32 LM-head shards (bandwidth or per-collective latency; the
TP2 bench below separates the two). M7b keeps the definition above bit for bit and
exchanges only what the draw can need. BF16 transport was rejected (not lossless for
fp32 logits).

Protocol (`mirage_deepseek_v4_sample_tp_{local,merge,scan,finish}`, `SamplerDecision`
in `sampler.hpp`; M = 2048 candidates per rank at TP2). The kernels take the layout
explicitly (vocab = world · shard_count, this rank's shard offset/count and rank);
nothing depends on the V4 vocabulary. The candidate exchange needs the model's
all-reduced local-argmax header (one (value, id) pair per rank at the buffer start,
the V4 lm_head local-argmax Package); a TP split without it uses the full exchange.

1. **Local** (per rank, 3 nodes): `m` from the all-reduced local-argmax header (the
   greedy order; a `-0.0` maximum arrives as `+0.0`, and keys are invariant under the
   sign of a zero `m`), keys of the own shard, the shard's level-1 histogram; θ_r = the
   lowest 1/16-octave bucket boundary with at most M tokens at or above it. The
   rank's block (16,448 bytes): magic, θ_r, the listed count, the exact count and
   mass below θ_r, the exact total mass `Q_r`, the id base, then every token with
   key ≥ θ_r as `(~key << 32) | global id`.
2. **Gather**: one all-gather of the blocks.
3. **Merge** (every rank, one block): Θ = max over ranks of θ_r (of `min_key` for a
   rank that listed all its positive tokens). Every token with key ≥ Θ is listed on
   its rank, and the order sorts by key first, so these tokens are exactly the first
   `|S|` tokens of the global (w desc, id asc) order; sorting them gives the exact
   prefix sums `C_1..C_|S|`. `P` and `Q` are exact sums of the headers.
   - top-k active and `K > |S|` → full exchange; otherwise `Z = C_K` (or `Q`).
   - `C_|S| >= tau` → **resolved**: the nucleus ends inside the prefix; `N`, `u` and
     the id-order inverse CDF come from the prefix alone.
   - top-k off and `tau == Q` (top_p ≥ 1 up to rounding) → **owner scan**: the nucleus
     is every positive token; ranks own contiguous id ranges, so the rank whose mass
     interval holds `u` scans its shard (the M7 draw kernel with the boundary "every
     positive key", at offset `u − Σ` lower ranks' `Q_r`) and one 8-byte all-gather
     shares the token.
   - anything else (nucleus below Θ, not sampled, `m = −inf`) → **full**: the M7
     exchange (`mirage_deepseek_v4_sample_shard_exchange`, the explicit-layout form
     of `mirage_deepseek_v4_sample_lm_head`), unchanged.

Every decision is a function of the gathered bytes and the parameters, so all ranks
run the same collectives and draw the same token.

Model-agnostic harness: `TokenSampler(gather, opaque, layout)` takes the vocabulary
from the logits port and the layout from a `LogitsLayoutSource`: `v4_lm_head_layout`
(default; the V4 lm_head node's record: full logits, or this rank's shard behind the
local-argmax header) or `full_logits_layout` for models whose LM head leaves
replicated full logits on every rank (the current V4.1 plugin: a local draw, no
collective). A model with its own TP vocab split passes its own `LogitsLayout`
(offset, count, rank, header present). The `TokenSampler` captures
the candidate sequence (params upload, local stage, all-gather, merge, decision
download) as one graph and the owner scan as a second one (replayed only when asked);
`MIRAGE_V4_SAMPLER_TP=0` restores the M7 full exchange for every draw,
`MIRAGE_V4_SAMPLER_EAGER=1` runs everything without graphs. `--generate` prints
`sampler_paths=resolved/owner/full`; the serving backend's close line prints
`paths(resolved/owner/full)=`. `MIRAGE_V4_SAMPLER_BENCH=N` (with `MIRAGE_V4_SAMPLE`,
both ranks) times, after the generation, all-gathers of 8 B / 16 KB / 64 KB / 258 KB
per rank (captured and eager), 8 chained 8-byte all-gathers, and the draws through
both exchanges (captured and eager), then cross-checks candidate == full-exchange
tokens at seven sampling settings on the same logits.

Gates (`mirage_deepseek_v4_sampler_test`, one GPU, both ranks emulated; Head,
2026-09-30, PASS): the candidate kernels on adversarial and random logits (ties
across shards, a rank whose top bucket alone exceeds M and lists nothing, exactly M
tokens on a rank, K = M/M+1 and 100/101 at the prefix edge, `-0.0` maxima, NaN/±inf,
all-NaN, all −inf, T = 0/NaN, mode 0) at V = 129,280 (540 cases: 411 resolved, 54
owner scans, 75 full) and V = 77,834 (190 cases: 139/23/28) give identical decisions
on both ranks; resolved draws equal the CPU reference in every field (P, Q, Z, tau,
N, u, boundary, n, token), owner scans give the reference token (nucleus = every
positive token), fallbacks go to the full path; 0 failures. The harness
`TokenSampler` (graph, eager, `MIRAGE_V4_SAMPLER_TP=0`, and explicit layout sources
at V = 77,834 incl. `full_logits_layout`) on both emulated ranks equals the reference
with identical path counts (60 draws per mode, all three paths).

Single-GPU cost (GB10, graph replay; the NCCL exchange replaced by device copies of
the same bytes): candidate graph (params upload, local stage, 2 × 16 KB exchange,
merge, 88-byte decision download) 36 µs per launch, 34 µs host launch + synchronize;
local stage 12.3 µs, merge 16.4 µs (resolved; the merge histograms the prefix and
sorts only down to the boundary bucket), 10.2 µs (owner-scan decision); the owner-scan
graph adds 15–20 µs. The M7 full path on the same logits: 28–37 µs plus the fp32
shard all-gather. On TP2 a resolved draw is therefore ≈ 35 µs + one 16 KB NCCL
all-gather; `scratchpad/m7b-tp2.sh` measures that all-gather against the 258 KB one.
