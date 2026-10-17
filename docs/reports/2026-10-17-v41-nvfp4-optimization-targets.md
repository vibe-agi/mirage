# V4.1 NVFP4 optimization targets — 2026-10-17

Product: `nvidia/DeepSeek-V4.1-Flash-NVFP4` + drowzeys overlay, colsplit2 TP2,
two Sparks. Quality: bit-exact vs today’s sequential path (default), no EXL3 /
extra head quant.

External reference (technique inventory only):
[sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41).

## Fair comparison (do not mix in one KPI)

| Stack | Weights | Speculation | Warm decode (their kit / our harness) |
| --- | --- | --- | ---: |
| sudoingX | EXL3 ~2.7 bpw, mostly resident | DSpark off | ~44.6 tok/s |
| sudoingX | same | DSpark on (code) | ~103 tok/s effective |
| Mirage (frozen / restored) | NVIDIA NVFP4 + overlay, dynamic experts | off | **~21.8–22.0 tok/s** |
| Mirage | same | on (not production yet) | see below |

EXL3 + DSpark is **not** an acceptance target for this product. Closest external
anchor for “engine without speculation” is ~45 tok/s on a much smaller resident
footprint — still not like-for-like with Expert Fault I/O.

## Current restored baseline (post paced-policy fix)

Harness: host `speedtest.py` (same as 2026-10-11/12). Generation `2b8a38b1ef69…`.

| Metric | Target band | Live 2026-10-17 restore |
| --- | ---: | ---: |
| Warm decode 22→128 | ≥ 21.5 tok/s (hold) | 21.87 / 21.77 |
| Cold decode (after dropcache) | ≥ 11.5 tok/s (hold) | 11.72 |
| 16K prefill | ≥ 1,200 tok/s (hold) | 1,240 / 1,284 |
| Four concurrent aggregate | ≥ 12 tok/s (hold) | 12.48 |
| Scheduling | adaptive / 32768 / duty 100 | confirmed |

## Targets (quality-preserving)

### T1 — Hold (ops)

Keep the restored schedule. Never reinstall `prefill-policy-paced.json` as the
live `$B/prefill-policy.json` without an explicit thermal trade-off decision.

### T2 — Near-term bit-exact decode (+10–20%)

**Goal:** warm decode **24–26 tok/s** (~42–38 ms/token) without speculation.
**Sources (article L4/L7 analogues + Mirage headroom):**

- Dense / owner path still ~half of a warm token after colsplit2; further
  fusion / fewer host drains only if nsys shows idle.
- Prefill-profile leftover that also helps decode-adjacent FFN: fewer
  `nvfp4_project_gathered` init clears; batch projection launches across
  experts (row identity / scale / K order preserved).

**Gate:** token hash + proof vs frozen pin (or fresh flag-off pin); HTTP warm
Δ ≥ +10% median of 3 samples.

### T3 — Mid-term: output-invariant speculation (article L3 analogue)

**Goal:** warm decode **26–30 tok/s** effective (×1.2–1.35 on T2 or on 22).
**Research:** `docs/reports/2026-10-17-v41-nvfp4-speculation-research.md`.

| Sub | Work | Gate |
| --- | --- | --- |
| T3.0 | Inventory + gap pin (done) | this targets table |
| T3.1 | Design Y speed: nsys + host drains / wide twins so verify beats C1 | vbench ms/token |
| T3.2 | Resident bank protocol for VERIFY/COMMIT (feature bit; `transmit` path) | toy + token identity |
| T3.3 | Side-gen HTTP enable, default env still 0 | Task 6 human OK |

External DSpark confidence/adaptive-k: **defer** until prompt-lookup verify pays.
Reject EXL3 drafter weights.

### T4 — Prefill stretch

**Goal:** 16K prefill **1,500–1,800 tok/s** (stretch; article ~2,090 on EXL3
prompt kernels — not portable as-is).
**Sources:** 2026-10-12 next experiments (init fusion, batched launches, then
gather/W1 overlap). Hold ≥ 1,200 as hard floor.

### Explicit non-targets

- 103 tok/s headline
- EXL3 / lower-bpw / MXFP8 head
- Quality trade for speed

## Ordered execution (updated)

1. **Done:** restore adaptive prefill (T1).
2. **T2 fuse:** GPU gates PASS both ranks (ffn + colsplit prefill ± STAGE_W2).
   See `docs/reports/2026-10-17-v41-nvfp4-t2-t31-measurement.md`.
3. **T3.1 measured:** verify w=5 ≈ **143 ms** vs C1 ≈ **44.5 ms**; at V10
   acceptance still **~0.91× slower**. SPECULATE stays off. Need ~−19 ms on
   verify (or higher acceptance) to break even.
4. **T3.2 (CPU):** resident bank VERIFY path landed; default env 0.
5. **Next:** cut verify fixed ~36 ms (host structure / wide twins); then
   re-bench. T4 batch projection launches; warm-safe miss hints.
6. **Ops:** generation stopped, `supervisor.pause` set for experiments.

## Borrow inventory (updated)

| External | Mirage status |
| --- | --- |
| EXL3 bit plan / head quant | rejected |
| DSpark EXL3 drafter | rejected |
| Speculative decode | **partial** — host+hooks exist; resident off; P0 doesn’t pay |
| Column / TP expert split | **done** (colsplit2 + shared split) |
| Prefill overlap / NCCL / grouped MMA | **done** |
| Prefill expert kernel polish | **next** (profile §Next) |
| Engram disk / L2 prefetch / page-cache ops | mostly done / ops hygiene |
