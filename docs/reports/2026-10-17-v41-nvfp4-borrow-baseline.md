# V4.1 NVFP4 borrow baseline — 2026-10-17

Frozen performance baseline for the quality-preserving lever plan
(`docs/superpowers/specs/2026-10-17-v41-nvfp4-quality-preserving-levers-design.md`).
No new harness: reuse the 2026-10-11/12 HTTP benches and host `speedtest.py`.

## Frozen baseline (do not rewrite)

Sources:

- `docs/reports/2026-10-11-v41-performance-headroom.md` Step 6 (colsplit2, page cache dropped)
- `docs/reports/2026-10-12-v41-prefill-profile.md` §Service restoration
- Host: `null@spark-2a59:/home/null/claude-perf-20261011/speedtest.py`
- Host raw: `.../restore-speedtest.jsonl`, `bench-cs-r0.json` / `bench-ep2-*.json`

| Case | colsplit2 (2026-10-11) | restore 2026-10-12 |
| --- | ---: | ---: |
| Cold decode (22→128) | 11.88 tok/s | 12.07 |
| Warm decode | 21.77–21.96 tok/s | 21.88 / 21.72 |
| 16K prefill | 1,238–1,315 tok/s | 1,234 / 1,292 |
| Four concurrent aggregate | 12.0 tok/s | 12.15 |
| Bit-exact pin | token `581e94e6`, proof `18225371663695156899` | EP2/colsplit identity texts matched |

Harness workloads (unchanged): short decode prompt set in `speedtest.py`,
`perf-mixed-fixture.json` for ~16K prefill, four concurrent 128-token prompts.

## Live drift sample (2026-10-17)

Generation under test (not a new baseline):

- Operator: `llc2-5801937e18c3-operator.py`
- State: `/home/null/mirage-nvfp4-20261008/first-model-perf-9b8502a24fbe`
- Generation id: `9b8502a24fbeb607c07aacc668f31a3bd562e155c5a22565ed9879a5faf25f2a`
- Health: `ok`, `nvidia/DeepSeek-V4.1-Flash-NVFP4`, kernel
  `deepseek_v41.nvfp4_routed_expert.colsplit2.v1`, overlay `5a777976d86d03b6…`
- Raw: `/home/null/claude-perf-20261011/drift-20261017.jsonl`
- Note: first `decode22-0` was **not** after an explicit page-cache drop, so it
  is a warm-ish “first sample”, not comparable to historical cold.

| Case | Frozen | Live 2026-10-17 | Verdict |
| --- | ---: | ---: | --- |
| Warm decode | 21.77–21.96 | 21.53 / 21.64 | within ~2% — OK |
| 16K prefill (3 samples) | 1,234–1,315 | **488 / 494 / 500** | **~2.5× slower — drift** |
| Four concurrent | 12.0–12.15 | 12.44 | OK / slightly better |

Prefill regression reproduced on three fresh uncached ~16K prompts
(`cached=0`). Host MemAvailable ~13 GiB, load ~1.5–2; not an obvious memory
starve. Concurrent decode still healthy, so this is not a total-service outage.

**Classification:** warm decode does not force a baseline rewrite; **live
prefill is the blocking drift**. Optimization target for throughput work remains
the frozen table; the next engineering task must explain and fix prefill before
chasing further warm-decode dense wins.

## Borrow inventory

| External lever | Status | Notes |
| --- | --- | --- |
| EXL3 / lower-bpw re-quant | rejected | violates quality premise |
| EXL3 / MXFP8 LM head | rejected | changes logits |
| DSpark EXL3 drafter weights | rejected | out of product identity |
| TP / column-split experts | already | colsplit2 shipped |
| Prefill overlap, NCCL, grouped MMA, sticky finite | already | headroom 2026-10-11 |
| Dense-path bit-exact bandwidth | candidate (P1) | deferred until prefill drift explained |
| Output-invariant speculation | candidate (P2) | design exists; after prefill/P1 |
| Warm-safe miss hints | candidate (P3) | naive lookahead previously hurt warm |
| Prefill I/O–compute polish | **next (elevated)** | live 16K ~500 vs frozen ~1.2k+ |
| Ops page-cache hygiene | candidate (P5) | still required at generation start |

## Next lever ranking (after drift)

1. **Prefill drift root-cause** on generation `9b8502a24fbe` vs restore
   `afc6979ecf40…` / build `7f43478` (policy env, overlap flags, SSD stall
   counters, stage identity). This is Task 1 follow-on / elevated P4.
2. Dense-path bit-exact (original P1) once prefill is back within ~10% of frozen
   or the regression is accepted with a written waiver.
3. Output-invariant speculation (P2).
4. Warm-safe miss hints (P3).

## Decision

- Frozen baseline: **2026-10-11 Step 6 + 2026-10-12 restore**.
- Live warm decode: **no material drift**.
- Live 16K prefill: **material drift; investigate next**.
- Do not treat 103 tok/s EXL3+DSpark numbers as an acceptance gate.
