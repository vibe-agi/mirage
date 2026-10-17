# T2 fuse GPU gate + T3.1 verify-bench — 2026-10-17

Hosts: `spark-2a59` / `spark-33bb`. Live generation
`2b8a38b1ef69…` stopped (`supervisor.pause` set; `confirmed_stopped`).
Binary tree: `latest-5801937e18c3-rank{0,1}` with fused
`nvfp4_project_gathered` workspace clear. Stage: colsplit2.

## T2 — projection fuse GPU gates

| Rank | Test | Result |
| --- | --- | --- |
| 0 | `mirage_deepseek_v41_nvfp4_ffn_test` | PASS |
| 0 | `mirage_deepseek_v41_nvfp4_colsplit_prefill_test` | PASS |
| 0 | same + `MIRAGE_V41_NVFP4_STAGE_W2=1` | PASS |
| 1 | same three | PASS |

Bit-exact kernel gates green. Fuse is admissible for a later generation
promote (Task 6 still human-gated). No HTTP delta claimed here.

## T3.1 — `MIRAGE_V41_VERIFY_BENCH` (context 0, all-hit)

Harness: `--prefill-gate` + `MIRAGE_V41_VERIFY_BENCH=0/1,3,5/5` +
`MIRAGE_V41_VERIFY_BENCH_SPAN=1`, run `VBENCH04`, both ranks
`v41_verify_bench_result=PASS`, state matches stepwise at w=5.

Median ms (rank 0; rank 1 within ~0.5 ms):

| Metric | w=1 | w=3 | w=5 |
| --- | ---: | ---: | ---: |
| decode step (C1) | 44.5 | 44.5 | 44.5 |
| layer-major span | 81.3 | 114.2 | 138.3 |
| small-span (non-verify) | 81.5 | 115.4 | 141.4 |
| **verify span** | **80.2** | **115.9** | **142.9** |

Fixed overhead vs one C1 step: ≈ **+36 ms** at w=1; ≈ **+16 ms per extra row**.

### Does speculation pay at these costs?

Using design V10 acceptance (draft on ~37% of steps, ~2.79 accepted tokens per
verify at k=4):

- wall = `0.63×44.5 + 0.37×142.9 ≈ 80.9 ms`
- tokens = `0.63 + 0.37×2.79 ≈ 1.66`
- → **≈ 48.7 ms/token** vs sequential **44.5** → **~0.91× (slower)**

Break-even verify cost at that acceptance: **V ≲ 124 ms** (need ~−19 ms /
~13% on w=5). Or need mean accepted tokens per verify **≳ 3.2** at current V.

**Verdict:** P0/Y-as-built still **does not pay** on this NVFP4 colsplit2 stack.
Keep `MIRAGE_V41_SPECULATE=0`. Next speed work: cut the ~36 ms fixed verify
overhead (host drains / small-M twins) before any live enable.

Raw logs: `/home/null/claude-perf-20261011/prof/runVBENCH04-r{0,1}.log`.

## Ops state after measurement

- `supervisor.pause` present
- generation stopped; service not restarted (machines reserved for experiments)
