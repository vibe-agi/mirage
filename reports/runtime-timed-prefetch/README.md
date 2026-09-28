# R1b: causal time accounting, not measured inference speed

Date: 2026-09-07. Main independently read the complete implementation and tests,
then ran the 20-test suite under `python -O` and the complete 255-test core suite
(245 passed, 10 environment/native-fixture skips). Ruff passed. The randomized
test uses one fixed seed, 32 scenarios and 800 command-prefix comparisons;
these are synthetic conservation/causality checks, not 32 training datasets.

[Implementation](../../src/mirage/timed_prefetch_replay.py) SHA-256:
`b77d9dad0f1cbdd29440bfa6e1e4901c6866a4b0e8ffe8f13f02a56076fd7b11`.
[Tests](../../tests/test_timed_prefetch_replay.py) SHA-256:
`b61107fbe1cfee84fb1f6b533602663beae5ccc27dca41c1137695cd8c189297`.

The frozen [Interface](../../docs/plans/runtime-performance-execution.md)
is one request, LRU, one FIFO/nonpreemptive materialization lane, explicit
compute gaps and one active Demand Lease. Loading reserves bytes and read
descriptors; prefetch only occupies free space and never evicts. Reserved
demand descriptors do not guarantee free Arena space. No online policy changed.

Hand-worked examples use 4-byte blocks and an **assumed** 10 ns service:

| Sequence | Model result |
|---|---|
| Cold Demand A/B, release, warm A/B | Wait 20 then 0 ns; 8 bytes submitted total |
| Prefetch A, advance 4, Demand A | 6 ns residual wait; 4 bytes read, not zero |
| Prefetch A/B, advance 4, Demand B | B still queued; 16 ns wait, no early B service |
| Wrong prefetch A fills 4-byte Arena, advance 2, Demand B | Wait 18 ns; 8 bytes read; 4 unused prefetch bytes evicted |

Reports separate Ready/Loading/absent at arrival, whole-Demand deadlines,
origin-preserving submitted/completed reads, admission/resource/completion wait,
and unused-prefetch eviction. Wait bins partition this model's elapsed Demand
wait (descriptor check first); they are not measured independent hardware costs.
EOF does not drain or turn undecided unused data into waste. Earlier records
are immutable under a legal future suffix. Candidate ranks are ignored.

This does **not** certify caller-supplied predictions as causal, model real I/O
parallelism or concurrent Demands, measure hash/publication latency, or establish
TTFT/TPOT/token throughput. Existing official 65-supplied-token traces have no
timing measurements. R2 must obtain actual complete-fault timing and an explicit
trace budget before hardware speed claims or selecting a default prefetch policy.

## Fixed bounded trace replay

Main independently re-ran [18 fixed cells](bounded-summary.json) using the
existing four-layer, 65-supplied-token trace. Both runs produced summary SHA
`dca030cfd5c5bd6034203c2c8b8dff935ae443901cb53dc46fc0375adc78fef7`.
The grid is 16/32/128 blocks × 0/1/10 ms **assumed** compute gap × no prefetch /
previous observed same-layer route, with **assumed** 1 ms/block FIFO service.
All nine pairs have zero difference in modeled reads and wait. No prefetch read
was submitted: at 16 blocks, all 2,048 suggestions were denied for lack of Arena
space; at 32/128 blocks all 2,048 were already Ready. This is a negative result
for this history/admission combination, not evidence against all prediction.

The [bounded runner](replay_bounded.py) reads the current Expert IDs only after
the matching Demand/Release; its guarded hand case and fixed input identities
were independently checked. The 18 raw reports (about 94 MB) remain in the local
experiment directory, not this repository. This does not complete R3 or select
an online policy; native complete-layer bring-up remains the priority.

Reproduce:

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests .venv/bin/python -B -O -m unittest test_timed_prefetch_replay -v
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:tests .venv/bin/python -B -m unittest discover -s tests -q
```
