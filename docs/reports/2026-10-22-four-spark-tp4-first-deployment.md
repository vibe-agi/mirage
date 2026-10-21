# Four-Spark TP4: first deployment (2026-10-22)

The official DeepSeek-V4.1-Flash-1017 (`1bae0e10…`, every source file hash-verified) now serves as one four-way
tensor-parallel group on the four Sparks, replacing the TP2×PP2 pipeline. Plan:
`docs/plans/deepseek-v41-tp4-dspark.md` (milestone T-A). Integration branch `tp4/integration`.

## Results (same frontend address and key, `100.64.0.9:18971`)

| Check | TP2×PP2 (`adaptive32k-20261021-v1`) | TP4 (`tp4-20261022-v1`) |
| --- | --- | --- |
| B+ tree, 128 tokens, warm decode | 17.5–17.7 tok/s | **24.6–25.5 tok/s** (+42 %); output identical run to run |
| B+ tree, cold first request | 8.18 s total | 5.52 s total, TTFT 0.36 s |
| ~18K-token needle prompt | 17.3 s prefill | TTFT 13.6 s (17,009 tokens), 3/3 needles |
| ~64K-token needle prompt | 55.2 s total | TTFT 34.0 s (60,223 tokens), 3/3 needles |
| Tool call + tool result | — | `add(17, 25)` → "17 + 25 = 42" |
| Start to readiness | ~65 s | ~40 s (15,360 blocks prewarmed per rank) |

## What runs

- Ranks 0–3 on spark-2a59, spark-33bb, spark-bc70, spark-c4e4 (ring order); patched NCCL 2.30.7 (ring-only), four
  RDMA functions, R4 rank-ordered reductions; session star (rank 2 reached through spark-33bb by IP forwarding).
- Experts: official MXFP4 in the colsplit4 cut (77.6 GB per rank, all resident); Engram tables on rank 0; FP32 LM
  head quarter through torch's cuBLAS configuration.
- Rule H headroom above the 16 GiB floor: 3.50 GB on rank 0, 5.57 GB on ranks 1–3.
- Serve `791a333a…` (= release build id), target `00e1541e…`, release `/home/null/mirage-tp4/tp4-20261022-v1`,
  stages `/home/null/tp4-deploy/rank{r}` on every host, launcher `runtime/experiments/deepseek_v41/tp4/tp4.sh`.

## Gates

Passed on GPU: colsplit4 MXFP4 decode, spans and prefill bit-exact against the EP4 reference (random and official
layer-3 weights); FP8 GEMV twins; the 8-head index and R4 rules against torch on GB10; NCCL four-rank ring
collectives; the LM head cuBLAS configuration against torch's `F.linear`. Not yet run: the whole-model G1–G3
comparison against the world-4 reference (needs a GPU host free of the service) and the TP2 regression G4 on the
merged tree.

## Issues found during bring-up (fixed)

1. The four colsplit4 indexes were derived before the Expert workspace was re-pinned (84,480 → 91,392 B/token);
   the plugin rejected the descriptors. Index field rewritten and every pack re-verified against the checkpoint.
2. A hard-linked stage on spark-bc70 changed inode ctime after binding ("stale Model Binding file identity");
   the rank-2 stage is now an independent copy.

## Next

- Whole-model reference gates (G1–G3) and G4.
- Decode budget at TP4 (per-step profile), the NCCL proxy wake-up (~1 % of collectives 0.5–0.7 ms), and a w-row
  LM head twin for cuBLAS option 75.
- DSpark (T-B), which needs memory on rank 0 (3.5 GB headroom against ~2.3 GB for the drafter).

Rollback: `tp4.sh CONF rollback` stops TP4 and starts the stopped TP2×PP2 containers and unit (kept unchanged).
