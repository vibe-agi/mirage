# Autoresearch loop: TP4 decode of the official DeepSeek-V4.1-Flash-1017 (2026-10-22)

Karpathy-style autoresearch (vibe-agi/autoresearch-creator rendering) applied to the four-Spark TP4
deployment of the official 1017 checkpoint. One mutation per experiment, one commit on `tp4/integration`,
one measurement with `runtime/experiments/deepseek_v41/tp4/autoresearch/harness.py` (3 prompts x 3 runs,
greedy 128 tokens; guards: byte-identical outputs against the baseline reference, tool call, 18K needle,
rank-0 MemAvailable >= 16 GiB, cancel-then-continue, kernel gates for code changes). Keep if the median
decode rate improves by >= 1 %. Logs: `autoresearch/results.tsv`, `autoresearch/knowledge.md`
(both gitignored, on the integration worktree), pillars in `autoresearch/pillars.json`.

## Result

| | decode tok/s | ms/token |
|---|---|---|
| baseline (TP4, 2026-10-22 morning) | 25.02 | 40.0 |
| after exp17 (live) | **32.99** | **30.3** |

+31.9 % decode speed, same arithmetic (every emitted token identical to the baseline reference on every
experiment that was kept), 18K-prompt TTFT unchanged (9.4-9.5 s), tool calls and cancel/continue intact.

## Experiments

| exp | mutation | tok/s | verdict |
|---|---|---|---|
| 1 | host: cpuidle states 2-3 off | 27.68 | keep (+10.6 %) |
| 2 | host: GPU clock lock | 27.89 | discard (+0.8 %, no effect on the sustained clock) |
| 3 | NCCL channels 4 -> 2 | 28.53 | keep (+3.1 %) |
| 4 | NCCL 1 channel | 27.83 | discard |
| 5 | NCCL_PROTO=LL forced | 27.49 | discard |
| 6 | profile (`MIRAGE_RUNTIME_STEP_TIMING=2`) | - | 40 host route drains per step, LM head at the bandwidth floor |
| 7 | device-routed Expert Windows (colsplit4 Plugin `resident` extension, `OwnerStore::prepare_windows`, demand_slots 41) | 29.01 | keep (+1.7 %) |
| 8 | Memory Rule H4 health observation every 16th token (was a `/proc/meminfo` read + star round trip per token) | 30.16 | keep (+4.0 %) |
| 9 | whole Window as a CUDA graph incl. NCCL | 16.69 | discard (-45 %: NCCL inside replayed graphs) |
| 10 | kernel-only Window graphs | 30.06 | discard (noise) |
| 11 | profile: per-kernel Window trace | - | FP4/FP8 GEMV twins at ~70 % of bandwidth in service, gathers ~0.06 ms/layer |
| 12 | host: ring NIC IRQs pinned, container cpuset, coalescing off | 29.22 | discard (-3 %), reverted |
| 13 | microbench: ring prefetch of the twins | - | twins already at ~227 GB/s DRAM-resident; prefetch < 1 % |
| 14 | profile: cursor + replica traces | - | frontend turnaround 1.5 ms/token is the whole rank-0 gap |
| 15 | engine run-ahead (`SessionEngine::run_ahead`) | 32.09 | keep (+6.4 %); incident: cancel after a committed step changed the frontend's snapshot -> fixed (uncommitted until consumed), `cancel_continue` guard added |
| 16 | 1 kHz keepalive pings on the ring | 31.26 | discard (hop latency is real) |
| 17 | route resolved in-kernel (no prepare launch), fused SwiGLU, ring prefetch 4,3 | 32.99 | keep (+4.8 %, 5 runs) |

## What the profile says now (per token, rank 0)

- run(1) ~ 30 ms: ~26.5 ms of weight reads at ~232 GB/s (Resident 4.97 GB + 6 colsplit4 Experts/layer +
  Engram wkv), ~2 ms of NCCL latency (~160 collectives), 0.3-0.5 ms waiting at the first collective for
  the followers' token command (TCP hop on the ring, rank 2 through the forwarding host), launch gaps.
- Between steps: 0.14 ms (the frontend's 1.5 ms turnaround is overlapped by run-ahead).
- Largest single item left: the FP32 LM head quarter (662 MB, 2.7 ms) - exact only through cuBLAS's
  option-75 order; a BF16-storage twin needs that order (plan §3.2 follow-up).

## Open levers (each <= 2 % except the last two)

follower run-ahead (followers already hold the identical greedy/drawn token; needs a one-step undo on a
non-run command), Engram row fill off the critical path (helper thread), an RDMA-write all-gather for the
8-16 KB ring collectives (~2 ms pool), the LM head order twin (2.7 ms).

## Deployment state

Serve of commit `e5c5488` lineage live as generation `tp4-20261022-v1`; stages re-bound with
`demand_slots` 41; pre-exp7 snapshots (serve, target, activation, profile) in
`/home/null/mirage-tp4/snapshots/pre-exp7/` on every host. Runtime switches (rank env):
`MIRAGE_V41_RUN_AHEAD=0`, `MIRAGE_V41_TP4_WINDOWS=0`, `MIRAGE_V41_WINDOW_GRAPH=kernels|all`,
`MIRAGE_V41_ROUTED_PREFETCH=<up>,<down>`. Profiling toggles: `touch /dev/shm/mirage-step-trace` /
`mirage-window-trace` inside a rank container. Tooling: `redeploy.sh build|gates|tests|snapshot|release`,
`mirage_deepseek_v41_colsplit4_bench` (DRAM-resident microbench of the routed layer).
