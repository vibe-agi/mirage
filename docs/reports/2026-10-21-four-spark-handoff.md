# Four-Spark Mirage handoff — 2026-10-21

Four DGX Sparks now run one DeepSeek V4.1 Flash 1017 model through the native Mirage TP2×PP2 path. The service is available. Single-request decode speed has **not** surpassed the previous two-host service. Work stopped at the user's request to commit a handoff; do not treat the broader goal as complete.

## Source and deployed versions

Branch: `perf/1017-production-optimization`. Use `git worktree list` to locate its existing worktree; leave the other checkout and its branch alone.

| Item | State |
| --- | --- |
| Latest committed implementation | `f63ec72`: permits pipeline fixed32K/100 in addition to fixed16K/75 |
| Running native executable | `0ec0975`: shared-expert split enabled on both TP pairs |
| Running frontend | `14affa3`: fixed16K/75 pipeline policy |
| Running transport | TP bootstrap and NCCL use RDMA; cross-stage boundary uses TCP |
| Running NCCL settings | Two channels, `NCCL_PROTO=^LL128`, `MIRAGE_V41_SHARED_SPLIT=1` |
| Running prefill policy | Fixed 16,384 tokens, duty 75%; one compute lane, four request/history slots |
| Context | Four logical histories of 1,048,576 positions; actual long-input testing reached 64,066 tokens |
| Expert loading | Capacity fits all 3,840 owned expert blocks per rank, but **`prewarm_blocks=0`**, so initial loads are on demand |
| Adaptive full preloading | Requested by user; investigated, **not implemented**; no partial implementation left in the worktree |
| 32K/100 candidate | Code, focused tests and ARM64 builds completed; **not deployed** |

Recent implementation commits are `fd8684a` (bounded agreement and shutdown ownership), `9a31a29` (NCCL settings), `0ec0975` (shared split), and `f63ec72` (32K/100 candidate). No model arithmetic, quantization, source weights, patch or default thinking was intentionally changed by these commits.

## Connection and topology

The user specifically requests **plain hostname SSH**, such as `ssh null@spark-c4e4`; these names resolve through Tailscale. Do not substitute LAN probes or force a different SSH HostName. HTTP remains at `http://100.64.0.9:18971`, model alias `deepseek-v4.1-flash`, using the user's existing authentication.

| Global rank | Host | Stage / TP rank | TP address | Boundary address |
| --- | --- | --- | --- | --- |
| 0 | spark-2a59 | 0 / 0, layers 0–19 | 10.10.12.11 | 10.10.14.11 |
| 1 | spark-33bb | 0 / 1, layers 0–19 | 10.10.12.21 | 10.10.23.21 |
| 2 | spark-c4e4 | 1 / 0, layers 20–39 | 10.10.34.41 | 10.10.14.41 |
| 3 | spark-bc70 | 1 / 1, layers 20–39 | 10.10.34.31 | 10.10.23.31 |

TP uses `rocep1s0f0`, GID 3 on the original pair and GID 5 on the new pair. TP base/control ports are 19510/19511 on the TP addresses; boundary port is 19511 on the separate boundary addresses. MTU is 9000. The earlier new-host 13 Gb/s transmit issue was resolved after reboot with the ring connected; no further network reconfiguration is needed for the current deployment. The high-speed ring is RoCE networking, not inter-host NVLink.

The two TP stages execute sequentially for one autoregressive token. Four-host capacity and reduced expert I/O do not automatically imply lower single-token latency. This implementation does not overlap independent requests across pipeline stages yet.

## Running service and recovery material

Remote base on every host: `/home/null/mirage-four-spark-20261021`.

- Current frozen runtime directory: `quick-pipeline-shared-20261021-v1` beneath that base. It contains `serve`, `runtime-manifest.json`, `launch.json`, the expected frontend projection, and a private peer key. The head additionally contains the frontend executable, `frontend.py`, `frontend-config.json` and `attach-pipeline`.
- Current containers: `mirage-quick-pipeline-shared-r0` through `r3`, one per corresponding host.
- Head user unit: `mirage-quick-pipeline-shared-20261021.service`.
- Current release identity: `d8bfb38df7818b0bc84238a8f15343a50bbf759a248451b54ac4a21c9621bd14`.
- Current target identity: `e457b53a870bba3be073c1685f36adcea963caf211f158c9cbdf9edf28f79390`.
- Rank activation/profile/target documents remain under `quick-pipeline-rdma-20261021-v1/rankN`; current containers mount the corresponding directory read-only.
- Packages and retained bindings remain under `subsets-c1a3e2d/stageS-tpR`. Do not recreate or rehash unchanged packages.

Read-only status commands:

```sh
ssh null@spark-2a59 'systemctl --user status mirage-quick-pipeline-shared-20261021.service --no-pager'
ssh null@spark-2a59 'journalctl --user -u mirage-quick-pipeline-shared-20261021.service -n 20 --no-pager'
curl --noproxy '*' http://100.64.0.9:18971/healthz
```

This is a working manual deployment, **not yet a persistent four-host recovery supervisor**. The user unit is transient and has `Restart=no`. Do not claim automatic reboot recovery. All four native processes must belong to the same launch configuration. A frontend-only restart after worker exit is insufficient.

If a restart is needed, stop the head unit and all four current containers, preserve their descriptors, start workers in rank order 3, 2, 1, then launch the frontend (its backend wrapper starts rank 0):

```sh
ssh null@spark-bc70 'docker start mirage-quick-pipeline-shared-r3'
ssh null@spark-c4e4 'docker start mirage-quick-pipeline-shared-r2'
ssh null@spark-33bb 'docker start mirage-quick-pipeline-shared-r1'
ssh null@spark-2a59 'systemd-run --user --unit=mirage-quick-pipeline-shared-20261021.service --property=Restart=no --property=TimeoutStopSec=15 /usr/bin/python3 -B /home/null/mirage-four-spark-20261021/quick-pipeline-shared-20261021-v1/frontend.py'
```

A failed transient unit may first need `systemctl --user reset-failed` for that exact unit. For a newly created candidate, generate a fresh operator nonce and corresponding release/expected-projection files, rather than mixing candidate artifacts. Never print key contents or full secret-bearing environments.

Retained stopped rollback options:

1. Previous two-host `mirage-socket-r0` / `mirage-socket-r1`. Head launch recipe is `/home/null/mirage-v41-1017-adoption-20261018/performance-20261020/frontend-existing.py adaptive32`; the original user unit was `mirage-1017-availability-adaptive32-20261020.service`. Exact container and frontend unit snapshots are in the first four-host `quick-pipeline-20261021-v1` directory. The original supervisor remains stopped; do not start it alongside a manual frontend.
2. First four-host TCP containers `mirage-quick-pipeline-r0..3` and head recipe `quick-pipeline-20261021-v1/frontend.py`.
3. Four-host RDMA without shared split, `mirage-quick-pipeline-rdma-r0..3`, head recipe `quick-pipeline-rdma-20261021-v1/frontend.py`.

Do not remove these or their model assets during handoff.

## Observed results and limits

| Test | Implementation | Observed result |
| --- | --- | --- |
| Text with default thinking | Four-host TCP, `fd8684a` | HTTP 200, exact `MIRAGE_FOUR_NODE_OK` |
| Tool call and tool-result continuation | Four-host TCP | Correct `add(17,25)` call and answer 42 |
| Same-session 1,961-token prompt | Four-host TCP | Repeat hit 1,960 tokens; 6.33 s → 1.62 s |
| Actual Claude CLI, AUTH_TOKEN mode | TP RDMA, `9a31a29` | Passed; CLI recognized 1,048,576 context; tool execution disabled for this canary |
| 18,066-token prompt, marker in middle | TP RDMA, `9a31a29` | Correct answer; 20.42 s total, 17.31 s prefill; cached repeat 2.13 s, 18,065 hits |
| 64,066-token prompt, marker in middle | TP RDMA, `9a31a29` | Correct answer; 55.17 s total; cached repeat 3.47 s, 64,065 hits |
| Number-list prompt, 138 generated tokens | TCP / TP RDMA | 8.69 / 16.08 warm decode tok/s; output and thinking identical |
| Original B+ tree benchmark, 55 cached prompt tokens and 128 generated thinking tokens | Old two-host / current `0ec0975` | 19.138 / about 17.9 tok/s; old 6.69 s versus current 7.21–7.25 s total; generated content identical |

The previous **16 tok/s and 19 tok/s were different prompts**. The restored B+ tree comparison still shows roughly a 6% four-host warm-decode regression; it has not been explained away. The original two-host measurement is historical, not a simultaneous fresh A/B. Current same-prompt token agreement is useful smoke evidence, not a full numerical accuracy evaluation.

RDMA writes were observed on the new pair (`rx_write_requests` increased from 82,967 to 153,277 during the two decode runs). The pipeline startup also checked actual TP QP identity and 848 bytes of registered bootstrap buffers per rank. Boundary remains TCP; this does not claim GPUDirect or full four-host NCCL.

After the RDMA long-input tests, health reported 7/7 completed requests, no backend failure, desync or sampling mismatch, and approximately 28.38 GB available on the head. Full 1M input execution, comprehensive numerical/logit comparison, sustained workload/failure recovery, and long-duration cache retention remain unqualified. The long-input tests above precede the shared-split deployment; do not relabel them as tests of a later executable.

## Builds and tests already completed

- `fd8684a`: seven focused ARM64 C++ tests passed, including production SessionLink deadlines and Spmd owner-thread lifecycle; native build and AOT checks passed.
- `9a31a29` and `0ec0975`: incremental RDMA-enabled native builds and AOT checks passed; deployed and exercised as described above.
- `f63ec72`: implementer ran 11 Python and four Rust policy tests; controller ran three ARM64 C++ tests (`pipeline_target`, session backend and cursor backend) and rebuilt the cursor harness. Native RDMA build/AOT passed; ARM64 Rust release build passed. No model payload verification was repeated for these code changes.
- `f63ec72` frontend binary is frozen on spark-bc70 at `/home/null/mirage-four-spark-20261021/quick-frontend-f63ec72/mirage-model-server`, SHA-256 `db7f55e1257c5cdfd308ab1d5a4055a0c5fbd99f24e3100f6f68225359e166b1`.
- The mutable native build cache is `/home/null/mirage-four-spark-20261021/native-build-workspace/output/native`. At handoff it contains `f63ec72`, RDMA enabled; freeze selected binaries before reusing this cache. Running services use their separate frozen copies.

No source implementation is left half-written. The unrelated untracked `docs/reports/2026-10-18-deepseek-v41-flash-1017-research.md` predates this work and must remain untouched.

## Next work, in user priority order

1. **Adaptive full loading.** The user's latest requirement is: if memory can hold all weights after system reserve, additional reserve, 4×1M histories and runtime buffers, preload all; otherwise retain bounded on-demand caching. Current pipeline profiles fit all 3,840 blocks but preload zero. Add a pipeline-specific adaptive derivation option while keeping existing on-demand profiles and legacy pair contracts loadable. Synchronize Python profile derivation and independent C++ target reconstruction. Wait for prewarming before publishing readiness and require the actual ready/resident count and read-failure counters to confirm success; `wait_prewarm()` alone does not prove success. Log a short completion/timing line to stderr.
2. **Deploy the prepared 32K/100 candidate with adaptive preloading in one change.** `f63ec72` supports exactly fixed(16384,75) and fixed(32768,100); cross-combinations/adaptive scheduling remain rejected. The two policies have identical activation and memory budgets before changing prewarm policy. Recompute four profile identities/file pins, target performance/target digests and the frontend expected projection; use the new frontend and set matching quantum/duty. Merely overriding environment variables on an old target is rejected.
3. **Measure cold startup, first request, warm decode and long prefill separately.** Use the preserved B+ tree test for comparison with 19 tok/s. Inspect per-stage computation, boundary transfers, consumer agreement and health RPC time. A larger cache mainly removes I/O misses; it does not remove PP serialization. Do not advertise four-host speedup until demonstrated.
4. Complete practical supervision/restart, large-context and numerical qualification incrementally. The user specifically wants a usable service first and dislikes repeated full asset scans or elaborate release tooling becoming a prerequisite to a real machine test.

Prewarm investigation already established from the implementation: retained-FD expert reads skip SHA-256 verification; I/O reads directly into existing Arena slots rather than allocating another weight copy. The asynchronous prewarm window is eight. 3,840 page indices add 30,720 bytes; the existing StoreLedger accounts for them, and its approximately 5.21 MiB total fits the existing 16 MiB expert-store metadata allowance. Relevant code is `runtime/src/expert_store.cpp`, `runtime/src/package_runtime.cpp`, `runtime/modules/model_runtime/model_package_loader.cpp`, pipeline profile derivation and `pipeline_target.cpp`. This is a code-based finding, not yet a full-preload hardware run.

## Local operational evidence

`reports/v41-1017-four-spark-20261020/` is ignored scratch in the existing worktree, not part of a fresh clone. It contains `quick-pipeline.py`, `quick-rdma.py`, `quick-shared.py`, `quick-api.py`, `quick-claude.py`, `quick-rust-build.py`, focused CPU/native build helpers, candidate JSONs and HTTP observations. The current launch material also exists on the hosts, so the status/start instructions above do not require these local helpers.

The original two-host request and result are in `reports/v41-1017-performance-20261020/adaptive32-v2/short-1/`. Its prompt is: `Explain in at least300 words how a B+ tree supports range queries, including page access, linked leaves and database tradeoffs.` Use `max_tokens=128`, `temperature=0`, `top_p=1`, streaming, and consistent conversation affinity so the warm run reuses 55 prompt tokens. Compare thinking/token output, not just final-answer text (the 128-token limit ends inside thinking).

The detailed implementation plan remains `docs/superpowers/plans/2026-10-20-v41-four-spark-pipeline.md`. Its original sequence is historical: the user explicitly authorized a manual real deployment before completion of its formal release/operator stages. Start from the deployed state above instead of rerunning tasks 1–9 or unchanged model checks.
