# First real NVFP4 plus overlay deployment

Date: 2026-10-09 UTC. Status: exploratory functional success; performance and long-context qualification remain incomplete.

This report preserves the first deployment snapshot. The later [performance report](2026-10-09-v41-nvfp4-performance.md) records subsequent optimizations and the current diagnostic generation.

The two Sparks have generated real answers with `nvidia/DeepSeek-V4.1-Flash-NVFP4` plus the drowzeys overlay. Native readiness and HTTP health both report four independent history slots, each with 1,048,576 positions. Four simultaneous requests occupied four different slots and completed. A tool call, supplied tool result and final answer also completed.

## Running endpoint

The diagnostic service is now listening on `0.0.0.0:18971`, accessible as `http://spark-2a59:18971`. Generation: `2741dc070105405b39967e84570aec95dad5fca1084646a7f1da443e3e85e0ef`. Both independent owner intents and the controller have `qualification_deadline=null`; the old 15-minute expiry no longer applies. Requests remain bounded at 3600s, and ownership leases, memory/thermal checks and cancellation remain active. This is continuous diagnostic serving, not a qualified release or a verified reboot-persistent deployment.

An actual control-machine HTTP request returned `READY`; a request without credentials returned 401. External health confirmed N4, active4 and 1M capacity. Keep the existing authentication/model settings and use:

```bash
export ANTHROPIC_BASE_URL=http://spark-2a59:18971
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576
export CLAUDE_CODE_GATEWAY_HINT_HEADERS=1
export API_TIMEOUT_MS=3600000
```

The raw HTTP and tool workflows below have been tested; this report does not claim that the six full Claude Code sessions have passed on this build.

## What ran

- Source model revision: `3431dde3247c13b5957f682b1e3c6fcae2566079`.
- Overlay: `drowzeys/DeepSeek-V4.1-Flash-Abliterated-Cybersecurity-Unleashed`, revision `87bb9850e6f49fd20ad9c8516b7817215cbbf5fc`; patch SHA256 `5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`.
- Native build: retained independently built `540dfce` artifacts plus the narrow Engram fix `a9c37bf`. The two incremental serve builds took 11.71 s and 11.13 s. Their complete ELF hashes differ; byte-identical builds are not claimed.
- Four resident banks, active limit 4, one physical execution lane. Joint decode, speculation, lookahead and prefill overlap disabled; prefill quantum 4096 and duty 50%.
- Additional host reserve 8 GiB after real memory-pressure failure. Cached expert slots: Head 3902, Worker 4006; streaming slots 192 per host. N4 and per-history 1M capacity remain unchanged.
- Diagnostic native identity: `38e31694c10315231354968e1774c6b5d22ab2d71e1068addc20c9d22c2e9651`. This explicitly records an incremental unqualified rebuild and does not inherit the base release's qualification.

## Real requests

The first successful generation was `9cb1e00902164605c5f732071d401fed057cc4889d6c842eb48eacb258cc3805` on experimental port 18977. Native Head activation took 23.14 s, followed by 1.40 s model warm-up. Eight HTTP requests returned normal API responses: the initial request hit its 16-token cap during thinking; the other seven responses comprise the complete-answer and tool workflows below.

| Request | Observed result | Client elapsed |
| --- | --- | ---: |
| First thinking-enabled prompt, 33 input tokens |16 generated tokens, cap reached before final text |6.914s server total |
| `2 + 2`, thinking disabled |`4`, end_turn |1.83s |
| Four simultaneous: Python list comprehension |Complete accurate sentence,31 output tokens |20.71s |
| Four simultaneous: requested JSON |Exact JSON object,11 output tokens |17.33s |
| Four simultaneous: Python addition function |Correct function in a code block,16 output tokens |9.15s |
| Four simultaneous: Chinese TCP explanation |Complete relevant sentence,20 output tokens |19.43s |
| Tool turn1 |`add` with integers 17 and 25, tool_use stop |12.96s |
| Tool turn2, after result42 |`The sum of 17 and 25 is 42.`, end_turn |6.47s |

The four synchronized requests used native/frontend slots 2,1,0,3 and completed within 20.71 s of the common start. They produced 78 output tokens in total. This proves short-request concurrency; it does not establish scaling efficiency or an optimal concurrency setting.

The first isolated 16-token sample reported 4.81 decode tok/s; the one-token arithmetic sample reported 4.69. Concurrent per-request decoder wall-time rates were 1.78–2.29 tok/s and include competition with other requests. Concurrent prefill/first-token intervals also include scheduling waits.

A subsequent isolated sample on the public endpoint generated exactly 128 tokens after model warm-up and two short requests. The server reported 22 input tokens, 2165ms prefill, **6.10 decode tok/s**, and 23.144s total; control-machine wall time was 24.113s. This is one exploratory sample, not a matched baseline comparison or statistical speedup claim. The response was deliberately capped at 128 tokens. Current performance still needs substantial optimization.

## Actual failures and fixes

1. The first attempt reached NCCL communication but a 4 s mapped-library status inspection timed out. The task-local diagnostic controller now renews ownership leases independently and allows 20 s for that inspection. This adjustment still needs integration into the public controller.
2. The next attempt exposed `Engram table descriptor differs`: the native reader still required the legacy source-layout hash. `a9c37bf` selects the pinned NVFP4 normalized source layout through the validated target, preserving the exact legacy check.
3. After that fix, Head activated successfully, but Worker MemAvailable fell to 7,224,811,520 bytes. Head's NVML read also stalled. Independent guards stopped both ranks. `0b5d012` adds explicit extra host reserve before sizing the expert cache. With 8 GiB extra reserve, complete answers and four-request concurrency worked without relaxing the existing memory or thermal thresholds.
4. The successful first run was still subject to the old 900 s qualification timer. `0de92a4` adds explicit unqualified diagnostic serving with no whole-run expiry and bounded requests up to 3600 s. Candidate qualification deadlines remain unchanged. Both owners subsequently confirmed the old run stopped and its original native/frontend processes were absent; the controller's aggregate stop snapshot was stale and is retained as a follow-up lifecycle issue.

All three production changes received independent scoped review. Focused checks covered the source-layout identity, reserve/default-profile behavior, and diagnostic/candidate lifetime separation. Incomplete Task8 CUDA/calibration work was preserved and excluded from deployment.

## Stability and evidence limits

During the successful functional run, sampled Head/Worker temperatures were 51/58°C, SM clocks 2405 MHz on both, and hardware thermal-throttle counters 0. A separate Worker sample showed 12,543,434,752 bytes available. These are samples, not recorded temperature maxima or a long-duration stability certification. The earlier three failed starts remain part of the evidence.

Full 1M input, eight resident GPU banks, long soak, same-target numerical goldens, clipping calibration, six real Claude Code sessions and matched baseline performance are not qualified by this report. Four 1M banks were admitted and allocated, but histories were short. The endpoint is an explicitly unqualified diagnostic deployment; main/feature cleanup and public clean-checkout reproduction remain outstanding.

Host evidence is under `/home/null/mirage-nvfp4-20261008/first-model-smoke-*` and `first-model-engram-fix-rank{0,1}`. Controller copies, raw responses, frontend logs, manifests, actual build receipts and per-file SHA256 retrieval inventories are retained under the plan workspace `first-model-smoke-evidence/`. Secrets were excluded from collection.

## Next measured work

Keep the working service available. First measure whole-model single-request decode and prefill costs, including expert misses and TP communication. The previously measured slow single-row NVFP4 kernel is a leading hypothesis, not yet a complete explanation of model latency. Optimize the largest measured contributor, verify short real requests, then compare small concurrency settings. Continue qualification and deployment reproducibility after these working-path improvements instead of making them a prerequisite to the next model run.
