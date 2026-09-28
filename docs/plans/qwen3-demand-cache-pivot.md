# Bounded parity audit, then demand-loaded Expert cache

2026-09-12/13, per latest user direction. Preserve the qualified compact native
control (51.7957tok/s vs normal-vLLM53.3542) and all numerical gates. Do not
keep chasing the last2.9% by blind parameter search.

## Ordered stop rule

1. One matched Nsight/CUDA-profiler capture per engine: same official Qwen
   revision,1024 input IDs,16 output IDs, one complete unprofiled warmup,
   capture only the second request after native reset/drain. Same Nsight
   version, node-level CUDA Graph tracing, no sampling. Keep normal-vLLM
   Graph/Inductor/fusions. Reject missing profiler ranges or warning-only
   start/stop failure. Profiling is not a throughput score.
2. Check the actual15 decode model steps and fixed IDs. Only act on a clear,
   material and bounded cause. Otherwise explicitly pause strict parity—not
   mark it achieved—and proceed to the capacity experiment below.

## Exact demand loading (authorized next step)

Resident Core remains fully resident; only the Expert Arena is bounded. The
real Target Router requests every required Expert. Missing Experts are read
from the existing CUDA-ready Package, executed and released with the current
Lease rules. No skipped Expert, quantization change, prediction or new engine.

Start with the same complete Qwen Package, not a new730GB build or a different
model. Compare capacities6144(full-capacity demand baseline),3072 and1536,
initially with no Expert prewarm. Use direct I/O so a warm OS page cache is
not silently counted as NVMe demand-loading performance. Exact settings and
available native counters must be confirmed before running.

All three cache tests use the same partial-compatible execution path: no
complete-domain permanent Window, no full-pool device-copy optimization and
no whole-model resident Decode Graph. Otherwise a slowdown would conflate
capacity with different execution paths. Retain the51.8tok/s all-resident
Graph result as a separate upper control, not the same-path cache baseline.

## Frozen experimental CLI seam

Main owns native_main.cpp/public headers/CMake and GPU scheduling. The
composition may add `residency="full"|"demand"` (default full) and
`profile_warm_replay=false|true` (default false). Demand mode must reject
resident-Window/whole-Arena-copy/Graph combinations rather than silently
fall back. It reports actual cache/I/O state, not an unconditional zero-I/O
success marker. Profile mode requires a real second request with matched
1024/16 workload. Generic Runtime and Plugin ABI remain v1 and unchanged.

## Acceptance / todos

- [x] Same-tool/warmup profile pair and bounded major-stage/ID validation.
  Fifteen LM-head cycles each contain48 W13/W2/QKV/O and one LM-head;
  collection warnings remain disclosed, not a claim of lossless tracing.
- [x] Strict parity subtask explicitly paused; no new tile/fusion sweep.
- [x] Ten Offline fixtures and11 native CLI rejects, including profile EOS.
- [x] Fresh machine-local Activations, preserving old Package/Binding.
  `demand-activations-2`: slots6144/3072/1536, prewarm0; unchanged direct-pread,
  demand_slots8, queue_depth6144 and retained-FD fault integrity.
- [x] Cold demand-loaded Prefill plus16 generated tokens/reset: fixed output IDs,
  exact demand completion, no stale Lease, no OOM or leaked resources.
- [x] Both genuinely partial caches produce real Expert Fault/read
  evidence; record prefill and decode separately. Do not call a cache ratio
  a complete physical UMA saving or extrapolate Qwen speed to753B.
- [x] Both bounded runs pass; extend one prompt to256 outputs and a second
  cache capacity. Report cache/I/O/throughput effects against same-path full
  capacity, not against the optimized full-resident Graph alone.
- [x] Half-cache C1024/16/reset complete-model CUDA memcheck:0 errors/0 leaks;
  real I/O, fixed IDs and final lease/resource retirement verified separately.
- [x] Three interleaved capacity groups complete: same-path reset Decode
  medians42.3607/37.2080/19.0831tok/s for6144/3072/1536slots. All9processes
  preserve256 reference output IDs twice and pass bounded resource/I/O gates.
  See[results and evidence](../../reports/qwen3-fully-resident-control/demand-cache.md).
  This is a fixed-Prompt cache experiment, not a GLM benchmark or full-UMA gate.

No commit/push, source checkpoint reads online, runtime repack/JIT, Python/
Torch/vLLM online dependency, or730GB-scale rebuild. The legacy GLM/N-node
Goal remains paused; tool status is not falsely completed or rewritten.
