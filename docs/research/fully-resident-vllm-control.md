# Fully resident Mirage / vLLM control models

2026-09-11; metadata-only primary-source research. No weights downloaded,
deployment switched, or Plan/Goal changed. This proposes a diagnostic control,
not a replacement for the official GLM-5.3 Target.

## Recommendation

**Start with official `Qwen/Qwen3-30B-A3B-FP8`, on one Spark.** Keep official
`zai-org/GLM-4.7-Flash` BF16 as the alternative if the local adaptation review
favors its MLA family. Do not use a partial 320B checkpoint or compare one
engine's FP8 weights against another engine's BF16/NVFP4/EXL3 weights.

| Candidate | Pinned revision | Relevant facts | Weight storage |
|---|---|---|---|
| Qwen3-30B-A3B-FP8 — first choice | `d206ba732169f29bb77fbf80fc2c4b81d4d30782` | 30.5B total / 3.3B active; 48 layers, 128 Experts/layer, Top-8; ordinary GQA, 32 Q / 4 KV heads, head dimension 128 | Index reports 32,444,792,832 bytes = 30.217 GiB, seven shards |
| GLM-4.7-Flash — BF16 alternative | `7dd20894a642a0aa287e9827cb1a1f7f91386b67` | 30B-A3B class; 47 main layers, 64 routed Experts, Top-4, one shared Expert; MLA, plus one MTP layer | 48 safetensors files total 62,444,175,504 bytes = approximately 58.16 GiB |

Sources: Qwen [official card](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8),
[pinned config](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json),
[pinned index](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/model.safetensors.index.json);
GLM [official card](https://huggingface.co/zai-org/GLM-4.7-Flash),
[pinned config](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/7dd20894a642a0aa287e9827cb1a1f7f91386b67/config.json),
[official shard metadata](https://huggingface.co/api/models/zai-org/GLM-4.7-Flash?blobs=true)
(returned the pinned revision above).

Important precision/size details:

- Qwen's official quantization is dynamic E4M3 FP8, 128x128 weight blocks.
  Its config explicitly excludes selected modules from conversion; FP8 does
  **not** mean every tensor is eight-bit. Preserve the same checkpoint,
  excluded-module handling and loader casts on both engines. The config declares
  BF16 compute dtype; confirm the actually selected GB10 kernel path, not just
  the model-name suffix. [Official config](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json)
- GLM's index `metadata.total_size=31,221,488,576` is **not a reliable byte
  budget**: it equals the reported parameter count. Official metadata lists
  31,221,485,568 BF16 elements plus 3,008 F32 elements, approximately 62.443 GB
  of tensor data, consistent with the shard-file sum. Do not mistake it for a
  31 GB checkpoint. [Index](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/7dd20894a642a0aa287e9827cb1a1f7f91386b67/model.safetensors.index.json),
  [dtype counts and file sizes](https://huggingface.co/api/models/zai-org/GLM-4.7-Flash?blobs=true)

vLLM lists both native model architectures. This establishes framework support,
not successful operation of a particular pinned vLLM build/kernel on `sm_121`.
Qwen's non-MLA/GQA graph is the simpler independent control **architecturally**;
the amount of Mirage code reuse remains a separate question.
[vLLM supported models](https://docs.vllm.ai/en/latest/models/supported_models/)

## Conservative single-node envelope

Proposed admission budgets, **not measured consumption**; batch/concurrency 1,
maximum total sequence 8,192, BF16 KV. All figures are binary GiB.

| Candidate | All resident weights + layout allowance | KV allowance | Engine / activation / workspace / graph allowance | Spare allowance | Total |
|---|---:|---:|---:|---:|---:|
| Qwen FP8 | 36 | 4 | 16 | 12 | 68 |
| GLM BF16 | 64 | 8 | 12 | 8 | 92 |

Config-derived estimates explain the KV headroom: Qwen uses
`48 * 2 * 4 * 128 * 2 = 98,304` bytes/token, or 0.75 GiB at 8K / 3 GiB at 32K.
For GLM, compressed MLA would use `47 * (512+64) * 2` bytes/token (0.413 GiB at
8K); a fully expanded 20-head K/V representation would need about 7.344 GiB.
Do not assume compression until actual cache layout is checked. These are
dimension-based estimates before allocation padding/metadata, not profiler
results. [Qwen dimensions](https://huggingface.co/Qwen/Qwen3-30B-A3B-FP8/blob/d206ba732169f29bb77fbf80fc2c4b81d4d30782/config.json),
[GLM dimensions](https://huggingface.co/zai-org/GLM-4.7-Flash/blob/7dd20894a642a0aa287e9827cb1a1f7f91386b67/config.json)

Actual load peak, duplicate/staging weights, final operand padding, allocator
reservation, CUDA graphs and driver/host allocations still require measurement.
Reject a configuration that exceeds the existing 96 GiB gate; do not silently
enable offload. On unified memory, count aliased host/device storage once but
do not omit independent copies. vLLM documents an explicit KV-byte budget;
use a bounded pool instead of allowing its memory-utilization default to consume
the remaining device memory. Verify resolved KV dtype and disable all weight/KV
offload. [vLLM cache/offload arguments](https://docs.vllm.ai/en/latest/configuration/engine_args/#cacheconfig)

## Minimal fair comparison

1. **Single node first:** same physical Spark, official checkpoint revision,
   precision/casts, BF16 KV, TP=1, EP=1, batch=1, one request. MTP/speculative
   decoding, external KV caching and prefix reuse are off on both. Fix exact
   token IDs, thinking/template treatment, EOS policy and output count; first
   use a 1K-token prompt plus 256 decode steps inside the 8K bound.
2. Load **all** required Resident and routed weights before timing, not just
   the Experts touched by warmup. Require zero timed Expert Faults/evictions and
   weight-file reads, no KV preemption/offload, and resource retirement. Fully
   resident removes capacity/NVMe pressure, **not DRAM bandwidth or cache traffic**.
3. Establish numerical/Router/greedy agreement before measuring. Use identical
   token histories; if outputs diverge, fix/characterize that before treating
   different Expert workloads as an engine comparison. Warm compilation and
   graph capture first; time prefill, per-token decode and startup separately.
   Keep normal optimized runs and optional matched eager diagnostics distinct;
   do not throttle only vLLM to make the result look favorable.
4. Then add two nodes only with explicit matching TP/EP/DP, attention placement,
   Expert placement, KV layout and batch. `TP=2` is not equivalent to Mirage's
   Head-resident/owner-local Expert split. vLLM's EP guide distinguishes sharded
   Experts from attention that is replicated at TP=1 or tensor-sharded at TP>1.
   If strategies differ, label it a system-design comparison, not an isolated
   engine/kernel gap. [vLLM EP layer behavior](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/#layer-behavior-with-ep-enabled)

## Mirage readiness

Neither model is drop-in today. The current
[compiler registry](../../src/mirage/compiler.py) registers the GLM5Next fixture
and GLM MoE-DSA adapters; the former lacks a complete Model Plan compiler, while
[GLM MoE-DSA admission](../../src/mirage/adapters/glm_moe_dsa.py) requires its own
architecture/model type. Current [native shape gates](../../src/mirage/adapters/glm_moe_dsa_plan.py)
also constrain dimensions such as hidden=6144. A new family Adapter and required
Plugin shape/attention support are needed; Generic Runtime must not gain model
branches. Main's local compatibility review determines which work is reusable.
