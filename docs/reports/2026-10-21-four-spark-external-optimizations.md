# Four-Spark DeepSeek-V4.1: what other stacks do, and what Mirage should adopt (2026-10-21)

Goal: faster single-conversation decode for the user's daily coding and automation work through the Claude CLI.
Today's Mirage is the four-Spark TP2×PP2 service (`adaptive32k-20261021-v1`, native `4b70b98`). On the B+ tree
benchmark it decodes 17.5–17.7 tok/s warm, a 57 ms step per token. The previous two-Spark TP2 decoded 19.1.

## Sources read

| Source | Model / stack | Reported single stream |
| --- | --- | --- |
| [MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-DGX-Sparks) (`64b02de`), TP4 line from [knapcio/…-TP4](https://github.com/knapcio/DeepSeek-V4.1-Flash-4x-DGX-Spark-TP4) | **Same checkpoint and revision** (`1bae0e10…`): SGLang + b12x + RoCEnante + DSpark k=5 | prose 87.7, code 124.8 tok/s (switched fabric). Over 45 varied prompts: 58–61 prose, 94–99 structured. Step 31–34 ms (prose), 37–39 ms (code) |
| Same repo, `docs/switchless-ring.md` and `tp4-switchless-ring-results.md` | Same stack on a **switchless 4-node ring** (our cabling) | NCCL collectives: prose 60.5, code 107.5. RoCEnante over hardware-forwarded opposite-node paths: prose 80.9, code 120.5 |
| [alexellis/glm-5.3-flash-4x-dgx-spark-switchless](https://github.com/alexellis/glm-5.3-flash-4x-dgx-spark-switchless) | GLM-5.3-Flash NVFP4, vLLM TP4 + DFlash2, patched NCCL ([switchless-nccl](https://github.com/alexellis/switchless-nccl) 2.30.7) | code 75.2, prose 29.8. Matched TP2→TP4: code ×1.77, prose ×1.34 |
| [NVIDIA forum, V4-Flash 4× Spark TP4](https://forums.developer.nvidia.com/t/deepseek-v4-flash-official-fp8-running-across-2x-dgx-spark-tp-2-mtp-200k-ctx-recipe-numbers/370309/174) | vLLM + b12x MoE, MTP-2 | ~70 |
| [LMSYS DSpark in SGLang](https://www.lmsys.org/blog/2026-07-06-dspark-sglang) | DSpark: semi-autoregressive block drafter + confidence-scheduled verify | 5–6 token verify windows at bs 1 |

Every published four-Spark result above 50 tok/s uses **TP4 plus model-native speculation**. None uses pipeline
stages for a single stream.

## Why our layout tops out low

Per token, the model reads about 9.7 GB of dense weights (attention, shared experts, head) plus about 4.5 GB of routed
experts, from the deployed packages. In TP2×PP2 only two GPUs read at any moment. The floor is therefore about
28 ms/token at 273 GB/s, about 35 tok/s at perfect bandwidth. The two-host profile was already near bandwidth on dense
and experts (memory budget note: dense ~21 ms, owners ~11.7 ms). Tuning the current layout is worth perhaps 25 tok/s,
not 50.

The reference stacks get there with two multipliers:

1. **TP4 (four GPUs per token).** Per-rank bytes per token roughly halve. Their TP4 step verifies 6 rows in 31–34 ms;
   our single-row step takes 57 ms.
2. **DSpark speculation.** One step verifies up to 1 + 5 tokens. Their measured acceptance is ~2.0–2.3 tokens/step on
   prose and ~3.7–3.9 on code. Code is the user's workload.

## Techniques and their measured value (knapcio history, same model)

| Technique | Measured effect | Applies to Mirage? |
| --- | --- | --- |
| DSpark k=5 + confidence cap (`conf:0.1`): verify only drafts whose running survival ≥ 0.1; dead rows reuse the anchor row's experts (no extra expert reads) | prose +5 % over uncapped; core of 87.7 / 124.8 | **Yes, top priority.** Our design `docs/plans/deepseek-v41-speculative-decode.md` already defines output-invariant verify spans and rollback. It assumed prompt lookup because the old checkpoint had no MTP. 1017 ships DSpark (`num_nextn_predict_layers=3`, `dspark_block_size=5`, target layers 37/38/39, 128 draft experts top-3, Markov rank 256). Our source contract already inventories its 2,401 tensors |
| EP1: every expert tensor-sharded (576-wide slice per rank at TP4) instead of whole experts per rank | MoE all-reduce 5.9 → ~2.6 ms/step; no expert-group straggler | **Yes, with TP4.** Our 192/192 whole-expert ownership has the same max-of-6 straggler (memory note: NCCL imbalance ~5.7 ms) |
| One-shot RDMA all-reduce/all-gather (RoCEnante) on both rails, ≤ 2 MiB | 600 → 400 µs per step for gathers; ring + mesh decode step −5.2 % vs NCCL | Later: our RDMA peer code is a base. First use patched NCCL |
| Switchless ring: patched NCCL skips tree/PAT setup (`NCCL_SWITCHLESS_RING_ONLY=1`); ~56 µs per decode all-reduce, ~90 per step | Required for any 4-rank NCCL on our ring | **Yes, prerequisite for TP4.** Qualify on our cables first |
| Hardware-forwarded opposite-node RDMA paths (sparkring `cx7_hairpin_diagonal`, tc flower + hairpin queues) | ~10 µs at 61 KB to the opposite node vs 8.5 µs direct | Optional, research-only upstream. Their "TX collapse" pitfall matches the 13 Gb/s TX issue in our handoff |
| fp8 twins of bf16 weights (`wo_a`, draft LM head), kept only when exact | `wo_a` 3.43 → 2.20 ms; draft head 1.4 → 0.7 ms | Check our `wo_a` path; exactness rule fits our numerics target |
| Column-split replicated linears (`wqkv_a`, `engram.wkv`) + all-gather, enabled only when bit-identical | step −1.4 ms | We already split the shared expert; extend the same check |
| L2 prefetch of next weights during collectives | −1 ms/step | Later |
| Engram row prefetch on a side stream | −2.2 ms/step | Check our Engram row service for exposed waits |
| NCCL buffer trimming (`NCCL_BUFFSIZE` 1 MiB, LL128 off, ≤ 8 channels) | 4.7 → 0.14 GiB pinned per node | We already run 2 channels, `^LL128` |
| Deterministic MoE reduction (fixed-order sum, no atomics) | greedy text identical run to run | Mirage is already deterministic |

Not adopted by them, noted for us:
- The NVFP4 checkpoint saved no bandwidth on GB10.
- Expert-sharing routing changes outputs.
- Split-K MXFP8 lost to b12x, which already reads at ~200 GB/s.

## Numerics

Our target stays faithful to the official arithmetic with deterministic output.
- **DSpark under our design.** Every emitted token is a target token and verify rows are row-identical to one-row
  decode, so speculation never changes an output byte. This is stricter than the reference, which is exact in
  distribution but not bit-identical across row counts.
- **TP4.** It changes the reduction tree relative to TP2, as TP2 did relative to the official single-device order.
  Gate it with the existing official-reference and agreement checks.

## Plan

**A. DSpark on the current TP2×PP2 service (stage 1 owns the drafter).**
- Placement: target layers 37–39 and the LM head are already on stage 1, so drafting needs no new boundary traffic.
- Memory: about 7.2 GB of draft experts, ~3.6 GB per stage-1 rank against ~19 GB Rule H headroom.
- Steps:
  1. Official-reference drafter forward on CPU/GPU from `inference/model.py` (blocks, 128-window attention, top-3 of
     128 experts, Markov head, confidence head), with a numerics gate.
  2. Package `scope=dspark` tensors for stage-1 ranks; extend profiles and Rule H.
  3. Native drafter kernels, reusing the target attention, MoE and FP8 kernels at draft shapes.
  4. Verify span w = 1 + k through the prefill-driver span path with per-row identity. Confidence cap; dead rows reuse
     anchor experts; rollback journal.
  5. Pipeline VERIFY operation, multi-token streaming in the frontend, Claude CLI tool-call tests.
- Expected: code ~2–2.5× (≈ 35–45 tok/s), prose ~1.4×.

**B. TP4 with EP1, replacing PP2.**
1. Fabric qualification: build switchless NCCL from source for sm_121 and measure 4-rank all-reduce latency at
   40–60 KB on our ring, both rails.
2. Four-way packages: 16 heads and 2 o_groups per rank, vocab/4 head, 576-wide expert slices, column-split replicated
   linears.
3. Kernels for the new shapes; numerics and agreement gates.
4. Serving on one TP group of four; drafter TP-sharded.
- Expected: the reference's envelope, 60–90 prose and 100–125 code tok/s with DSpark.

**C. Small items, any time:** per-stage decode timing (opt-in `MIRAGE_V41_PIPELINE_TIMING`), `wo_a` fp8 twin check,
Engram wait check, L2 prefetch.

Order: A first. Its drafter, verify and rollback work carries over to TP4 unchanged, and it pays most on code. Run B1
early because it decides B's feasibility on our cables.

## Alternative for immediate use

The reference SGLang stack runs this exact checkpoint revision on four Sparks. Deploying it beside Mirage would give
60–120 tok/s within hours. It needs the original 476 GiB checkpoint on each node, its images and NVMe Engram shards.
Its numerics are not Mirage's: lossless in distribution, not bit-identical.
