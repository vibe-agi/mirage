# V4.1 NVFP4 quality-preserving levers (borrowed from EXL3 Spark recipe)

Status: design. Target service: `nvidia/DeepSeek-V4.1-Flash-NVFP4` + drowzeys
`wo_b` overlay on two DGX Sparks (`spark-2a59` rank 0, `spark-33bb` rank 1),
current kernel `deepseek_v41.nvfp4_routed_expert.colsplit2.v1`.

External reference (not a dependency):
[sudoingX/dgx-spark-deepseek-v41](https://github.com/sudoingX/dgx-spark-deepseek-v41)
(EXL3 ~2.7 bpw + vLLM + DSpark; headline ~103 tok/s with speculation on,
~44.6 tok/s with speculation off).

## Goal

Raise useful decode and prefill throughput on the deployed Mirage NVFP4 +
overlay stack **without lowering model effect or numerical fidelity**.

Success is measured on the live product identity (NVIDIA NVFP4 base + pinned
overlay SHA), not on EXL3 or a different checkpoint.

## Non-goals

- Re-encoding experts or dense weights into EXL3 / lower bpw.
- Quantizing the LM head or attention beyond what the NVIDIA package already
  ships.
- Changing Expert Block bytes, reduction order, or activation scales without a
  bit-identical (or explicitly waived) gate.
- Matching the article's 103 tok/s headline as a KPI (different weight stack and
  DSpark multiply).

## Quality contract (hard)

Every candidate change must pass **one** of these admission classes before it
may ship to the generation that serves `:18971`:

1. **Bit-exact class (default).** Same binary generation A/B against the frozen
   baseline on both ranks: identical generated token hash, proof hash, and
   (where the existing harness records them) session-state digests for the
   fixed `--generate` and HTTP smoke prompts already used in
   `docs/reports/2026-10-11-v41-performance-headroom.md`.
2. **Frozen quality class (only if bit-exact is impossible).** Requires an
   explicit written waiver in the task report: held-out Claude Code scenarios
   (existing six) must not regress task assertions; greedy token streams on a
   pinned prompt panel must match baseline; any KL/top-1 panel is informational
   and cannot alone admit a change. Prefer redesigning for bit-exact over using
   this class.

**Forbidden without a new product decision:** weight re-quantization, Expert
pruning, overlay changes, sampler changes that alter seeded draws, and any
speculation that can emit a different token than sequential decode.

## What the external recipe optimized (inventory)

| Lever | Their mechanism | Quality impact on their stack |
| --- | --- | --- |
| L1 Expert bit allocation | Per-expert EXL3 K2–K5 from sensitivity | Lossy vs native (KLD ~0.024) |
| L2 Dense / head EXL3 | K4/K5 linears and head | Lossy |
| L3 DSpark speculation | Native drafter + verify, adaptive depth | Effective tok/s; tokens match if verify is exact |
| L4 Decode kernels | `exl3_smoe` / `exl3_mrow`, Marlin MXFP8 | Engine-local; they gate vs reconstruction |
| L5 Prefill expert kernels | TensorFold grouped EXL3 prompt path | Prefill only |
| L6 Engram on disk | Pread pool, CUDA-graph safe | Bit-exact vs in-memory tables |
| L7 Comm / overlap | RDMA ring, mHC side stream, L2 prefetch | Speed if ordering preserved |
| L8 Ops | Page-cache drop, FlashInfer autotune off | No model change |
| L9 Short-context graph | Skip sparse indexer when all selected | Bit-exact under the guard |

## Mirage mapping

### Already adopted (do not re-litigate)

- **TP intermediate / column split** → shipped as colsplit2 (and shared-expert
  split). Closest analogue to their “each rank keeps half the expert channels”.
- **Prefill overlap, NCCL RoCE knobs, grouped NVFP4 owner MMA, sticky finite
  flag** → already measured in the 2026-10-11 headroom report; warm decode rose
  from ~11.6 to ~22 tok/s with bit-identical A/B.

### Borrow now (quality-safe)

Ordered by expected gain under the hard contract:

| Priority | Borrow | Mirage shape | Gate |
| --- | --- | --- | --- |
| P0 | Same-caliber baseline | **Reuse** 2026-10-11 Step 6 + 2026-10-12 restore HTTP numbers and host `speedtest.py`; optional live drift sample only | Measurement only |
| P1 | Dense-path bandwidth (L4/L7 analogue) | Cut host drains / fuse independent dense ops that are already row-identical; keep FP8/NVFP4 arithmetic twins | Bit-exact |
| P2 | Output-invariant speculation (L3 analogue) | Execute `docs/plans/deepseek-v41-speculative-decode.md` on the NVFP4 serve path (prompt-lookup draft first; no EXL3 drafter) | Bit-exact tokens/logits/state |
| P3 | Miss policy that does not regress warm (L7 prefetch analogue) | Replace naive `MIRAGE_V41_LOOKAHEAD` with residency- and cost-aware hints; default off until warm ≥ baseline | Bit-exact; warm must not lose tok/s |
| P4 | Prefill I/O–compute polish (L5 analogue) | Improve overlap and batched NVFP4 prefill expert path without new weight formats | Bit-exact vs current prefill |
| P5 | Ops hygiene (L8) | Document/automate page-cache drop before generation start; keep autotune/off patterns that already apply | No model change |

### Explicitly rejected under this design

| External lever | Why rejected here |
| --- | --- |
| L1 / L2 EXL3 re-quant | Directly lowers fidelity vs NVIDIA NVFP4 + overlay |
| Optional MXFP8 / EXL3 LM head | Changes logits; fails the premise |
| Shipping their DSpark EXL3 drafter weights | New lossy stack; out of product identity |
| Claiming 103 tok/s parity | Different bytes and speculation multiply |

Using the **checkpoint’s own DSpark layers** (if present in the NVIDIA pack) as
a draft model is deferred: only revisit after P2 prompt-lookup speculation is
live and gated, and only under the same bit-exact verify contract.

## Current performance anchor (for deltas)

From deployed colsplit2 measurements
(`docs/reports/2026-10-11-v41-performance-headroom.md`, Step 6):

- Warm decode HTTP: ~21.8–22.0 tok/s (22-token prompt, 128 out)
- Cold first decode: ~11.9 tok/s
- 16K prefill: ~1.2–1.3k tok/s
- Remaining bit-exact headroom called out there: dense GEMV bandwidth, idle /
  shared-expert contention, miss stall on real sessions

Do not mix these with sudoingX kit_bench numbers in the same table without an
explicit “different weights / client” footnote.

## Architecture constraints

- Keep Package → Activation → Kernel Plugin boundaries; no vLLM plugin port.
- Keep Expert Fault / Arena correctness; speculation must not demand-page draft
  rows (existing design §3).
- Production remains `0.0.0.0:18971`, served name `deepseek-v4.1-flash`,
  provenance identifying NVFP4 + overlay.
- Builds and deploys follow `docs/operations/v41-nvfp4.md` and
  `runtime/experiments/deepseek_v41/nvfp4/ops/`.

## Numeric targets

See `docs/reports/2026-10-17-v41-nvfp4-optimization-targets.md`:

- Hold: warm ~22 tok/s, 16K prefill ≥ 1,200 (restored adaptive schedule).
- Near-term bit-exact: warm **24–26** tok/s; prefill polish toward **1.5–1.8k**.
- Mid-term: output-invariant speculation **26–30** tok/s (see speculation
  research: T3.1 design-Y speed, then T3.2 resident bank VERIFY/COMMIT).
- Non-targets: EXL3, 103 tok/s headline, quality trade-offs.
  Detail: `docs/reports/2026-10-17-v41-nvfp4-speculation-research.md`.

## Decision log

- 2026-10-17: User corrected target to NVIDIA NVFP4 + ablation overlay; required
  no quality/precision regression; asked to plan from transferable external
  levers first.
- External 103 tok/s is treated as motivation and technique inventory, not a
  numeric acceptance gate.
- 2026-10-17: Prefill paced-policy drift fixed; adaptive defaults restored.
- 2026-10-17: Research — speculation host/hooks exist but resident clears them;
  next code lever is NVFP4 projection/prefill polish then resident speculation P1.
- 2026-10-17: Speculation research pin — P0 span does not pay; resident hello
  and `transition()` reject VERIFY; DSpark confidence/adaptive-k deferred;
  T3 split into T3.1 speed / T3.2 bank protocol / T3.3 enable.
