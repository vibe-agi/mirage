# V4.1 Multi-Spark Ring (world>2) Readiness

> **Status:** R0 seam landed + full hardcode inventory. TP2 / colsplit2 remain the only production geometry until R1 gates pass.

**Goal:** Grow from 2 Sparks (TP2 column-split) to a 4-Spark ring without breaking today's bit-exact TP2 path.

**Related:** `docs/reports/2026-10-17-v41-nvfp4-t2-t31-measurement.md`; speculate action-order (non-goal-loop).

## Constraints

- Keep `world==2` behavior bit-identical (VBENCH / serve-session gates).
- Do not claim N>2 serve until collectives, EP/TP factoring, and stage manifests agree.
- Colsplit2 (`nvfp4_colsplit.hpp` `ranks=2`) is a **pair** cut — N>2 needs a new layout or a different EP/TP split, not a silent reinterpret of halves.
- Arithmetic `/2` inside NVFP4 MMA packing, tensor `view.rank==2`, and resident `bank.version==2` are **not** TP world hardcodes.

### Topology decision (2026-10-18)

**Even world only:** supported TP/world sizes are **2, 4, …** (powers-of-two preferred). Odd (3, 5, …) is **out of scope** — not a NCCL limit, but `hidden=5120` / `intermediate=2304` / `experts=384` do not factor cleanly for odd TP/EP without padding waste. First stretch target after TP2: **world=4** (e.g. TP4 or TP2×EP2 — pick in R2 before layout work).

### Hardware (2026-10-18)

| Sparks | State |
| --- | --- |
| 4 | Owned |
| 2 | **Usable now** (current TP2 / colsplit2 path) |
| 2 | Not initialized yet — block physical world=4 bring-up |

Until the second pair is ready: keep shipping/optimizing on **world=2**; multi-Spark R1/R2 can proceed as **code + loopback/docs** only, no 4-host smoke.

## Env surface (R0)

| Variable | Role |
| --- | --- |
| `MIRAGE_V41_TP_WORLD` | Serve / NCCL / activation world (even ∈ [2,64]; default **2**). Parsed in `tp2_serving/tp_world.hpp`. Values &gt;2 fail closed until R1/R2. |
| `MIRAGE_V41_TP_RANK` | Cluster rank ∈ `[0, world)`. |
| `DEEPSEEK_V41_TP_WORLD` | Plan/adapter world (falls back to `MIRAGE_V41_TP_WORLD`; default **2**). Layouts admit 2 only until R2. |

## R0 seam (landed)

- `tp_world.hpp`: `configured_tp_world()` / `require_admitted_tp_world()` / `configured_tp_rank()`.
- `CollectiveHooks::world` ← serve `Collectives.world` ← Spmd/Loopback `world()` ← env.
- `PrefillConfig.world` ← `inputs.collectives.world` (gate + serving).
- Activation `tensor_parallel_world` ← collectives; gates use `rank < world` / admit-2 messages.
- Class **B** layouts (colsplit2, y_A/y_B, vocab halves, SessionLink 0↔1) unchanged — still pair geometry with clear reject if world≠2.

## Hardcode inventory (post-R0)

### A. Collective shape — **configized; admit-2 until R1**

| Location | State |
| --- | --- |
| `tp2_serving/tp_world.hpp` | **NEW** env parser + admit gate |
| `tp2_serving/spmd_collective.hpp` | ctor `world` arg; `ncclCommInitRank(world)`; `rank < world`; pair bootstrap protocol remains |
| `tp2_serving/loopback_collective.hpp` | ctor `world`; admits 2 only; staging still pair-sized |
| `serve/prefill_bindings.hpp` | `CollectiveHooks::world{2}` default |
| `serve/v41_serve.cpp` | `configured_world()`; activation/hooks from collective |
| `serve/span_head.cpp` | staging `[world][rows][half+1]` still requires world==2 |
| `backends/.../prefill_ffn_v41.cu` | Dual `y_A/y_B` (class B) |
| `backends/.../nvfp4_plugin.cpp` | create_colsplit rejects world≠2 with env message |

### B. EP/TP factoring — **unchanged (R2)**

| Location | Hardcode |
| --- | --- |
| `nvfp4_colsplit.hpp` / Python `RANKS=2` | pair cut |
| `prefill_ffn` OWNED=192 / y_A/y_B | pair combine |
| `plugin.cpp` `tp2=(world==2)` | vocab half path |
| `deepseek_v41_plan.py` | env-backed; admits 2 until R2 |

### C. Stage / manifest — **tp2 until R2**

| Location | Hardcode |
| --- | --- |
| `target_manifest.cpp` | schema/rank tp2; transform `world_size==2` |
| Kernel/layout IDs | name embeds `colsplit2` |
| `resident_metrics.hpp` | rank &lt; admitted 2 |

### D. Protocol / hello — **pair until R1**

| Location | Hardcode |
| --- | --- |
| `tp2_link` / `SessionLink` | 0↔1 single peer |
| `joint_decode_gate` | finite-flag gather `flags[0], flags[1]` |

### E. First failures at world&gt;2 (intentional)

1. `require_admitted_tp_world` / Loopback ctor / plan `_configured_tp_world`
2. `nvfp4_plugin::create_colsplit` / span_head staging / joint_decode `p.world()==2`
3. SessionLink / manifest `world_size==2` / colsplit `ranks=2`

## Phases

### R0 — Config seams (no behavior change) ← **done**

1. ~~Env parser + admit-only-2~~ **landed** (`tp_world.hpp`, Python plan).
2. ~~Plumb world through Collectives → activation → PrefillConfig~~ **landed**.
3. ~~Class-A gates use `world` / `rank < world` with clear messages~~ **landed**.
4. Do **not** change (R1/R2): Loopback N-way staging, colsplit `ranks=2`,
   y_A/y_B, S5 `%2`, vocab halves, SessionLink 0↔1, manifest `world_size:2`.

### R1 — Collective port for N ranks (API + loopback N=2 regression)

1. SpmdCollective: `ncclCommInitRank(comm, world, …)`; multi-peer/ring bootstrap; Loopback N-way.
2. SessionLink multi-follower or all-to-all control.
3. Gate: existing TP2 VBENCH unchanged.

### R2 — Topology + EP/TP factoring (even only)

1. **Pick one 4-Spark map before coding layout:** TP4 column-split vs TP2×EP2.
2. Keep colsplit2 ⇒ TP stays 2; extra Sparks are EP/replica (even EP counts).
3. TP4 ⇒ new cut + AG parts; new kernel/layout IDs; generalize `ranks` to 4; replace y_A/y_B.

### R3 — Serve/cluster bring-up

1. `--cluster` → N addresses; hello version bump.
2. Manifests `world_size=N`; plan `DEEPSEEK_V41_TP_WORLD`.
3. Multi-host ring smoke.

## Explicit non-goals this cycle

- Shipping N>2 production default
- Rewriting colsplit2 payload without an ADR
- Goal-loop perf cuts on world>2 before R1

## Bottom line

World size is **configuration** (`MIRAGE_V41_TP_WORLD` / plan env), not a silent product hardcode; default and admitted path remain world=2. Real multi-Spark still needs **R1 collectives + R2 column-split-N (or hybrid EP/TP)**.
