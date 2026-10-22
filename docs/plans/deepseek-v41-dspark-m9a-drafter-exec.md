# DSpark M9a: the drafter runs in the TP4 serve (runbook)

Branch `dspark/m9a-drafter-exec` (on `tp4/integration` e4c491d). Module M9a of
`deepseek-v41-dspark-integration.md` §3: the M3c drafter ModelRuntime actually executes on the four
Sparks inside the TP4 serve, and the ≥ 99 % greedy draft-agreement gate (`deepseek-v41-dspark-drafter.md`
§6 gate 1) is closed by a replay/record mode against `dspark_reference.py record`. M9b (speculation
protocol, `session_draft`, the k rule) calls the API in §2; M10 (verify span) may add its own w-row
dispatch to the OwnerStore beside §1.

## 1. What was built

**Generic Runtime (fixed-rows domains over a `max_tokens` 1 pool).** M2's drafter Expert index declares
`workspace: {bytes_per_token: 91392, max_tokens: 1}` (the target's TP4 pools do too) while the drafter
Plan's routed domains fix 5 rows (route buffers [5, 3]). `ModelRuntime` bounded a domain's rows by the
pool's `workspace_max_tokens` at projection ("routed token capacity exceeds its package bounds") and sized
its route scratch by that minimum (3 routes for 15); the loader's host-payload estimate did the same. The
M3c CPU test never saw it (mock contract `max_tokens` 16). Now (`model_runtime.cpp`,
`model_package_loader.cpp`): a fixed-rows domain is bounded by its route buffers alone (the Window runs it
from the node's workspace and the Plugin validates the capacity; a host fallback of more rows than the pool
admits fails at `PackageRuntime`'s launch bound, closed). The drafter CPU test's mock contract is now
`max_tokens` 1, so it runs the real projection.

**OwnerStore over the drafter pool** (`v41_serve.cpp`, additive): one store = one domain shape, the
target's (layers < 40, 384, top-6, the step's tokens) or the drafter's (layers 40..42, 128, top-3, the
Plan's fixed rows), never mixed; `selected_domains_` / `window_of_layer_` cover 43 layer ids;
`try_dispatch_resident` admits `tokens == 1` for target stores (unchanged bytes and sequence) and
`tokens == fixed rows (5)` for the drafter store (the Runtime launches the Expert node with `tokens =
rows`; the colsplit4 Window takes the M3b-moe multi-row path `rows_up/rows_down`, the six shared-expert
operands = this rank's quarters at offset 0, validated by the Plugin); `dispatch_routed` refuses drafter
domains (the colsplit4 host entry serves target domains only), so a drafter store without Windows fails
closed; the route-count check uses the store's top-k. `window_rows()` / `drafter()` accessors.

**Drafter wiring at rank start** (`activate_resources`, `MIRAGE_V41_DSPARK=1`): requires world 4 and
`MIRAGE_V41_TP4_WINDOWS` on; the drafter's `ExpertStoreFactory` builds `Rank::drafter_store` (8 MiB
declared scratch) over `Rank::drafter_pool`; after `activate_drafter` the pool's full prewarm (384 blocks)
is awaited and checked, the three Windows are prepared (3 × 5 rows required), then `Rank::drafter`.
MemAvailable before/after is logged as the footprint against `tp4::dspark_reserve_bytes`. Unset or 0:
nothing runs (the serve is unchanged). `MIRAGE_V41_DSPARK_ACTIVATION` may hold `{rank}` (expanded to the
TP rank: `tp4.sh` gives every rank the same `EXTRA_RANK_ENV`).

**Replay/record mode** (`serve/dspark_replay.{hpp,cpp}`, `official_reference/dspark_replay.py`):
`MIRAGE_V41_DSPARK_REPLAY=<trace.bin>[:<trace.bin>]` + `MIRAGE_V41_DSPARK_REPLAY_OUT=<dir>` run, on every
rank, after activation and before any session (in `run_cluster`, the real four-rank group: the draft step's
16 collectives need all ranks), the recorder's sequence through `DsparkDrafter::draft_step`: seed = one
step with E = min(L, 128) rows at P = L−1 from `tokens[L]`, then E = 1 at P = q from `tokens[q+1]` for q =
L .. N−1 (anchors L−1 .. N−1, exactly `record()`'s). Each rank writes `<out>/<stem>.native-rank<r>.bin`
(+ `.json`: timing split, acceptance against the trace's own tokens, the 0.1-cap k); the serve then goes
on to serve. `MIRAGE_V41_DSPARK_REPLAY_LIMIT=<steps>` for smoke runs. The step cost comes from the same
run: `DsparkDrafter::draft_step(request, &timing)` splits set_position + uploads / run (enqueue +
completion) / readbacks; the `[v41-dspark-replay] ... done` line reports seed_step_ms and mean / median /
min / max of the one-row steps.

**Host adoption** (§3): `build_package.py --phase tp4-dspark-adopt --plan <plan.json>` adopts a Plan
compiled elsewhere (2a59/33bb hold no official checkpoint); `tp4/m9a_dspark_adopt_bc70.sh` (compile +
adopt all four ranks on bc70, the M5 reserve terms, ship bundles) and `tp4/m9a_dspark_bind_host.sh`
(adopt from the bundle + bind on the serving host; the binding records inode/ctime, so bind where the
files serve and never re-link afterwards).

**Tests.** `mirage_deepseek_v41_dspark_replay_test` (CPU: file layouts, the recorder's sequence, summary,
cap, env switch, `{rank}`), `mirage_deepseek_v41_dspark_drafter_test` (now over a `max_tokens` 1 contract),
`official_reference/test_dspark_replay.py` (layouts pinned to the C++ constants; the `.pt` test needs
torch), the existing Python dspark tests (`--plan` keeps `adopt_dspark_package` unchanged).

## 2. The API M9b uses (`serve/dspark_drafter.hpp`)

- `Rank::drafter` (`std::unique_ptr<dspark::DsparkDrafter>`, null when off), `Rank::drafter_store`,
  `Rank::drafter_footprint_bytes`.
- `drafter.bind(slot)` with the target's `bind_state(slot)` (state i = resident slot i, 3 states);
  `draft_step({P, t, rows, row_stride, on_host}, &timing)` → `drafts[5]` (−1 = the Markov step saw an
  invalid token: never verify it), `confidence[5]` (logits; sigmoid them for the k rule); `truncate(slot,
  L)` on session truncate/rollback below the committed position; `fork`, `checkpoint`/`restore`, `clear`,
  `recover()` after a failed step (poisoned session).
- Rules: serve thread only, strictly serialized with the target's steps (shared NCCL communicator; 16
  collectives per step; the Expert node runs through the drafter store's Windows on the drafter session's
  stream), never from the speculator thread; one `draft_step` per commit with the committed
  `MainHiddenView` rows (`request.main_hidden = view.data`, `rows = e`, `row_stride = view.row_stride_bytes
  / 2`, `on_host = false`, `P = p0 + e − 1`, `t` = the token drawn at P).
- `DraftStepTiming` for the step trace; the replay's `[v41-dspark-replay]` summary is the offline form.

## 3. Host adoption (the activation documents)

Inputs: M2's packages `/home/null/tp4-dspark/rank{r}/model/dspark` on HOSTS[r] (spark-2a59, spark-33bb,
spark-bc70, spark-c4e4); bc70 holds all four. Only bc70 and c4e4 hold the official checkpoint
(`/home/null/models/DeepSeek-V4.1-Flash-1017`) and the manifest (`/home/null/dsv41-sglang/
official-1017-manifest.json`); the M9a tree is at `/home/null/tp4-agents/m9a/src` on bc70 (ship
`m9a-src.tgz` of `runtime src tests pyproject.toml` to the other hosts as `/home/null/tp4-agents/m9a/src`).

```
# bc70: compile + adopt the four ranks, M5 terms, bundles  (CPU/disk; service state irrelevant)
ssh null@spark-bc70 'bash /home/null/tp4-agents/m9a/src/runtime/experiments/deepseek_v41/tp4/m9a_dspark_adopt_bc70.sh 0 1 2 3'
#   -> /home/null/tp4-dspark/rank{r}/dspark/{model/plan.json,adoption.json,m9a-terms.json}
#      /home/null/tp4-dspark/ship/rank{r}-dspark-plan.tgz(.sha256)
# ship rank{r}-dspark-plan.tgz(+.sha256) to HOSTS[r]:/home/null/tp4-dspark/ship/ (ring copy or scp)
# every host (its own rank), including bc70 for rank 2: adopt from the bundle + bind
ssh null@spark-2a59 'bash /home/null/tp4-agents/m9a/src/runtime/experiments/deepseek_v41/tp4/m9a_dspark_bind_host.sh 0'
ssh null@spark-33bb 'bash .../m9a_dspark_bind_host.sh 1'
ssh null@spark-bc70 'bash .../m9a_dspark_bind_host.sh 2'
ssh null@spark-c4e4 'bash .../m9a_dspark_bind_host.sh 3'
#   -> /home/null/tp4-dspark/rank{r}/dspark/{binding.json,activation.json}
```

`--ceiling` = `TP4_DSPARK_RESERVE_BYTES` = 2,368,809,576 (the loader's known-allocation bound: device image
+ pool + bank + the 8 MiB store scratch must fit the M5 reserve, else the rank fails at start — the
intended gate). `MIRAGE_V41_DSPARK_BANK_BYTES` = the Plan's `runtime_state_bank` term at 3 states = **95,222,898 B**
(`m9a-terms.json`; the script asserts the terms' total equals the M5 pin 2,368,809,576).

*Done 2026-10-22 (bc70):* `m9a_dspark_adopt_bc70.sh 0 1 2 3` adopted all four (26-node Plans, 384 blocks,
resident pack 260,677,632 B each; plan_sha256 rank 2 `bc3ff6d5…`); `m9a_dspark_bind_host.sh 2` bound rank 2:
activation.json `286629f5…`, binding.json `194fd09f…`, pool `dspark-routed` 384 slots / demand 15 / prewarm
384, limits 1 session × 1,048,576 positions, ceiling 2,368,809,576. Ranks 0, 1, 3: bundles + `m9a-src.tgz`
shipped to their hosts (`/home/null/tp4-dspark/ship`, `/home/null/tp4-agents/m9a`); bind status in §5.

## 4. The GPU runs (integrator's window)

Serve env (`tp4.conf` `EXTRA_RANK_ENV`, applied to all four ranks) and mounts (`EXTRA_RANK_MOUNTS`; every
source directory must exist on every host):

```
EXTRA_RANK_ENV=("MIRAGE_V41_DSPARK=1"
                "MIRAGE_V41_DSPARK_ACTIVATION=/home/null/tp4-dspark/rank{rank}/dspark/activation.json"
                "MIRAGE_V41_DSPARK_BANK_BYTES=<bank_bytes from m9a-terms.json>"
                "MIRAGE_V41_DSPARK_REPLAY=/home/null/mirage-tp4/trace/code-trace.bin:/home/null/mirage-tp4/trace/prose-trace.bin"
                "MIRAGE_V41_DSPARK_REPLAY_OUT=/home/null/mirage-tp4/trace"
                "MIRAGE_RUNTIME_STEP_TIMING=2")          # optional: per-node split of the drafter steps (also perturbs the target later)
EXTRA_RANK_MOUNTS=("type=bind,src=/home/null/tp4-dspark,dst=/home/null/tp4-dspark,readonly"
                   "type=bind,src=/home/null/mirage-tp4/trace,dst=/home/null/mirage-tp4/trace")
```

The traces are exported (bc70, 2026-10-22): `/home/null/mirage-tp4/trace/code-trace.bin` (N = 333, L = 78,
256 anchors, sha256 `05507260…`) and `prose-trace.bin` (N = 307, L = 52, 256 anchors, `45602963…`);
`traces.sha256` beside them. Before the window: `redeploy.sh build` from this branch (new serve = new `target.json`
`release_build_id`; the stages are untouched); the traces exported on bc70 and copied to the same path on
every host (10 MB each):

```
ssh null@spark-bc70 'cd /home/null/tp4-agents/m9a/src/runtime/experiments/deepseek_v41/official_reference && \
  /home/null/pyenv-cpu/bin/python dspark_replay.py export /home/null/dspark-ref/code-trace.pt /home/null/mirage-tp4/trace/code-trace.bin && \
  /home/null/pyenv-cpu/bin/python dspark_replay.py export /home/null/dspark-ref/prose-trace.pt /home/null/mirage-tp4/trace/prose-trace.bin'
# copy both .bin to spark-2a59, spark-33bb, spark-c4e4:/home/null/mirage-tp4/trace/ (the M1 mount dir, writable)
```

Then `redeploy.sh release` (or `tp4.sh ... remove/prepare/create/start`). What to look for in each rank's
log, in order:

1. `V4.1 rank r drafter Resident image placed in device memory: <bytes>` — the M2 pack on the device.
2. `V4.1 rank r DSpark drafter activated in <s>: states=3 block=5 window=128 state_bytes=394240
   resident_bytes=... expert_blocks=384 windows=3`.
3. `V4.1 rank r DSpark drafter footprint: mem_available_before=... after=... footprint_bytes=<F>
   reserve_bytes=2368809576 within_reserve=1` — **F is the measured footprint (activation + prewarm +
   Windows)**; `within_reserve=0` means M5 must be re-pinned (its runbook §9).
4. `[v41-dspark-replay] rank r trace=... positions=N prefill=L steps=S -> <out>/code-trace.native-rank r.bin`,
   progress every 64 steps, then `[v41-dspark-replay] rank r done trace=code-trace steps=S wall_s=...
   seed_step_ms=... step_ms mean=... median=... min=... max=... (upload=... run=... readback=...)
   accepted_k5=... first_hit=... k_cap=... invalid_drafts=0 mem_available_gib before=... after_first_step=...
   after=...` — **the step cost** (mean/median of the one-row steps; `run` is the Plan execution incl.
   the 16 collectives) and the lazy allocations of the first step (before − after_first_step).
5. `V4.1 TP4 rank r Rule H after activation: mem_available_gib=...` (≥ 16) and, on rank 0 after the
   warm-up, `V4.1 TP4 Rule H after warm-up: rank0_mem_available_gib=... min_follower_mem_available_gib=...`
   — **rank 0 ≥ 16 GiB after warm-up with the drafter loaded** (deliverable 2).
6. The ready line; the service serves as before (M9b not merged: no draft steps during serving).
Failures to expect first: `V4.1 DSpark drafter Expert prewarm incomplete`, `MXFP4 colsplit4 Window ...`
(the Plugin refused the drafter node), `routed token capacity exceeds its package bounds` (an old
Runtime). Two admission failures are decision points, not bugs: (a) `known Model Package allocations
exceed ceiling` — the loader's bound (image ~263 MB + arena 1,939 MB + bank 95 MB + 8 MiB store scratch +
ledger; ~60 MB under the M5 pin): the drafter does not fit M5 as pinned; remedy for the window is `rm -rf
/home/null/tp4-dspark/rank<r>/dspark` and `m9a_dspark_bind_host.sh` with a larger ceiling
(`CEILING` is read from the bundle's `m9a-terms.json`; edit `ceiling_bytes` there), but the M5 pin must
then be re-derived (its runbook §9); (b) `conversation bank ceiling is below Plan payload minimum` (or
another bank admission error) — raise `MIRAGE_V41_DSPARK_BANK_BYTES` (it counts toward the ceiling).
After the gate run: drop the two `MIRAGE_V41_DSPARK_REPLAY*` entries (the replay runs on every start and
overwrites its files — atomically, never partially) and `MIRAGE_RUNTIME_STEP_TIMING` (it drains after
every node of the target's steps too) from `EXTRA_RANK_ENV`; keep `MIRAGE_V41_DSPARK=1` + `_ACTIVATION` +
`_BANK_BYTES` for M9b.

The gate, on bc70 (CPU torch; the reference drafts `/home/null/dspark-ref/{code,prose}-drafts.pt`):

```
cd /home/null/tp4-agents/m9a/src/runtime/experiments/deepseek_v41/official_reference
P=/home/null/pyenv-cpu/bin/python; T=/home/null/mirage-tp4/trace
# each rank's file lands on its own host (rank 0 on 2a59, rank 2 on bc70, ...): fetch rank 0's two files to bc70 first
$P dspark_replay.py check $T/code-trace.native-rank0.bin $T/code-trace.native-rank2.bin   # rank identity: exit 0 iff identical
$P dspark_replay.py import $T/code-trace.native-rank0.bin $T/native-code-drafts.pt --trace /home/null/dspark-ref/code-trace.pt
$P dspark_replay.py import $T/prose-trace.native-rank0.bin $T/native-prose-drafts.pt --trace /home/null/dspark-ref/prose-trace.pt
$P dspark_reference.py compare /home/null/dspark-ref/code-drafts.pt $T/native-code-drafts.pt     # exit 0 iff agreement >= 0.99
$P dspark_reference.py compare /home/null/dspark-ref/prose-drafts.pt $T/native-prose-drafts.pt
```

`compare` requires equal anchors (both are L−1 .. N−1) and prints `draft_token_agreement`; report also
row-0 agreement and the confidence max-abs difference (`torch.load` both, `(a["drafts"][:, 0] ==
b["drafts"][:, 0]).float().mean()`, `(a["confidence"] - b["confidence"]).abs().max()`).

## 5. Results

**CPU (2026-10-22, bc70 build of 501b25b+e18d2f5, g++ 13 -Werror):** `mirage_deepseek_v41_serve`,
`mirage_deepseek_v41_ffn_plugin` built; `mirage_deepseek_v41_dspark_drafter_test` (max_tokens 1 contract),
`mirage_deepseek_v41_dspark_replay_test`, `mirage_model_package_plan_test`,
`mirage_model_runtime_candidate_test` PASS; Python: `test_deepseek_v41_dspark_activation.py` +
`test_deepseek_v41_dspark_plan.py` 27 passed, `test_dspark_replay.py` 3 passed (+ the torch case run by hand
on bc70's pyenv-cpu: export of the real code trace round-trips bit-exactly, an oracle drafts file imports
and `dspark_reference.py compare` reads it: agreement 1.0).

**Host adoption (2026-10-22, all four bound; `MIRAGE_V41_DSPARK_BANK_BYTES=95222898`, ceiling
2,368,809,576):** rank 0 (2a59, `--plan`) activation `2d42e6ab…` binding `eb687aa1…` plan `3c6299af…`;
rank 1 (33bb, `--plan`) activation `21a5bc0f…` binding `a369f296…` plan `8f42b7dd…`; rank 2 (bc70)
activation `286629f5…` binding `194fd09f…` plan `bc3ff6d5…`; rank 3 (c4e4, `--plan`) activation
`998ba8d3…` binding `ee8a4b81…` plan `1dc60186…`. The M9a tree is at `/home/null/tp4-agents/m9a/src` on
every host (`m9a-src.tgz` sha256 `5184bb49…`). Traces at `/home/null/mirage-tp4/trace/{code,prose}-trace.bin` on all four hosts
(sha256 `05507260…` / `45602963…`), shipped over the ring (`python3 -m http.server` on the link IPs, as
`redeploy.sh release` does).

**GPU (the integrator's window), to be filled:** footprint F per rank (vs 2,368,809,576), first-step lazy
allocation, Rule H after warm-up, step cost (seed / one-row mean / median / split), agreement (code,
prose), row-0 agreement, confidence max-abs.

## 6. Open items

- The drafter step runs no CUDA graph (M3c (e)); the step cost is the direct-launch cost of the 26
  nodes + 16 collectives. The M3b-attn findings (fp8 GEMM cubins at M > 1, the Markov chain) are the
  levers once the gate passes.
- `MIRAGE_RUNTIME_STEP_TIMING` applies to both runtimes: use it in the replay window only.
- The replay writes one file per rank; the gate uses rank 0's. A difference between ranks (`check`)
  is a fault (the drafter is rank-identical by construction).
- Lookahead reads are refused for the drafter store (off at TP4 anyway).
