# DSpark M1: the main_hidden trace from the TP4 serve (runbook)

Branch `dspark/m1-trace` (on `tp4/integration` after M6). Produces the recorder's `trace.pt`
(`{"tokens": int64 [N+1], "main_hidden": bf16 [N, 15360], "prefill": L}`,
`official_reference/dspark_reference.py record`) from the running TP4 service for a code prompt
and a prose prompt. The M3 drafter kernels are gated on ≥ 99 % greedy draft agreement against the
recorder on these traces (`deepseek-v41-dspark-integration.md` §M1/M3).

## 1. What was built

**Sink (serve).** `runtime/experiments/deepseek_v41/serve/main_hidden_trace.hpp` (host-only writer)
and `MainHiddenSink` in `v41_serve.cpp`. With `MIRAGE_V41_MAIN_HIDDEN_TRACE=<dir>` set, the ranks
named by `MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS` (default `0`; the hc stream is rank-identical) append
one record per committed session position. Off by default: every hook tests one null pointer. On:
synchronous device→host copies (trace mode; decode is slower, nothing else changes). Attach points,
all in `replica_hooks` (`v41_serve.cpp`):

| hook | record kind | what is written |
|---|---|---|
| `hooks.step` | `step` (0) | after `session_step`: session output 3 (bf16 [1, 15360]) of the position read *before* the forward; `token` = the token fed, `produced` = the greedy token when the step wanted one, else −1 |
| `hooks.prefill` | `prefill_tail` (1) | after `prefill.run`: `PrefillResult::main_hidden` (the run's last min(N, 128) rows, `first_position`..), `token` = `tokens[position − P]`; every fed token of the run also goes to the tokens sidecar |
| `hooks.verify` + `hooks.commit` | `span` (2) | the span's usable rows are copied to the host at verify time; `commit(accepted)` writes rows 0..accepted−1 (`token` = `inputs[j]`, `produced` = `drawn[j]`); rows ≥ accepted are rolled back and fed again later, so they are never written |

Not covered: the joint multi-bank decode (`MIRAGE_V41_JOINT_ROWS > 0`) — `run_session` refuses the
combination. The sink needs the M6 TP4 Plan (session `output_count() == 4`): on a pre-M6 stage the
rank fails at session open with `MIRAGE_V41_MAIN_HIDDEN_TRACE needs the TP4 Plan's main_hidden
output (M6)`. Any write failure throws and the rank fails (fail closed; not for production). No
protocol change: no new frames, no cancel-path edits (knowledge: the exp15 cancel incident).

**Record format** (`<dir>/main_hidden-rank<r>.bin`, little-endian; schema also in
`main_hidden-rank<r>.json`):

```
header 64 B:  magic "MIRMHT01" | u32 schema=1 | u32 header_bytes=64 | u32 hidden=15360 | u32 dtype=1 (bf16)
              | u32 prefix_bytes=48 | u32 record_bytes=30768 | u32 rank | u32[7] zero
record 30768 B: i64 slot | i64 position | i64 token (fed at position) | i64 produced (−1 none)
              | i64 run_begin (where the run/step/span began) | u32 kind (0 step, 1 prefill_tail, 2 span)
              | u32 reserved=0 | bf16[15360] main_hidden = cat(mean_hc(h_37), mean_hc(h_38), mean_hc(h_39))
tokens sidecar main_hidden-rank<r>.tokens.bin, 32 B each: i64 slot | i64 run_begin | i64 position | i64 token
              (every token a prefill run fed; the .bin holds hidden rows for a run's last <= 128 rows only)
```

Existing files are rotated to `<name>.<unix seconds>` when the serve opens the sink (a restart never
appends to or truncates an earlier trace). `tp2::warm_up` runs before the ready line: the trace
always starts with a 4-position sequence on slot 0 (prompt `{0, 671, 4787}`, one greedy and one
sampled step).

**Converter.** `runtime/experiments/deepseek_v41/official_reference/main_hidden_trace.py`:
`list` (sequences per slot, no torch needed) and `convert` (one sequence → `trace.pt`). A slot's
records are split into sequences (one per request from an empty slot): a record continues the
sequence when its position is the next one, or when it is the first exported tail row of a prefill
run that begins exactly at the sequence's end; a record at or below the end starts a new sequence
(reset, rollback replay, the next request); a step/span row above the next position is an error
(a row the sink missed). `L` = 1 + the position of the first record that produced a token (prompt
body rows produce nothing). `tokens[N]` = the greedy token the last record produced (`--last-token`
for sampled requests, with `--allow-sampled`). Rows below the first exported one are zeros; the
recorder's `append_main(main_hidden[:L], 0)` keeps only the last `window` = 128 rows (verified in
`record()`/`append_main`: `keep = min(n, window)`, `window_indices` never looks further back), so
the converter requires rows `L − min(L, 128) .. L − 1` and fails otherwise. The prefill tail gives
`L−129 .. L−2`, the last prompt token's step `L−1`: a 129-row margin. Prompt tokens below the tail
come from the sidecar (else 0; the recorder reads `tokens[q]` for q ≥ L only). A reused prefix
(the engine rolled back to a checkpoint T and replayed from T, or forked another slot's checkpoint,
so the sequence starts at T > 0) is stitched by default from the most recent earlier sequence of any
slot that holds every missing row (`--no-stitch` disables; `meta["stitched_rows"]` /
`meta["stitched_from"]` report it). This matters for the probe prompts: both are short (L < 128 +
template), so the converter needs every row from 0, and both share the chat-template prefix. The
`run_ahead_decode` step after the last served token shows up as one extra row (one more anchor);
`--positions N` drops it when N = L + generated is wanted.

**Tests.** `serve/tests/main_hidden_trace_test.cpp` (CMake target
`mirage_deepseek_v41_main_hidden_trace_test`, host only) and
`official_reference/test_main_hidden_trace.py` (pytest; the `.pt` test skips without torch).

## 2. Enable the sink on rank 0

The rank containers are `--read-only`; every bind mount is read-only and the only writable path is
the 256 MB `/tmp` tmpfs (`tp4/tp4.sh`). Two options; (a) is the one to use.

**(a) A writable bind mount (new `EXTRA_RANK_MOUNTS` in `tp4.sh`, applied to every rank like
`EXTRA_RANK_ENV`).** On all four hosts (docker create refuses a missing bind source):

```
for h in spark-2a59 spark-33bb spark-bc70 spark-c4e4; do ssh null@$h 'mkdir -p /home/null/mirage-tp4/trace'; done
```

In the `tp4.conf` that `redeploy.sh release` uses (`CONF=.../scratchpad/tp4.conf`):

```
EXTRA_RANK_ENV=("MIRAGE_V41_MAIN_HIDDEN_TRACE=/home/null/mirage-tp4/trace" "MIRAGE_V41_MAIN_HIDDEN_TRACE_RANKS=0")
EXTRA_RANK_MOUNTS=("type=bind,src=/home/null/mirage-tp4/trace,dst=/home/null/mirage-tp4/trace")
```

Then build the serve from this branch and release (`redeploy.sh build`, `redeploy.sh release`:
stop, swap serve + target, `tp4.sh remove/prepare/create`, start, wait for `/healthz`). Keep any
other `EXTRA_RANK_ENV` entries the deployed experiment needs. Rank 0's log shows
`V4.1 main_hidden trace: rank 0 records -> /home/null/mirage-tp4/trace/main_hidden-rank0.bin ...`
before the warm-up. Only rank 0 writes (`_RANKS=0`); the mount on ranks 1-3 stays unused.

**(b) No mount: `/tmp` tmpfs.** `MIRAGE_V41_MAIN_HIDDEN_TRACE=/tmp/trace`; capacity: one 256-token
prompt ≈ (128 + 257) × 30.8 KB ≈ 12 MB, so ~20 prompts fit in 256 MB. tmpfs content is not reachable
with `docker cp` and dies with the container, so copy *while r0 runs*:
`ssh null@spark-2a59 'docker exec mirage-tp4-20261022-v1-r0 cat /tmp/trace/main_hidden-rank0.bin' > main_hidden-rank0.bin`
(and `.tokens.bin`, `.json`).

Preconditions: the deployed stages are the M6 re-bound TP4 Plans (session output 3 exists; the plan
digest changed with M6, `deepseek-v41-dspark-drafter.md` §8). Speculation off (`MIRAGE_V41_SPECULATE=0`,
the default) gives step/prefill rows only; on, the committed verify rows come as `span` records —
both convert identically. `MIRAGE_V41_JOINT_ROWS=0` (prod) is required.

To disable: drop the two `EXTRA_RANK_ENV` entries (the mount may stay) and release again.

## 3. Prompts

On spark-2a59 (the frontend host; `probe.py` reads the API key from the release's
`frontend-config.json` and never prints it), with the synced tree's
`runtime/experiments/deepseek_v41/tp4/autoresearch/`:

```
python3 trace_prompts.py /home/null/mirage-tp4/trace/prompts.json          # code, then prose
```

`trace_prompts.py` streams probe.py's `code` and `prose` prompts greedily (temperature 0, top_p 1,
`max_tokens` 256), one fresh session id each, strictly sequentially, and records
`output_tokens`, sha and text per prompt. Do not run anything else against the service meanwhile
(every request lands in the trace; the converter can still pick sequences apart, but keep it simple).
Afterwards copy the trace directory to the controller (`scp null@spark-2a59:/home/null/mirage-tp4/trace/'*' .`).

## 4. Convert

```
cd runtime/experiments/deepseek_v41/official_reference
python3 main_hidden_trace.py list main_hidden-rank0.bin
```

Expected: the warm-up (slot 0: positions 0..3, kinds 2 prefill_tail + 2 step), then one sequence per
prompt in request order, each with `prefill` = the prompt length L (+ chat template), 128
`prefill_tail` rows (prompt > 129 tokens) or all body rows (shorter), 256 or 257 `step` rows
(257 = one run-ahead row), `window_complete: true`. Match `output_tokens` from `prompts.json`:
`positions − prefill` = 256 (or 257). Then, with torch on `PYTHONPATH`:

```
PYTHONPATH=<torch deps> python3 main_hidden_trace.py convert main_hidden-rank0.bin --slot S --sequence K --output code-trace.pt
PYTHONPATH=<torch deps> python3 main_hidden_trace.py convert main_hidden-rank0.bin --slot S' --sequence K' --output prose-trace.pt
```

(`--positions L+256` to drop the run-ahead row; `--slot`/`--sequence` from the `list` lines; both
prompts may land on the same slot as sequences 1 and 2, or on different slots as sequence 0 each.)
The command prints the meta it saved (`prefill`, `positions`, `first_hidden_row`, `zero_rows`,
`greedy_consistent: true`, `stitched_rows`, `stitched_from`). A `sampled`/`--allow-sampled` error
means the request was not greedy; a `window needs rows from` / `no earlier sequence holds rows`
error means the prefill tail is incomplete (a reused prefix whose rows no earlier sequence exported,
or a pre-M6 export). When either trace reports `stitched_rows: [0, T]`, check the stitch:
`code["tokens"][:T]` must equal `prose["tokens"][:T]` (the shared chat-template prefix; both
`tokens` tensors are in the .pt files).

## 5. Record the reference drafts (one Spark, service stopped, ≈ 12 GB)

Prerequisites on the host (not verified from here): python3 with CUDA torch and TileLang (the
official `inference/kernel.py`), the pinned 1017 inference source (`official-1017/` as in the
devcontainer's `scratchpad/official-1017/`: `config.json` + `inference/`; `load_official` verifies the
source revision), the 1017 checkpoint at `/home/null/models/DeepSeek-V4.1-Flash-1017`.

```
bash runtime/experiments/deepseek_v41/tp4/tp4.sh $CONF stop       # or any single idle Spark with 22+ GiB free
cd runtime/experiments/deepseek_v41/official_reference
python3 dspark_reference.py record --official /path/to/official-1017 \
  --checkpoint /home/null/models/DeepSeek-V4.1-Flash-1017 --trace code-trace.pt --output code-drafts.pt --device cuda
python3 dspark_reference.py record --official /path/to/official-1017 \
  --checkpoint /home/null/models/DeepSeek-V4.1-Flash-1017 --trace prose-trace.pt --output prose-drafts.pt --device cuda
```

Each prints the summary (`mean_accepted_drafts_k5`, `first_draft_hit_rate`, ...: the realised stream
is `tokens`, so these are also the target's own speculation statistics on that text). When M3's
native drafter has produced `native_*.pt` on the same anchors:

```
python3 dspark_reference.py compare code-drafts.pt native-code-drafts.pt     # exit 0 iff agreement >= 0.99
python3 dspark_reference.py compare prose-drafts.pt native-prose-drafts.pt
```

## 6. Open items

- The M6 gate "rows equal the reference's main_hidden" (the kernel's reduction order is derived, not
  measured) is not closed by this trace alone: it needs the official world-1 `Transformer.forward` on
  the same `tokens` (≈ the full model) or a world-4 reference row dump; the trace gives the Mirage
  side of that comparison. Sign of trouble before that: a draft agreement well below 99 % on both
  prompts with a drafter whose kernels pass their own tests.
- `trace_prompts.py` sends the raw user prompt; the frontend's chat template adds its tokens to L
  (the converter infers L from the trace, so no tokenizer is needed).
- Sampled requests are recorded faithfully (fed = sampled token, `produced` = greedy) but need
  `--allow-sampled --last-token <final sampled token>`; the gate uses greedy traces only.
