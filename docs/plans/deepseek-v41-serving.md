# DeepSeek-V4.1-Flash agent serving (V11) and its end-to-end harness (V12)

Updated 2026-10-02. Modules V11/V12 of `deepseek-v41-agent-design.md` (§3.8, §4.4, §5.1): the V4-0731 serving
stack (protocol v2, SessionEngine, splice, sampler, exact rollback, side slots) serves DeepSeek-V4.1-Flash
through a model card. The protocol-v1 V4.1 frontend and backend are gone. No commit/push.

## Status

| Piece | State |
| --- | --- |
| Model card (`src/model_card.rs`) | `deepseek-v4.1` (default) and `deepseek-v4-0731`; one service binary |
| V4.1 encoder (`src/dsv41.rs`, port of `encoding/encoding.py`) | 34 official cases (30 prompts, 4 raised errors) and 98 real Claude Code / Codex / smoke prompts byte-exact against the pinned file |
| V4.1 output parsing | `deepseek-recipe` stream parser; equal to the official parser on 7 completions, byte-level and real-tokenizer token streams |
| Real tokenizer (`c90dfa01…`) | special ids, segment = whole-prompt tokenization on all 128 cases, token-stream parsing |
| Mock backend | profiles `v41-serve` (target readiness: main slot 1,048,576 + 3 side slots of 131,072), `v41-serve-s1` (V3's first stage), `v4-0731-serve`, `plain`; M8 checkpoint emulation; scripted agent tasks and compactions |
| Context windows (v11h) | the main conversation: the main slot (1,048,576), advertised to Claude Code; a subagent: its side slot (131,072): a longer subagent prompt is refused as too long and Claude Code compacts the subagent instead of the service evicting the main conversation. Mock e2e with Claude Code: a main conversation to 195.6K tokens on slot 0, a subagent refused at 137,961 tokens, compacted in its side slot, finished |
| Claude Code 2.1.283 / Codex 0.157.1 vs the V4.1 mock | 12/12 sessions (incl. a 20-turn session and three Agent-tool subagents), 80/80 service-log lines joined, no egress; over an SSH tunnel to a mock on the Head 6/6 |
| Side slots (V11e) | main + `MIRAGE_V41_SIDE_SLOTS` (3) side slots of `MIRAGE_V41_AUX_POSITIONS` (131,072) in `v4st::SessionStates`; subagent conversations keep their own side slot (engine). Host store tests (V4 toy, V4.1 layout), TP2 replica test, `v41_serve.cpp` compiles on the Head; V3's GPU serve smoke and a loopback run pending |
| CED in serving (V11e) | on by default (`MIRAGE_V41_CED=0` turns it off). Planner: -38% FFN row-layers for a 14.9K prompt, -42% at 128K. Loopback measured -1.6% to -3.5% (NVMe-bound). Real-model check of the state-only CED end pending (V8's v8e gate) |
| V4.1 checkpoint layout (`experiments/deepseek_v41/serve/v41_session_state.hpp`) | classification for `v4st::SessionStates` (`Config::layout`); host test passes |
| Removed | `deepseek_v41.rs` (v1 frontend), `backend.rs` (v1 client), v1 `serve()`; `native_main --serve-stdio` (`DeepSeekTokenBackend` with its 512-position service cap); `dual_node/test_long_prefill_stdio.py` |
| Real TP2 V4.1 backend | V3 (`v41_serve --serve-session`); the service accepts any readiness, only model and vocabulary must match. Served on TP2 (lead): cc-bugfix 83.5 s, first 14.9K TTFT 17.6 s, later turns 3.0-4.8 s, decode 11-14 tok/s; an interactive ~25K-token Claude Code session (prefill 20.8 s, decode 10.9-13.7 tok/s) |
| TP2 deployment (`v41_serve_tp2.sh`, scratchpad) | persistent root `/data/mirage`, ldd-checked self-contained backend bundle, V2 Package mounts, Rule H per host; `check` and `install-backend` exercised on the Head (128K and 1M rank-0 stages); Worker side dry run only (Worker down) |
| Head-only loopback (`V41_MODE=loopback`, `v41_loopback.sh`) | both ranks in one backend process on the Head; `check` passes on the Head with the default sibling activations (77.10 of 102.90 GiB); not started yet (waiting for V3's production serve loop) |

## Model card

| | `deepseek-v4.1` | `deepseek-v4-0731` |
| --- | --- | --- |
| backend model / served name | `deepseek-ai/DeepSeek-V4.1-Flash` / `deepseek-v4.1-flash` | `deepseek-ai/DeepSeek-V4-Flash-0731` / `deepseek-v4-flash` |
| tokenizer SHA-256, vocabulary, BOS/EOS | `c90dfa01…`, 129,280, 0/1 | `8f9f37ca…`, 129,280, 0/1 |
| encoder | `dsv41.rs` (`encoding.py`) | `dsv4.rs` (`encoding_dsv4.py`) |
| DSML tags | `<｜DSML｜ calls>`, ` invoke`, ` parameter` | `<｜DSML｜tool_calls>`, `invoke`, `parameter` |
| effort scale, default | budget 1..=100; `low`/`high`/`max` = 50/75/100; default `high` (75) | low (no prefix) / high / max; default low |
| sampling defaults | temperature 1.0, top_p 0.95 (README) | 1.0 / 0.95 |
| context window | 1,048,576 (served window = the backend's slots) | 1,048,576 |

`MIRAGE_FRONTEND` selects the card; the old value `deepseek-v41` is rejected with the list of cards. Everything
else in the service (engine, splice, protocol normalization, SSE, errors) is shared.

## Encoder port

`dsv41.rs` renders the official message model itself (OpenAI-format message objects: `role`, `content`,
`content_blocks`, `reasoning_content`, `tool_calls`, `tools`, `response_format`, `task`, `wo_eos`), so the same
JSON is rendered by `encoding.py` and by Rust and compared byte for byte. It keeps Python semantics (missing keys,
`x or ""`, truthiness, dict order, `str.format` of `None`) and ports `process_image_messages` (list content,
without images), `merge_tool_messages`, `sort_tool_results_by_call_order` (last index wins for a repeated call id),
`_drop_thinking_messages`, `render_message` (the `<｜System｜>` + effort head at index 0, mid-conversation system
messages that count as user turns, `latest_reminder`, tasks, `wo_eos`), `tools_from_openai_format` with
namespaces, and `encode_arguments_to_dsml` (double-decoded JSON strings). JSON inside prompts goes through
`pyjson.rs`: `json.loads` (unbounded integers, `-0` is `0`, `NaN`/`Infinity`, duplicate keys) and
`json.dumps(ensure_ascii=False)` (Python float `repr`: `1e+16`, `1e-05`, `100000.0`). Residual differences, all
outside realistic traffic: schemas arrive parsed by `serde_json`, so integers beyond 64 bits and the literal `-0`
in a tool *schema* print as floats; a lone UTF-16 surrogate escape in tool arguments is a parse error (Python keeps
it). Not ported: `context` (incremental encoding), image records (Mirage runs no vision encoder: images become
`[Unsupported image]` or are rejected by `MIRAGE_IMAGE_POLICY`), and the output parser (see below).

Service conversion (`messages_from_conversation`): every system message keeps its position (V4.1 renders later
ones as mid-conversation `<｜System｜>` messages); declared tools become `{"name", "description" (when given),
"parameters"}` function objects on the leading system message, inserted empty when absent; `response_format`
json_object likewise. Service tail (policy, not in `encoding.py`): the generation header when the official
rendering does not end with one (a conversation of system messages only), and `\n\n<｜DSML｜ calls>\n` for a
required tool call. A trailing assistant message (prefill) is rejected.

Note on `deepseek-recipe`: its Anthropic conversion wraps Claude Code's mid-conversation `system` messages into
`<system-reminder>` user text (so Claude Code prompts contain no mid-conversation `<｜System｜>`); Chat and
Responses system messages keep their role. Its own V4.1 renderer is not used (it renders assistant turns
differently from `encoding.py`).

Effort (`MIRAGE_REASONING_EFFORT_CAP`, `MIRAGE_DEFAULT_REASONING_EFFORT`, request efforts): the official values
`low`/`high`/`max` (50/75/100) or an integer 1..=100; client spellings map as `deepseek-recipe` maps them
(`minimal`/`low` 50, `medium`/`high`/`xhigh` 75, `max`/`ultra` 100; `none` disables thinking). Claude Code sends
`high` (75); with the deployment cap `low` every request renders "Reasoning Effort: 50". The effort line is part of
the first tokens of every thinking prompt, so one cap keeps the prefix stable across requests. (Design §1.1 lists
"low/medium/high = 50/75/100"; `encoding.py` has `{"low": 50, "high": 75, "max": 100}` and no `medium`.)

## Output parsing

The `deepseek-recipe` state machine parses reasoning, text and DSML tool calls incrementally and accepts both tag
spellings (`tool_calls` and ` calls` end tags; `invoke name=` and `parameter name=` anywhere after the DSML token).
`tests/fixtures/dsv41/cases.json` records the official `parse_message_from_completion_text` results for thinking
and chat completions (text, one and two invokes, multi-line and unicode string parameters, JSON parameters, a
namespaced call, a parameterless invoke); the service's parse of the same completions, fed token by token through
the stream processor and captured by the splice recorder, must match (content, reasoning, `namespace::name`,
arguments as JSON values) with the byte-level and with the real V4.1 tokenizer.

## Backend

`v41_serve --serve-session` (V3) speaks protocol v2 (`session_backend.rs`). Target readiness: `slots [1048576,
131072, 131072, 131072]` on the 1M Plan (the main slot is the Plan's capacity, `[131072; 4]` on the p131072 Plan;
main + 3 side slots, below; design §3.8 had one 32,768-position auxiliary slot), `rollback exact`, `prefill_chunk 32768`, `sampling true`, `rollback_points true`. V3's
first stage reports `slots [512]`, `recompute`, chunk 1, `sampling false`, `rollback_points false`; the service
accepts that (sampling requests decode greedily and count as `greedy_fallbacks`; longer prompts get each protocol's
context-length error). Only a different model or vocabulary is refused (`MIRAGE_ALLOW_UNVERIFIED_TOKENIZER=1`
overrides).

Checkpoint layout (`experiments/deepseek_v41/serve/v41_session_state.hpp`, `layout_v41` for
`v4st::SessionStates::Config::layout`; the store and its layer-major API are V8's): rings
`state.layer.N.window_kv` [128, 512] (window), ratio-2 tails `compressor_{kv,score}_tail` [2, 512] of layers
2/8/14 (tail, ratio 2: the store skips them at even positions), `compressed_kv` / `index_k` of layers 2/8/14 (ratio
2) and 20 (ratio 1) and `state.engram.token_cache` (append-only, ratio = max_positions / rows), `index_topk` and
the layer-20 candidates (scratch: rewritten before every read). A checkpoint is 5,267,456 bytes; a side slot's
prefix is 5,267,456 + 3,208 B per position (105.3 MiB at S = 32,768, 406.0 MiB at 131,072). An unclassified buffer
is refused.

Side slots (V11e). `v4st::SessionStates` (`experiments/deepseek_v4/v4_session_state.hpp`) multiplexes 1 +
`Config::side_slots` logical histories on the one ModelSession (one Plan, one set of state buffers, weights and
graphs). A side slot's state is the prefix of every state buffer that positions < S touch (rings and tails whole,
`ceil(S / ratio)` append-only rows). Every inactive slot parks that prefix in a backup of its own; `select` swaps
the live prefixes with the target slot's backup (three device copies of the prefix through one scratch), which then
parks the previously active slot. Main's rows beyond S never move, so a main history longer than S survives every
switch; a full reset after a failure loses the live slot and main's rows beyond S, never a parked slot. Each side
slot keeps its own checkpoints (`aux_checkpoints` 4; main 8). `v41_serve`: `MIRAGE_V41_SIDE_SLOTS` (default 3, at
most 16, 0 = main only), `MIRAGE_V41_AUX_POSITIONS` = S (default 131,072, clamped to the Plan's capacity),
`MIRAGE_V41_CHECKPOINTS` / `_AUX_CHECKPOINTS` / `_CHECKPOINT_INTERVAL` (8 / 4 / 8,192). The startup line declares
the terms: `V4.1 session slots=4 main_positions=131072 side_slots=3 side_positions=131072 per_slot_bytes=446816256
aux_prefix_bytes=425746432 swap_scratch_bytes=134217728 ...`. V4-0731's runtime keeps one side slot (the
`side_slots` default). Still one generation at a time: side slots keep each conversation's state, so switching
between conversations costs a swap (a few ms) instead of a prefill; batched decoding is a later project (below).

Rule H per side slot and rank (p131072 Plan, S = 131,072):

| term | bytes |
| --- | ---: |
| parked prefix: rings 5,242,880 + tails 24,576 + 3,208 B x S | 425,746,432 (0.397 GiB) |
| its 4 checkpoints | 21,069,824 |
| **per side slot** | **446,816,256 (0.416 GiB)** |
| main slot's 8 checkpoints | 42,139,648 |
| swap scratch, once (layer 20's ratio-1 `compressed_kv` prefix, S x 1,024 B) | 134,217,728 |
| total with 3 side slots | 1,516,806,144 (1.41 GiB; loopback: both ranks on the Head, 2.83 GiB) |

V2's current budgets declare `aux_slot_state` at 32,768 positions (110,387,200) and 12 checkpoints (63,209,472), and
no swap scratch, so 3 x 131,072 needs 1.25 GiB more per rank. The new terms are `side_slots x
_state_prefix_bytes(plan, S)`, `(8 + 4 x side_slots) x _checkpoint_bytes(plan)` and `swap_scratch` = the largest
single buffer prefix at S, taken from the Expert arena (V2). Until the budgets carry them, `v41_serve_tp2.sh check`
adds the undeclared part to the footprint and says so. The loopback pair has 25.8 GiB of headroom. The exact-fit
Rule-H-sized TP2 activation (102.89 of 102.90 GiB) does not fit; it still fits with `V41_SIDE_SLOTS=0`, and needs
V2's regenerated budget for side slots. The 32 MiB scratch of the old single aux slot was never budgeted either.

Mock (`mock.rs`, `mirage-mock-backend`): `MIRAGE_MOCK_PROFILE` gives a real backend's readiness (default per
card); with `checkpoints` it emulates the M8 store (turn point, `rollback_points` as shared-prefix checkpoints,
periodic interval; restore the largest checkpoint <= keep and replay the rest; eviction as
`SessionStates::evict`). `MIRAGE_MOCK_SCRIPT` replies per `[task:NAME]` tag and tool-result count (the V12 agent
sessions); otherwise `MIRAGE_MOCK_REPLY` / `MIRAGE_MOCK_TOOL`.

## Service additions

- Rule H (H4, service side): `MIRAGE_MEM_FLOOR_GIB` (default 16; 0 = off) refuses new requests while the host's
  `MemAvailable` is below the floor (Anthropic 529 `overloaded_error`, OpenAI 503, `retry-after: 5`); `/healthz`
  reports `mem_available_bytes`. Cancelling at 12 GiB and aborting both ranks at 8 GiB are the backend's.
- Log line: `effort=<card label>`, `kept=<engine keep>`, `slot=<engine slot>` and `class=main|agent|aux` after
  `sampling=` (the harness joins them). A request whose client goes away before it finishes is logged too, as
  `cancelled: client disconnected` (Claude Code abandons its prompt-suggestion request when `claude -p` exits).
- Service-clock TTFT (v11g), right after `class=`: `first_token_ms` (request start, i.e. after the body was read and
  parsed, to the first token from the engine, before the stream parser), `decode1_ms` (the backend's `prefilled` to
  that token: the first decode step) and `emit_ms` (request start to the first SSE event carrying model output, after
  the parser; streaming only). `-` when not reached. `first_token_ms` is the TTFT that measures the service: it
  excludes the client's transport and the model's content (thinking or not); `emit_ms − first_token_ms` is the
  parser's hold-back (e.g. a DSML tool-call prefix).
- Expert paging per request (V7; the backend's optional `done.stats`): when the backend reports Expert-store
  statistics, the log line carries one token per TP rank right after `class=`, before the outcome:
  `xs<r>=d:LOOKUPS/HITS/MISSES/MISS_MB/STALL_MS,p:LOOKUPS/HITS/LATE/STREAM_MB/STALL_MS,io:BULK_BUSY_MS,lim:PAUSES/THROTTLED_MS`
  (decode = per-layer `acquire_set` of the owned routes, HITS including ring hits; prefill = layer-major streaming,
  HITS = LRU hits plus Blocks prefetched in time, LATE = prefetched Blocks the prefill waited for; MB = 10^6 bytes;
  `xs1=-` when rank 1 could not be reached). `/healthz` `expert_store` holds the backend's latest cumulative
  `total` and the `last_request` counters of both ranks (all fields; `null` before the first `done`).
  `MIRAGE_MOCK_STATS=1` makes the mock backend report a fixed object of the same shape.
- Side requests (Claude Code's `x-claude-code-request-class: auxiliary`) on a backend with more than one slot run
  where they save the most prefill overall: the prefix they reuse in a slot, minus the main-conversation history
  they would evict there, which the conversation must recompute on its next turn. On an exact-rollback backend a
  prompt suggestion (the whole conversation plus one message) therefore shares the main slot (the next main turn
  restores a checkpoint and drops only its tokens), while an unrelated side request (a title) or one sharing less
  than half of the history (e.g. only the system/tools block of a longer conversation) runs in the side slot,
  where later side requests then reuse that block. On a recompute backend any side request in the main slot costs the
  conversation a full replay, so side requests stay out of it unless only the main slot fits. Ties go to the
  smallest slot that fits. `/healthz` marks the slot holding a main conversation (`"main": true`) or a
  subagent's (`"agent": "<id>"`). The evicted history counts for any conversation (main thread or subagent).
- Subagents (V11e, `engine.rs` `plan`). Claude Code sends `x-claude-code-agent-id` on every request of a subagent it
  spawned (the Agent tool; request class `subagent`, or `compaction` / `auxiliary` for that subagent's side
  requests) and never on the main thread's. Slot 0 is the main slot; the others are side slots. A slot's owner is
  set by the last main-class request on it (main thread, subagent id, or none). A subagent's main-class request runs
  in the side slot it owns; a new subagent takes a side slot nobody owns (empty, or holding only side requests),
  then the least recently used one, keeping the prefix it shares there. Subagents of one type share the
  system/tools block, so recycling a slot restores its shared-prefix checkpoint (Claude Code 2.1.283: about 9.3K of a
  subagent's 11.1K first-turn tokens), and a slot's longest common prefix only breaks ties after LRU. Admission keeps
  a subagent within the side window (below), so it never takes slot 0 while side slots exist. The main thread prefers reuse, then slot 0 (a new conversation replaces
  slot 0's, never a subagent's), then the largest slot. Side requests use the cost model above. The log class is
  `agent` for subagent requests. A `fork` subagent (agent type `fork`) inherits the main conversation, so in its
  own side slot its first turn recomputes that history; forking a slot (below) would remove that cost.
- Context windows (v11h, `v4_service.rs` `admit`). The main conversation's window is the main slot (`/healthz`
  `max_positions`, 1,048,576 on the 1M Plan), which `connect` and the e2e harness advertise as
  `CLAUDE_CODE_MAX_CONTEXT_TOKENS`. Claude Code applies that one setting to its subagents too, so the service bounds
  a subagent (any request with `x-claude-code-agent-id`, whatever its class) by the side slot's window
  (`engine.side_capacity()`, 131,072): when its prompt plus an output reserve, min(`max_tokens`,
  `MIRAGE_SIDE_OUTPUT_RESERVE` = 8,192), exceeds the side slot, the request is refused before prefill with
  Anthropic's 400 `invalid_request_error` "prompt is too long: N tokens > 122880 maximum" (OpenAI shapes:
  `context_length_exceeded`) and logged as `kept=0 slot=- class=agent refused: side window 131072 (output reserve
  8192): ...`; otherwise its `max_tokens` is clamped to the side slot. Claude Code 2.1.283 answers with a reactive
  compaction of that subagent (request class `compaction`, `x-claude-code-compaction: reactive`, the subagent's agent
  id, so it runs in the subagent's side slot; the gap N - maximum sizes what it summarizes) and the subagent goes on
  from its summary. Before v11h such a request ran in slot 0 (no side slot fit prompt + `max_tokens`) and evicted
  the main conversation, whose next turn recomputed its whole history. Main-thread and side requests (no agent id)
  keep the main window. `/healthz` exposes the policy as `"side_window_policy": "refuse"` (`"none"` without side
  slots) and `"side_window": 122880`; `connect` and the e2e harness advertise `max_positions` only when it is
  present, else at most 131,072 (an older service would run an oversized subagent in slot 0). A compaction request reuses only the system/tools block in the mock run (11,152 of 103,225
  tokens: the rendering diverges at the first assistant turn), so one subagent compaction costs about one
  side-window prefill plus the summary's decode. Known limit: a `fork` subagent inherits the main conversation; once
  that exceeds ~122K tokens its first request is refused and Claude Code compacts the fork's copy.
- `MIRAGE_DUMP_PROMPTS=<dir>`: per request the official message list, options and the rendered prompt (the input
  of the transcript fixtures below). Contains prompts.
- Backend death: the backend counts as dead when its stdout ends, writing its stdin fails, or the process exits.
  The service reaps the process and logs its exit status (`[mirage] model backend exited (exit status: 1)`), which
  also covers another process keeping the backend's stdout open. The in-flight request then fails at once
  (streaming: an `error` event, Anthropic type `overloaded_error`; otherwise Anthropic 529 / OpenAI 503 with
  `retry-after: 5`), `/healthz` answers 503 with `"status": "backend_down"` and `backend_failure`, and every new
  request is refused the same way with the reason. The service does not restart the backend. A backend `error`
  event is not death: the request fails as `api_error` and later requests are served.
- Stall watchdog, for a backend that stays alive but stops answering. After `MIRAGE_BACKEND_STALL_WARN_S`
  (default 60) with no event on a running request, the service logs the silence, whether the request was written
  to the backend and its last event. With `MIRAGE_BACKEND_STALL_S` (default off; `v41_serve_tp2.sh` sets 600) it
  then declares the backend dead, as above.

## Tests

`cargo test` (96 by default, 8 opt-in): encoder units and the official fixtures (`tests/dsv41_fixtures.rs`),
`pyjson` (Python float repr, `json.loads` rules), model cards, mock profiles and checkpoint emulation, scripted
tasks keyed on user turns only and scripted compactions, engine (including the side-request policy on exact and
recompute backends, subagents in their own side slots with LRU recycling, slot 0 only when no side slot fits, forks of new
conversations from a slot sharing their prefix), mock fork emulation, Expert-store statistics (V7), splice,
protocol, HTTP tests for both cards
(V4.1 prompt rendering, DSML round trips, echoed Edit defaults spliced, effort defaults and cap, mid-conversation
system, Codex-shaped Responses, checkpoint restore on the `v41-serve` profile, the auxiliary slot, side requests
sharing the main slot only when they extend it or share most of it, the slot/class log fields, abandoned
requests logged, the memory floor, three subagents with `x-claude-code-agent-id` on side slots 1-3 with
class `agent` while the main thread keeps slot 0, the second and third forking from the first's shared system
block, a subagent bounded by the side window: refused as too long with the main slot untouched and logged, the same
prompt served on the main thread, `max_tokens` clamped to the side slot), the stdio mock (target, S1 and V4-0731 readiness, a fork over the pipe),
backend death (`tests/backend_death.rs`: exit, a child holding stdout open, SIGKILL, the HTTP errors, service
after an `error` event, stall warning and limit).
Opt-in: `MIRAGE_TEST_TOKENIZER_V41` (and `MIRAGE_TEST_TOKENIZER` for V4-0731) run the real-tokenizer tests;
`MIRAGE_TEST_DSV41_FIXTURES=file.json` checks more official renderings (e.g. real prompts captured with
`MIRAGE_DUMP_PROMPTS` and rendered by `generate.py`). Also passes with Rust 1.94 on the Head (aarch64).
C++ (host): `mirage_deepseek_v41_session_state_test` (V4.1 layout, budgets of a 131,072-position side slot and
the swap scratch, three side slots switched in any order), `mirage_deepseek_v4_session_state_test` (toy model:
three side slots with interleaved turns, own checkpoints and rollbacks, main untouched, full-reset loss
accounting, forks), `mirage_tp2_serving_test` (the startup line's Rule-H fields, FORK replayed on rank 1),
`mirage_session_backend_service_test` (`fork_from`: digest against the source, capacity of the target, replay,
lost source, readiness, the wire field).

## End-to-end harness and bench (V12, scratchpad)

Derived from the M9 harness: `v41_agent_e2e.sh` (targets `--mock`, `--url`, `--ssh-head`), `v41_e2e.py`
(sessions smoke-*, cc-report, cc-bugfix, cc-resume, cc-aux with an auxiliary-slot probe, cc-subagents, cx-report,
cx-bugfix, cx-resume, cc-20turn: 20 `claude -p --resume` invocations with reads, edits, commands and memory
questions, and the 1M-window sessions (set `context`, part of `long`): cc-long1m reads ten ~19K-token files in the
main conversation (to ~196K tokens; pass: the last file's codeword, peak prompt > 131,072 on slot 0, no
compaction, no error, every turn reuses the previous prompt) and cc-bigsub has one subagent read nine such files
(pass: the codeword, the subagent refused as too long, a compaction request with its agent id, the subagent
continuing after it, no subagent request on slot 0, the main thread resuming on slot 0 with its history)),
`v41_proxy.py`, `v41_prefill_bench.py` (cold TTFT at 2K/8K/15K/32K/128K; later turns n = 20/300/2,000 on a 15K
conversation; decode at 16K and 64K; the §4.4 targets U1-U3), `v41_memwatch.sh` (Memory Rule H watchdog log at
4 Hz against 16/12/8 GiB), `v41_mock_serve.sh`, `v41_remote_mock.sh`, and `v41_serve_tp2.sh` for the main session
(`check`, `start`, `stop`, `status`, `connect`, `bench`, `e2e`, `build-service`, `install-backend`; `V41_MODE`
`tp2` or `loopback`, below) with the one-command wrapper `v41_loopback.sh`. The service script keeps
everything under a persistent root (default `/data/mirage`: service binary, backend bundle, key path, tokenizer,
logs, toolchain and registry; `/tmp` is emptied at boot). `install-backend BUILD_DIR` creates the self-contained
backend bundle `bin/<tag>/` on each host from its build tree: the binary, `libnccl.so.2` and
`libcute_dsl_runtime.so` from the persistent build inputs (`buildenv/`), and any other library the binary links
that the runtime image lacks (from the build tree or the build inputs, when exactly one file of that name exists).
`ldd` inside the runtime image, with the bundle first on `LD_LIBRARY_PATH` and no `/tmp` mount, must resolve every
dependency inside the bundle or the system directories (only the driver's `libcuda.so.1` is left to the container
runtime); `MANIFEST.sha256` records the bundle. The containers mount it read-only, first on `LD_LIBRARY_PATH`, which
overrides the binaries' `/host-tmp` RUNPATH. Each rank's V2 stage is mounted read-only at its own path, with the
payloads its `mounts.json` lists (Expert pack, Engram shards) bind-mounted read-only over the Package's 0-byte
placeholders (`--mount`, so a missing source fails instead of being created). `check` verifies every asset on both
hosts: the bundle against its manifest, and each rank's Package, which it reads in a root container (the stage files
are root-only) and then mounts exactly as the backend will, comparing every mounted size with `mounts.json`, and
it checks Rule H (below). It fails with the missing paths. `V41_SIDE_SLOTS` (3), `V41_SIDE_POSITIONS` (131,072)
and `V41_CED` (1) set the backend's side slots and CED, and the check counts the side slots. `start` takes the
mounts and the footprint from the
check, drops caches and compacts memory on the hosts it uses, requires `MemAvailable >= footprint + 16 GiB` on each
(so H1 still holds once the backend is up), starts rank 1 (TP2), then the service with rank 0 as its stdio backend,
and runs the watchdog. The service runs with `MIRAGE_REASONING_EFFORT_CAP=low`.

**Rule H per host.** Following V2's H1 (`src/mirage/rule_h.py`), `check` sums, for every rank that runs on a
host, the steady terms of its stage's `memory-budget.json`, the Expert streaming ring and its activation's Expert
slots times the slot size; with two ranks on one host it adds the larger activation transient once (the second
rank activates on top of a steady first rank, and each loader knows only its own ceiling). The sum must fit
`MemTotal - 16 GiB - X_ext` (the budgets' measured external baseline). The Rule-H-sized v2b rank-0 activation
fits the Head exactly (102.89 of 102.90 GiB).

**Head-only loopback** (`V41_MODE=loopback`, `v41_loopback.sh`). While the Worker is unavailable, both ranks run in
one backend process on the Head GPU: `mirage_deepseek_v41_serve RANK0_ACTIVATION --serve-session --loopback
RANK1_ACTIVATION` (host-emulated collectives; the container has no network, no RDMA devices and no NCCL
environment). The ranks use sibling activations whose Expert caches let both fit one host; the default pair is
V3's `activation-v3gate-1024.json` in `rank0-p131072-v2b` and `rank1-p131072-v2b-headdev`: 35.53 + 34.53 GiB + a
7.03 GiB transient = 77.10 GiB <= 102.90 GiB (the Rule-H-sized pair, 213.74 GiB, is refused). The Worker is never
contacted. `v41_loopback.sh check|start|stop|status|connect|e2e|bench` are the one-command forms.

**Using the service from Claude Code.** The service listens on the Head's 127.0.0.1 only. Forward its port over
your usual SSH access to the Head (`ssh -N -L 18971:127.0.0.1:18971 <head>`, kept running), then start `claude`
with the environment below (the e2e harness uses the same; `connect` prints it with the served window from
`/healthz`):

```sh
export ANTHROPIC_BASE_URL=http://127.0.0.1:18971
export ANTHROPIC_AUTH_TOKEN=mirage-local   # any value: the service needs no key unless MIRAGE_API_KEY is set
export ANTHROPIC_MODEL=deepseek-v4.1-flash ANTHROPIC_SMALL_FAST_MODEL=deepseek-v4.1-flash
export ANTHROPIC_DEFAULT_OPUS_MODEL=deepseek-v4.1-flash ANTHROPIC_DEFAULT_SONNET_MODEL=deepseek-v4.1-flash
export ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4.1-flash CLAUDE_CODE_SUBAGENT_MODEL=deepseek-v4.1-flash
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576  # the served max_positions (/healthz): the main slot
export CLAUDE_CODE_ATTRIBUTION_HEADER=0 CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 CLAUDE_CODE_GATEWAY_HINT_HEADERS=1
export API_TIMEOUT_MS=3600000 CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000
export DISABLE_TELEMETRY=1 DISABLE_ERROR_REPORTING=1 DISABLE_AUTOUPDATER=1 DISABLE_BUG_COMMAND=1
```

Claude Code 2.1.283 with exactly these settings, through such a forward, was checked against the service on the
Head with the mock backend.

Mock results (real V4.1 tokenizer, `v41-serve` profile, 500 µs/token prefill, 30 ms/token decode): 12/12
sessions pass, 80/80 log lines joined, no egress. In cc-subagents, Claude Code's Agent tool runs three
general-purpose subagents from one message. Their three first requests (11.1K tokens each, the main prompt 14.8K)
arrive together and queue (one generation at a time: 7, 17 and 27 s in the mock). Each subagent keeps its own side
slot, and its second turn reuses its whole history (cached 11,183 of 11,570 tokens). The main thread stays on slot 0
and resumes with 15,145 of 15,746 tokens cached. Every later request recomputes only its new suffix (cc-bugfix
turns 45-162 tokens; the 20-turn
session 33 main requests, 97% of prompt tokens reused, final prompt 18,884 tokens); in cc-aux, Claude Code's
prompt suggestions share slot 0 and the next main turn keeps the main history, and the harness's unrelated title
probe runs on slot 1; new conversations restore a checkpoint (Codex after Claude
Code keeps 7,856 shared tokens and replays 103). The official encoder renders all 98 distinct prompts of these
runs (up to 74.7K characters) byte-identically to the service.

1M-window sessions (v11h, mock, 200 µs/token prefill): cc-long1m passes with the main conversation at 195,615
tokens on slot 0 (11 requests, each reusing the previous prompt, no compaction). cc-bigsub passes: the subagent ran
in side slot 1 up to 119,972 tokens, its next request (137,961 tokens) was refused ("> 122880 maximum"), Claude
Code sent a reactive compaction with the subagent's agent id (103,225 tokens, slot 1), the subagent continued from
its summary (46,678 tokens, slot 1), and the main thread resumed on slot 0 with 15,005 of 15,225 tokens cached. The
same session against the v11g service: the subagent moved to slot 0 at 101,919 tokens (prompt + `max_tokens`
32,000 no longer fit a side slot) and ran there up to 174,175 tokens; the main thread's next turn found its history
gone (0 of 15,218 tokens cached).

Egress: every CLI talks only to the harness's proxy and to an egress blackhole that refuses and logs anything
else. Claude Code makes no other connection. Codex 0.157.1's plugin marketplace sync was the only startup
egress (per invocation: CONNECT github.com, api.github.com and twice chatgpt.com, all refused); the harness now
sets `[features] plugins = false`, with which Codex makes none.

## CED in serving (V11e)

The serving prefill (`prefill_bindings.cpp` `serving_config`) runs V8's exact decoder-cone skipping by default:
decoder layers 20-39 compute only the rows that a checkpoint or the run's end state can see, which is bit-exact by
construction. V8's TP2 gate and loopback runs at N = 300, 3,000 and 3000:300 matched scalar decode. `MIRAGE_V41_CED=0`
turns it off (anything but `0`/`1` is refused), and the ready line prints `ced=1|0`. The state-only end (no decode
step, as serving runs it) has not yet been checked on the real model. V8's `v8e` gate covers it at the next gate
window. Planner row-layers for cold prompts, served as the replica serves them (runs of up to 32,768 tokens, the
last token as a decode step, checkpoints every 8,192 plus the shared-prefix and turn points):

| prompt | FFN row-layers, CED off -> on | attention row-layers | Expert prefetch per run |
| ---: | --- | --- | --- |
| 2,048 | 0.08M -> 0.07M (-16%) | -14% | 40 -> 39 layers |
| 8,192 | 0.33M -> 0.21M (-37%) | -35% | 40 -> 39 |
| 14,900 | 0.60M -> 0.37M (-38%) | -35% | 40 -> 39 |
| 32,768 | 1.31M -> 0.78M (-41%) | -38% | 40 -> 39 |
| 131,071 | 5.24M -> 3.03M (-42%) | -40% | 40 -> 39 per run, 4 runs |

CED saves compute, not Expert reads: every layer's cone still has enough rows to prefetch its whole owned set.
Loopback streams both ranks' Experts from one NVMe (about 25 s per cold prompt), and there V8 measured -1.6% (N =
300) and -3.5% (N = 3,000). On TP2, the first 14.9K turn (17.6 s) sits about 5 s above the per-host read floor
(about 12.5 s). The exposed compute is what CED shortens, so the expected gain there is a few seconds; it has not
been measured. A loopback window will run a serving A/B: one long prompt with CED on and off, greedy, with
identical tokens and digests required, plus the TTFT difference.

## Decode Expert prefetch and eviction switches (V7g)

V10's §12 replay of the int5 service: about half of the decode misses can be read ahead from the Routers of the
next two layers, and decayed-LFU eviction cuts misses by about 7% at no read cost. Both are off by default and switch
at service start, so the service can A/B them. Speculative reads never change routing or numerics.

| switch | values (default) | what it does |
| --- | --- | --- |
| `MIRAGE_V41_LOOKAHEAD` | `0`, `1` (`0`) | After layer L's one-token Router, a side stream ranks L's Router input with the Routers of L+1 and L+2 (top 6 each). The host reads the ids after enqueueing L's experts and issues this rank's guesses as speculative ring reads. |
| `MIRAGE_V41_LOOKAHEAD_CAP` | `0`-`12` (`1`) | Speculative reads per rank and layer, L+1's guesses first by score. A per-token cap starves the late layers (V10 §13). |
| `MIRAGE_V41_LOOKAHEAD_ASYNC` | `0`, `1` (`1`) | V7h: a speculator thread polls the lookahead and issues the reads, so the decode thread never waits for it. `0` restores v7g's in-line poll. |
| `MIRAGE_V41_LOOKAHEAD_WAIT_US` | `0`-`10000` (`1000` async, `100` sync) | Longest poll for a layer's lookahead; in async mode a newer layer also ends it. If it isn't ready, the previous layer's L+2 guesses are used. |
| `MIRAGE_V41_LOOKAHEAD_DEPTHS` | `12`, `1`, `2` (`12`) | V7h: which of L+1 / L+2 the plugin scores. One depth halves the lookahead's GEMV bytes. |
| `MIRAGE_V41_LOOKAHEAD_OWNED` | `0`, `1` (`0`) | V7h, TP2: each rank scores only its own 192 Experts (half the GEMV bytes) and takes its owned top 6. |
| `MIRAGE_V41_LOOKAHEAD_K` | `1`-`6` (`6`) | V7h: the first K ids of each depth, in score order. Use `3` with `OWNED=1`: V10's oracle puts owned k=3 within 0.4 ms/token of global top-6, while owned k=6 triples the speculative reads. |
| `MIRAGE_V41_SPEC_CHUNKS` | `1`-`16` (`1`) | V7h: speculative reads in that many sequential parts, each queued behind demand again. A miss then shares the drive with one part instead of a whole 18.8 MB Block. |
| `MIRAGE_V41_EVICT` | `lru`, `lfu` (`lru`) | Expert cache eviction. `lfu`: decayed access counts over decode tokens, with a prior from the prewarm profile order. |
| `MIRAGE_V41_LFU_HALF_LIFE` | `1`-`1e6` (`128`) | LFU half-life, in decode tokens. |

**Store rules.**
- Speculative reads go behind every demand read, take only ring slots (or free cache slots), and never evict or wait.
- A guess still queued when its layer is demanded becomes demand.
- A guess still queued after its layer has passed is dropped unread.

**Where to read the results.**
- Per request, the store log line ends with `| spec issued= used= promoted= cancelled= wasted=`.
- The activation line prints `evict=` and `lookahead=`.
- The rank's close line prints `lookahead_ready=` and `lookahead_late=`. These are the evidence for tuning the
  poll.

**A/B plan.**
- Run `LOOKAHEAD=0/1` × `EVICT=lru/lfu` with the route logger on.
- Compare each arm with V10's replay oracle on the same log: `ab_oracle.py --depths 1,2 --topk 6 --cap-layer 1`.
- Price the side stream's bandwidth with the all-hit C1 step, lookahead on and off.

**Prefill routes in the route log (V7i).** With `MIRAGE_V41_ROUTE_LOG=DIR` on rank 0, `routes.bin` also gets one
kind-3 record per prefill FFN layer (one per super-chunk), after the run's kind-2 marker:
`u8 3, u8 layer, u16 n, u32 step, u16 first owned id, u8 on_demand, u8 0, n x (u16 id, u16 rows)`. It lists the
rank's touched owned Experts (owner 0) with the rows routed to each, clipped to 65,535. The record comes from
the driver's host counts right after `route()`, before any block is requested (`PrefillDriver::set_route_observer`).
- Size: about 9 KB for a 50-row turn and 25 KB for a 15K-row turn, against about 0.8 KB per decode token.
- The log's cap applies (`MIRAGE_V41_ROUTE_LOG_MAX_MB`, default 1,024): logging stops at the cap.
- Without the log, no observer is installed: the driver pays one branch per layer.
- `prefetch_eval.read_route_log` puts the records in `Stream.prefill_routes`, keyed by the prefill event. This
  is the input for the prefill-admission replay (M3).

## Store calls for arrival-order prefill and speculative verify (V7j)

Designed with V8 (v8h, lever 1) and V3 (speculative verify, deepseek-v41-speculative-decode.md §3). All are
allocation-free after activation.

**Prefill, completion order (V8's driver).**
- `bool try_acquire_stream(key, lease&)`: pins the key exactly as `acquire_stream` does when its Block is ready now
  (a cache hit or a landed ring read). Otherwise it returns false and reads, waits for and pins nothing.
- `size_t acquire_stream_any(pending, lease&)`: blocks until a key of `pending` is ready, pins it, and returns its
  index.
  - The lowest ready index wins, so traces are reproducible.
  - Every call scans all of `pending` once. An absent, unqueued key gets its on-demand read then, so the wait cannot
    deadlock.
- Driver loop per on-demand layer:
  1. `prefetch(touched)`.
  2. A try pass that submits the hits.
  3. `while (n) { i = acquire_stream_any(pending.first(n)); expert(); pending[i] = pending[--n]; }`
- V6's FFN combines in ascending Expert order, so the arrival order never changes a bit.
- Counting:
  - A prefill lookup counts once per key and layer pass, across `acquire_stream`, `try_acquire_stream` and
    `acquire_stream_any`. Before v7j, `acquire_stream` counted once per call.
  - Each lookup is classified when the key is acquired:
    - `on_demand`: read by a stream call;
    - `inflight` ("late"): a blocking call waited while it was outstanding;
    - otherwise `cache_hits` or `ready`.

**Speculative verify, one lease per layer (`demand_slots` = 1).**
- `acquire_set(keys, required)`:
  - `keys[0, required)` (row 0) behave exactly as `acquire_set`.
  - `keys[required, n)` (rows ≥ 1) are resident-only. A Block that is ready at the call is pinned before any required
    miss or ring promotion picks a victim, and it stays valid until release.
  - Any other key (absent, queued or loading) gets no read, no wait and no promotion. Its entry has a null
    `device_block`; the caller marks the row invalid and drops its routes. Launch validation rejects a route to an
    absent entry.
  - A key that is also in the required part is required.
  - Only required keys change eviction state (LRU touch, LFU access). Resident-only ring hits stay in the ring.
  - If the required misses would find no victim besides the pinned resident-only Blocks, the call fails fast
    (`resource_exhausted`) instead of deadlocking.
- `acquire_resident(keys) noexcept`: `acquire_set(keys, 0)` that never throws and never reads.
  - It returns an empty set when it cannot run: shutting down, no free Demand slot, or no keys or more than
    `max_keys`.
  - Keys the pool does not hold come back absent.
- Model adapter: `PackageRuntimeExpertStore::acquire(slot, demand, required, cancelled)`.
- Counters: `decode.resident_only_lookups` and `decode.resident_only_absent`, one per unique Block that no required
  key names. Required keys count as decode does today.

**Prefill speculation (V7l, for v8h step 2).** `speculate_prefill(candidates, cap)` issues guesses for the next
layer's owned Experts while the current layer computes.
- Placement and counting:
  - It places reads like `speculate`: a free or recyclable ring slot, else a free cache slot.
  - It never evicts the LRU, never steals a protected prefetched block and never pins. It is never queued for a
    slot: it stops at the first key without one and returns the count started.
  - Guesses run in the bulk FIFO behind every read already queued.
  - They are counted in their own group, `prefill_spec` (issued, used, promoted, cancelled, wasted), apart from the
    decode lookahead's `spec`. The per-request store log line prints both.
- Promotion: `prefetch(stream)`, `acquire_stream`, `try_acquire_stream` and `acquire_stream_any` make a still-queued
  guess of their key demand. It moves to the urgent FIFO, and its remaining parts go as demand.
- Staleness: guesses are judged against the consumer's current layer. Decode `acquire_set` and the three stream
  acquire calls set that layer, so a chunked guess (`MIRAGE_V41_SPEC_CHUNKS` > 1) is no longer dropped against a
  stale decode layer. Entering a layer drops, unread, every queued guess for a layer that is not ahead of it (1–2
  layers). Landed unused guesses are recycled like any unprotected ring block and counted as wasted. The driver
  never has to clean up, not even after a whole-set layer or one with no owned rows.

**Prefill hits in the decayed LFU (V7m, `MIRAGE_V41_PREFILL_LFU=s`, default 0, recommended 1).**
- Behaviour:
  - Each prefill stream hit on a cache-resident Block adds s × the current LFU weight to the Block's score,
    once per key and layer pass, through any of the three stream acquire calls.
  - It has no effect with LRU eviction.
  - There is no admission and no change to pinning, placement or victim choice. Ring hits and reads are not
    scored.
  - The serve activation reads it on both ranks (`PackageRuntime::set_prefill_lfu`), and the activation line
    prints `prefill_lfu=`.
- Why (M3 replay of the int11 e2e trace: 69 prefill runs, owner 0):
  - Under decode-only LFU, the prewarmed prompt-hot Blocks that decode never touches stay at their prior and are
    always the eviction victims.
  - Scoring prefill hits keeps them: −17% prefill misses on on-demand turns and −6% decode misses, a net
    +8..10.6 s over the 69 turns (s = 1). Decode after a tool result reuses the Experts the result touched.
  - Admitting prefill misses instead loses (−2..−3.5 s at s = 0.25): every admission evicts one of those prompt-hot
    Blocks, often one that a later layer of the same turn needs.


## Subagent end-to-end plan (real backend)

Prerequisites: a v11e backend bundle (new `V41_TAG`) and service; `check` passes with the side slots counted
(loopback: 2.83 GiB more on the Head; TP2 needs V2's budget or `V41_SIDE_SLOTS=0`).

1. `v41_loopback.sh e2e --sessions cc-subagents,cc-aux,cc-bugfix --timeout 3600`. Pass: the three subagents each on
   one distinct side slot (log `class=agent`), the main thread only on slot 0, and its resume recomputing < 4,096
   tokens. Also no egress, and the memwatch log >= 16 GiB throughout. Record each subagent's first-turn queue wait
   and TTFT (cold, about 11.1K tokens each, served one after another), later-turn TTFT (tool-result suffix only),
   the main thread's resume TTFT, the backend's swap count and the wall time.
2. CED A/B (above) with `V41_CED=0` and `1`.
3. Interactive: the user's own Claude Code session asking for three parallel subagents (Agent tool), watching
   `/healthz` slots (`agent` owners) and the log.

Expected cost: the subagents' first turns dominate. They share about 9.6K of their 11.1K tokens with each other
(9.3K up to the system/tools checkpoint) but only the first 186 characters with the main thread, and the three are
prefilled one after another (about 13 s each on TP2 at the measured 14.9K rate). V11f (below) starts the second
and third from the first one's shared-prefix checkpoint, so they prefill about 1.8K tokens instead of 11.1K.

## Shared-state start for new subagent slots (V11f)

Claude Code's subagents of one type send the same system/tools block (Claude Code 2.1.283: about 9.3K of an 11.1K
first-turn prompt), and a `fork` subagent inherits the main conversation. With V11e each new subagent conversation
still prefilled that block in its empty side slot. V11f starts the slot from another slot's state instead.

- **Protocol** (additive, above): `generate.fork_from = A`; `keep`/`keep_digest` then name a prefix of slot A's
  history, which replaces the target slot's; `done.reused` = R, the source checkpoint the backend restored.
  `backend_ready.fork` advertises it (the C++ engine: when every `SlotModel::supports_fork`, which
  `tp2_serving::ReplicaSlotModel` does).
- **Store** (`SessionStates::fork(target, source, R)`, R = 0 or one of the source's checkpoint positions, at most
  S): the active slot parks in the target's backup (the target's old state is discarded), the source's parked
  prefix is copied into the live buffers (a live source's bytes are there already), and the source's checkpoint
  at R supplies the rings and tails; the target becomes the active slot at position R and keeps a copy of that
  checkpoint as its own first one. Append-only rows above R are the source's dead continuation, rewritten
  before they are read (as after a rollback). Cost: one or two prefix copies (no scratch) and one 5.3 MB
  checkpoint copy; no new memory (backups and checkpoint buffers are V11e's, preallocated per v3ef).
- **TP2**: control-link opcode FORK (256) carries [target, source, R]; rank 0 picks R = `best(source, keep)` and
  both ranks call `fork` with it.
- **Engine policy** (`engine.rs` `commit_plan`): a main-class request that starts a new conversation in its slot
  (the slot's owner differs: a new subagent, or a new main conversation) forks from the slot sharing the most
  prompt tokens when that is at least `MIRAGE_MIN_FORK_GAIN` (default 1024; 0 = never) more than the target
  itself shares, on an exact backend that forks. Side requests keep the V11d cost model. `/healthz` reports
  `fork` (effective: the backend forks and the gain is not 0) and `stats.forks`. The deployment keeps forks off
  (`v41_serve_tp2.sh`: `V41_FORK=0` -> `MIRAGE_MIN_FORK_GAIN=0`) until the real-model gate below passes on the
  bundle; `V41_FORK=1` turns them on.
- **Exactness**: host tests fork on the V4 toy model and continue exactly like a fresh run of the same prefix
  (live or parked source, empty, used or active target, from main longer than S into a side slot, main as the
  target, a fork position inside a compressor group whose source continued past it, rollback to the fork point,
  a target at its checkpoint limit without allocation, full-reset loss accounting after forks); the V4.1 layout
  test checks the bytes (odd position: ratio-2 tails from the checkpoint; the source and main keep theirs). The
  C++ engine test checks the protocol (the source's digest, the target's capacity, replay above the source's
  snapshot, a lost source recomputed, readiness, the wire field); the replica test replays FORK on rank 1. Real
  model gate: `scratchpad/v11/v41_fork_gate.py -- <backend command>`: a fork from an active side slot at an odd
  shared prefix, a fork from the parked main slot with a replay above its checkpoint, each against a fresh run of
  the same prompt (greedy tokens and `done.digest` equal, `reused` = the checkpoint), then the source and main
  continue exactly. It passes against the mock backend; the GPU run is V3's next window.
- **Effect** (mock e2e, real Claude Code prompts, 500 µs/token prefill): in cc-subagents the second and third
  subagents' first turns reuse 9,370 of 11,105 tokens (prefill 1.7 s instead of 11.1 s; the third subagent's
  queue wait 17.2 s instead of 26.6 s). On TP2 at the measured first-turn rate (14.9K tokens in 17.6 s) that is
  about 11 s per forked subagent, about 22 s per wave of three.

## Batched concurrency (later project, design sketch)

Today the backend runs one generation at a time. Concurrent requests queue FIFO, and side slots only keep each
conversation's state. True concurrency means decoding several sequences per step:

- **Decode rows.** One decode step carries B rows (one token per active sequence), each with its own position and
  slot. Attention, the Indexer and the compressors read and append per-row state through a row -> slot map. The
  MoE FFN runs the B rows together, so an Expert read once serves every row routed to it. Decode is bound by Expert
  reads today (11-14 tok/s), so B rows cost far less than B steps.
- **State.** Every slot in a batch must be live at once, so the side slots' parked prefixes become live state
  buffers (the Plan's session state x (1 + N)). The memory is the same as the backups' (0.4 GiB per 131,072-position
  slot and rank), but the slots stop swapping.
- **Graphs.** Decode graphs captured per batch size (1, 2, 4), with per-row positions as inputs. The kernels need a
  batch-invariance gate: each row's tokens must equal its single-sequence decode bit for bit (M-v1 rule).
- **Scheduler** (service engine plus a backend step loop). Iteration-level batching: each step decodes every running
  sequence. A new request's prefill runs as layer-major chunks between decode steps, with a per-step token budget
  so it cannot stall the decoders. Priorities: main thread, then subagents, then side requests. Per-request
  cancellation and the Rule H4 guard stay per sequence.
- **Protocol and TP2.** Protocol v2 already tags events by request id. The new parts are batch membership per step
  and per-request slots. Rank 0 sends each step's batch composition over the control link, and rank 1 replays it
  as it replays commands today.
