# DeepSeek-V4-Flash-0731 agent serving (M5)

Updated 2026-09-29. Module M5 of `deepseek-v4-0731-agent-serving.md`: the serving
layer that lets Claude Code (Anthropic Messages) and Codex CLI (OpenAI Responses)
drive the TP2 V4-0731 runtime, with token-prefix session reuse. No commit/push.

## Status

| Piece | State |
| --- | --- |
| HTTP frontend `deepseek-v4-0731` (Anthropic `/v1/messages` + `count_tokens`, OpenAI `/v1/responses`, `/v1/chat/completions`, `/v1/models`) | Implemented; 47 Rust tests (43 default: unit, HTTP golden transcripts, stdio; 4 opt-in: real tokenizer, C++ interop) |
| Official V4 encoding | Rust port of `encoding/encoding_dsv4.py`; official fixtures 1–3 byte-exact |
| Session engine (prefix reuse, FIFO queue, cancel, splice) | Implemented in Rust (frontend) and C++ (`SessionEngine`, backend side) |
| Backend protocol v2 (sessionful stdio JSON lines) | Rust client + C++ server + Rust mock binary; cross-language interop test passes |
| V4 TP2 driver `--serve-session` | Implemented in `layer0_ffn_model_runtime.cpp` (rank 0 serves, rank 1 follows over an authenticated TCP control link); compiles and links; **not yet run on GPU** |
| Real clients | Claude Code 2.1.283 and Codex CLI 0.157.1 ran full tool round trips against the mock backend (real tokenizer, real stdio backend process) with 100 % prefix reuse per turn |
| Exact rollback + auxiliary slot (M8, `deepseek-v4-0731-session-rollback.md`) | V4 backend reports `rollback: "exact"` (checkpoints of the window ring and compressor tails + bounded replay) and `slots: [N, S]` (a small auxiliary history multiplexed on the one session); host tests pass; TP2 gate `m8_gate.sh` for the main session |

Blocking on other modules: the qualified packages hold 16/256 positions (a
Claude Code request is about 15 K tokens, Codex about 8.6 K), prefill is scalar
(one decode-speed forward per prompt token), and a session could not be
truncated in place (M8 added exact rollback and the auxiliary slot). M5 is
designed so that M2 (capacity), M8 (rollback, slots), M3/M4 (batched prefill)
plug in behind `SlotModel` without frontend changes.

## Architecture

```
Claude Code ── Anthropic /v1/messages (SSE) ──┐
Codex CLI ──── OpenAI /v1/responses (SSE) ────┤  mirage-model-server (Rust, axum; Head host)
other ──────── /v1/chat/completions ──────────┘   ├─ deepseek-recipe: request conversion, output
                                                  │  parsing (reasoning, DSML tool calls), events
                                                  ├─ dsv4.rs: official V4 prompt encoding
                                                  ├─ splice.rs: reuse generated turn tokens
                                                  ├─ engine.rs: slots, LCP keep, FIFO, cancel
                                                  └─ session_backend.rs: protocol v2 over stdio
                                                        │ JSON lines (stdin/stdout of a child)
                    layer0_ffn_model_runtime --serve-session --cluster … (rank 0, Head GPU)
                      SessionEngine + V4SlotModel(ModelSession, graph decode)
                        │ authenticated TCP control link (PORT+1): RESET / RUN / CLOSE
                    layer0_ffn_model_runtime --serve-session --cluster … (rank 1, Worker GPU)
                      follower: replays every step; NCCL all-reduce keeps both in lockstep
```

Files:
- `runtime/services/deepseek_v41_agent/` (crate `mirage-model-server`, now a
  library + two binaries): `src/v4_service.rs`, `src/protocol.rs`, `src/dsv4.rs`,
  `src/splice.rs`, `src/engine.rs`, `src/session_backend.rs`, `src/mock.rs`,
  `src/testing.rs`, `src/bin/mirage-mock-backend.rs`, `tests/*.rs`,
  `tests/fixtures/dsv4/` (official encoding fixtures). V4.1 (`deepseek-v4.1`,
  the default frontend) runs on the same stack through its model card
  (`docs/plans/deepseek-v41-serving.md`); the protocol-v1 V4.1 path is gone.
- `runtime/modules/model_runtime/session_backend_service.{hpp,cpp}` and
  `tests/session_backend_service_test.cpp` (host-only; ASan/UBSan clean).
- `runtime/experiments/deepseek_v4/layer0_ffn_model_runtime.cpp`:
  `--serve-session` mode (`SessionLink`, `V4SlotModel`, follower).

## Protocol layer

All three APIs go through `deepseek-recipe` conversion into one `Conversation`,
the official V4 renderer, tokenization, the engine, and the `deepseek-recipe`
stream processor, which turns generated tokens back into reasoning, text and
structured tool calls and then into each protocol's events.

Encoding (`dsv4.rs`, port of `encoding_dsv4.py`, SHA-256 `abc0d261…`):
BOS, system text (+ `## Tools` block with the DSML format and JSON schemas,
+ response format), `<｜User｜>` turns with merged `<tool_result>…</tool_result>`
blocks sorted by call order, assistant turns `{reasoning}</think>{content}\n\n<｜DSML｜tool_calls>…<｜end▁of▁sentence｜>`,
generation prefix `<｜Assistant｜><think>` (thinking) or `<｜Assistant｜></think>` (chat).
`drop_thinking` follows the official rule: earlier reasoning is dropped only
when no tools are declared (agent requests always declare tools, so all
reasoning stays, which also keeps the prompt an extension of the history).
Differences from the upstream `deepseek-recipe-encoding` V4 renderer, which is
still used for V4.1: it never drops thinking and defaults to the `high` effort
prefix; the official file defaults to `low` (no prefix). Deviations from the
Python file (outside its test cases) are listed in the module header.

Thinking and effort: thinking follows the request (`thinking.type`
enabled/adaptive/disabled, OpenAI `reasoning_effort`/`reasoning.effort`, `none`
disables), else `MIRAGE_DEFAULT_THINKING` (default on); `MIRAGE_THINKING=on|off`
forces it. Effort maps `low|medium|minimal → low`, `high|xhigh → high`,
`max|ultra → max`; unspecified uses `MIRAGE_DEFAULT_REASONING_EFFORT` (default
`low`); `MIRAGE_REASONING_EFFORT_CAP` caps it. Claude Code sends
`output_config.effort: "high"` on every request for unrecognized model IDs,
which selects the long "Absolute maximum" prefix; set the cap to `low` for
interactive use until decode and prefill are faster. Sampling (M7,
`deepseek-v4-0731-sampler.md`): `temperature`/`top_p` (all APIs), `top_k`
(Anthropic) and `seed` (Chat) are passed to the backend; omitted values use
`MIRAGE_DEFAULT_TEMPERATURE` (1.0) and `MIRAGE_DEFAULT_TOP_P` (0.95), the model
card's agent settings; temperature 0 is greedy.

Tool calls: the model's DSML block is parsed incrementally (reasoning and
tool-call markup across arbitrary token boundaries, verified with the real
tokenizer) into Anthropic `tool_use` + `input_json_delta`, Responses
`function_call` + `function_call_arguments.delta`, or Chat `tool_calls` deltas;
`stop_reason`/`finish_reason` become `tool_use`/`tool_calls`. Parallel calls
are several invokes in one block.

Normalization for real clients (`protocol.rs`, before the strict
deserializers): Anthropic `custom` tool type accepted, server/built-in tool
types dropped with a `tool_choice` naming them, unknown content blocks become
`[Unsupported <type>]` text in user turns and are dropped from assistant turns,
unknown `thinking`/`effort` spellings dropped, the Claude Code attribution
system block (`x-anthropic-billing-header…`) stripped (`MIRAGE_STRIP_ATTRIBUTION`);
Chat `developer→system`, `max_completion_tokens`, `reasoning→reasoning_content`;
Responses freeform custom tools other than `apply_patch` become `{input}`
functions and are reported back as `custom_tool_call`, `previous_response_id`
rejected (no server storage), unknown enum spellings dropped. Images become
`[Unsupported image]` (the official spelling for non-text tool results) or are
rejected with `MIRAGE_IMAGE_POLICY=reject`; the checkpoint has no vision input.

Streaming: SSE starts immediately with a keepalive; `message_start` (or the
first Responses/Chat chunk) is sent when the backend reports the prefill done
(`prefilled`), because only then are the cache hits exact: with checkpoint
rollback (M8) the backend may restore below the kept prefix and replay the
rest, and `cache_read_input_tokens` / `cached_tokens` report the tokens it did
not recompute (`prefilled.reused`), not the kept prefix (M8b). Keepalives
cover the queue and the prefill. Keepalives every `MIRAGE_SSE_KEEPALIVE_MS` (5000):
Anthropic `event: ping` (Claude Code aborts after 20 s without bytes on a
started stream), Responses `{"type":"keepalive"}` events (Codex resets its
`stream_idle_timeout_ms` only on events, not SSE comments; unknown types are
ignored), Chat empty-`choices` chunks or comments (`MIRAGE_CHAT_KEEPALIVE`).
Mid-stream failures end with a protocol error event (`event: error`,
`response.failed`, `data: {"error":…}`), never a bare connection drop.

Errors and limits (window = backend slot capacity):
- Prompt ≥ window: Anthropic 400 `invalid_request_error` "prompt is too long: N
  tokens > M maximum" (Claude Code's reactive compaction wording); Chat 400
  `context_length_exceeded`; Responses streaming `response.failed` with code
  `context_length_exceeded` (Codex maps it to ContextWindowExceeded, no retry),
  non-streaming 400.
- Prompt + max_tokens > window: `max_tokens` is clamped to the free window by
  default; `MIRAGE_STRICT_MAX_TOKENS=1` returns the Anthropic "input length and
  `max_tokens` exceed context limit: a + b > c" wording that Claude Code retries
  with a smaller budget. Missing `max_tokens` uses `MIRAGE_DEFAULT_MAX_TOKENS`
  (8192); all are capped by `MIRAGE_MAX_TOKENS_CAP` (65536).
- Queue full (`MIRAGE_QUEUE_DEPTH`, 16): Anthropic 529 `overloaded_error`
  (retried by Claude Code), OpenAI 503 `server_is_overloaded`; `retry-after: 5`.
- Backend gone: 503; every later request fails until the service restarts.

Other endpoints: `/v1/messages/count_tokens` renders and tokenizes exactly like
`/v1/messages`; `/v1/models` returns a superset of the OpenAI and Anthropic
shapes; `GET|HEAD /api/hello` answers Claude Code's warm-up; `/healthz` reports
slots, queue and cache statistics. Optional auth `MIRAGE_API_KEY` (`x-api-key`
or `Authorization: Bearer`). Any model name is accepted by default
(`MIRAGE_ACCEPT_ANY_MODEL`), a `[1m]` suffix is stripped, and responses echo the
requested name. IDs embed the boot time, so tool-call IDs never repeat across
restarts. `MIRAGE_DUMP_REQUESTS=<dir>` writes request bodies for debugging
(contains prompts; credentials are omitted).

## Session reuse

The backend keeps one committed token history per slot (a persistent
ModelSession). The engine mirrors it and, per request: picks a slot (longest
common prefix ≥ `MIRAGE_MIN_REUSE_TOKENS`, then slot size — main requests the
largest, auxiliary requests the smallest that fits —, then conversation affinity
from `x-claude-code-session-id`/`metadata.user_id`/`prompt_cache_key`, then an
empty slot, then LRU; an auxiliary request never evicts the largest history when
another slot exists), sets `keep = min(LCP, prompt_len - 1)` (at least one token
must run to produce the next logits), sends the digest of the kept prefix and
the suffix, and after `done` commits `prompt[..position] + generated[..]`
(position from the backend) and checks the backend's history digest. A desync
empties the mirror, so the next request recomputes instead of reusing wrong
state. Usage reports the tokens that were not recomputed as cache hits
(Anthropic `cache_read_input_tokens`, OpenAI `cached_tokens`).

Committed history semantics: the prompt plus every generated token that was fed
back. On EOS every emitted token was fed (EOS itself was sampled, not fed); on
`max_tokens` or cancel the last emitted token was not fed. The next agent turn
is `old prompt + completion + EOS + new messages`, so it extends the history
and needs no rollback.

Splice (`MIRAGE_SPLICE=structural|exact|off`): after an EOS-terminated turn the
service records the official rendering of the parsed turn and the generated
token ids. When a later prompt contains that assistant body, the recorded ids
are used instead of re-tokenizing. `structural` (default) matches the
canonical form of the turn (M8b): tool-call arguments with object keys sorted,
JSON spacing normalized and arguments equal to the tool schema's `default`
dropped, because clients echo calls in forms the model never wrote (Claude
Code 2.1.283 adds `"replace_all": false` to every Edit call; that forced a
rollback per Edit turn before). This removes divergences from non-canonical
BPE merges, parser-trimmed newlines around `</think>` and JSON spacing in tool
arguments, which would otherwise force a rollback at the start of the last
turn. `exact` splices only if the ids decode to the rendered text. Segment-wise
tokenization equals whole-prompt tokenization for this tokenizer because every
boundary is at an added token (verified on the real tokenizer).

Measured with real clients (mock backend, real tokenizer): Claude Code
2.1.283, 4 requests, 3 `Read` tool round trips: turn k reused exactly the whole
turn k−1 history (15,098/15,149, 15,207/15,264, 15,322/15,379 prompt tokens).
Codex 0.157.1, 3 requests: 8,675/8,808 and 8,855/8,989. Claude Code keeps the
per-turn `<total_tokens>` system messages in place (only their block form
changes), so the rendered prefix is stable.

Queue and cancellation: one generation at a time (tokio's fair semaphore, FIFO).
A client that disconnects while queued leaves the queue; one that disconnects
while running (or a stop sequence) cancels the backend, which stops at the next
forward-step boundary and commits what ran. A retry of the same request then
resumes from the kept prefix instead of restarting the prefill.

Side requests: with one slot, a request unrelated to the cached conversation
evicts it. Claude Code in `-p` mode sent none; in interactive mode it may send
titles/classifiers (`x-claude-code-request-class: auxiliary` with
`CLAUDE_CODE_GATEWAY_HINT_HEADERS=1`). The V4 backend now serves a second, small
slot (M8: `slots: [N, S]`, `MIRAGE_V4_AUX_POSITIONS`, default 32768): auxiliary
requests take the smallest slot that fits (and never the largest history when
they cannot reuse it), main requests the largest, so side requests no longer
evict the main history; one larger than S still runs on the main slot.

## Backend protocol v2

One JSON object per line; requests on stdin, events on stdout, logs on stderr.

```
→ {"schema_version":2,"op":"generate","request_id":"r1","slot":0,"keep":K,
   "keep_digest":"<16 hex>","append":[ids],"eos_ids":[1],"max_new_tokens":N
   [,"sampling":{"temperature":T,"top_p":P,"top_k":K,"seed":S}]
   [,"rollback_points":[p,...]][,"fork_from":A]}
→ {"schema_version":2,"op":"cancel","request_id":"r1"}
← {"schema_version":2,"event":"backend_ready","model":"deepseek-ai/DeepSeek-V4-Flash-0731",
   "vocab_size":129280,"slots":[{"max_positions":P}],"rollback":"recompute|exact","prefill_chunk":C,
   "sampling":true|false,"rollback_points":true|false,"fork":true|false}
← {"event":"prefilled","request_id":"r1","reused":R,"position":p}   (then token events)
← {"event":"progress","request_id":"r1","position":p}               (about 1/s during prefill)
← {"event":"token","request_id":"r1","token_id":t}
← {"event":"done","request_id":"r1","stop_reason":"eos|max_new_tokens|cancelled",
   "position":P,"reused":R,"digest":"<16 hex>","completion_tokens":n,"forward_steps":s
   [,"sampling":{…echo…}]}
← {"event":"error","request_id":"r1","message":"…"}                 (slot is empty afterwards)
```

Rules: requests run in order; `cancel` may arrive at any time and takes effect
at the next forward step; `keep ≤ |history|` and the digest (FNV-1a 64 over
little-endian u32 ids) must match, else `error`; `keep + |append| +
max_new_tokens − 1 ≤ max_positions`; rollback to `keep` restores what the
model can in place (exact truncation, or with `"rollback":"exact"` a checkpoint
at R ≤ `keep` followed by a replay of `history[R..keep]`), otherwise resets and
replays `history[..keep]`; `reused` in `prefilled`/`done` is the number of kept
tokens that were not recomputed (R); prompt tokens run state-only except the
last; every error empties the slot and the frontend does the same. `sampling` is optional (absent or temperature 0: greedy) and is sent
only to a backend whose `backend_ready.sampling` is true; the draw for the token
at absolute position p depends only on the logits, the parameters and p.
`rollback_points` (M8b, at most 16, sent only to a backend whose readiness
has `"rollback_points": true`) are absolute prompt positions of message
boundaries other conversations are likely to share: the frontend names the
end of the leading system/tools block and of the first user message (with the
real tokenizer and Claude Code 2.1.283: 12,766 and 14,937 of a 14,939-token
first prompt); the engine forwards those inside the suffix it runs to
`SlotModel::mark_rollback_point(p, shared_prefix)`, and the V4 target keeps a
checkpoint there, so a new conversation sharing that prefix restores it
instead of recomputing from position 0. `fork_from` (V11f, sent only to a
backend whose readiness has `"fork": true`): `keep`/`keep_digest` name a prefix
of slot A's history (A ≠ `slot`), which replaces the slot's own; the backend
starts the slot from A's state at A's best checkpoint R ≤ `keep`
(`SlotModel::fork_from`; the V4/V4.1 target copies A's side-slot-sized state
prefix and that checkpoint's rings and tails) and replays A's
`history[R..keep]`; `reused` is R; A keeps its history. A lost source, or a
target without forks, recomputes the kept prefix (R = 0).

## Backend seam (C++)

`mirage::model_service::SlotModel` is the only thing a target implements:
`max_positions()`, `max_run_tokens()`, `reset()`, `truncate(position) -> R`
(the prefix length R ≤ position the state holds afterwards: exact, a snapshot
below it, or 0 after the default reset; the engine replays `history[R, position)`),
`run(tokens, want_greedy) -> token`, and optionally `supports_sampling()` /
`set_sampling(params)` (called at the start of every request),
`mark_rollback_point(position)` (the history length before a request's final
prompt token) and `state_lost()` (the engine recomputes the kept prefix).
`SessionEngine` owns histories, digests,
keep/rollback/prefill/decode/cancel; `serve_session_stdio` owns the wire.

V4 today (`layer0_ffn_model_runtime.cpp --serve-session`): each rank opens one
ModelSession for the process lifetime and prepares the device graph
(`MIRAGE_V4_DEVICE_GRAPH`). Rank 0 wraps it in `V4SlotModel` and serves stdio;
before every forward it sends `RUN{token, want_greedy, position, previous
token, [sampling]}` (and `RESET`/`CLOSE`, M3b `CHUNK`, M8 `TRUNCATE`/`CHECKPOINT`/`SELECT`;
`deepseek-v4-0731-session-rollback.md` §2.5) over a dedicated authenticated TCP connection on
`PORT+1` (HMAC with the cluster key; poll-based, so an idle Worker does not
spin, unlike the RDMA peer). Rank 1 replays each step and checks the position
and that both ranks produced the same token (greedy or sampled); any mismatch
aborts both.
Each step synchronizes before and after the pageable token upload (the session
stream is non-blocking). Prompt tokens use `run_state_only(1)` when the Package
supports it (`MIRAGE_V4_SESSION_FULL_PREFILL=1` disables). The close proof is
the step count, which both ranks must agree on. Launch both ranks with the same
arguments as `--generate`, replacing `--generate ACTIVATION TOKEN N` with
`ACTIVATION --serve-session`; the Worker must start first.

Contract needed from other modules:
- M2: `max_positions` ≥ the target window (the service reports and enforces
  whatever the Package admits). Rollback: done in M8
  (`deepseek-v4-0731-session-rollback.md`): generic `ModelSession::state(i)` +
  `set_position(p)`; V4 checkpoints of the window ring and tails, restore + replay
  (exact under contract R); `TRUNCATE` (opcode 3) replayed by the follower;
  `backend_ready.rollback` is `exact`.
- M3/M4: batched prefill `run(M)` at any position with the token port sized M;
  `V4SlotModel::max_run_tokens()` returns M, `run()` uploads M tokens, calls
  `run_state_only(M)`/`run(M)` and reads the last greedy row; the control link
  carries a whole chunk in one frame, up to 16,384 ids (M8b; the arena admits
  `MIRAGE_V4_PREFILL_CHUNK` up to 16384 rows at ~340 KiB per row and rank, 2.66
  GiB at 8192; M4's M-row FFN is ~1.7x cheaper per token at 8192 rows than at
  2048). `SessionEngine` already chunks prefill by `max_run_tokens()`; chunks
  also end at checkpoint-interval multiples and rollback hints.
- M1: continuation equivalence: scalar prefill + decode continuation is the same
  M=1 step sequence as one long run, so a continued session matches a fresh one
  bit for bit; batched prefill must meet M1's contract at chunk boundaries.
- Side requests: done in M8 as a second logical slot multiplexed on the one
  ModelSession (`slots: [N, S]`; a second ModelSession would need a second full
  state or a second Plan/Runtime sharing the weights).

## Deployment

Service (Head host; Rust toolchain in `/tmp/mirage-rustup-home`, see commands):
```
MIRAGE_FRONTEND=deepseek-v4-0731
MIRAGE_TOKENIZER=<model dir>/tokenizer.json          # SHA-256 8f9f37ca… pinned
MIRAGE_BACKEND=<wrapper that execs `docker run -i … <harness> ACTIVATION --serve-session --cluster …`>
SERVER_ADDR=<tailnet ip>:8888   MIRAGE_API_KEY=<secret>   MIRAGE_REASONING_EFFORT_CAP=low
# sampling defaults (model card agent settings; 0 = greedy): MIRAGE_DEFAULT_TEMPERATURE=1.0
# MIRAGE_DEFAULT_TOP_P=0.95 [MIRAGE_DEFAULT_TOP_K, MIRAGE_DEFAULT_SEED, MIRAGE_FORCE_GREEDY=1]
```
`MIRAGE_BACKEND=mock` runs an in-process mock; `mirage-mock-backend` is the
same mock as a protocol-v2 child process (`MIRAGE_MOCK_TOOL=name|{args}`,
`MIRAGE_MOCK_TOOL_TURNS`, `MIRAGE_MOCK_REPLY`, `MIRAGE_MOCK_SLOTS`, delays).

Claude Code:
```
ANTHROPIC_BASE_URL=http://<head>:8888  ANTHROPIC_AUTH_TOKEN=<secret>
ANTHROPIC_MODEL=deepseek-v4-flash      ANTHROPIC_DEFAULT_HAIKU_MODEL=deepseek-v4-flash
CLAUDE_CODE_MAX_CONTEXT_TOKENS=<backend max_positions>   # or ANTHROPIC_MODEL='deepseek-v4-flash[1m]' at 1M
CLAUDE_CODE_ATTRIBUTION_HEADER=0  CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1
CLAUDE_CODE_GATEWAY_HINT_HEADERS=1  API_TIMEOUT_MS=3600000  CLAUDE_STREAM_FIRST_BYTE_TIMEOUT_MS=1800000
```
With `ANTHROPIC_AUTH_TOKEN` set, background tasks use the main model name.
Claude Code prints `[claude-code:unrecognized_model]` for custom IDs; harmless.

Codex (`~/.codex/config.toml`; `wire_api = "chat"` was removed in 0.157):
```toml
model = "deepseek-v4-flash"
model_provider = "mirage"
model_reasoning_effort = "low"
model_context_window = 131072          # the backend's max_positions
[model_providers.mirage]
name = "Mirage DeepSeek-V4-Flash-0731"
base_url = "http://<head>:8888/v1"
wire_api = "responses"
env_key = "MIRAGE_API_KEY"
stream_idle_timeout_ms = 3600000
```
Codex 0.157 sends `exec_command`/`write_stdin`, a `namespace` tool
(`multi_agent_v1`), goal tools and `web_search` (ignored), reasoning
`{effort, summary}`, `include: ["reasoning.encrypted_content"]` (no encrypted
reasoning is produced; plaintext `reasoning_text` round-trips), and
`prompt_cache_key` (used as slot affinity).

## Tests

- Rust (`cargo test`, 43 default + 4 opt-in): `dsv4` official fixtures 1–3 and
  upstream agreement; engine keep/rollback/queue/cancel/desync/aux slots;
  `tests/http.rs` Anthropic normalized golden SSE transcript, Anthropic,
  Responses (Codex-shaped) and Chat tool round trips with prefix-reuse
  assertions, splice modes, client-disconnect cancel, context-limit shapes,
  auth/models/count_tokens/hello/health, keepalive during slow prefill, exact
  rollback retry; `tests/stdio.rs` engine over the stdio mock binary;
  opt-in `tests/real_tokenizer.rs` (`MIRAGE_TEST_TOKENIZER`) and
  `tests/cxx_interop.rs` (`MIRAGE_TEST_CXX_BACKEND`).
- C++ `mirage_session_backend_service_test` (Release, ASan+UBSan): engine
  contract, exact rollback + chunked prefill, model failure recovery, stdio
  transcript, cancel mid-decode over the stream; `--serve-fake` serves a fake
  model for the interop test.

## End-to-end plan

1. Mock, no GPU (done): Claude Code 2.1.283 `-p` and Codex 0.157.1 `exec`
   through an SSH tunnel to the service with the stdio mock backend and the
   real tokenizer: tool round trips, SSE, prefix reuse per turn.
2. TP2 GPU smoke with the p256 Package (main session schedules): `--serve-session`
   on both ranks behind the service; curl: chat-mode "Hi" (≤ 32 tokens) equals
   the `--generate` reference for the same prompt; a second turn extending the
   first reports `cached` = previous history and matches a fresh single-shot
   run of the extended prompt; cancel mid-decode then a retry; a 300-token
   prompt returns the context-limit error; SIGTERM closes both ranks (step-count
   proof). Record per-step overhead of the control link vs `--generate`.
3. After M2 (≥ 32 K positions, rollback): Claude Code and Codex from a Mac over
   Tailscale with real tool use; record first-turn prefill time (scalar: about
   15 K tokens × one forward each), per-turn cached vs recomputed tokens, TTFT.
4. After M3/M4: batched prefill behind `max_run_tokens`; TTFT and prefill tok/s
   against the M6 vLLM baseline; 1M window with `[1m]` model IDs.

## Open questions

- Rollback and side requests: done in M8 (checkpoint restore + bounded replay;
  auxiliary slot). Remaining: the replay after a deep rollback runs at the
  prefill speed of the day; the usage reported at scheduling counts `keep` as
  cached for an exact backend (the replay below it is in `done.reused`).
- Default reasoning effort for agents: official default `low`, the model card's
  agent evaluations use `max`, Claude Code always requests `high`.
- Responses call IDs sort lexicographically in `deepseek-recipe` history
  grouping; turns with 10+ parallel calls re-render in a different order (no
  correctness issue, a rollback at that turn).
- Sampling: done in M7 (`deepseek-v4-0731-sampler.md`): device sampler with an
  exact definition, both ranks draw from all-gathered logits, protocol v2
  `sampling`, service defaults 1.0 / 0.95.
