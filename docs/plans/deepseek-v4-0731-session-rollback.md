# DeepSeek-V4-Flash-0731: exact session rollback and the auxiliary slot (M8)

Updated 2026-09-29. Module M8 of `deepseek-v4-0731-agent-serving.md`. Agent CLIs resend
the whole conversation every turn and the M5 service keeps the longest common token
prefix. Before M8 the V4 backend reported `rollback: "recompute"`: any divergence inside
the cached history (a re-rendered or edited turn, `/compact`, a stop sequence, a retry)
recomputed the whole kept prefix from position 0, and the single slot made Claude Code's
auxiliary requests (`x-claude-code-request-class: auxiliary`: titles, summaries) evict
the main history. M8 adds exact in-place rollback (`backend_ready.rollback: "exact"`) and
a second, small slot (`slots: [N, S]`). No commit/push.

## 1. Why rollback needs a snapshot

A V4 session's state per layer (M2, `deepseek-v4-0731-long-context.md` §1.1): the window
ring (`window_kv` rows 0..127, position q in row q % 128), the compressor/Indexer tails
(ratio 4: fp32 [8][1024] + [8][256], previous and current group; ratio 128: fp32
[128][512], row p % 128), and the append-only arrays (compressed rows `window_kv[128 + g]`,
`indexer_kv[g]`). Rows of the append-only arrays below floor(P / ratio) depend only on
tokens < P, and every kernel derives its row counts from the position, so after the
history diverges at P they stay valid; later rows are dead until rewritten.

The ring and the tails cannot be rolled back by moving the position. M2's note offered,
as an alternative to snapshots, "reset the tails and recompute Q..P-1 (<= 255 tokens)".
That is not exact: the KV of position q in layer l > 0 is a function of layer l-1's
attention over window positions q-127..q, whose ring rows are overwritten 128 positions
later. Recomputing position Q therefore needs the ring as it was at Q (positions
Q-127..Q-1), which no truncation leaves behind. Only layer 0 could be rebuilt from token
ids alone. So exact rollback = restore a snapshot of (ring rows 0..127, every tail) taken
at some position C <= P, set the position to C and replay tokens C..P-1. Under prefill
contract R (`deepseek-v4-0731-prefill-contract.md`: chunked prefill rows equal the M = 1
decode bit for bit, at any chunking and any start position) the replay reproduces the
state of having run `tokens[..P]` exactly, for any P, and rewrites the dead append-only
rows with the same bits.

## 2. Design

### 2.1 Generic seams (model-agnostic; v1 Plugin ABI unchanged)

- `ModelSession::state_count()/state(i)/state_id(i)`: the Plan's `session_state` buffers
  with their buffer IDs (like `input()`/`output()`). The Runtime still zeroes them on open
  and reset and interprets no byte.
- `ModelSession::set_position(p)`: set the committed position (<= `max_positions`, healthy
  session) without touching state. The caller asserts the state is that of p tokens (it
  restored the position-dependent bytes itself). A prepared graph replays at p through the
  device cursor.
- `SlotModel::truncate(position) -> R` (was `bool`): roll back to at most `position` and
  return the length R of the history prefix the state holds (R == position: exact in place;
  R < position: the engine replays `history[R, position)` through `run()` — state only,
  chunked, cancellable, with progress events; default: reset, R = 0). `done.reused` = R.
- `SlotModel::mark_rollback_point(position)`: before a request's prompt suffix runs the
  engine names the history length just before the final prompt token (a retried or
  re-rendered last turn resumes there).
- `SlotModel::state_lost()`: the target lost a slot's state behind the engine's back (see
  2.4); the engine resets it and recomputes the kept prefix from its committed history, so
  the request still succeeds.

### 2.2 V4 checkpoints (`runtime/experiments/deepseek_v4/v4_session_state.hpp`)

- Content: ring rows 0..127 of every `window_kv`, every tail buffer (unknown session-state
  buffers: whole). At positions % 128 == 0 the ratio-128 tails hold only the pooled group
  (every row is rewritten before the next pool) and are not copied: 17.02 MiB per
  checkpoint, 7.02 MiB at 128-aligned positions, independent of the Package capacity.
- Positions: the engine's rollback point (prompt end - 1, taken when a run passes it: the
  V4 target splits a prefill run there) and periodic positions (multiples of
  `MIRAGE_V4_CHECKPOINT_INTERVAL`, default 8192, during prefill, replay or decode).
- Rollback to P: restore the largest checkpoint C <= P, drop checkpoints above C (they
  belong to the abandoned continuation), `set_position(C)`; the engine replays C..P-1. No
  checkpoint <= P: the slot is emptied (R = 0, full recompute as before).
- Budget: `MIRAGE_V4_CHECKPOINTS` (8) per main slot, `MIRAGE_V4_AUX_CHECKPOINTS` (4). When
  full, the two newest stay and among the rest the one closest to its predecessor goes
  (checkpoints stay spread, bounding the replay after a deep rollback, while the latest turn
  ends survive). `MIRAGE_V4_CHECKPOINTS=0` restores the old behaviour (`recompute`).
- Typical replays: a retry of the same prompt (keep = prompt - 1) restores the rollback
  point exactly (0 tokens); a stop sequence or a cancel inside a completion replays up to the
  completion length; `/compact` or an edit deep in the history replays at most the interval.

### 2.3 Auxiliary slot

The small slot is a second logical history on the SAME ModelSession (one Plan, one set of
state buffers; weights, Resident image, Expert store, graph, sampler and prefill arena
shared). Its state is the prefix of every buffer that positions < S can touch:
`window_kv` rows 128 + ceil(S / ratio), `indexer_kv` rows ceil(S / 4), whole tails and
window-only rings. Selecting the other slot swaps those prefixes with a backup (three
driver copies per buffer through one scratch buffer the size of the largest prefix) and
sets the position; the main history keeps every byte beyond the prefix in place. Each slot
has its own checkpoints and position.

Why not a second ModelSession: the Runtime sizes every session from the one Plan (a second
session would be another full 1M state, 6.75 GiB per rank), V4 Plans admit one session
(`max_sessions` 1; the Expert store, the SPMD store and the Plugins' capacity checks assume
it), and a second, smaller Plan would need a second Runtime sharing the Resident image and
the Expert store — neither is supported without Package and store changes. The multiplexed
slot needs none of that and costs only its own prefix.

`MIRAGE_V4_AUX_POSITIONS` (default 32768, clamped to the Package; 0 = main slot only).
`backend_ready.slots` = `[{"max_positions": N}, {"max_positions": S}]`. The Rust engine
already routes `auxiliary` requests away from the largest history; it now also prefers the
smallest fitting slot for them and the largest for main requests among equally reusable
slots (ranked above conversation affinity: Claude Code sends one session id with both), so
a side request that arrives first cannot take the main slot and a main conversation never
starts in the small one. An auxiliary request that does not fit S runs on the main slot
(unchanged).

### 2.4 Failures

Every model error empties the failing slot (as before). If the session itself failed
(poisoned), the Runtime requires `ModelSession::reset`, which zeroes all buffers: the other
slot is then lost if its bytes lived there — the active slot's, or the main history's
positions >= S while the auxiliary slot was active. Such a slot reports `state_lost()` and
the engine recomputes it on its next request (no client-visible error). Rank 0 sends the
decision (`RESET` flag `full`) so rank 1 does the same.

### 2.5 TP2 control link (`layer0_ffn_model_runtime.cpp`)

Rank 0 decides and sends, rank 1 replays: `RESET` (1; values: slot; flag 1 = full),
`RUN` (2), `TRUNCATE` (3; values: the restored checkpoint position, 0 = emptied),
`CLOSE` (4), `CHUNK` (8; up to 16,384 ids, M8b), `CHECKPOINT` (16; values: the
checkpoint kind, M8b), `SELECT` (32; values: slot). Every command
but `RESET` carries rank 0's position, which rank 1 checks; rank 1 also requires the
restored checkpoint to exist, and the RUN token cross-check covers the replayed and
continued steps. Both ranks take and evict checkpoints identically (same commands, same
policy).

## 3. Memory budget (per rank; from `mirage_deepseek_v4_session_state_test`)

| Item | Bytes |
| --- | ---: |
| One checkpoint (any capacity) | 17.02 MiB (7.02 MiB at 128-aligned positions) |
| Default checkpoints (8 main + 4 auxiliary, worst case) | <= 204 MiB |
| Auxiliary prefix at S = 32768 (Packages >= p32768) | 232.0 MiB |
| Swap scratch (largest prefix: ratio-4 `window_kv` 8,320 rows) | 8.1 MiB |
| Total at defaults, 1M Package | <= 0.44 GiB (a second full session would be 6.75 GiB) |
| p256 / p4096 Packages (S clamped) | 18.7 / 43.9 MiB prefix at S = 32768 |

Time: a checkpoint is ~170 device copies (17 MiB), a slot switch ~570 copies over
3 x 232 MiB at S = 32768 (milliseconds; paid only when the slot changes); a rollback costs
the replay of C..P-1 at chunked-prefill speed.

## 4. Tests

- `mirage_model_runtime_candidate_test`: state views, `set_position` restore/forward,
  bounds, poisoned/closed sessions, graph replay at the set position.
- `mirage_session_backend_service_test`: exact truncation, snapshot rollback + replay equals
  a fresh run (rollback into a completion, retry at the rollback point with no replay, below
  every snapshot), a model claiming more than the kept prefix is refused, two slots with
  independent histories and capacities, two-slot `backend_ready`, lost state recomputed.
- `mirage_deepseek_v4_session_state_test` (host): a toy model with the V4 state semantics
  (ring reads over the last 128 positions, ratio-4 tails with the group shift and the p = 0
  score reset, ratio-128 tails pooled at 127, append-only rows, every write depending on
  everything read) — rollback + replay equals fresh for 11 targets (checkpoint, ratio-4
  group interior, just after a ratio-128 boundary, rollback point, below every checkpoint),
  contiguous and separate layouts; eviction; the auxiliary slot with main shorter and longer
  than S (main outputs identical to a run without it, auxiliary outputs equal fresh runs,
  auxiliary rollback, an auxiliary history filling S); full-reset loss accounting; the byte
  budget of the real 43-layer layouts. Ten mutants of the bookkeeping (ring rows, tail
  skips, prefix rows, swap, drops, zeroing, loss, position) all fail it.
- Rust: `side_requests_take_the_small_slot_and_main_the_large_one`, existing engine tests.
- TP2 gate for the main session: `scratchpad/m8_gate.sh` (harness `--generate` with
  `MIRAGE_V4_ROLLBACK_GATE`: every rollback continuation and auxiliary turn against a fresh
  run, tokens and per-step final-hidden hashes bit for bit; eviction variant; `--serve-session`
  over the control link with a protocol-v2 driver; optional p4096).

## 5. M8b: findings from the real clients (M9)

- **Echoed tool calls splice again.** Claude Code 2.1.283 echoes every Edit call
  with `"replace_all": false` added as the first key. The splice store now keys
  generated turns (in `structural` mode) by a canonical rendering: tool-call
  arguments with object keys sorted at every level, compact JSON, and top-level
  arguments equal to the tool schema's `default` dropped (defaults from the
  request's `tools`, the same on the recording and the lookup side). The model's
  own tokens are spliced, so the prompt extends the history: no rollback, no
  replay. With M8 the first real TP2 session (M9 `cc-bugfix`, p131072) rolled
  back after its Edit turn (keep 15,725 of 15,884, replay 94) and after its
  Bash turn (keep 16,069 of 16,185, replay 29), consistent with the echoed
  default (Edit) and with a reordered argument list (Bash: the echo is
  `command`, `description`; inferred, that run kept no request dumps).
  Argument order is part of the rendering but not of the canonical form, so a
  reordered echo splices as well. `exact` mode still keys by the exact
  rendering.
- **Usage is exact.** `cache_read_input_tokens` / `cached_tokens` are the kept
  tokens the backend did not recompute (`prefilled.reused`; the engine
  statistics already used `done.reused`). The protocol start event waits for the
  prefill (keepalives cover it). M9 `cc-bugfix` turn 3 reported 15,725 cached
  tokens although 94 of them were replayed; it now reports 15,631. A new Codex
  session that shared 7,945 tokens with the slot but restored nothing now
  reports 0 cached, not 7,945.
- **Shared-prefix checkpoints.** The frontend sends `rollback_points` (protocol
  v2, capability `backend_ready.rollback_points`): the token positions of the end
  of the leading system/tools block and of the first user message, computed at
  segment boundaries followed by a special token (flushing the tokenizer there
  changes no token; checked with the real tokenizer). The engine passes those
  inside the prompt suffix it runs to `mark_rollback_point(p, shared_prefix)`;
  the V4 target splits the prefill there (chunks end on the hints) and keeps a
  checkpoint of kind `shared_prefix` (the kind travels in the CHECKPOINT frame,
  so rank 1 evicts alike). Real Claude Code 2.1.283 (14,939-token first
  prompt): points 12,766 (system + tools) and 14,937 (first user message); a new
  session restores 12,766 and recomputes ~2.2K tokens instead of 14.9K.
- **Budget and eviction.** Unchanged memory: at most `MIRAGE_V4_CHECKPOINTS` (8)
  per main slot and 4 per auxiliary slot, 17.02 MiB each (7.02 MiB at 128-aligned
  positions), <= 204 MiB per rank. Eviction keeps the two newest checkpoints and
  the two newest `shared_prefix` checkpoints (`Config::shared_keep`); among the
  rest it drops the one closest to its predecessor; if everything is protected
  only the newest is. Pending hints per slot: at most 8; a new turn hint
  replaces a pending one; a position hinted as both keeps `shared_prefix`.
- **Chunks > 2048 on the service path.** `MIRAGE_V4_PREFILL_CHUNK` admits up to
  16384 rows; the control link carries a whole chunk in one CHUNK frame (up to
  16,384 ids, 128 KiB; `session_limits` raised, rank 1's receive buffer on the
  heap), so rank 1 replays exactly the chunks rank 0 ran, with no reassembly
  state. `max_run_tokens` = min(arena rows, 16384) (it was min(arena, 2048)). A
  prefill chunk ends at the first of: the arena rows, the next multiple of
  `MIRAGE_V4_CHECKPOINT_INTERVAL`, the next rollback hint; with the default
  interval 8192 an 8192-row arena runs aligned 8192-row chunks, a smaller
  interval caps them. Arena memory per rank (p131072): 0.71 GiB at 2048 rows,
  1.36 GiB at 4096, 2.66 GiB at 8192, 5.25 GiB at 16384 (about 340 KiB per row:
  attention workspace ~155 KiB, chunk buffers ~104 KiB, M4 FFN workspace ~78
  KiB, plus a 64 MiB Indexer score budget). TP2 on p4096 (prompt gate, both
  ranks, 2026-09-29): 2999- and 3999-row chunks give the same tokens and
  per-step hidden hashes as 1024- and 2048-row chunks; prefill 1836 / 1925
  tok/s for 3000 / 4000-token prompts, against 1593 / 1684 at 2048 rows and
  1370 / 1413 at 1024.

## 6. Limits and follow-ups

- One auxiliary slot, S <= the Package capacity. More logical slots would need one backup
  per slot.
- The replay after a deep rollback runs at the prefill speed of the day.
- Shared-prefix points cover the system/tools block and the first user message; a
  client whose shared prefix ends elsewhere still restores the nearest checkpoint below
  its LCP (a periodic one at worst).
- Checkpoints belong to the slot's current history: a conversation with another prefix
  (Codex after Claude Code) restores below its LCP and drops the checkpoints above it
  (they hold the ring and tails only; the compressed rows above the LCP are
  overwritten). Consecutive sessions of one client reuse the shared prefix; alternating
  clients in one slot recompute at every switch (M9: Codex after Claude Code kept 4 of
  16,195). Keeping several prefixes would need per-prefix copies of the compressed rows
  or more slots.
