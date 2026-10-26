# G1: the next verify's "go word" over NCCL (the command hop off the critical path)

Branch `perf/g1-go-word` (from `perf/v4b-step-glue` 7ccb102). Module V4b, goal 1.

## The problem, measured

Rank 0 reaches a verify span's first collective (`embed_reduce`) and waits 1.3 ms; rank 1
waits 0.9, rank 3 0.7, rank 2 0.3 (span timing, rows = 4, trace off). Rank 2 arrives last:
its VERIFY frame travels rank 0 -> spark-33bb -> spark-bc70 over TCP (no cable 0 <-> 2;
knowledge.md exp14/exp16: 0.3-1 ms per hop). The followers cannot start the span before
the frame names its rows, so every verify pays the slowest hop, about 1 ms per cycle.

Arm E's `chain` counter (rank 0, whole session): 4535 of 4607 DSpark verifies were
followed by exactly COMMIT(kept = bound) and a DSpark VERIFY of the same slot (0.984).
So in 98 % of the cycles every follower already holds everything that VERIFY says except
k: the drafts (rank-identical, M14's early draft step), the token (its own drawn
t_{bound-1}) and the position. Only k (rank 0's measured T(k) rule) and the fact that
the next op IS that verify are rank 0's knowledge.

## Why not follower speculation

Starting the span before any word from rank 0 fails on two facts of the serve:

* A verify span's collectives need every rank. If the followers run a span rank 0 does
  not run (the request ended, a switch, a truncate: the 2 %), they block in NCCL forever.
  Rank 0 would have to run the predicted span too and both sides undo it: a wasted
  ~50 ms span per deviation, and at 2-3 concurrent requests a deviation per switch.
* The undo does not exist: `rollback_span(accepted)` keeps row 0 (`accepted >= 1`), a
  second verify span cannot start while one is pending (one journal set; the J1 sets
  never overlap a scalar span), and a commit drops the journal, so an assumed
  `commit(bound)` cannot be taken back without a checkpoint restore and a replay.

## The design: one NCCL broadcast of the decision

Rank 0 broadcasts one 8-byte word on the TP communicator at the moment it knows what
follows the armed verify: `go(k)` when the next frame is the predicted verify, `no-go`
otherwise. The followers wait for the word instead of the VERIFY frame, start the real
verify with inputs they compute themselves, and later check the VERIFY frame against what
they ran (fail closed). NCCL on the ring is 30-45 us against the TCP hop's 0.3-1 ms; the
followers then arrive at `embed_reduce` before rank 0, and rank 0's wait there becomes its
own launch latency only. No speculation: every forward the followers run is one rank 0
runs, with the same inputs, in the same collective order.

### Wire and negotiation

* Bank feature bit `go_word = 512` (resident_protocol.hpp; the feature masks of
  `validate_version` grow to 1015 / 1023), requires `dspark` and `draft_ahead`;
  advertised iff the rank has the word hooks and
  `MIRAGE_V41_GO_WORD=1`; the hello must agree (a rank without it fails the hello on
  both sides, as draft_ahead does). Frames are unchanged; the word is a side channel
  that every frame still validates.
* Refused at start (fail closed) when the bank has `go_word` but a knob could make rank
  0's k depend on rank-0-only state the followers cannot see: none today (the
  concurrency cap is carried by the word's k; `fixed_k` likewise), so the check is a
  static list kept next to the predicate.

### Hooks (ReplicaHooks, every rank)

* `word_begin(std::int64_t word)`: enqueue the broadcast on the span stream (rank 0
  passes the word after an H2D copy of it; followers pass 0 and receive), record an
  event. Serve side: an 8-byte device buffer, a pinned mirror, one event, the P1
  `broadcast` hook of the collective; nothing allocated per call.
* `word_ready() -> std::optional<std::int64_t>`: `cuEventQuery`; the word once the
  broadcast landed (followers), never blocks.
* The replica only uses them when `go_word` is negotiated; `draft_ahead` is mandatory
  (the followers' inputs are the early draft step's drafts).

### Rank 0

* Arm: after transmitting a DSpark VERIFY (session_draft) on a go_word bank,
  `word_armed_ = {slot, sampling words}`.
* The COMMIT of that verify (`resolve`) records `word_kept_ok_ = (kept == early.rows)`,
  i.e. no redraft: the followers' drafts are the early step's.
* Decide in `transmit()`: the armed verify's own COMMIT decides `no-go` when it carries
  session_redraft (kept < bound: the redraft's drafter collectives follow that COMMIT on
  rank 0 at once, so the word must precede the frame); a plain COMMIT of the armed verify
  and HEALTH do not decide. Otherwise the first frame after that COMMIT decides: `go(k)`
  iff it is a VERIFY with session_draft, on the same slot (a SELECT is itself a frame and
  decides no-go), `word_kept_ok_`, the same sampling words as the armed verify, and its
  inputs are `[t_{bound-1}, d_1 .. d_k]` of the early drafts (true by construction of
  `dspark_inputs`; checked anyway). Else `no-go`: CLOSE, RUN, CHECKPOINT (the follower
  must take it before the span, and the frame may lose the race with the word), TRUNCATE,
  RESET, FORK, MODEL, JOINT_VERIFY, a lookup VERIFY, a VERIFY of another slot.
  `word_begin(word)` runs before the frame is sent; exactly one word per armed cycle,
  disarmed after.
* Word payload: k (bits 0-7; 0 = no-go), slot (8-15), bound (16-23), the bank sequence
  after the armed VERIFY's transition (24-63). Every rank knows all four; a follower
  requires them to equal its armed cycle's, so a word is never consumed for another
  cycle, slot or acceptance (a go(k) after a concurrent switch is refused, not applied).
* A request end (the engine's `end_request`, rank 0) settles the armed word as no-go at
  once (after the deferred draft step): the predicted verify cannot follow, and waiting
  for the next request's frames would leave the followers' enqueued broadcast spinning.
* Collective order on rank 0: span_n, (deferred) early draft step, [HEALTH frames: no
  collective], word, then span_{n+1} or the redraft's drafter collectives. The followers
  issue the same sequence (below). Invariant, checked on every rank in `draft_rows()`:
  no drafter collective while a word is armed and undecided (fail closed); the redraft
  is the only path that could violate it, the check catches any other.
* HEALTH never decides and never waits for anything new: it is answered by the
  followers while they wait for the word (the position is the provisional end on both
  sides, as today).

### Followers (follow())

After handling a DSpark VERIFY on a go_word bank and its early draft step, the follower
enters `await_word()` instead of `receive()`:

1. `word_begin(0)` is enqueued at arming (right after the early draft step): rank 0
   sends COMMIT_n only microseconds before it issues the word, so a follower that waited
   for the frame would complete the broadcast a TCP hop late and the gain would vanish.
   The enqueued broadcast spins a kernel on the follower's span stream until rank 0's
   word: between COMMIT_n and the decision that is rank 0's turnaround (ms); a request
   end settles no-go at `end_request`; a client that holds a yield (the 30 s pause probe)
   keeps three GPUs spinning for that long (bounded by the client, noted for the A/B).
   Loop: `word_ready()` -> the word; `link.pending(poll)` -> a frame, decoded and
   transitioned in order as it arrives (the envelope's sequence demands it); HEALTH is
   answered at once; COMMIT_n, a CHECKPOINT and the deciding frame (at most three) are
   held with their model work deferred. Poll cadence: tight for the first ~8 ms, then
   1 ms steps.
   Bank bookkeeping while frames are held: `bank_ = transition(...)` per frame as today;
   after COMMIT_n's transition set `bank_->states[active].last_drawn_token` to the
   frame's last kept token (what `complete_bank()` would set after the handler), so
   VERIFY_{n+1}'s greedy check decodes; `validate_inventory()` is suspended from the go
   run until VERIFY_{n+1}'s frame is processed, where the physical and the bank
   positions agree again and it is required to pass. The two frames' positions are
   checked against the values recorded at go time (`start + rows_n`, `start + bound`),
   not the physical position. While frames are held the bank is ahead of the state by
   exactly those frames, so the inventory check also stands down until the last held
   frame's handler ran (the no-go path).
2. `no-go`: replay the held frames through the normal handler; nothing else.
3. `go(k)`: if V_n is still pending, commit it as the COMMIT frame would with
   kept = bound (`hooks_.commit(bound)`, counters, `last_token_`, drafts = the early
   step's; `finish_early`); then `inputs = [last_token_, drafts[0..k)]` (require
   `k >= 1 && k <= drafts.count && k + 1 <= hooks_.max_verify_rows`, else fail closed),
   `hooks_.verify(inputs, pending sampling)`, the acceptance bound, the early draft step
   of this new verify (M14), `word_begin(0)` for the next cycle is NOT issued yet (only
   after this verify's frame arrived: the word for cycle n+1 is decided after
   COMMIT_{n+1}). Remember `spec_ = {inputs, drawn, sampling, k}`.
4. Frames then arrive and are checked, not re-run: COMMIT_n must carry session_draft,
   no session_redraft, kept == bound and the drawn tokens; VERIFY_{n+1} must carry
   exactly `spec_.inputs`, the same flags, the greedy-check word, the sampling words;
   its handler installs `spec_.drawn` as the pending verify instead of calling
   `hooks_.verify`, runs `observe_verify` and the counters, `++steps_` (the close proof
   is unchanged). Any difference: "go word differs" -> fail closed on both sides (rank 0
   sees the follower's abort through the link).
5. `ControlLink::pending(timeout)` is new: SessionLink polls the socket; LoopbackLink
   waits on its condition variable; the legacy default returns true (receive blocks as
   today). The follower's poll loop also stops on `peer_closed()` / abort (fail-stop).

### What the followers compute identically (the contract)

`bound` (rank-identical acceptance rule, M14's contract), the early drafts (the same
draft step on every rank), `t_{bound-1}` (the drawn tokens are compared by the COMMIT),
the position; k and the go/no-go come from rank 0's word. Every quantity the word
leaves open is checked by the frames. A follower never runs a forward rank 0 does not
run; it only runs it earlier.

### Tests beyond the scenario list

Every rank's mock hooks append `draft` / `redraft` / `word` / `span` as they are called;
every test asserts the four logs are identical (the collective-order invariant, directly).

## Expected effect

Span timing: rank 0 `embed_reduce` 1.3 -> ~0.3 ms (it becomes the last to arrive and
waits only for its own enqueue), followers' `embed_reduce` grow accordingly; no change
to `inter_ms`. T(k) for k >= 1: about -1 ms each; T(0) unchanged (plain steps do not
use the word). Code at ~3.6 tokens per verify: about +1.5-2 %. Costs: one 8-byte
broadcast per verify (~40 us, off the critical path on the followers, on rank 0's path
once: ~0.05 ms), a follower core polling for ~6-9 ms per cycle.

## Probes and gates

CPU (mirage_tp2_serving_test, a word mock = one atomic per test world, the loopback
link's pending): outputs and histories equal the M14 run's in copy_session (greedy,
sampled, truncating, 4 ranks), interleaved + run-ahead + cancel-continue + J1 (no-go on
joint frames), every AfterVerify op after an armed verify (no-go path == M14), HEALTH
answered while waiting, frames held before the word, go rate == chain, fail closed: a
follower whose VERIFY frame differs from its go run, a rank without the hooks (hello), a
word with k > drafts. Live: identity (harness, 44-replay compare, concurrency 2/3, long
context), cancel_continue, the 30 s SSE pause, 0 restarts; counters `go_words=a/b`,
`word_wait_ms` (followers), `held_frames`; span timing per rank.

## State (2026-10-26)

Implemented on this branch: `ControlLink::pending` (socket poll / loopback wait), the
feature bit (masks 1015 / 1023), `MIRAGE_V41_GO_WORD` (needs DSPARK and FOLLOWER_AHEAD;
refused without the serve's word hooks), rank 0's arming, decision and word, the
collective-order invariant, the followers' await / go run / check-only frames,
`PrefillSession::word_begin / word_ready` (a 4-slot ring of device word, pinned mirror
and event on the span stream over the P1 broadcast; refused at start when the harness
has no broadcast hook), counters `go_words=a/b` (rank 0), `word_runs`, `held_frames`
(followers) in the `[v41-speculation]` line. CPU tests (mirage_tp2_serving_test,
dspark_go_word): outputs, histories, step counts and drafter windows equal the M14 run's
(greedy / sampled / truncating, 4 ranks), identical hook orders on every rank, go words ==
follower runs, every op after a verify no-go'd (close, sampling change, truncate, switch
with and without carry, reset, fork; HEALTH answered while waiting), interleaved +
run-ahead cancel-continue + J1, fail closed on a missing hook (hello), a tampered k, a
stale cycle, hooks without the early steps. Next: bc70 build, CPU gates, then the A/B on
one binary: `MIRAGE_V41_GO_WORD=0/1`, 3 runs each, span trace on all ranks; also the
30 s pause probe with the word on (GPU spin while the client holds the yield).
