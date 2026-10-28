# V4.1 cursor serving

Cursor serving is an explicit opt-in on both sides. Rust owns admission,
cache leases and fair scheduling; C++ executes begin/advance/cancel on the
existing ordered TP2 model thread. Physical `max_sessions=1`, eager execution
and speculation off remain required. A state count alone never enables it.

Set `MIRAGE_V41_CURSOR_STDIO=1` on the native resident backend and
`MIRAGE_CURSOR_BACKEND=1` on `mirage-model-server`. Keep `MIRAGE_BACKEND`,
`MIRAGE_BACKEND_ARGS`, the pinned `MIRAGE_TOKENIZER` and `SERVER_ADDR`
(default `127.0.0.1:8888`) as for serial serving. The frontend requires an
exact schema 3/cursor 1 or opt-in schema 4/cursor 2 capability handshake and rejects `mock`, schema 2 or
unequal slots. Production main requires each actual slot to have at least
524,288 positions; the target is 1,048,576 for **each** main, child and unrelated
session. Capacities are never added together. `MIRAGE_ALLOW_UNVERIFIED_TOKENIZER=1`
is only used by the synthetic CPU test fixture; normal card identity and
vocabulary checks remain enabled.

## Configuration

Numeric cursor settings are positive integers, except joint width which also accepts canonical `0`; invalid values fail startup.
An explicitly empty namespace is invalid. Omitted settings use these defaults.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `MIRAGE_CURSOR_JOINT_ROWS` | `0` | Disable joint scheduling, or canonical integer 2..8 within negotiated joint and active limits |
| `MIRAGE_CURSOR_MAX_ACTIVE` | Unset: negotiated native maximum | Optional positive active-request limit, at most the native maximum |
| `MIRAGE_CURSOR_NAMESPACE` | `default` | Server-controlled 1..128 UTF-8 bytes |
| `MIRAGE_CURSOR_QUANTUM` | 256 | Fixed input budget or adaptive upper bound, at most negotiated 32768 |
| `MIRAGE_CURSOR_PREFILL_SCHEDULING` | `fixed` | Exact `fixed` or `adaptive`; resident opt-in adaptive budgeting |
| `MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM` | unset | Optional positive integer <= quantum, valid only in resident adaptive mode; exact contended input budget |
| `MIRAGE_CURSOR_PREFILL_DUTY_PERCENT` | 100 | Operator-set prefill duty, integer 1..100 |
| `MIRAGE_CURSOR_PROMPT_BYTES` | 67108864 | Aggregate admitted prompt backing bytes |
| `MIRAGE_CURSOR_READY_S` | 300 | Transport handshake timeout |
| `MIRAGE_CURSOR_OPERATION_S` | 120 | Transport-owned operation timeout |
| `MIRAGE_CURSOR_SHUTDOWN_S` | 5 | Bounded child shutdown/reaping timeout |
| `MIRAGE_CURSOR_QUEUE_S` | 900 | Deadline while waiting for a slot/owner |
| `MIRAGE_CURSOR_REQUEST_S` | 7200 | Total deadline starting at submission |
| `MIRAGE_CURSOR_CANCEL_S` | 150 | Cancellation completion deadline |

Frontend settings outside the cursor transport (KV1, 2026-10-28):

| Variable | Default | Meaning |
| --- | ---: | --- |
| `MIRAGE_SPLICE_STORE_MIB` | 32 | Byte budget (1..=1024 MiB) of the generated-turn splice store, least recently used out; 4 B per token + 256 B per turn. A full 1M-token context of generated turns needs < 5 MiB |
| `MIRAGE_STREAM_PROGRESS_S` | 60 | Anthropic streams: after this long without `message_start`, start the message with the planned cache hits, then every period until the first token send an empty `thinking_delta` of the open thinking block (else a `message_delta` without stop reason). 0 = off (pings only) |

Claude Code (2.1.283) ignores `ping` events: its event watchdog counts its own
10 s heartbeats while bytes arrive, stops counting them after 30 (300 s) and then
aborts after `CLAUDE_STREAM_IDLE_TIMEOUT_MS` (default and minimum 300 s): a
stream without any other event for ~600 s is cut ("Stream idle timeout") and
retried, whatever `API_TIMEOUT_MS` says. `MIRAGE_STREAM_PROGRESS_S` keeps long
prefills inside that window; client-side, `CLAUDE_STREAM_IDLE_TIMEOUT_MS=7200000`
has the same effect.

The request log line also carries `spliced=` (assistant turns replaced by the
model's own tokens), `splice_missed=` (turns tokenized from text while splicing is
on), `splice_first_miss=` (index of the first missed turn, `-` if none) and
`evicted=` (history rows of the chosen bank the request discards; `-` in serial
mode).

Request timeout must be at least queue timeout; cancel timeout must exceed
operation timeout. These are failure bounds, not latency promises. The legacy
`MIRAGE_BACKEND_STALL_WARN_S`/`MIRAGE_BACKEND_STALL_S` watcher runs only in
serial mode. Resident queue waiting is not backend silence.

In fixed mode, at the default duty 100, dispatch has no pacing wait. A lower duty inserts a
service-owned gap after each successful complete prefill Advance, including
the final prefill exchange: an exchange lasting `T` waits another
`T * (100-duty) / duty` before the next prefill Advance. At duty 50, a 100 ms
exchange requires a 100 ms gap. One global eligibility timestamp covers all
resident requests, including new arrivals; the gap naturally expires during
idle time. Begin, cancellation and already-prefilled scalar decode remain
eligible. An authoritative position more than one token behind the prompt plus
emitted output is replay work and receives the same prefill pacing. Cached
output does not receive a per-token charge; each physical prefill exchange is
charged once. Scheduling continues group/request round-robin among eligible
work, retaining finite progress for eligible requests.

All waiting counts toward wall-clock queue/request/cancel deadlines and reported
service latency. Clients can submit continuously; operators should report the
configured duty, total wall time and useful throughput together. This setting
controls sustained prefill scheduling; it does not sense temperature, guarantee
thermal safety or establish a measured speedup. Scalar decode can still heat
the device. It changes no slot capacity, native transport or model arithmetic.
Serial mode ignores this setting.

`MIRAGE_CURSOR_PREFILL_SCHEDULING=adaptive` opts into adaptive scheduling.
Only exact `fixed` and `adaptive` are accepted: empty, whitespace, case variants
and unknown values fail resident startup. Serial mode ignores this setting.
Fixed remains the default, with quantum 256 and duty 100 unchanged.

Adaptive uses bulk advances of at most the configured `quantum` when no scalar work
or pending arrivals exist. Accepted decode-ready requests and cached-first
probes count as scalar demand; pending arrivals also request smaller advances.
Contended advances use a 1500 ms target and a conservative elapsed-time per
committed-input-row estimate, seeded at 3 ms per row. Budgets round down to
multiples of 256, with minimum `min(quantum, 256)` and maximum
`min(quantum, 1024)`. A quantum below 256 is used unchanged. Scalar decode and
cached-first probes always receive budget 1. Only validated, prepared,
nonterminal, token-free contended prefill deltas train the estimate; bulk,
preparation, final, cancellation, replay decreases and invalid replies do not.

An explicit `MIRAGE_CURSOR_PREFILL_CONTENDED_QUANTUM` replaces the estimator's
selected budget with that positive integer, bounded by the configured quantum.
For example, quantum32768 and contended quantum8192 retain large idle exchanges
while bounding each exchange issued with ready scalar/joint decode or pending
admissions to8192 input tokens. Short prompts may consume fewer tokens. Validated
observations retain their bounds and overflow checks but cannot lower this explicit
budget; the1500ms estimator target is inactive. Unset preserves the existing
estimator. Fixed and serial mode reject the override. This changes no native
allocation and cannot preempt an exchange already in flight.

In adaptive mode duty is a reservation for runnable scalar work. With only
prefill runnable, the scheduler bypasses the gap without accumulating debt;
pending arrivals alone do not close the gate. Prefill turns remain independent
at duty 100, while scalar, cancellation and admission retain bounded normal
rotations. One launched exchange stays pinned until its reply; arrivals and
cancellation never preempt it. Increased utilization can increase heat, and
1500 ms is a target with no hard latency guarantee. Smaller chunks can require
extra expert reads. Adaptive changes no per-conversation 1,048,576-position
capacity, active limit, native allocation or protocol. CPU tests establish
scheduling/output correctness. After the finite [matched actual-model
comparison](../reports/2026-10-07-v41-prefill-scheduling.md), adaptive remains
optional and unselected; fixed is retained because adaptive failed the mixed
and followup performance screen.

`MIRAGE_CURSOR_MAX_ACTIVE` limits simultaneous native requests independently
of allocated histories. Unset preserves the negotiated native maximum. An
explicit empty, zero, negative, malformed, overflowing or above-native value
fails resident startup; values are never clamped. Serial mode ignores it.
Cancelling requests consume the limit until native acknowledgement or transport
teardown. All allocated slots and idle histories remain available for reuse and
fork, including slots whose index exceeds the active limit. The current native
capability supports every integer from one through eight histories. This
setting does not allocate histories or regenerate a memory budget.

Choose any native bank count `N=1..8` and an active limit `1..N` to suit the
workload. Four banks with active4 is the measured starting configuration,
not a changed public default or a universal optimum. Eight banks require
matching eight-bank memory budgets and activations on both ranks; changing
only `MIRAGE_CURSOR_MAX_ACTIVE` cannot create those banks. When N changes,
follow the matched-profile steps below and restart both native ranks and the
frontend together. Every bank retains 1,048,576 positions on the one physical
lane. The finite [joint-decode report](../reports/2026-10-07-v41-joint-decode.md)
retains scalar decoding; it does not qualify filled-1M histories, eight-bank
assembled-model execution, long stability or independent clean deployment.
The user chose configurable concurrency and closure of this work, with no
further search for an optimal count. No persistent endpoint remains running
from that measurement window.

### Experimental joint decode

Three settings control different quantities: `MIRAGE_V41_RESIDENT_STATES`
allocates independent full histories; `MIRAGE_CURSOR_MAX_ACTIVE` limits live
requests; `MIRAGE_CURSOR_JOINT_ROWS` limits the number of ready independent
inputs submitted in one physical joint operation. A wider batch does not
allocate another history, shorten a conversation, or create another model lane.
All histories retain their own generations, sampling and 1,048,576-position
capacity. The joint path uses the shared native multirow executor and hooks.

Both joint settings default to `0`. Native `MIRAGE_V41_JOINT_ROWS=2..8`
requires resident banks, `MIRAGE_V41_CURSOR_STDIO=1`, speculation off and
actual joint hooks, and selects schema4/cursor2. Native zero keeps exact
schema3/cursor1. The frontend requires schema4 for a positive joint width,
which must fit the advertised width and active admission. Canonical single
digits only are accepted: `1`, signs, whitespace, empty text, leading zeros
and above-capacity values fail startup. There is no fallback after stateful
work starts. A schema4 child with frontend width `0` provides the scalar
comparison using the same native binary and allocation.

For an official `deepseek-ai/DeepSeek-V4.1-Flash` deployment, retain the
verified official model package, tokenizer, rank-local budgets and activation
files. An example four-history configuration is:

```sh
# Both native TP2 ranks, over their verified official-model activations:
export MIRAGE_V41_RESIDENT_STATES=4
export MIRAGE_V41_CURSOR_STDIO=1
export MIRAGE_V41_SPECULATE=0
export MIRAGE_V41_JOINT_ROWS=0
# Frontend:
export MIRAGE_CURSOR_BACKEND=1
export MIRAGE_CURSOR_MAX_ACTIVE=4
export MIRAGE_CURSOR_JOINT_ROWS=0
```

This scalar example preserves the default-disabled joint protocol. For an
explicit joint experiment, native width must first be enabled within N; with
native width4, frontend widths0/2/3/4 select schema4 scalar or the corresponding
joint limit, provided the active cap is large enough. Keep matched profiles
and the other comparison settings fixed. The completed four-bank overlay
screen passed correctness at widths2/3/4 but none passed every frozen
performance guard, so both joint defaults remain0. This official-model
configuration example is not a measured official-model deployment or a
validated clean-room one-command launcher.

Preparation explicitly yields before a final prompt draw or pending feed.
The scheduler immediately combines currently ready rows in group round-robin
order, without waiting to fill a batch. A singleton uses scalar advance.
Prepared final-prompt rows are ready even before their `Prefilled` observation.
Existing prefill reservations, deadlines and source/writer leases continue to
apply. One pinned exchange owns the only command queue and reader. Every row,
authoritative digest and ordered `joint_complete` is checked before delivery;
a malformed last row or timeout fails the lane. Cancellation during a batch
suppresses that caller's output while keeping native membership until the
bounded reply and retirement.

`/healthz` reports `resident.joint`: `effective_limit`,
`negotiated_max_rows`, dispatched `calls`, `rows`, width histogram `widths`,
scalar fallback counts `singleton`, `unprepared`, `disabled`, and
`oldest_ready_wait_ms`. Dispatch counters are not GPU kernel counters.
Native cumulative diagnostics separately expose `host_work.joint_calls`,
`joint_rows`, `joint_ns` and the actual driver's `joint_decode` calls, rows,
failures, widths, attention/router/expert/head counts. Existing Expert/Engram
metrics retain their ownership and I/O meanings. Kernel-width and TP2
completion evidence must accompany actual-model validation; synchronizing
traces belong in diagnostic runs, separately from performance measurements.
The CPU child's `--stats-file` reports actual generic executor calls/rows and
scalar calls after graceful EOF and process exit. Its arithmetic loop is a CPU
interoperability fixture and makes no GPU batching claim.

### Matched resident-bank profiles

`MIRAGE_V41_RESIDENT_STATES` selects the native allocation on **both** TP2
ranks. Unset or canonical `0` disables resident mode; canonical single digits
`1` through `8` opt in to that many full histories. Empty text, signs,
whitespace, leading zeros and values outside `0..8` fail startup. There is no
automatic default increase. The Python `deepseek_v41_memory_budget` API accepts
strict integer `resident_states=0..8`, with positive counts requiring explicit
`side_slots=0`; booleans and floats are rejected.

For each candidate, retain 1,048,576 positions **per state**, physical
`max_sessions=1`, and native cursor maximum equal to the allocated bank count.
Keep `MIRAGE_CURSOR_MAX_ACTIVE` within that advertised capability; changing the
active limit alone leaves the allocation unchanged. The eight-bank bound belongs
to this serving/protocol profile; the generic ModelRuntime allocator remains
dynamic. Before loading a new count, both ranks and the frontend must use newly
verified compatible builds. Regenerate the rank-local memory budgets and
activations for that count and restart both ranks and the frontend together.
An old four-bank budget cannot authorize a larger bank.

Set these native settings explicitly on each rank for the candidate profile:

```sh
export MIRAGE_V41_SIDE_SLOTS=0
export MIRAGE_V41_AUX_POSITIONS=0
export MIRAGE_V41_SIDE_FORKS=1
export MIRAGE_V41_SPECULATE=0
export MIRAGE_V41_LOOKAHEAD=0
export MIRAGE_V41_PREFILL_LOOKAHEAD=0
export MIRAGE_V41_CHECKPOINTS=8
export MIRAGE_V41_AUX_CHECKPOINTS=4
```

`SIDE_SLOTS=0` and `AUX_POSITIONS=0` disable parked side histories.
`SIDE_FORKS=1` preserves the measured baseline's shared-expert overlap; it
is a separate control and does not allocate parked side histories.

The bank budget pays for full persistent histories, shared lane scratch, two
padded node workspaces, native metadata and physical alignment. Checkpoints
cost `8 + 4 * (N - 1)` copies of the window rings and compressor tails. Parked
side prefixes and swap scratch remain zero. The host floor stays 8 GiB.

Prepare a separate deployment profile over the verified package for **each
rank**, using the existing public APIs:

1. Read the actual rank Plan, verified package root/Plan SHA-256 hashes,
   resident pack bytes, expert block count and arena slot bytes. Call
   `deepseek_v41_memory_budget` with those facts, the rank, `resident_states=N`
   and `side_slots=0`. Call `derive_rule_h(budget, mem_total_bytes=host_mem_total)`
   with that rank host's actual `MemTotal` in bytes. When accepted operating
   measurements show an external-memory allowance above the budget's default,
   pass the reviewed, evidence-bound value with `external_bytes=...`. Keep one
   fixed effective allowance per rank across candidate counts, record its
   measurement inputs and any declared guard band, and distinguish this override
   from the unchanged public budget default. Fail if the fixed terms or minimum
   expert cache do not fit; retain the 8 GiB floor and 192 stream slots. Actual
   memory headroom must still pass the operating gate.
2. Set cache slots to
   `min(derived["expert_slots"], accepted_four_bank_cache_slots_for_this_rank)`.
   Read the accepted cache size from the frozen four-bank activation; do not
   hardcode projected slot counts. Reject any result below the declared cache
   minimum, and clamp `prewarm_blocks` to at most the selected cache slots.
3. Write a new activation with `expert_pools[0].slots` equal to the selected
   cache, `stream_slots=192`, `io.queue_depth=cache_slots + stream_slots`, and
   `limits.cuda_uma_ceiling_bytes=derived["cuda_uma_ceiling_bytes"]`. Keep the
   1M positions, one physical session, package identity, mounts, binding and
   prewarm profile consistent. Clamp any demand-slot setting to the cache
   bound as required by activation validation.
4. Validate the complete activation, package and local binding before use,
   including all content hashes, rank joins, prewarm/demand bounds, queue
   depth and loader ceiling. Freeze the new profile and its matching source
   and build identities only after independent review. Preserve the original
   overlay publication and its four-state construction contract unchanged;
   deployment profiles are separate artifacts, not replacement publications.

The matched hardware candidate retains the selected drowzeys overlay,
`MIRAGE_V41_PREFILL_OVERLAP=0`, prefetch threshold 3072, cursor quantum 4096,
duty 50%, native workspace 32768 and stream 192. These settings and CPU Rule H
checks do not prove actual allocation, compatible build identity, model output
equivalence, filled-1M quality, sustained memory/thermal safety, finite
performance or actual-client overlap. Those require separate controller-owned
evidence. The public official-model deployment default remains unchanged.

`MIRAGE_QUEUE_DEPTH` defaults to 16: admission count is effective active limit
plus that queue depth (checked for overflow), reserved before polling a
generation body or tokenization.
Detached body/tokenizer work retains its permits until it exits. The existing
`MIRAGE_PREPROCESS_MAX_BYTES` (67108864) and `MIRAGE_PREPROCESS_CONCURRENCY` (1)
bound preprocessing separately from retained resident prompts.

After existing global max-token normalization (`MIRAGE_DEFAULT_MAX_TOKENS`
default 8192 and `MIRAGE_MAX_TOKENS_CAP` default 65536), resident mode reserves
**all** requested or configured-default output tokens. It rejects prompt plus
budget beyond an actual slot's capacity for main, child and unrelated requests,
even when `MIRAGE_STRICT_MAX_TOKENS=0`. The legacy subagent-only reserve/cutoff
and free-window output clamp apply only in serial mode.

Resident count, preprocessing-byte and retained-prompt-byte admission overload
returns HTTP 429 with the existing protocol error body and `retry-after`.
Serial overload retains Anthropic 529/OpenAI 503. Context and unavailable errors
retain their existing protocol statuses. A stopped or dropped SSE receiver
cancels only its request; the native reader never waits on an HTTP receiver.
One shared admission permit survives until both authoritative native completion
(or lane teardown) and receiver drain/drop, so completed unread responses
cannot recycle admission indefinitely.

Group identity combines the configured namespace and main affinity; missing
affinity gets a request-unique group. Agent IDs are scoped to that group.
Affinity is a reuse hint, not authentication. The actor dispatches group then
request round-robin, including cancellations and idle-slot admission. Active
writers and fork source leases remain protected through yield/backpressure;
only authoritative completion releases native leases.

## Bounds and health

| Storage / parser | Bound |
| --- | --- |
| Command frame excluding LF | 16 MiB, checked before serialization/fragment append |
| Event frame excluding LF | 64 KiB, fixed reader plus 4096-byte read scratch |
| Staged scalar operation | At most 8 events, exactly one independent boundary |
| Staged joint operation | At most 8 events per row and 65 overall, including `joint_complete`; at most 4,259,840 payload bytes plus 65 LF delimiters |
| Command arrays | append at most 2^21 u32 IDs; EOS at most 256; rollback points at most 16 |
| Strict native JSON nesting | Existing 32-depth limit; closed fields, duplicate/UTF-8/type checks |
| Public mailbox per admitted response | At most 256 data events and 64 KiB charged payload, plus one independently reserved 64 KiB terminal |
| Aggregate admitted prompt backing | 64 MiB default, charged from Vec capacity at submission |
| Preprocessing charged bodies/rendered text | Separate 64 MiB default, at most admitted-count request leases and 1 heavy tokenizer |
| Logical authoritative slot mirror | At most C u32 tokens and C+1 u64 prefix digests per slot, about 12 MiB at C=1048576 |
| Additional active prefix digests | At most C+1 u64 per active cursor (up to 8 MiB each at target) |

Wire bounds are allocation guards, not a total RSS claim: native strict parsing
also builds a DOM bounded by the frame/array/depth limits, and tokenizers,
protocol parsers, allocator slack and HTTP/socket buffers need separate space.
Rust mirrors retain Vec backing capacities and previous authoritative mirrors
while a cursor is active. A conservative token-backing bound per slot is
`max(prompt_byte_limit, 8*C)` plus `8*(C+1)` digest bytes; active prompt/output
vectors, bounded metadata and active digest tables are additional. Begin has
one transient prompt-suffix copy (at most 4*C bytes) and one command buffer;
there is one exchange total and no forwarding output queue. Emitted tokens
can remain pending: a max-token terminal commits all but the last output,
which must not be fed or emitted twice.

`GET /healthz` includes `resident` with namespace, actual capacity/slot count,
effective `active_limit`, active/queued/cancelling counts, admission and
retained-prompt limits, quantum,
`prefill_duty_percent`, `prefill_scheduling`, deadlines and mailbox limits.
`adaptive_prefill` is null in fixed mode; adaptive mode reports effective
`min_tokens`, `bulk_max_tokens`, `contended_max_tokens` and `target_ms`.
When supplied, `fixed_contended_tokens` reports the explicit override and both
contended minimum and maximum equal it; `target_ms` then describes the inactive
estimator, not a latency bound. The new field is omitted when unset, preserving
the old health shape. `output_window_policy=reserve_full_budget` and
`side_window=null` describe resident admission. `resident=null` and
`output_window_policy=legacy` describe serial. These report configuration and
current bookkeeping; they are not measured capacity or throughput qualification.
No public yield/prefilled SSE vocabulary is added. Existing Anthropic
message_start/message_delta/message_stop and tool conversion/usage remain intact.

## CPU evidence and rollback

Set `MIRAGE_CURSOR_CPU_BACKEND` to the built
`mirage_cursor_backend_harness` when running Rust `cursor_stdio_interop` and
`resident_http`. Its actual C++ SessionEngine has two 1048576-position slots,
vocab 1024, model `cursor-cpu-fixture` and deterministic history/position/seed
arithmetic. The tests never silently skip this gate. The HTTP tokenizer covers
all 1024 IDs and card EOS 1. Interleave/history/cancel, actual loopback SSE and
executable startup/SIGTERM cases use that child. Capacity 128 exact boundary,
DSML tool flow, count/byte overload and stopped/drop receiver tests use an
explicit scripted CPU text backend; startup capacity refusal uses a controlled
Python pipe fixture. These fixtures do not establish model quality.

Short CPU histories and readiness do not qualify filled million-token histories,
GPU HTTP throughput, stability or host memory. Both ARM builds and both-host GPU
HTTP gates belong to the controller; keep at least 8 GiB headroom on each host.

To roll back, remove/set `MIRAGE_CURSOR_BACKEND=0` in the frontend and remove
`MIRAGE_V41_CURSOR_STDIO` from the native launcher, restoring its original
schema 2 resident/serial settings. Both sides must agree. The default frontend
remains `Engine::new` and schema 2; existing serial cache, child compaction,
output clamping, stall watcher and shutdown semantics remain in place.

## Opt-in native cumulative diagnostics

For a bounded resident measurement, set these environment variables on each
native TP2 rank's launcher before starting `--serve-session`:

```sh
export MIRAGE_V41_RESIDENT_METRICS_DIR=/existing/private/measurement-directory
export MIRAGE_V41_RESIDENT_METRICS_INTERVAL_MS=1000
export MIRAGE_V41_RESIDENT_METRICS_MAX_MB=16
```

The directory must already exist. Use a fresh directory for each process pair/case. Each rank exclusively creates
`rank-0.metrics.jsonl` or `rank-1.metrics.jsonl`, respectively, as a regular file
with mode 0600. Existing files, symlinks and incompatible generation, serial or
gate modes are rejected before serving. The interval accepts 1000–60000 ms;
the cap accepts 1–256 MiB (defaults 1000 ms and 16 MiB per rank). These are native
launcher settings; the frontend does not enable diagnostics automatically.
Leaving `MIRAGE_V41_RESIDENT_METRICS_DIR` unset disables diagnostics and creates
no files or extra clock/provider observations.

Records use `schema=mirage-v41-resident-metrics-v1`, identify rank/process and
sequence, and carry wall-clock nanoseconds for correlation and monotonic
nanoseconds for interval eligibility. `kind=start` forces an initial snapshot;
`interval` is emitted only after successful completed model work and at least
the minimum interval; `close` forces a final snapshot after clean replica close.
Idle time creates no samples and no timer/worker thread. `snapshot_elapsed_ns`
measures the host snapshot-provider call, including counter JSON conversion;
it excludes line serialization/writing and is not total logging overhead.

Every record has `scope=rank_cumulative`. `host_work.one_row_forward_calls` and
`one_row_forward_ns` count/time successful one-row host calls, including warmup
and the last prompt row. They are **not output-token counts**.
`prefill_runs`, `prefill_input_tokens` and `prefill_ns` count successful prefill
host calls, input rows and elapsed nanoseconds. Host-call time includes backend
waits and excludes frontend duty pacing. It does not establish exclusive GPU,
kernel or communication time. No new GPU synchronization is added.

`expert_store` reuses the existing 46-field grouped counter snapshot (decode,
prefill, cache/SSD I/O, limiter and prediction activity). Rank 0's
`engram.counters` contains row references, cache hits, row reads, read bytes,
fills and fill-wait nanoseconds, plus submitted/filled positions or rows,
read I/O/error totals, latency bucket counts, eviction/restart totals and
backlog/capacity waits.
Rank 1 explicitly reports
`engram.available=false`, `reason=rank_not_owner`, `counters=null`; it owns no
row service. `snapshot_available=true` means the required provider snapshot
succeeded, including that explicit rank-1 absence. Provider failure records
report false and null snapshots instead of fabricated zeros. These counters
include warmup and all interleaved requests; there are no prompts, token IDs or
request IDs in the log. Resident serial `RequestStats` remains disabled.

A complete collection must have a start, contiguous sequences and a final
`kind=close`, `collection_state=closed`, `clean_close=true` record. The sampler
reserves space for an incomplete terminal record when the cap is reached:
`collection_state=capped`, `clean_close=false`, `snapshot_available=false`.
Provider/write failures disable logging with one concise stderr notice and a
best-effort `failed` terminal record. Partial failed writes are rolled back on
the owned descriptor where the filesystem permits it. Missing/invalid final
lines, a missing clean close, or capped/failed records mean **incomplete**;
never infer a successful finish from a file ending in LF alone. A model error
propagates unchanged, and error unwinding does not manufacture a clean close.
Regular-file writes are synchronous host work; filesystem stalls and diagnostic
sampling can perturb service time even without a new worker or GPU fence.

Compare quiescent cumulative snapshots or complete fresh-process cases, and
bind both rank logs to the binary/model/case identities. Do not attribute
interleaved deltas to individual requests. Verify same-weight output identity
first; quantify instrumentation overhead with matched logging-off/on runs of
the same new binary. Public TTFT, elapsed time and actual emitted output-token
rates require independent frontend/native evidence. Diagnostics alone do not
qualify model quality, throughput or the four-state performance target.

The [2026-10-06 routed-prefill comparison](../reports/2026-10-06-v41-routed-prefill.md)
retains `MIRAGE_V41_PREFETCH_MIN_ROWS=3072` for the tested drowzeys ablated
model/profile at quantum 4096, duty 50%, four allocated 1M states and 192
stream slots. Setting 32769 exceeds the existing 32768-row native super-chunk
cap and selects routed touched-expert prefetch. It reduced logical delivered
bytes on both ranks but failed the preregistered long-request latency and mixed
short-request maximum content-SSE gap gates in both ordered comparisons.
Diagnostics-OFF confirmation was NOTRUN; runtime qualification remains OPEN.
This result does not change the official-model deployment default or establish
physical SSD bandwidth, exclusive GPU time or filled-1M performance.

The [2026-10-06 prefill-overlap comparison](../reports/2026-10-06-v41-prefill-overlap.md)
retains `MIRAGE_V41_PREFILL_OVERLAP=0` at threshold 3072 for that tested
drowzeys model/profile. Baseline already uses automatic waves; overlap1 changes
explicit arrival scheduling. The first ordered pair passes, while the second
fails cold median improvement and two individual long-request latency gates.
Exactness and finite operating/closure gates pass. Diagnostics-OFF is NOTRUN;
runtime qualification remains OPEN. This does not select final concurrency:
eight is an exploration ceiling, with selection based on measured aggregate
and per-request speed, reuse/replay, queueing, stability and actual-client
usability. Active generation, queued HTTP requests and allocated histories
are separate counts; the current native capability permits 1..8 slots.
The cited comparison used four allocated histories.
Public latency includes admission, preprocessing and queued waiting before
native Begin: lowering the active limit can increase time to first content and
completion even when native per-request speed improves.

The [2026-10-06 active-limit comparison](../reports/2026-10-06-v41-concurrency-balance.md)
retains active4 for the tested drowzeys model/profile with four allocated 1M
histories, overlap0, threshold3072, quantum4096 and duty50. In the fixed
4/1/3/2 screen, only active4 passes all 28 individual latency/phase elapsed
bounds; active1/2/3 fail 6/3/1. Lower caps can improve descriptive aggregate
rates while delaying cached short requests' first content by about 10–27s.
Native occupancy reaches the configured 1/2/3/4 caps without changing the
allocated history bank. Confirmation is NOTRUN by the selection rule.
This finite lower-range choice does not establish the global optimum,
native5..8 capacity, filled1M quality, long stability or actual-client overlap
qualification. The generic unset behavior and official-model public deployment
default remain unchanged; complete runtime qualification remains OPEN.
