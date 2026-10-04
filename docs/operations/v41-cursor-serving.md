# V4.1 cursor serving

Cursor serving is an explicit opt-in on both sides. Rust owns admission,
cache leases and fair scheduling; C++ executes begin/advance/cancel on the
existing ordered TP2 model thread. Physical `max_sessions=1`, eager execution
and speculation off remain required. A state count alone never enables it.

Set `MIRAGE_V41_CURSOR_STDIO=1` on the native resident backend and
`MIRAGE_CURSOR_BACKEND=1` on `mirage-model-server`. Keep `MIRAGE_BACKEND`,
`MIRAGE_BACKEND_ARGS`, the pinned `MIRAGE_TOKENIZER` and `SERVER_ADDR`
(default `127.0.0.1:8888`) as for serial serving. The frontend requires an
exact schema 3/cursor 1 capability handshake and rejects `mock`, schema 2 or
unequal slots. Production main requires each actual slot to have at least
524,288 positions; the target is 1,048,576 for **each** main, child and unrelated
session. Capacities are never added together. `MIRAGE_ALLOW_UNVERIFIED_TOKENIZER=1`
is only used by the synthetic CPU test fixture; normal card identity and
vocabulary checks remain enabled.

## Configuration

All numeric cursor settings are positive integers; invalid values fail startup.
An explicitly empty namespace is invalid. Omitted settings use these defaults.

| Setting | Default | Meaning |
| --- | ---: | --- |
| `MIRAGE_CURSOR_NAMESPACE` | `default` | Server-controlled 1..128 UTF-8 bytes |
| `MIRAGE_CURSOR_QUANTUM` | 256 | Input tokens per advance, at most negotiated 32768 |
| `MIRAGE_CURSOR_PREFILL_DUTY_PERCENT` | 100 | Operator-set prefill duty, integer 1..100 |
| `MIRAGE_CURSOR_PROMPT_BYTES` | 67108864 | Aggregate admitted prompt backing bytes |
| `MIRAGE_CURSOR_READY_S` | 300 | Transport handshake timeout |
| `MIRAGE_CURSOR_OPERATION_S` | 120 | Transport-owned operation timeout |
| `MIRAGE_CURSOR_SHUTDOWN_S` | 5 | Bounded child shutdown/reaping timeout |
| `MIRAGE_CURSOR_QUEUE_S` | 900 | Deadline while waiting for a slot/owner |
| `MIRAGE_CURSOR_REQUEST_S` | 7200 | Total deadline starting at submission |
| `MIRAGE_CURSOR_CANCEL_S` | 150 | Cancellation completion deadline |

Request timeout must be at least queue timeout; cancel timeout must exceed
operation timeout. These are failure bounds, not latency promises. The legacy
`MIRAGE_BACKEND_STALL_WARN_S`/`MIRAGE_BACKEND_STALL_S` watcher runs only in
serial mode. Resident queue waiting is not backend silence.

At the default duty 100, dispatch has no pacing wait. A lower duty inserts a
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

`MIRAGE_QUEUE_DEPTH` defaults to 16: admission count is actual slot count plus
that queue depth, reserved before polling a generation body or tokenization.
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
| Staged operation batch | At most 8 events, exactly one independent boundary |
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
active/queued/cancelling counts, admission and retained-prompt limits, quantum,
`prefill_duty_percent`, deadlines and mailbox limits. `output_window_policy=reserve_full_budget` and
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
