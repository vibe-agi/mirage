# Cached first-token latency under prefill pacing

This extends the approved long-context concurrency design and delivery route. The user asks for continuing measured performance optimization while the newly delivered 1M concurrent service remains usable; no new long soak is authorized by this change.

## Evidence and problem

Final frontend15759422/source2f6d9d6 uses q4096 and duty50. In the completed 30-minute mixed checkpoint, `cycle-000009-family/request-a.json` has237 prompt tokens,236 cached tokens and10.067433106s to first public content. Its native first content followed admission by approximately10s even though the eventual first scalar operation was short. Source `resident_scheduler.rs` classifies every not-yet-prefilled request as prefill work, so an already cached request waits behind global pacing and other prefill turns. The observation motivates a focused optimization; it is not a claimed new benchmark.

Logical reuse alone does not prove materialized device state. `SessionEngine::advance` may truncate, restore, fork or reset before replay. Simply treating every `keep == prompt_len - 1` request as decode with the normal4096 budget would let a lost-state replay bypass prefill pacing.

## Required behavior

- With duty<100, an accepted, unprepared request with no emitted tokens, a positive kept prefix, exactly one appended prompt token, and no fork source may take one first Advance with `max_input_tokens=1` without waiting for the prefill gate. Cancellation remains on its existing path. The request already owns its normal target writer lease; admission/ownership rules do not change.
- This is a single scalar operation, not permission to run an unknown restored prefix at the normal chunk size. Native preparation may discover replay; the first Yield marks the request prepared, and any remaining prefill/replay must return to the existing paced round-robin. Native arithmetic, tokens, rollback and protocol remain unchanged.
- Such a scalar first operation is scheduled on the existing normal group/request round-robin, like scalar decode. It neither shortens nor extends the outstanding global prefill deadline and does not rotate the independent prefill turn. The clock may expire naturally while the pinned physical exchange runs. Replenishing cached arrivals must not indefinitely postpone eligible long work.
- The successful warm path emits the same first token as the former single appended-token run. It then uses the existing decode path. A first Yield without full prefill is never eligible for another unpaced bootstrap, even if its position repeats or decreases.
- Requests with a fork source, no kept prefix, more than one appended token, or existing prepared/replay state retain pacing. Duty100 keeps the original command budgets, ordering and timing behavior.
- Validation bounds follow the actual issued Advance budget rather than always assuming config.quantum. Existing old-snapshot cancellation and Begin validation are preserved; no unverified physical state is inferred from a mirror.

## Acceptance and delivery boundary

Deterministic paused-time CPU tests must demonstrate cached first-token progress during a closed gate, actual command budget1, unchanged global deadline, no bypass for cold/fork/long suffix/replay, no repeated probe after state loss, and eventual long-work progress under replenishing cached requests. Cancellation, request expiry, transport failure and pinned-exchange behavior remain covered. Relevant scheduler, protocol, real CPU C++ interoperability and HTTP tests run before review.

CPU tests establish scheduling and correctness contracts, not GPU speed or temperature. The existing1M service stays on frontend15759422 until a separately prepared short, measured comparison is reviewed and executed. No full capacity rerun, service restart, GPU workload, weights download or new deployment follows automatically from this local implementation. Preserve the old build and all qualification evidence. Do not claim a performance win from simulated time alone.
