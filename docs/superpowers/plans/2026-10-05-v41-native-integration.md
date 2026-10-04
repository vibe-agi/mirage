# V4.1 Resident State Native Integration Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run the real V4.1 prefill/decode and ordered TP2 replica on independent resident conversation states, then prove alternating real request cursors match isolated execution.

**Architecture:** Reuse the merged ModelRuntime state bank, resident SessionStates and resumable SessionEngine. One lane owns computation and scratch; each logical state owns full persistent history and checkpoints. Add explicit activation admission, a negotiated TP2 command guard, and coordinated cached prefill bindings; use the same serving objects for a native interleave gate.

**Tech Stack:** C++20/CUDA, existing TP2 authenticated control link, Python package/budget tests, CMake/CTest.

**Spec:** `docs/superpowers/specs/2026-10-03-long-context-concurrency-design.md`, sections 3–6 and 8–9; delivery order `docs/superpowers/plans/2026-10-04-v41-delivery.md`. Prerequisites already implemented: generic resident bank, request cursor, resident checkpoint store. This child plan delivers the native part of S2/S3. Rust multiplexed HTTP scheduling and full long-context acceptance follow immediately as dependent work.

## Global Constraints

- Target **1,048,576** total positions per main, child and independent session; minimum **524,288** only as an explicit matching Plan, never silent truncation. Start hardware admission at two resident states; four is a planning target, subject to measured memory.
- Physical `max_sessions=1`, one ordered lane, no production scheduler added in C++; native gate alone chooses a deterministic test order. Rust remains the future sole scheduler.
- Keep at least **8 GiB** system headroom on each host. Admit all bank/checkpoint/prefill/sampler/ExpertStore/Engram/collective/warmup resources. Payload estimates are bounds, not observed memory.
- Ordinary state selection changes precomputed pointers/metadata only: no history copying, device allocation, memset or new synchronization. Prior work must already have completed. Reset may clear shared derived scratch; it must preserve inactive persistent histories.
- Rebind node input/output/mutable-state, prefill window/KV/index/tails, Engram history, positions and generations consistently. No graph capture in initial bank mode; speculation must be off.
- Keep old defaults and serial clients supported. Native IDs are process-local and are never TP2 wire IDs. Existing authenticated deployment/connection epochs and frame sequence remain authoritative.
- No push or production promotion from CPU/gate evidence. Preserve int12 rollback and all failed test evidence. Controller owns SSH/build/load windows; implementers do not touch hosts. S0 work remains parked.

## Review Focus

1. A bound that pays for one state while allocating several must fail before model allocation; malformed or overflowed configuration must not consume native resources (Task 1).
2. A reset, stale generation, switch, or truncated command must be rejected before a follower invokes a model/collective hook (Task 2).
3. Alternating every token must still detect different rank outputs, including the last output before close; switching cannot erase the comparison (Task 2).
4. A dependent attention layer or Engram lookup must use the newly bound conversation's actual arrays; failed or unfinished prefill/verify cannot partially rebind (Task 3).
5. Cancellation, odd/even prefix fork and rollback must leave another active cursor's history, digest and generated tokens unchanged (Task 3).

---

## File Responsibilities

- `model_package_loader.{hpp,cpp}`: generic optional bank admission and activation forwarding.
- `deepseek_v41_budget.py` / `deepseek_v41_plan.py`: complete bank terms and actual 512K descriptor option.
- `resident_protocol.hpp` / `session_replica.hpp` / `tp2_link.*`: checked bank wire context, ordered dispatch, bounded message assembly.
- `resident_session.hpp`: native ModelSession adapter and opt-in configuration; no CUDA kernels.
- `prefill_state_binding.hpp`: validated immutable V4.1 state pointer records shared by production and host tests.
- `prefill_bindings.*`: coordinated publication and completed prefill/rollback boundaries.
- `resident_gate.hpp` / `v41_serve.cpp`: actual serving construction, opt-in, deterministic gate entry.

### Task 1: Admit a complete resident bank through Package activation

**Files:**
- Modify: `runtime/modules/model_runtime/model_package_loader.{hpp,cpp}`
- Modify: `src/mirage/adapters/deepseek_v41_budget.py`, `src/mirage/adapters/deepseek_v41_plan.py`
- Test: `runtime/modules/model_runtime/tests/model_package_native_harness.cpp`, `tests/test_model_package_native.py`, `tests/test_deepseek_v41_rank_package.py`

**Interfaces:**
- Consumes existing `ConversationStateConfig { size_t count; vector<string> lane_state_buffers; size_t max_reserved_bytes; }` and `ModelRuntime::activate(..., ConversationStateConfig)`.
- Produces trailing default argument `ConversationStateConfig states = {}` on `activate_model_package(...)`.
- Produces trailing keyword `resident_states: int = 0` on `deepseek_v41_memory_budget(...)`; zero is byte-for-byte legacy output. Nonzero accepts exactly 1, 2, 4 with explicit `side_slots=0`; `side_positions` stays irrelevant but valid in this mode.
- Budget names for bank: `runtime_state_bank` (payload ceiling), `runtime_state_bank_alignment` (physical arena alignment bound); both `loader_ledger=True`. Omit `plan_buffers_main_slot` and `plan_node_workspace` only in bank mode. No new budget schema keys.

- [x] **Step 1: Add failing native and Python tests.** `test_resident_bank_package_activation` uses the real loader and CPU native plugin: two states alternate distinct inputs/positions, reset one and preserve the other, no duplicate original arena, all resources released. `test_resident_bank_admission_before_allocation` asserts zero platform allocation for invalid disabled-mode options, max_sessions!=1, duplicate/unknown/non-state lane IDs, zero/obviously undersized ceiling, overflowing count/padding and activation ceiling below admitted bank. Python tests assert legacy budget equality, allowed count/side options, unknown persistent state classification refusal, exact checkpoint multiplier, no swap/aux allocation, bank/alignment terms, and real 524288 state shapes/rope extents.
- [x] **Step 2: Run RED.** Build the native harness then run `ctest --test-dir <build> --output-on-failure -R '^mirage_model_package_native_test$'`; run `PYTHONPATH=src:tests python3 -B -m unittest test_deepseek_v41_rank_package -v`. New option/interface assertions must fail before implementation.
- [x] **Step 3: Implement checked admission and budget.** Forward config only after generic package/Plan checks; validate it before first platform allocation. Preserve current weights/factory/ExpertStore peak accounting. In bank mode replace the old single-session allocation estimate with the explicit payload ceiling plus conservative physical alignment slack `2*(count+1)*(max_buffer_alignment-1) + 2*(max_workspace_alignment-1)`, using checked arithmetic. Check a Plan-derived minimum (lane and multiplied persistent arenas, workspace and existing launch/route host payloads) against the supplied ceiling before allocation; the Runtime remains the authoritative exact payload/side-fork bound checker. Do not build a second general Runtime layout engine.

  In Python classify `.index_topk` and `.candidates` as shared scratch; every other known session-state buffer is persistent. A conservative payload ceiling is the sum of `bytes + alignment - 1` for each Plan buffer with persistent multiplicity `resident_states`, plus **two** maximum node workspace allocations including their alignment padding, plus **16 MiB** declared native metadata reserve (launch arrays, bank records, optional side-fork records). This reserve is not an assertion that arbitrary future layouts fit: native exact admission rejects excess. Add the physical alignment term using the same formula as the loader. Keep all existing other budget terms and 8 GiB floor; checkpoints cost `(8 + 4*(resident_states-1))*checkpoint_bytes`, aux/swap cost zero. Add `524288` to `DEEPSEEK_V41_POSITION_CAPACITIES` and validate actual shapes. Record the bound formula in notes, not fake byte-valued metadata terms.
- [x] **Step 4: Run GREEN.** The two commands above pass; the native harness remains under its existing timeout and validates cleanup. Run `git diff --check`. Report 1/2/4-state bank terms at 512K/1M for both ranks, explicitly as computed admission bounds.
- [x] **Step 5: Commit.** `feat: admit resident state banks through model packages`.

### Task 2: Negotiate and guard every TP2 resident operation

**Files:**
- Create: `runtime/modules/tp2_serving/resident_protocol.hpp`
- Modify: `runtime/modules/tp2_serving/session_replica.hpp`, `runtime/modules/tp2_serving/tp2_link.{hpp,cpp}`
- Test: `runtime/modules/tp2_serving/tests/session_replica_test.cpp`, `runtime/modules/tp2_serving/tests/memory_protocol_test.cpp`

**Interfaces:**
- Add `ReplicaStateSnapshot { uint64_t generation, position, max_positions; }` and optional `ReplicaHooks::state_snapshot: function<ReplicaStateSnapshot(size_t)>`; absent retains legacy mode.
- Add `SessionReplica::negotiate()` for rank 0 before any bank operation; `follow()` performs its matching startup handshake. Bank count must be 1, 2 or 4, generation nonzero, actual capacities identical, positions initially zero, active slot zero, max_run_tokens in 1..32768. No speculation in this mode.
- Add opcodes `session_bank_command=8192`, `session_bank_hello=16384`, `session_bank_hello_reply=32768`, version **1**. Existing frame authentication and reply direction domain unchanged.
- Extend `receive_long(ControlLink&, size_t max_values = numeric_limits<size_t>::max())`; check each frame and aggregate bound **before insertion**. Reject empty continued fragments; preserve legacy valid traffic.

- [x] **Step 1: Add failing behavioral tests.** Real `SessionReplica` plus LoopbackLink/host states: negotiate two/four banks, alternate independent run/prefill, reset and fork, preserve greedy/fixed-seed sampling equivalence, verify close proof. Inject mismatched mode/count/capacity/generation/features, stale/skipped/replayed operation sequence, wrong active state, stale fork source/target, invalid committed count/result position, overflowed/negative counts, unsupported flags/speculation and aggregate continuation overflow. Assert zero state/model hooks invoked for a rejected command. Divergent last drawn token must be detected on the very next switch, health or close, not lost on select. Bound reassembly tests observe no aggregate growth past the cap and abort peer waiters on failure.
- [x] **Step 2: Run RED.** Build both `mirage_tp2_serving_test` and `mirage_tp2_memory_protocol_test`, then run `ctest --test-dir <build> --output-on-failure -R '^(mirage_tp2_serving_test|mirage_tp2_memory_protocol_test)$'`; new interface/guard cases must fail.
- [x] **Step 3: Implement one shared codec/transition validator and wrap all bank dispatch paths.** Logical wire ID is `slot+1`. Hello has four header words `(version,count,max_run_tokens,feature_bits)` (bits prefill=1, chunk=2, sampling=4), followed by each state `(ID,generation,position,capacity)`; reply must match exactly. Extend the real SessionLink reply decoder with a closed allowlist: existing health reply remains exactly three words; bank hello reply has flags=0, position=0, exactly `4+4*count` words and allowed count 1/2/4, still authenticated to the same deployment/connection/reply sequence/direction. Add actual TCP tests, including malformed hello and wrong reply opcode/direction/sequence; Loopback-only tests cannot prove this path. It has no collective and completes before warmup. Calling a bank method before negotiation fails locally. Reject mixed bank/legacy before the first model operation; failures use existing pair abort behavior.

  The command envelope contains version, monotonic operation sequence (starts at **1**, overflow fails closed), inner opcode/flags, active ID, declared committed-token count, predicted post-active ID/generation/position, state count, payload word count, all states' `(ID,generation,position,capacity,last_drawn_token)`, then the unchanged inner payload. Snapshot records use slot order; capacities are actual admitted capacities. Generation/sequence encode all uint64 bits losslessly rather than narrowing signed casts. Outer flags are zero after reassembly; outer position equals active start. Maximum aggregate words are `3*max_run_tokens + 64` with checked arithmetic; negotiated state count is at most four. Command payload/count/flags and deterministic transition are validated before either rank invokes a hook. Reuse one transition validator on leader and follower; do not duplicate wire rules in each opcode branch.

  Transitions: run commits 1; chunk commits token count; prefill commits tokens after checkpoint-pair prefix. Select only changes active ID. Reset selects target, increments only its generation, position=0. Fork selects target, increments only target generation, position=the transmitted source checkpoint. Truncate changes active position; truncation to zero increments its generation through reset. Checkpoint, health, stats/model and close do not change positions/generations. All other states remain unchanged. Validate actual post snapshots on both ranks before the next operation. Bank model extension is state-preserving; initial V4.1 extensions are existing stats begin/end. Reject verify/commit in bank mode before dispatch.

  Keep last drawn token per resident state. Preserve it over select, invalidate only the affected target on reset/fork/truncate, and invalidate current state after state-only work/model extension. Every envelope compares prior drawn tokens on follower, including switch/health/close, so interleaving cannot remove rank-output checks. All direct send paths (step, chunk, prefill, select/reset/fork/truncate/checkpoint, health, model, close) go through this guard; health retains its existing bounded reply. Normal command traffic gains no new per-command ACK.
- [x] **Step 4: Run GREEN.** Focused TP2 tests including existing legacy speculation/health pass; record guard rejection evidence and compare isolated/interleaved output/positions. Run `git diff --check`.
- [x] **Step 5: Commit.** `feat: guard resident TP2 operations by state generation`.

### Task 3: Bind native V4.1 state and prove real interleaving

**Files:**
- Create: `runtime/experiments/deepseek_v41/serve/resident_session.hpp`, `prefill_state_binding.hpp`, `resident_gate.hpp`
- Modify: `runtime/experiments/deepseek_v41/serve/v41_serve.cpp`, `prefill_bindings.{hpp,cpp}`, `prefill_driver.{hpp,cpp}` only for a missing boundary query if required, `CMakeLists.txt`
- Test: `runtime/experiments/deepseek_v41/serve/resident_binding_test.cpp` and existing `tests/prefill_driver_test.cpp` where rollback completion requires coverage

**Interfaces:**
- Native opt-in `MIRAGE_V41_RESIDENT_STATES=1|2|4`, absent/0 legacy. Bank requires `MIRAGE_V41_SIDE_SLOTS=0`, `MIRAGE_V41_AUX_POSITIONS=0`, speculation off, graph capture off and budget terms from Task 1. Initial service/gate keeps capacities from its real Plan (512K/1M); no descriptor resizing.
- `ResidentSessionPort` implements existing `v4st::SessionPort` and `v4st::ResidentStatePort`, with constructor `ResidentSessionPort(model::ModelSession&)` and `set_binder(function<void(size_t,uint64_t)>)`. Cache startup layouts; `snapshot(slot)` reads actual native handles; `active()` observes actual native binding. No raw native handle IDs on the wire.
- `PrefillSession::bind_state(size_t slot, uint64_t expected_generation)` prevalidates cached pointers and current transaction state, calls native bind, then publishes pointer records without throwing. Expose `binding_ready() const noexcept` if a caller needs the completed/healthy transaction condition; no implicit draining/rollback in normal bind.
- `PrefillLayerState { void* window; void* kv_cache; void* index_cache; float* kv_tail; float* score_tail; int capacity; }`; `PrefillStateBinding { array<PrefillLayerState,40> layers; int64_t* token_cache; uint64_t max_positions; }` and `make_prefill_state_binding(span<const v4st::StateView>, uint64_t max_positions)` in the pure host header. It validates actual geometry before returning a complete immutable record.
- `--resident-gate` requires two or four resident states and uses the same run_session construction and real `ReplicaSlotModel`/`SessionEngine::begin/advance/cancel`. It emits evidence and exits nonzero on mismatch; it is not a production scheduler or HTTP concurrency claim.

- [x] **Step 1: Add failing host tests.** Use actual allocated 4096-position V4.1 host state layouts for two/four states, then build pointer records. Assert all 40 windows and dependent compressed/index caches point to the selected state, tails only for sources 2/8/14, Engram history isolated, scratch unchanged on bind; reject missing/aliased/misshaped/overflowed views. With real CPU ModelSession bank plus adapter, assert cached views, positions, generation refresh after reset, old generation/out-of-band bind rejection and zero platform operations/allocations on ordinary select. Transaction tests reject bind during incomplete verify/prefill/open checkpoint and after failure; rollback work must complete before binding can be allowed.
- [x] **Step 2: Run RED.** Add host target `mirage_deepseek_v41_resident_binding_test`; build then `ctest --test-dir <build> --output-on-failure -R '^(mirage_deepseek_v41_resident_binding_test|mirage_deepseek_v41_session_state_test|mirage_tp2_serving_test)$'` plus `mirage_deepseek_v41_prefill_driver_test_remaining` if rollback code changes (do not rerun the unchanged long equivalence groups). Missing types/behavior must fail.
- [x] **Step 3: Implement activation and atomic binding.** Forward Task 1 config from serving activation only. Native derived scratch IDs are index_topk at layers **2,8,14,20,24,28,32,36**, plus `state.layer.20.candidates`; all other state is persistent. Read the bank bound from the rank's memory-budget document; reject missing/duplicate/malformed terms and configured checkpoint allocations beyond its checkpoint term before checkpoint allocation. Use the legacy single-mode path for existing generate/prefill gates unless explicitly serving/gating a resident bank.

  Construct runtime bank -> native port -> resident SessionStates -> PrefillSession -> install port binder -> negotiated replica -> warmup. During startup, cache each state's immutable views/prefill pointer record by temporarily binding native handles and restore slot zero before publishing readiness; do not call the not-yet-installed binder. At execution boundaries bind prevalidates all data and handle, native bind next, fixed-size/no-throw pointer publication last. Reuse shared weights, streams/events, workspace, sampler and verify journal. Replace only attention window/KV/index/tail/capacity fields and Engram token_cache; keep shared scratch derived. `commit()` must complete rollback's external prefill stream work before returning to a bindable boundary. Any CUDA failure remains pair-fatal. Legacy numerics and checkpoints remain unchanged.

- [x] **Step 4: Implement deterministic real resident gate.** Use bounded `AdvanceBudget{256}`, scalar decode, distinct valid prompts of **301,302,513,769** tokens (choose first N for N states), **16** output tokens, greedy and existing sampling `{temperature=1,top_p=.95,seed=7}`. Run isolated reference then alternating cursors on reset states; compare generated token sequences, actual committed history, digest and position per state. Require two cursors to make model progress before either long prompt completes. Add cancellation of one cursor while another completes equivalently, and explicit fork/rollback at **301/302** with a retained checkpoint and source lease protections. Print ordered progress, zero history-copy bind assertions/counters, runtime bank bytes, checkpoint bytes, actual capacities, snapshots and both-rank close proof. Do not set fake positions to claim capacity. Stats for the gate are aggregate; existing whole-request statistics are not claimed multiplexed.
- [x] **Step 5: Run GREEN.** Focused host targets and rollback test pass; `git diff --check`. Implementer reports code/test completion; controller then builds full ARM Release on both hosts before the final whole-branch review. CUDA compile/build problems return to this task implementer for a focused fix; passing host tests do not establish native compilation. Real numerical qualification is the controller acceptance below.
- [x] **Step 6: Commit.** `feat: run V4.1 resident states through prefill and TP2`.

## Controller Native Acceptance

After all code tasks and whole-branch review, use the exact reviewed ARM candidate to run three frozen legacy references, latest prefill gate and new **two-state/1M-Plan** resident gate with speculation off and paired thermal/memory monitoring. Compare source/binary identities and collect both-rank results/close proof/teardown. Restore int12 after the bounded window. This short gate proves state switching and numerics, not two processed 1M histories, HTTP concurrency, speed or stability qualification. Hardware failures remain failures and must be resolved before integration/deployment claims; native code changes after review need a scoped fix review.

## Build and Execution Notes

- Working branch: `codex/v41-native-integration-20261005`; isolated worktree under `/home/developer/.cache/mirage-ops/worktrees/v41-native-integration-20261005` after checkpoint branch merge. Controller owns its ledger and reviews; one implementer at a time.
- Use CMake/CTest `/home/developer/.cache/mirage-ops/codebase-review-20261003/build-tools/cmake/data/bin/`; host-only external build project analogous to the checkpoint project, with paths changed to this worktree. JSON headers `/home/developer/.cache/mirage-scratch/v3/deps/include` are already installed. No package installation or full unrelated suite.
- Each task reports RED/GREEN commands/output, exact commits, interface decisions and limitations. Independent task review plus whole-branch review; locally merge when passed, archive ledger, remove own merged branch. Standing authorization covers dependent plan execution and local merge; do not request another approval.
- Controller may amend exact test plumbing where existing target names differ, with a ledger ruling. No implementation task is complete merely because documentation or a fake state test passes when its production wiring is missing.

## Self-review

Spec sections 3–4 and native section 6 map to Tasks 1/3; native state order in section 5 maps to Task 2; interleaving/cancellation/fork numerical acceptance in section 9 maps to Task 3. All five Review Focus risks have owner tests. Shared interfaces match the definitions above; Task 3 consumes Task 1's loader config/budget and Task 2's snapshot/negotiation. Full Rust fairness, HTTP bounded routing and two/four genuinely filled 1M histories remain the next dependent plan and acceptance work; they are explicit scope gaps, not waived user requirements. Scope is native integration only, with no independent S0 prerequisite revival.

## Completed acceptance — 2026-10-05

Implementation and independent task reviews complete: Task1 `57493a0`; Task2 `ea7ffab` plus scoped allocation fix `3804000`; Task3 `9edc867` plus test-only GCC13 Release hook fix `5edfc12`. Final whole-branch code review approved with no open findings. Both complete ARM/CUDA Release builds pass at `5edfc126a8ad469158ac6563db048cd76b040915`; related native tests7/7 perhost, CTest4.14/4.30s. Both1872-file source manifests verified, stripped serving executable SHA256 `91951d926a6c03426b5cd3179b1aec2af2afcc35a24f6a59e3341cd2dd16f22c` agrees.

The exact candidate passed three frozen reference cases on both ranks with identical output artifacts, plus10 prefill/verify cases perrank matching the prior frozen numerical fields. Two and four actual resident states on unchanged1048576-position Plans passed greedy/seeded isolated-vs-alternating output/history/position checks, cancellation,301/302-prefix fork/rollback and concurrent source continuation. Measured ordinary-bind history-copy bytes were0, with248(two-state)/376(four-state) binds perrank. Both-rank close proofs and clean exits match.

Two-state run: Head/Worker minimum MemAvailable15.54/15.75GiB, max62/65C. Four-state run:13.63/13.88GiB, max65/68C; initial four-state Expert cache reduced by256slots perrank to4141/4188 plus192stream slots. All hardware/software thermal counter deltas0; boots and direct links unchanged. These are short real histories on fully allocated Plans, not filled multiple1M histories, HTTP/SSE concurrency or speed/stability qualification.

Evidence root: `/home/developer/.cache/mirage-ops/v41-native-integration-20261005/`, gate-{c1,gen16,w2,prefill,resident2-retry1,resident4}/numeric-result.json. First resident2 launch failed before model execution because of a missing bind-mount target in a readonly directory; failed evidence remains in gate-resident2. Corrected harness overlays an existing activation filename, without modifying the original deployment. The first ARM build failure logs also remain preserved.

Next dependent work is the negotiated cursor stdio protocol and Rust HTTP scheduler, followed by genuine concurrent long-history and performance/stability acceptance. This implementation is eligible for authorized local integration; production promotion remains withheld.
