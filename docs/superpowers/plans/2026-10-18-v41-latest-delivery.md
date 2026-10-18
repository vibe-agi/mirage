# Latest V4.1 performance delivery implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deploy the latest verified Mirage NVFP4 implementation on the two Sparks for real agent use, retaining model fidelity and measuring prefill, decode, and cache reuse.

**Architecture:** Preserve the existing colsplit2 TP2 packages, CUDA backend, Rust HTTP frontend, generation owner, and recovery supervisor. Freeze the user's current dirty source in an isolated worktree, build both ranks from one committed archive, qualify bounded performance changes, then promote the same admitted artifacts. Operational work and GPU use are coordinated by the root agent; source changes receive independent review.

**Tech Stack:** Python, C++20/CUDA 13 sm_121a, Rust, CMake, offline Docker toolchain, NCCL/RoCE, native stdio and Anthropic/OpenAI HTTP protocols.

**Spec:** The active user goal and the session clarification requiring latest optimized deployment take precedence over historical plans. Technical quality contract: `docs/superpowers/specs/2026-10-17-v41-nvfp4-quality-preserving-levers-design.md`; runbook: `runtime/experiments/deepseek_v41/nvfp4/ops/README.md`; fresh evidence: `reports/v41-quality-speed-20261018/summary.json`.

## Global Constraints

- Preserve `nvidia/DeepSeek-V4.1-Flash-NVFP4`, overlay SHA `5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`, quantization, sampler semantics, and the existing 1,048,576-token/four-slot capacity. No quality waiver is authorized.
- Keep TP world 2; physical hosts are `null@spark-2a59` (rank 0) and `null@spark-33bb` (rank 1). No four-host work.
- Final endpoint remains `0.0.0.0:18971`, model alias `deepseek-v4.1-flash`, and the existing protected API token. Never print credentials.
- Keep the 8 GiB reserve, memory/thermal guards, authenticated ownership, seccomp/container restrictions, lease checks, and cooldown/recovery policy.
- Preserve the original checkout and its user changes. Execute delivery work in the managed isolated worktree returned by the worktree tool; resolve its root with `git rev-parse --show-toplevel`. It has no CodeGraph index, so do not create one.
- Keep tracked source, tests, and documentation portable: use repository-relative paths or runtime-discovered roots instead of machine-specific macOS home paths.
- User explicitly authorized the latest optimized deployment. An old-version restart is only a comparison or rollback and never completes this goal.
- Source archive hashes must match on both hosts. Do not infer source identity from matching binaries or repin unexplained bytes.
- SPECULATE and SPEC_ADAPT stay off unless representative HTTP measurements justify enabling them. Latest code does not mean every experimental switch is enabled.
- Across optimization arms compare token arrays, committed history, sampled configuration, and available state digests. Compare close/protocol proofs between ranks within a run; operation counts can legitimately differ between sequential and speculative execution.
- Cold requests, warm weights, prefix reuse, TTFT, decode time, and total time are separate measurements. Divide by actual generated tokens; zero-token responses have no token throughput.
- Run only one full-model GPU workload on the pair at a time. Before builds or starts, confirm the service is paused/stopped and no other GPU workload is running. Keep original builds and rollback artifacts.

## Task 1: Make the offline build include the current correctness gates

**Files:**
- Modify `runtime/experiments/deepseek_v41/nvfp4/ops/build_tree.py`.
- Create `runtime/experiments/deepseek_v41/nvfp4/ops/build_checks.py`.
- Create `tests/test_deepseek_v41_nvfp4_build_checks.py`.

**Interfaces:** `build_checks.native_checks()` and `build_checks.rust_checks()` return the existing JSON runner's `[name, argv, timeout_seconds]` entries. `build_tree.py RANK FULL_COMMIT [PRIOR_BUILD_PREFIX]` and its receipt format remain compatible. Task 2 consumes the committed script and both check lists.

- [ ] Write a failing contract test before implementation. Import `build_checks` without starting a container or parsing process argv. Required behavior includes an explicit configure before the build, both new speculation targets built and run, and the already-built session-backend test actually run. A concrete assertion set is:

```python
checks = build_checks.native_checks()
names = [row[0] for row in checks]
assert names.index("native-configure") < names.index("native-build")
build_argv = next(row[1] for row in checks if row[0] == "native-build")
for target in ("mirage_tp2_speculation_test", "mirage_deepseek_v41_speculation_policy_test"):
    assert target in build_argv
    assert any(row[1][0].endswith("/" + target) for row in checks)
assert any(row[1][0].endswith("/mirage_session_backend_service_test") for row in checks)
```

- [ ] Preserve all existing native targets/tests and Rust `--locked --offline` lib/bin/build checks. Tests additionally assert positive bounded timeouts, native parallelism 2, Rust jobs 4, and no Docker invocation during check-list import.
- [ ] Extract the current check lists into the pure module. Add `cmake -S /workspace/src/runtime -B /workspace/output/native` before the build so targets added since the prior Makefile are available. Add the two speculation executables to the build and checks using their CMake paths under `native/modules/tp2_serving` and `native/experiments/deepseek_v41/serve`.
- [ ] Have `build_tree.py` consume those lists. Address its outer timeout being shorter than the native build's inner timeout using a bounded timeout derived from the check list. Preserve fresh-output and source-archive binding behavior; do not alter deployment or model execution.
- [ ] Run `PYTHONPATH=src:. pytest -q tests/test_deepseek_v41_nvfp4_build_checks.py` and the supervisor/prefill-policy regression subset locally. Run deploy/colsplit-release regressions on Linux (the real `renameat2` and `CLOCK_BOOTTIME` are required); do not weaken publication or clock checks to make macOS pass. Review and commit only this task's code and test changes after the user snapshot commit.

## Task 2: Build and qualify one complete latest source snapshot on both hosts

**Files/artifacts:** source commit/archive, host `latest-<commit12>-source`, host `latest-<commit12>-rank{0,1}`, their build receipts and logs, local delivery evidence under `reports/v41-latest-delivery-20261018/`.

**Interfaces:** Task 1's CLI produces `diagnostic-build.json` with source commit/archive, native/frontend pins and phase results. Subsequent tasks take the full commit, short tag, and exact binary hashes from those receipts.

- [ ] Compare copied tracked diff and untracked file hashes with the original checkout's receipt `reports/v41-quality-speed-20261018/source-snapshot-input.json`. Commit the isolated user snapshot separately from delivery changes; never amend or reset original work.
- [ ] Set `DELIVERY_REV` from `git rev-parse HEAD` in the isolated worktree and `DELIVERY_TAG` to its first 12 hex digits. Produce `git archive --format=tar` of that exact commit. Transfer the same archive to both hosts and compare SHA-256 before extraction to a new path.
- [ ] Check host memory, free disk, GPU processes, pause marker, and confirmed stop. Use the installed offline build inputs. Run the snapshot's `ops/build_tree.py` for each assigned rank with prior prefix `latest-5801937e18c3`. Retain and monitor the actual process/container handle; never duplicate an uncertain build.
- [ ] Verify every build/test phase's exit code and the archive pin in both receipts. Run the snapshot's `pin_receipt.py`. A failed build is diagnosed from its exact logs; reuse it only through the supported prior-build mechanism or an explicit, recorded resume.
- [ ] Run the existing component gates on each rank via `ops/gpu_run.py`: NVFP4 FFN, colsplit prefill with and without `MIRAGE_V41_NVFP4_STAGE_W2=1`, prefill FFN, and FP8 GEMV with that build's `native/resident-aot/cubins`.
- [ ] Run the native fixed-prompt generation identity gate using `ops/ab/genrun.sh` and explicit `--binary-root` overrides for the frozen prior/candidate builds. Compare all output tokens and available state/proof records, not only PASS lines. Repeat `MIRAGE_V41_VERIFY_BENCH=0,128/1,3,5/3` with span mode, checking both ranks' state equality and clean closes.

## Task 3: Qualify the user-experience improvements and select defaults

**Files/artifacts:** `ops/bench/speedtest.py`, existing prefix/agent fixtures, Task 2 binaries, fresh JSON/raw logs and a lever decision table in the delivery evidence.

**Interfaces:** Consume the qualified source/build pins. Produce a measured configuration and a closed list of this round's levers: admitted, no repeatable gain, regression, or evidence insufficient.

- [ ] Reuse the frozen service workloads: 22-token/128-output cold and warm decode; fresh 16K prefill; 16K/128-output; and four-request aggregate. Keep adaptive prefill/quantum 32768/contended quantum 8192/duty 100 as the initial reference.
- [ ] Carry over the fresh 2026-10-18 findings accurately: adaptive speculation benefits repeated continuations but did not establish generic code/chat gains, and the old zero-output chat rate is invalid. Do not use these native-stdio numbers as HTTP results.
- [ ] Inspect candidate HTTP request metrics for actual cached tokens and rank-wise Expert misses/stall time. Compare same-prefix repeats, true multi-turn tool histories, and fresh-prefix controls. Alternate execution order so a warm Expert cache cannot masquerade as a prefix-cache improvement.
- [ ] Review the existing prefill/Nsight reports before new tuning. Evaluate only evidence-backed bounded levers on the existing arithmetic path: grouped projection clears/launches already in the snapshot, prefill scheduling/overlap, cache reuse and checkpoint retention, and speculative draft depth/fault admission. Do not repeat previously rejected span AG/compute micro-tuning without new profile evidence.
- [ ] For a new source change, first record the bottleneck and write a focused regression/identity test, then implement the smallest change and rebuild from a new commit. For a configuration candidate, change one variable per A/B. Use at least three interleaved measurements for a claimed performance gain; keep output equality, prior warm-decode and prefill floors, and normal code/chat behavior.
- [ ] Preserve default-off speculation unless the relevant representative workloads demonstrate benefit. Explicitly record unsupported/low-payoff levers rather than declaring all optimization space exhausted. Independent review checks both evidence coverage and default selection before promotion.

## Task 4: Exercise the complete HTTP service on the latest candidate

**Files/artifacts:** `runtime/experiments/deepseek_v41/dual_node/test_agent_roundtrip.py`, `tests/test_deepseek_v41_agent_roundtrip.py`, snapshot `ops/make_operator.py`, generated operator/helper, current release/manifest receipts, HTTP qualification JSON and request logs.

**Interfaces:** Produce an immutable operator/release/configuration set for Task 5. The API token remains at the existing protected host path and is read only into request-client memory.

- [ ] Make the existing real tool/response/SSE gate usable against an authenticated endpoint: preserve `run(base_url)` compatibility, add keyword-only `api_token=None` and optional CLI `--api-token-file`, and send the token only in the API request header. Do not print/store the supplied token or use it in a URL/argv. Reject redirects instead of forwarding credentials to another endpoint. Keep the arithmetic-only tool handler and capacity/tool-result/READY assertions.
- [ ] Measure a bounded synthetic prompt through authenticated `/v1/messages/count_tokens` before checking its context rejection with max_tokens=1. The old output-budget-only probe is invalid because service admission caps the output request. Require the actual Anthropic prompt-too-long error shape and counted limit; a generic error, body-size limit, or failed count is not a passing capacity check.
- [ ] Add local HTTP-server regression tests before that harness change. Cover authenticated and unauthenticated compatibility, CLI token-file reading and empty-file rejection, incomplete/duplicate/out-of-order SSE terminal events, stream errors, and credential-safe redirect rejection. A valid stream must contain exactly one message_start, message_delta with stop_reason=end_turn, and terminal message_stop, in order. Permit the service's initial/interleaved ping events before terminal completion. These CPU tests qualify the client harness only; real model gates below remain mandatory.
- [ ] Generate the candidate operator from the qualified tag and preserve the historical template. For isolated HTTP qualification, make a separate operator copy on both hosts with its own `SCRIPT` filename and `server_addr=0.0.0.0:18972`; assert each expected replacement occurs once. Record both hashes. Keep canonical final operator at 18971.
- [ ] Follow existing owner preparation and start flow; do not bypass admission checks or alter unknown mismatched pins. The candidate may use the repository's diagnostic release mechanism, but its actual test coverage and remaining qualification scope must be stated honestly.
- [ ] Verify `/healthz`, target identity, capacity, scheduling, and both owner states. From the controller, exercise authenticated OpenAI and Anthropic requests, streaming completion, an actual emitted tool call followed by a tool result and final response, seeded sampling, two concurrent requests, and automatic prefix reuse on a multi-turn history.
- [ ] Compare candidate outputs with the frozen baseline's identical requests where applicable. Use actual HTTP usage/cached counters, complete stream termination, tool IDs/arguments, and final responses as evidence. Reject nonzero backend failures or missing completion events.
- [ ] Run a bounded ten-minute mixed-use trial including short chat/code, cached continuation, tool round trips, and a 64K input while preserving guard limits. Record throughput/TTFT, request errors, GPU temperature/memory, and terminal health. This does not claim an exhaustive 1M-context or day-long soak qualification.

## Task 5: Promote and hand over the latest verified implementation

**Files/artifacts:** canonical operator/helper, supervisor config, live generation/health/ownership records, delivery summary and client settings.

**Interfaces:** Final live generation must reference the exact qualified source/archive and artifacts; the user receives the actual accessible endpoint and remaining limitations.

- [ ] Complete an independent final review of source changes, receipts, quality/performance evidence and remaining findings. Resolve blocking findings before promotion.
- [ ] Stop the candidate through its owner/controller and verify both `confirmed_stopped` records. Drop clean page cache/compact memory using the existing runbook only while stopped after copies/builds; preserve all guard thresholds.
- [ ] Start the canonical latest operator on 18971, wait for `ready`, and repeat external authenticated generation, streaming, tool-result continuation and automatic-cache smoke on the final generation.
- [ ] Atomically select the new canonical operator in `supervisor/config.json`, resume the supervisor, and verify healthy supervision and clean ownership. Do not induce a destructive crash merely to test recovery; check the existing recovery tests, configuration and live status.
- [ ] Verify no candidate/test containers or detached test clients remain. Record both hosts' source/archive/binary hashes, generation ID, API/model settings, measured performance, quality checks, and explicit residual limits. Retain rollback artifacts.
- [ ] Audit every objective requirement against current evidence. Only then mark the active goal complete; an old stable restart, native-only smoke, or unfinished promotion does not satisfy delivery.
