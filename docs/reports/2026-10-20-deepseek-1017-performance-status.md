# DeepSeek 1017 optimization status — 2026-10-20

## Available service

The two-Spark service was restored and tested with the selected performance
configuration. It serves official `DeepSeek-V4.1-Flash-1017` with the dedicated
drowzeys 1017 abliteration patch, native MXFP4 weights and FP8 activations. The
model arithmetic, attention Q/DQ and default thinking were preserved.

- Anthropic base URL: `http://100.64.0.9:18971` (without `/v1`).
- Served alias: `deepseek-v4.1-flash`; existing credentials are unchanged.
- Four resident slots, each with 1,048,576-token capacity.
- Adaptive prefill: maximum quantum 32,768, duty 100%, contended quantum 8,192.
- Explicit device resident copy, shared split, lookahead with K=3 and RDMA.
- Request timeout: 3,600 seconds. Cache has no configured time expiry; eviction
  or service restart can remove retained state.

The active service uses the retained `95ed68dcd9ba` binaries and original EP2
containers, with the measured improved prefill configuration. It is owned by
`mirage-1017-availability-adaptive32-20261020` on the head. The new formal runtime
release described below is **not active**, and its supervisor remains paused.
Do not describe the current manual service as a completed supervised release.

After restoration, two warm short requests measured 19.20 and 19.18 output
tokens/s, each reporting 55 cached input tokens. A deterministic answer check
passed. An isolated real Claude Code request using `ANTHROPIC_AUTH_TOKEN`
returned the expected answer, and Claude reported contextWindow=1,048,576.
These are completed-request checks, not a full 1M-token workload test.

## Controlled prefill comparison

The same official model, patch, default thinking, temperature zero and synthetic
requests were used on the retained runtime. Short requests had a 128-token
output budget; long-input timing requests had a 16-token output budget.

| Measurement | Fixed 16K, duty 75% | Adaptive 32K, duty 100% |
| --- | ---: | ---: |
| Warm short decode | 19.35–19.40 tok/s | 19.12–19.14 tok/s |
| 16K first output | 14.174 s | 11.634 s |
| 64K first output | 55.735 s | 37.123 s |
| 16K retrieval, cold first output | 13.971 s | 10.114 s |
| 64K retrieval, cold first output | 54.449 s | 35.947 s |
| 16K retrieval, repeated first output | 0.078 s | 0.068 s |
| 64K retrieval, repeated first output | 0.119 s | 0.112 s |

The selected policy reduced first output latency by about 18% at 16K and 33%
at 64K in this comparison. Warm decode remained approximately 19 tok/s.
All 13 case outputs, including complete thinking text, matched the baseline
hashes; all eight answer checks passed. A fixed 32K/100% comparison produced
similar timing and the same outputs.

First output can be a thinking delta. It is not necessarily the first visible
answer. The first short request after a model restart was slower (about 4.14 s
to first output and 10 tok/s); the baseline had already been warmed, so that
cold request is not a controlled policy comparison. The tests do not establish
universal quality equivalence, base-versus-patch fidelity, or full 1M-input
performance. No speed gain from a smaller context or disabled thinking is
claimed.

## Prepared runtime and deployment limit

Runtime commit `7b121c0a7072672a481eda9c57e3f65d33baad3d` removes the
unauthenticated full-replica admission shortcut from the earlier experiment,
adds explicit recoverable performance/RDMA configuration, and preserves cleanup
when RDMA hardware drifts. A missing or changed device is checked before the
durable container-create intent. Source review passed; the final Linux CPU
suite passed 501 tests. Both new CUDA builds completed successfully.

The pair release is
`74435a1f578a9fcd3e8580cf6275d126994d0f853bab047966bfbf83650f60b6`.
Its full publication audit completed in 2,406 seconds. That existing release
path redundantly rereads unchanged model payloads when republishing a runtime;
future routine work must follow the incremental-validation policy instead.

The new operator configuration was prepared and installed while paused. Its
first actual startup failed before activating either GPU and closed its attempt
cleanly. Both old destination stages contain changed `binding.json` and
`composition-receipt.json` files from an earlier operation; the original
approved hashes still refer to the prior bytes. Other accepted document hashes
matched. The unchanged head model files retain their original inode, size and
mtime; ctime changed, and hard-linked files have link count two instead of one.
Equivalent historical worker continuity has not yet been established.

A subsequent read-only public `_rank_acceptance` check rejected the head's
current stage in 1.77 seconds: its startup profile no longer matches the
admitted stage facts. The profile incorporates the binding hash. Replacing
only the approval label would therefore be insufficient, independently of the
missing continuity evidence. This check read metadata and did not restart or
modify the available service.

Original approvals and the discrepant current files were preserved. Existing
binding metadata and successful answer tests are not a new payload hash audit.
A separate, explicitly documented adoption needs adequate continuity evidence
and public profile/acceptance checks before the formal operator can be switched
on. The retained tested service was restored so this work does not block use.

## Further work and permission

Continue local code optimization and offline checks. Default to validating
changed artifacts and affected dependencies, reusing valid unchanged model
evidence. Keep runtime regression scope separate from model byte verification.
Before the next deployment, restart, live configuration change, or disruptive
GPU experiment, present the candidate and ask the user for approval. The user
explicitly changed this permission after service restoration.

Local task evidence is retained under `reports/v41-1017-performance-20261020/`:
`prefill-comparison.json`, the baseline/candidate request records,
`pair-status-7b-current.json`, installation and failed-start observations,
`availability-smoke.stdout`, and `claude-auth-token-performance.stdout`.
Some helper artifact names contain the candidate tag even though their later
availability canaries used the retained runtime; the actual served provenance,
not the filename, determines the runtime under test.

## Next offline candidate

Commit `a15af5fb4c6e16577f1012130e50298d84341851` changes zero-wait
`lookahead_ids` polling to try the registry and submission mutexes once and
return unavailable if busy. Positive-wait calls keep their existing blocking
behavior. Successful lookup, stamp validation, CUDA event check and output copy
are unchanged. This affects optional prefetch timing, not model arithmetic or
real expert routing.

The existing CUDA test now also checks zero-wait results against ordinary Router
reference IDs and verifies that unavailable queries preserve output sentinels.
The successful zero-wait query follows the existing positive-wait completion
query because lookahead executes on a separate side stream. Independent scoped
review passed for specification compliance and code quality.

This candidate has **not** been CUDA-compiled, hardware-tested, timed or deployed.
The local machine has no CUDA compiler/GPU. The added test does not force actual
mutex contention. Fewer successful speculative polls could offset reduced
waiting, so no speed improvement is claimed. A user-approved isolated CUDA and
A/B experiment is the next step; the available service remains unchanged.
