# Latest Spark service deployment — 2026-10-11

The service is running the native backend and frontend built from
`dd6e5c0e79de83a024f040cf0bd28d768023a01f` on both Sparks. It listens on
`0.0.0.0:18971`; actual requests from the controller over Tailscale succeeded,
and the Worker independently reached the Head's Tailscale address.

## Runtime identity

- API: `http://spark-2a59:18971`, served name `deepseek-v4.1-flash`.
- Base: `nvidia/DeepSeek-V4.1-Flash-NVFP4`, existing replacement-weight package.
- Overlay SHA-256: `5a777976d86d03b681fde951c08908bc49e3b243007e8cfed3c1934bcb07a2c5`.
- Resident capacity: 1,048,576 tokens per slot; four slots and active limit four.
- Shared session policy: checkpoints 8/4, interval 8,192; generic
  `MIRAGE_SESSION_*` environment names.
- Adaptive prefill: bulk 32,768, contended 8,192; joint decode limit four.
- Generation: `9beacb98f247573e1ea572d90d667bcd27ce2527b892bb85116b7408fccf4301`.
- Release: `7a51420831d8772b917fc98cd7ef1ae04eae9050052fc7ed12e64e3ee385772b`.
- Both hosts retain their source/archive/build receipts under
  `/home/null/mirage-nvfp4-20261008/latest-dd6e5c0e79de-*`.
- Head lifecycle state:
  `/home/null/mirage-nvfp4-20261008/first-model-perf-9beacb98f247`.

## Fault and fix

The prior process exited with `V4 open checkpoints exceed the slot's limit`
during prefill. The common TP2 replica had sent every pending rollback hint
and periodic checkpoint in one layer-major transaction, exceeding the active
slot's finite checkpoint buffers. A CPU regression reproduced that exception.

The shared replica now splits transactions only when their requested captures
exceed the active slot's budget. It preserves hints, token order and rank replay.
Adjacent checkpoints can create a one-token piece; that piece uses the existing
step/checkpoint protocol, preserving the resident prefill minimum of two rows.
The fix applies to the shared scheduler rather than selecting a specific model.
The latest build also includes the previously merged configuration-driven model
composition support and generic session policy.

## Verification

- Controller: TP2 replica and session-state tests passed; target-manifest test
  passed; Python deployment suite **208 passed**.
- Each Spark: native compilation, complete TP2 replica test and session-state
  test passed. Frontend library tests **187 passed, 1 ignored**; binary tests
  **6 passed, 1 ignored**; release build passed.
- Both source archives have SHA-256
  `a97e4ded1a8a9c6ccb215beaf37f4a831f32fe7cc424d57ac7bec2343621ae55`.
- Eight real external requests passed: one normal request, one completed SSE
  stream, four concurrent arithmetic requests, a 7,348-token multi-turn request
  with many checkpoint boundaries, and its cached continuation.
- The multi-turn request completed in 9.40 seconds. Its continuation reused
  7,349 tokens and completed in 1.10 seconds. These are smoke observations,
  not a representative throughput benchmark.
- Health remained `ok`, no backend failure, zero active/queued requests after
  the run. Joint decode counters recorded a width-four batch.

Native SHA-256: rank 0
`c8fdb19a9e6fdf078943bccc0b74421eeb606d8769cc8ad3f6c0d23c7cde4f20`, rank 1
`ef1675a9bef791fbdae756e96c32354aacffe6f07d39be1949992de49a52ae7e`.
The native binaries are not byte-identical; no reproducible-binary or new
full-model bit-exact qualification is claimed. Both frontend binaries have
SHA-256 `bcabadd509cb429353ab9f753ce7930369909234b611afe64da7ff6161c20704`.

## Scope and recorded decisions

The user's deployment request superseded the earlier composition plan's ban on
live service changes. Prior builds and the unrelated dirty task report were
preserved. The existing 1M/four-slot model packages were reused; no model download
or replacement-weight change was needed. Rebuilt AOT cubins and their receipts
are bound to this new release rather than inheriting historical byte pins.

The deployment remains a diagnostic release with real smoke evidence. The user
asked to defer very long runs: this deployment did not repeat a full 1M prompt,
extended soak, model-quality evaluation, or complete frozen numerical suite.
Independent code review found no remaining Critical/Important issue. Its one
coverage limitation remains: the replica's toy store does not model checkpoint
eviction; real legacy one-checkpoint replacement is unsupported and is not part
of this resident deployment. No deferred minor code findings were reported.

## Client

The previous API URL, authentication and model aliases still apply. To expose
the configured context capacity to Claude Code, set:

```sh
export CLAUDE_CODE_MAX_CONTEXT_TOKENS=1048576
claude
```
