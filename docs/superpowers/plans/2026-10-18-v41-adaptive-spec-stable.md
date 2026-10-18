# V4.1 AdaptiveSpec C′ Stable Slice

> **For agentic workers:** land a *shippable* AdaptiveSpec C′ slice only.
> Do not mix unrelated NVFP4 kernel / multi-Spark ring dirt into this slice.

**Goal:** A stable, default-off AdaptiveSpec C′ that both ranks can enable
identically (`SPECULATE=1` + `SPEC_ADAPT=1`), with host gates green and a
pinned Spark timed A/B recipe. Production defaults stay off until Spark
bit-exact + throughput evidence lands.

**Architecture:** EMA accept-length adapts draft `k`; `SPEC_FAULT=all` only
when multi-token accept is likely, or during a bounded draft-hit discovery
probe under cold `row0`. Explicit `MIRAGE_V41_SPEC_FAULT` locks fault mode.

**Tech Stack:** `adaptive_spec.hpp`, `speculation_policy.hpp`,
`session_replica.hpp`, V4.1 `--serve-session`; hosts `spark-2a59` /
`spark-33bb` side trees.

**Prior review:** `docs/reports/2026-10-18-v41-adaptive-spec-review.md`.

## Stable-slice file set (commit boundary)

**In scope (adapt only):**
- `runtime/modules/tp2_serving/adaptive_spec.hpp` (new)
- `runtime/modules/tp2_serving/session_replica.hpp` (on_verify_stats, controller, k truncate)
- `runtime/modules/tp2_serving/tests/speculation_test.cpp`
- `runtime/experiments/deepseek_v41/serve/speculation_policy.hpp` (new)
- `runtime/experiments/deepseek_v41/serve/tests/speculation_policy_test.cpp` (new)
- `runtime/experiments/deepseek_v41/serve/v41_serve.cpp` (policy wiring + logs)
- `runtime/experiments/deepseek_v41/serve/prefill_bindings.hpp` / `.cpp` / `.cmake`
- `runtime/experiments/deepseek_v41/serve/CMakeLists.txt` (policy test target only)
- `docs/reports/2026-10-18-v41-adaptive-spec-review.md`
- `docs/reports/2026-10-17-v41-nvfp4-t2-t31-measurement.md` (C′ note only)
- `docs/reports/2026-10-17-v41-nvfp4-speculation-research.md` (C′ row only)
- this plan

**Out of scope (leave dirty / separate):**
- NVFP4 CUDA kernels / plugin / projection
- `tp_world.hpp`, Spmd/Loopback world changes, multi-spark ring plan
- unrelated serve/driver/metrics churn not required by adapt

## Global Constraints

- `MIRAGE_V41_SPECULATE` and `MIRAGE_V41_SPEC_ADAPT` default **0**.
- Both ranks must use identical env (including `SPEC_FAULT` / `_MAX`).
- Bit-exact vs sequential before any throughput claim.
- No EXL3 / DSpark weights; prompt-lookup only.
- Do not claim Spark speedup until timed A/B with token identity.

---

### Task 1 — Residual harden (Codex)

**Gate:** host speculation + policy tests PASS under -Wall -Werror; ASan/UBSan if available.

1. Re-audit P1/P2 fixes from the review report; close any leftover gaps:
   - follower observe parity
   - probe expire on short drafts
   - `k < fault_k_min` forces row0
   - legacy + resident both call `configure_speculation`
   - `FAULT_MAX` with automatic adapt
2. Add any missing unit/integration case that would have caught those bugs.
3. Keep defaults off; keep explicit FAULT lock.

### Task 2 — Host verification (local)

**Gate:** both binaries exit 0.

```sh
OUT="${TMPDIR:-/tmp}/mirage-adapt-host"
mkdir -p "$OUT"
c++ -std=c++20 -Wall -Wextra -Wpedantic -Werror \
  -I runtime/modules/tp2_serving \
  -o "$OUT/mirage_tp2_speculation_test" \
  runtime/modules/tp2_serving/tests/speculation_test.cpp
"$OUT/mirage_tp2_speculation_test"

# policy test: CMake target mirage_deepseek_v41_speculation_policy_test,
# or the portable recipe in docs/reports/2026-10-18-v41-adaptive-spec-review.md
```

### Task 3 — Spark timed A/B (both ranks identical)

**Gate:** token IDs / histories match baseline; report verifies/usable/draft_hits + adapt_k/ema/fault; no claim without ≥2 reps each of rep + chat.

```sh
unset MIRAGE_V41_SPEC_FAULT MIRAGE_V41_SPEC_FAULT_MAX
export MIRAGE_V41_SPECULATE=1 MIRAGE_V41_SPEC_ADAPT=1
export MIRAGE_V41_SPEC_K=5 MIRAGE_V41_SPEC_NMIN=2
export MIRAGE_V41_CURSOR_STDIO=0
# --serve-session protocol-v2; rebuild side trees from same tip
```

Arms: (0) SPECULATE=0; (1) SPECULATE=1 SPEC_ADAPT=0 SPEC_FAULT=all k=5; (2) adapt.

### Task 4 — Land notes + commit-ready slice

**Gate:** measurement.md has C′ status; adapt-only `git status` clean of out-of-scope files when staging; commit only on user request.

---

## Done when

1. Host gates green (evidence in this session). **PASS**
2. Stable-slice file set is isolated and documented. **PASS** (see review)
3. Spark recipe pinned; if Spark reachable, A/B numbers recorded; else residual risk explicit. **PASS (SAPA 2026-10-18)** — see measurement.md C′ table; rep ADAPT 1.21× vs OFF, FIXED 1.34×; chat flat; digests match within class.
4. Defaults remain off — “stable” ≠ “prod-on”. **PASS**

**Ship note:** production default still SPECULATE=0 / SPEC_ADAPT=0. Enable on
Spark side trees only after matching env on both ranks. Commit adapt-only
slice on user request (keep NVFP4/multi-spark dirt separate).
