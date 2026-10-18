# V4.1 Speculate Action Order (Mirage map of sudoingX sequence)

> **For agentic workers:** execute phases in order; do not start B/C until A’s gate passes.

**Goal:** Make output-invariant speculation *pay* on NVFP4 colsplit2, then enable it — mirroring sudoingX’s Oct 10–11 *order of moves*, not their EXL3/DSpark stack.

**Architecture:** Exact verify first (T3.1), then SPECULATE + depth table (T3.2/3), then proven overlap only. Product contract: bit-exact vs sequential; no EXL3 drafter weights; do not claim 103 tok/s.

**Tech Stack:** Sparks side trees `m1-span-20261017-rank{0,1}`; `VBENCH` / `MIRAGE_V41_PREFILL_TRACE`; `speculation.hpp` prompt-lookup.

**Spec / research:** `docs/reports/2026-10-17-v41-nvfp4-speculation-research.md`, `docs/plans/deepseek-v41-speculative-decode.md`.

## Global Constraints

- `state_matches_stepwise=yes` and finite checks on every VBENCH.
- SPECULATE production default stays 0 until Phase A+B gates pass.
- Reject EXL3 / DSpark weights; prompt-lookup (or later EAGLE-class) only if verify path stays exact.
- Do not re-open host-serial SPAN_MX, fused FFN AG, AG∩up pipeline, or set-release∩LM without new nsys proof.
- Break-even at C1≈42: verify w=5 ≲ **~117 ms** — **met (VBENCHA28: 112.2; A32 fused MX: 103.6)**.

---

### Phase A — Verify pays (their “kernels + k=5” morning)

**Gate:** verify w=5 median ≲ 117 ms; drafted ms/token (V10 or measured acceptance) < C1.
**Status: GATE PASS (VBENCHA28).**

1. TRACE / nsys on current V26 stack (attribute attn / FFN / span_head / NCCL).
   - **Done (VBENCHA27, V26 stack):** verify w=5 untraced **123.5**; traced
     `run_span_verify` wall **124.8** vs `layer_major` **118.5**.
     Buckets (verify): expert **62.1**, attention **33.7**, combine **17.5**,
     route **3.8**, engram **3.1**, span_head/decode **4.0**.
2. **Landed:** skip per-layer `cudaStreamSynchronize` finite check in
   `mirage_v41_prefill_ffn_partial` for `rows <= kSpanRows` (same env as
   decode: `MIRAGE_V41_NVFP4_SYNC_FINITE=1` restores sync).
3. **VBENCHA28 (untraced):** verify w=5 **112.2** (was 123.5); w=3 **86.2**;
   w=1 **59.7**; C1 **42.3**; `state_matches_stepwise=yes`. Gap to break-even
   closed with ~11 ms headroom.

### Phase B — Speculate + depth (their “depth + AR” afternoon)

**Gate:** side-gen SPECULATE=1 token/proof identity vs off; report acceptance.
**Status: GATE PASS (serve-session SPECS0/1).** Phase A verify w=5 = 112.2 ≲ 117.
48-token greedy streams bit-identical (digest `432087d60daf3967`);
`verifies=11 rows=66 kept=11 usable=11 draft_hits=2`; replica
`successful_steps=39` (vs 48 off). Production default stays SPECULATE=0.

1. **Done:** resident keep verify/commit when SPECULATE=1; `can_speculate`
   allows `state_snapshot`; advertise `resident_protocol::speculate`.
2. **Done:** allow `session_health` while VERIFY is provisional (peer_memory
   after verify was failing closed at `provisional_rows == 0`).
3. Fixed k=5 harness (`/tmp/run_specb_serve.py` + `prof_launch_serve.py`).
4. **Done:** acceptance/depth table k∈{1,3,5} vs SPECULATE=0 — all
   bit-identical (`432087d60daf3967`); each k: `verifies=11 draft_hits=2
   kept=11`. Serve SPECULATE w≤4 was failing `route_poll` on fused span M1;
   `colsplit_span_m1_enabled` skips rows 2..4 (wave path; keep rows=1 and
   w≥5 on fused M1). Raw: `/tmp/m1_spec_accept_table.json`.
5. Next: attention (~33) residual; AR only if nsys still shows collective
   dominate.

### Phase C — Overlap / bytes (their “overlap” morning)

**Gate:** nsys shows idle bubble closed; wall improves; bit-exact.
**Status: EXHAUSTED** (no new independent overlap edge).

1. **Inventory (safe knobs exhausted / prior regress):**
   - Default stack keeps: `SPAN_UP`, `SPAN_MX`, `SPAN_DOWN_MX`, `WO_A_FP8`,
     WO-B BF16 AR, `SHARED_SPLIT` side gather, finite-sync defer on small spans.
   - Opt-in only (prior no-win or regress): `SPAN_AG_PIPELINE`,
     `SPAN_AG_FUSED`, `SPAN_DOWN`, set-release∩LM, host SPAN_MX.
   - Span M1 skipped for verify rows 2..4 (serve `route_poll`); w=1 and w≥5
     stay on fused M1.
   - Attention ~33 ms: WO A/B env flips reconfirmed (ATTN probe).
2. **VBENCHNSYSC1** (current stack, verify w=5×3 under nsys): wall
   `span_ms_median=102.863` / C1 `44.9` / PASS. Densest 200 ms verify
   window: GPU busy ≈96% (`idle_frac≈0.043`); AG ≈11.5 ms with
   `solo_frac≈0.22` (most AG already concurrent). Session-level ~9–10 ms
   serial AGs sit outside verify density (init/teardown). No clear
   independent producer/consumer left that is not a re-try of regressed
   `SPAN_AG_*` / set-release∩LM. Residual is compute-bound (attn/batch),
   not idle-bubble overlap.
3. **Plateau:** B accept table PASS; C nsys shows no new overlap lever;
   VBENCH deltas vs A32/A34b/ATTN (~103–105) within noise. Stop goal loop.
4. **Post-plateau compute cuts:** `span_down_mx` (VBENCHEDOWNMX ≈−8.7 ms,
   verify ~95–97). ATTR95 residual: expert ~46 > attn ~33 > combine ~12.
   NSYS95: `span_mx_grouped` up 15.5% / `fp8_gemm_small` 9.1% /
   `span_mx_grouped_down` 8.9%.    Up Steps=32/Stages=2 launch-fail (smem >
   SM121 101376); Steps=32/Stages=1 PASS but Δ≈−1.8 ms — both reverted.
   `fp8_gemm_small` N→64/Stages→2 PASS but **+2.7 ms** — reverted.
   Down Steps→20 PASS but Δ≈−1.3 ms — reverted. Local compute micro-opts
   under gate; next class: AG / multi-Spark /
   `docs/superpowers/plans/2026-10-18-v41-multi-spark-ring.md`.

## Explicit non-goals

- 103 tok/s headline as acceptance
- Shipping EXL3 / DSpark drafter
- Confidence-head adaptive k before Phase A gate
