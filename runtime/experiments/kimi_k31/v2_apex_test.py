"""Offline unit & integration tests for Kimi K3.1 V2 Apex optimizations.

Covers:
  - Exact Leviathan rejection sampling distribution (Top-32 softmax q & Dirac q,
    chi-squared + TV distance + boundary cases: top_k=1, top_p<1, q(d)=0, p(d)=0, T->0).
  - O(1) 4-gram hash-chain SuffixMatcher (scoring, vision tokens, rollback truncation,
    adaptive cooldown, high-temperature guard, latency).
  - V2Pipeline & Engine.generate protocol wiring for AS, US, UX (R=5/9), UXS (R=5/9),
    and clean env-flag A/B switches (MIRAGE_K31_SAMPLED_SPEC, MIRAGE_K31_SUFFIX_LOOKUP).
"""

from __future__ import annotations

import math
import os
import random
import struct
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

K31_DIR = Path(__file__).resolve().parent
if str(K31_DIR) not in sys.path:
    sys.path.insert(0, str(K31_DIR))

from frontend_test import Bytes, MockV2Rank
from serve import Engine, Sampler
from suffix_matcher import SuffixMatcher
import v2_pipeline


def _filtered_target_probs(logits: list[float], temp: float, top_p: float, top_k: int) -> list[float]:
    n = len(logits)
    best = max(range(n), key=lambda i: (logits[i], -i))
    if temp <= 0.0 or top_k == 1:
        p = [0.0] * n
        p[best] = 1.0
        return p
    order = sorted(range(n), key=lambda i: (-logits[i], i))
    if top_k > 0:
        order = order[:top_k]
    mx = logits[order[0]]
    weights = [math.exp((logits[i] - mx) / temp) for i in order]
    total = sum(weights)
    if top_p < 1.0 and len(order) > 1:
        cutoff = total * top_p
        acc = 0.0
        m = 0
        for w in weights:
            acc += w
            m += 1
            if acc >= cutoff:
                break
        order = order[:m]
        weights = weights[:m]
        total = acc
    p = [0.0] * n
    for idx, w in zip(order, weights):
        p[idx] = w / total
    return p


def _top32_draft_q(draft_logits: list[float], temp: float, top_p: float, top_k: int) -> list[float]:
    n = len(draft_logits)
    order = sorted(range(n), key=lambda i: (-draft_logits[i], i))[:32]
    if top_k > 0:
        order = order[:top_k]
    mx = draft_logits[order[0]]
    weights = [math.exp((draft_logits[i] - mx) / temp) for i in order]
    total = sum(weights)
    if top_p < 1.0 and len(order) > 1:
        cutoff = total * top_p
        acc = 0.0
        m = 0
        for w in weights:
            acc += w
            m += 1
            if acc >= cutoff:
                break
        order = order[:m]
        weights = weights[:m]
        total = acc
    q = [0.0] * n
    for idx, w in zip(order, weights):
        q[idx] = w / total
    return q


def _sample_discrete(probs: list[float], rng: random.Random) -> int:
    u = rng.random()
    acc = 0.0
    last = 0
    for i, w in enumerate(probs):
        if w > 0.0:
            last = i
            acc += w
            if acc > u:
                return i
    return last


class LeviathanExactnessTests(unittest.TestCase):
    def _assert_leviathan_exact(
        self,
        p: list[float],
        q: list[float],
        *,
        trials: int = 80000,
        seed: int = 2026,
    ) -> None:
        n = len(p)
        # 1. Exact analytical identity: P_lev(x) == p(x) for every token x.
        alpha = sum(q[x] * min(1.0, p[x] / q[x]) for x in range(n) if q[x] > 0.0)
        resid = [max(0.0, p[x] - q[x]) for x in range(n)]
        z_res = sum(resid)
        resid_norm = [r / z_res for r in resid] if z_res > 0.0 else [0.0] * n
        for x in range(n):
            p_acc = q[x] * min(1.0, p[x] / q[x]) if q[x] > 0.0 else 0.0
            p_rej = (1.0 - alpha) * resid_norm[x]
            self.assertAlmostEqual(p_acc + p_rej, p[x], places=12)

        # 2. Monte Carlo chi-squared & Total Variation verification
        rng = random.Random(seed)
        counts = [0] * n
        for _ in range(trials):
            d = _sample_discrete(q, rng)
            qd = q[d]
            pd = p[d]
            accept = False
            if pd > 0.0 and qd > 0.0:
                accept = True if pd >= qd else (rng.random() < pd / qd)
            if accept:
                counts[d] += 1
            else:
                counts[_sample_discrete(resid_norm, rng)] += 1

        tv = 0.5 * sum(abs(counts[x] / trials - p[x]) for x in range(n))
        chi2 = 0.0
        df = -1
        for x in range(n):
            if p[x] == 0.0:
                self.assertEqual(counts[x], 0)
            elif p[x] * trials >= 5.0:
                exp = p[x] * trials
                chi2 += (counts[x] - exp) ** 2 / exp
                df += 1
        self.assertLess(tv, 0.012)
        if df > 0:
            self.assertLess(chi2, df + 4.5 * math.sqrt(2.0 * df) + 5.0)

    def test_top32_softmax_q_and_boundaries(self):
        rng = random.Random(1337)
        t_logits = [rng.gauss(0.0, 1.8) for _ in range(64)]
        d_logits = [x + rng.gauss(0.0, 0.6) for x in t_logits]

        # Standard top_k + top_p nucleus with Top-32 reranked q
        self._assert_leviathan_exact(
            _filtered_target_probs(t_logits, 0.8, 0.9, 20),
            _top32_draft_q(d_logits, 0.8, 0.9, 20),
            seed=1,
        )
        # Full vocab target where tail tokens 32..63 have q(x) == 0
        self._assert_leviathan_exact(
            _filtered_target_probs(t_logits, 1.0, 1.0, 0),
            _top32_draft_q(d_logits, 1.0, 1.0, 0),
            seed=2,
        )
        # top_k == 1 boundary
        self._assert_leviathan_exact(
            _filtered_target_probs(t_logits, 0.9, 1.0, 1),
            _top32_draft_q(d_logits, 0.9, 1.0, 0),
            trials=10000,
            seed=3,
        )
        # T -> 0 boundary
        self._assert_leviathan_exact(
            _filtered_target_probs(t_logits, 1e-4, 0.9, 0),
            _top32_draft_q(d_logits, 0.8, 0.9, 0),
            trials=10000,
            seed=4,
        )
        # p(d) == 0 boundary (Dirac draft outside target top_k=5)
        p_k5 = _filtered_target_probs(t_logits, 0.8, 1.0, 5)
        zero_idx = next(i for i, v in enumerate(p_k5) if v == 0.0)
        q_zero = [0.0] * 64
        q_zero[zero_idx] = 1.0
        self._assert_leviathan_exact(p_k5, q_zero, trials=40000, seed=5)

        # Dirac suffix draft on high-probability token (UXS mode)
        p_nuc = _filtered_target_probs(t_logits, 0.7, 0.85, 0)
        best_idx = max(range(64), key=p_nuc.__getitem__)
        q_dirac = [0.0] * 64
        q_dirac[best_idx] = 1.0
        self._assert_leviathan_exact(p_nuc, q_dirac, trials=40000, seed=6)


class SuffixMatcherTests(unittest.TestCase):
    def test_longest_back_match_and_r9_vs_r5_selection(self):
        m = SuffixMatcher()
        # Occurrence 1 (earlier): 7-token match ending at 106 -> [100..106] followed by [201..208]
        # Occurrence 2 (more recent): only 4-token match [103..106] followed by [301..308]
        hist = [
            100, 101, 102, 103, 104, 105, 106, 201, 202, 203, 204, 205, 206, 207, 208,
            999,
            103, 104, 105, 106, 301, 302, 303, 304, 305, 306, 307, 308,
            888,
            100, 101, 102, 103, 104, 105,
        ]
        m.extend(hist)
        drafts, mlen = m.match(106, max_drafts=8)
        self.assertEqual(mlen, 7)
        self.assertEqual(drafts, [201, 202, 203, 204, 205, 206, 207, 208])
        r_size, prop, plen = m.propose(106, steps=16, remaining_ctx=100, temp=0.0)
        self.assertEqual((r_size, plen), (9, 7))
        self.assertEqual(prop, [201, 202, 203, 204, 205, 206, 207, 208])

        # With only 4-token match, selects R=5
        m2 = SuffixMatcher()
        m2.extend([10, 11, 12, 13, 50, 51, 52, 53, 54, 55, 99, 10, 11, 12])
        r_size2, prop2, plen2 = m2.propose(13, steps=16, remaining_ctx=100, temp=0.0)
        self.assertEqual((r_size2, plen2), (5, 4))
        self.assertEqual(prop2, [50, 51, 52, 53])

    def test_vision_tokens_truncate_and_cooldown(self):
        m = SuffixMatcher()
        # Vision marker ('img', 0) must not create false 4-grams or leak into drafts
        m.extend([1, 2, 3, 4, 5, 6, ("img", 0), 7, 8, 9, 1, 2, 3])
        drafts, mlen = m.match(4, max_drafts=8)
        self.assertEqual((drafts, mlen), ([], 0))  # only 2 tokens before vision marker (< 4)

        # Truncate removes rolled-back 4-grams cleanly
        m.reset()
        m.extend([10, 20, 30, 40, 41, 42, 43, 44, 99, 10, 20, 30])
        self.assertEqual(m.match(40, max_drafts=4)[0], [41, 42, 43, 44])
        m.truncate(3)
        m.extend([99, 10, 20, 30])
        self.assertEqual(m.match(40), ([], 0))

        # Adaptive cooldown: low accept triggers cooldown requiring L >= 8
        m.reset()
        m.extend([1, 2, 3, 4, 50, 51, 52, 53, 99, 1, 2, 3])
        r0, _, _ = m.propose(4, steps=10, remaining_ctx=100, temp=0.0)
        self.assertEqual(r0, 5)
        m.record_result(accepted=0)
        self.assertEqual(m.cooldown, 2)
        # During cooldown, 4-gram match is skipped (falls back to DFlash2) and decrements cooldown
        self.assertEqual(m.propose(4, steps=10, remaining_ctx=100, temp=0.0)[0], 0)
        self.assertEqual(m.cooldown, 1)
        self.assertEqual(m.propose(4, steps=10, remaining_ctx=100, temp=0.0)[0], 0)
        self.assertEqual(m.cooldown, 0)
        # Once cooldown clears, 4-gram is active again
        self.assertEqual(m.propose(4, steps=10, remaining_ctx=100, temp=0.0)[0], 5)
        m.record_result(accepted=3)
        self.assertEqual(m.cooldown, 0)

        # High temp (> 0.7) requires L >= 6
        self.assertEqual(m.propose(4, steps=10, remaining_ctx=100, temp=0.9)[0], 0)

    def test_latency_under_budget(self):
        m = SuffixMatcher()
        prompt = [i % 2000 for i in range(4096)]
        m.extend(prompt)
        t0 = time.perf_counter()
        iters = 2000
        for step in range(iters):
            anchor = prompt[step % 2000]
            m.match(anchor, max_drafts=8)
            m.extend((anchor,))
        us_per_step = (time.perf_counter() - t0) * 1e6 / iters
        # Typical ~3-8 us/step; assert generous 100 us/step ceiling for busy CI hosts
        self.assertLess(us_per_step, 100.0)


class ApexMockV2Rank(MockV2Rank):
    def call(self, command, payload=b"", count=0, deadline=None):
        parts = command.split()
        op = parts[0]
        if op == "F" and self.rank == 0:
            # Put sharp ASCII logits [65..72] so sampled first-token stays within Bytes.pieces (0..255).
            self.commands.append(command)
            pos, n = int(parts[1]), int(parts[2])
            assert self.pos == pos
            self.pos += n
            from array import array
            from pipeline import VOCAB

            logits = array("f", [-100.0]) * VOCAB
            for code in range(65, 73):
                logits[code] = 10.0 - 0.1 * (code - 65)
            return logits.tobytes()
        if op == "AS":
            self.commands.append(command)
            tok = int(parts[1])
            self.pos += 1
            return struct.pack("<i", 65 + ((tok + 1) % 26))
        if op == "US":
            self.commands.append(command)
            anchor, max_emit, s0, s1 = map(int, parts[1:5])
            out = []
            cur = anchor
            accepted = 0
            for j in range(min(max_emit, 3)):
                nxt = 65 + ((cur + 1) % 26)
                out.append(nxt)
                if j < 2 and j + 1 < max_emit and nxt not in (s0, s1):
                    accepted += 1
                cur = nxt
                if nxt in (s0, s1):
                    break
            self.pos += len(out)
            self.last_meta = (1, min(4, max_emit - 1), accepted)
            return struct.pack(f"<{len(out)}i", *out)
        if op in ("UX", "UXS"):
            self.commands.append(command)
            r_size, max_emit, s0, s1 = map(int, parts[1:5])
            tok_off = 5 if op == "UX" else 9
            toks = list(map(int, parts[tok_off : tok_off + r_size]))
            assert len(toks) == r_size and r_size in (5, 9)
            # Simulate verbatim match accepting all provided drafts up to max_emit
            out = []
            accepted = 0
            for j in range(max_emit):
                if j + 1 < max_emit:
                    nxt = toks[j + 1]
                else:
                    nxt = 65 + ((toks[j] + 1) % 26)
                out.append(nxt)
                if j + 1 < max_emit and nxt == toks[j + 1] and nxt not in (s0, s1):
                    accepted += 1
                if nxt in (s0, s1):
                    break
            self.pos += len(out)
            self.last_meta = (1, min(r_size - 1, max_emit - 1), min(accepted, len(out) - 1))
            return struct.pack(f"<{len(out)}i", *out)
        return super().call(command, payload, count, deadline)


class V2ApexProtocolTests(unittest.TestCase):
    def test_precision_flags_validate_before_creating_container(self):
        import deploy
        import tempfile

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
            os.environ, {"MIRAGE_K31_BLAS_NO_REDUCED_RED": "on"}, clear=True
        ), patch.object(deploy, "build_readonly_worker_cmd") as build, patch.object(deploy.subprocess, "run"):
            with self.assertRaises(ValueError):
                deploy.worker(Path(tmp), 0, "dummy", v2=True)
            build.assert_not_called()

    def test_worker_and_unit_share_precision_and_literal_tap_path(self):
        import deploy
        import tempfile

        opts = {"MIRAGE_K31_BLAS_NO_REDUCED_RED": "1", "MIRAGE_K31_KDA_WY_PREC": "bf16_dbuf",
                "MIRAGE_K31_LAYER_TAP_OUT": "/prefix/probe %x FINAL=1.bin"}
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, opts, clear=True), patch.object(
            deploy, "build_readonly_worker_cmd"
        ) as build, patch.object(deploy.subprocess, "run"), patch.object(Path, "home", return_value=Path(tmp)):
            root = Path(tmp)
            key = root / "fixture"
            key.write_text("local")
            deploy.worker(root, 0, "dummy", v2=True)
            deploy.unit(root, ["-"] * 4, "127.0.0.1:1234", key, v2=True)
            unit = (root / ".config/systemd/user/mirage-k31-v2.service").read_text()
            for k, v in opts.items():
                self.assertEqual(build.call_args.kwargs["env"][k], v)
                self.assertIn('Environment="' + k + '=' + v.replace("%", "%%") + '"\n', unit)

    def _make_model(self, env_overrides: dict[str, str] | None = None, draft: bool = True):
        env = env_overrides or {}
        with patch.dict(os.environ, env, clear=False), patch.object(
            v2_pipeline, "V2Rank", ApexMockV2Rank
        ):
            model = v2_pipeline.V2Pipeline(["-"] * 4, ".", 1 << 20, 3, draft)
        self.addCleanup(model.close)
        return model

    def test_sampled_spec_and_ar1_in_serve_engine(self):
        model = self._make_model({"MIRAGE_K31_SAMPLED_SPEC": "1", "MIRAGE_K31_SUFFIX_LOOKUP": "0"})
        tok = Bytes()
        vision = SimpleNamespace(ready=True)
        eng = Engine(tok, model, vision)
        from chat import Prompt

        prompt = Prompt(tok, {"messages": [{"role": "user", "content": "hi"}]})
        chunks = []
        req = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "temperature": 0.7, "seed": 42}
        eng.generate(req, prompt, lambda d, r, u: chunks.append((d, r, u)), lambda *_: None)
        cmds = model.stages[0].commands
        self.assertTrue(any(c.startswith("US ") for c in cmds), f"expected US in {cmds}")
        # Only the single prompt-tip prefill uses F; zero decode steps use F!
        self.assertEqual(sum(1 for c in cmds if c.startswith("F ")), 1, f"unexpected decode F in {cmds}")
        self.assertGreater(eng.proposed, 0)

        # speculative=False with temp>0 uses GPU AS, never F for decode!
        model.stages[0].commands.clear()
        req_ar = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 5,
            "temperature": 0.7,
            "seed": 42,
            "speculative": False,
        }
        eng.generate(req_ar, prompt, lambda *_: None, lambda *_: None)
        cmds_ar = model.stages[0].commands
        self.assertTrue(any(c.startswith("AS ") for c in cmds_ar), f"expected AS in {cmds_ar}")
        self.assertEqual(sum(1 for c in cmds_ar if c.startswith("F ")), 1, f"unexpected decode F in {cmds_ar}")
        self.assertFalse(any(c.startswith("US ") for c in cmds_ar))

        # MIRAGE_K31_SAMPLED_SPEC=0 A/B toggle cleanly reverts to F + Python Sampler
        model_ab = self._make_model({"MIRAGE_K31_SAMPLED_SPEC": "0"})
        eng_ab = Engine(tok, model_ab, vision)
        eng_ab.generate(req, prompt, lambda *_: None, lambda *_: None)
        cmds_ab = model_ab.stages[0].commands
        self.assertFalse(any(c.startswith(("US ", "AS ", "UXS ")) for c in cmds_ab))
        self.assertGreater(sum(1 for c in cmds_ab if c.startswith("F ")), 1)

    def test_suffix_ux_and_uxs_r5_and_r9(self):
        model = self._make_model({"MIRAGE_K31_SAMPLED_SPEC": "1", "MIRAGE_K31_SUFFIX_LOOKUP": "1"})
        # Build a prompt with a 7-token match ending at anchor=56 -> triggers R=9 UX & UXS!
        base = [50, 51, 52, 53, 54, 55, 56, 70, 71, 72, 73, 74, 75, 76, 77, 99, 50, 51, 52, 53, 54, 55]
        model.prefill(base)
        out, acc, prop = model.verify(56, 12, set())
        self.assertEqual(len(out), 9)
        self.assertEqual(prop, 8)
        self.assertEqual(acc, 8)
        self.assertTrue(model.stages[0].commands[-1].startswith("UX 9 9 "))
        self.assertEqual([s.pos for s in model.stages], [len(model.history)] * 4)

        # Now test sampled UXS with R=9 and padded 6-draft tail before a vision marker (max_emit == 7!)
        model.reset()
        from pipeline import HIDDEN

        img = struct.pack(f"<{HIDDEN}f", *([0.0] * HIDDEN))
        short_tail = [50, 51, 52, 53, 54, 55, 56, 80, 81, 82, 83, 84, 85, ("img", 0), 50, 51, 52, 53, 54, 55]
        model.prefill(short_tail, images={("img", 0): img})
        sampler = Sampler({"temperature": 0.6, "top_p": 0.9, "top_k": 40, "seed": 123})
        out_s, _acc_s, prop_s = model.verify_sampled(56, 12, set(), sampler)
        last_cmd = model.stages[0].commands[-1]
        self.assertTrue(last_cmd.startswith("UXS 9 7 "), f"got {last_cmd}")
        self.assertEqual(len(out_s), 7)
        self.assertEqual(prop_s, 6)
        self.assertEqual([s.pos for s in model.stages], [len(model.history)] * 4)

        # MIRAGE_K31_SUFFIX_LOOKUP=0 disables UX/UXS cleanly
        model_nosuf = self._make_model({"MIRAGE_K31_SUFFIX_LOOKUP": "0"})
        model_nosuf.prefill(base)
        model_nosuf.verify(56, 12, set())
        self.assertTrue(model_nosuf.stages[0].commands[-1].startswith("U 56 "))

    def test_sampler_seed_determinism_and_env_forwarding(self):
        s1 = Sampler({"temperature": 0.7, "seed": 999})
        s2 = Sampler({"temperature": 0.7, "seed": 999})
        s3 = Sampler({"temperature": 0.7, "seed": 1000})
        self.assertEqual(s1.seed, s2.seed)
        self.assertNotEqual(s1.seed, s3.seed)
        self.assertTrue(0 <= s1.seed < (1 << 64))

        # Check V2Rank allowlist forwarding (mock WorkerPipe so no subprocess starts)
        captured = []

        class FakeWorkerPipe:
            def __init__(self, cmd, cwd=None):
                captured.append(cmd)
                self.p = SimpleNamespace(poll=lambda: None)

        with patch.dict(
            os.environ,
            {
                "MIRAGE_K31_GU8_SMEM": "0",
                "MIRAGE_K31_ATTNRES_SP": "0",
                "MIRAGE_K31_KDA_WY_PREC": "tf32",
                "MIRAGE_K31_BLAS_NO_REDUCED_RED": "1",
                "MIRAGE_K31_Q8_NO_TILE": "1",
            },
            clear=False,
        ), patch.object(v2_pipeline, "WorkerPipe", FakeWorkerPipe):
            v2_pipeline.V2Rank("-", Path("."), 0, 4096, 2, True, None, False)
        self.assertIn("MIRAGE_K31_GU8_SMEM=0", captured[0])
        self.assertIn("MIRAGE_K31_ATTNRES_SP=0", captured[0])
        self.assertIn("MIRAGE_K31_KDA_WY_PREC=tf32", captured[0])
        self.assertIn("MIRAGE_K31_BLAS_NO_REDUCED_RED=1", captured[0])
        self.assertIn("MIRAGE_K31_Q8_NO_TILE=1", captured[0])

    def test_precision_prefix_cache_isolation_and_default_compatibility(self):
        # An empty suffix preserves the default namespace for unset, "", bf16, and bf16_pipe.
        self.assertEqual(v2_pipeline.v2_precision_cache_suffix({}), "")
        self.assertEqual(v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_KDA_WY_PREC": ""}), "")
        self.assertEqual(
            v2_pipeline.v2_precision_cache_suffix(
                {
                    "MIRAGE_K31_KDA_WY_PREC": "bf16",
                    "MIRAGE_K31_BLAS_NO_REDUCED_RED": "0",
                    "MIRAGE_K31_Q8_NO_TILE": "0",
                    "MIRAGE_K31_PREFILL_W8A8": "0",
                    "MIRAGE_K31_ATTNRES_SP": "1",
                }
            ),
            "",
        )
        self.assertEqual(
            v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_KDA_WY_PREC": "bf16_pipe"}),
            "",
        )

        # Explicit non-default precision modes (including bf16_sync fallback) must each get a distinct namespace.
        configs = [
            {},
            {"MIRAGE_K31_BLAS_NO_REDUCED_RED": "1"},
            {"MIRAGE_K31_KDA_WY_PREC": "bf16_sync"},
            {"MIRAGE_K31_KDA_WY_PREC": "bf16_sync", "MIRAGE_K31_BLAS_NO_REDUCED_RED": "1"},
            {"MIRAGE_K31_KDA_WY_PREC": "bf16_dbuf"},
            {"MIRAGE_K31_KDA_WY_PREC": "bf16_dbuf", "MIRAGE_K31_BLAS_NO_REDUCED_RED": "1"},
            {"MIRAGE_K31_KDA_WY_PREC": "tf32"},
            {"MIRAGE_K31_KDA_WY_PREC": "tf32", "MIRAGE_K31_BLAS_NO_REDUCED_RED": "1"},
            {"MIRAGE_K31_KDA_WY_PREC": "fp32"},
        ]
        suffixes = [v2_pipeline.v2_precision_cache_suffix(cfg) for cfg in configs]
        self.assertEqual(len(set(suffixes)), len(configs))
        self.assertEqual(suffixes[0], "")
        self.assertEqual(suffixes[1], ":blas_no_reduced_red=1")
        self.assertEqual(suffixes[2], ":kda_wy=bf16_sync")
        self.assertEqual(suffixes[3], ":blas_no_reduced_red=1:kda_wy=bf16_sync")
        self.assertEqual(suffixes[4], ":kda_wy=bf16_dbuf")
        self.assertEqual(suffixes[7], ":blas_no_reduced_red=1:kda_wy=tf32")

        # Invalid precision env values must fail fast rather than colliding with production keys.
        with self.assertRaises(ValueError):
            v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_BLAS_NO_REDUCED_RED": "true"})
        with self.assertRaises(ValueError):
            v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_KDA_WY_PREC": "fp16"})

        # Verify derive_prefix_namespace produces identical keys for default/bf16_pipe and distinct keys for bf16_sync/non-default.
        import tempfile
        from native_serve.prefix_cache import compute_prefix_key, derive_prefix_namespace

        with tempfile.TemporaryDirectory() as td:
            bin_path = Path(td) / "k31_v2"
            bin_path.write_bytes(b"fake-k31-v2-binary")
            ns_default = derive_prefix_namespace(b"K31-V2", bin_path, v2_pipeline.V2_LAYOUT, "abc", True)
            ns_empty = derive_prefix_namespace(
                b"K31-V2", bin_path, v2_pipeline.V2_LAYOUT + v2_pipeline.v2_precision_cache_suffix({}), "abc", True
            )
            ns_pipe = derive_prefix_namespace(
                b"K31-V2",
                bin_path,
                v2_pipeline.V2_LAYOUT + v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_KDA_WY_PREC": "bf16_pipe"}),
                "abc",
                True,
            )
            ns_sync = derive_prefix_namespace(
                b"K31-V2",
                bin_path,
                v2_pipeline.V2_LAYOUT + v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_KDA_WY_PREC": "bf16_sync"}),
                "abc",
                True,
            )
            ns_nored = derive_prefix_namespace(
                b"K31-V2",
                bin_path,
                v2_pipeline.V2_LAYOUT + v2_pipeline.v2_precision_cache_suffix({"MIRAGE_K31_BLAS_NO_REDUCED_RED": "1"}),
                "abc",
                True,
            )
            self.assertEqual(compute_prefix_key(ns_default, [1, 2, 3]), compute_prefix_key(ns_empty, [1, 2, 3]))
            self.assertEqual(compute_prefix_key(ns_default, [1, 2, 3]), compute_prefix_key(ns_pipe, [1, 2, 3]))
            self.assertNotEqual(compute_prefix_key(ns_default, [1, 2, 3]), compute_prefix_key(ns_sync, [1, 2, 3]))
            self.assertNotEqual(compute_prefix_key(ns_default, [1, 2, 3]), compute_prefix_key(ns_nored, [1, 2, 3]))


if __name__ == "__main__":
    unittest.main()
