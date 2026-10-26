"""Drafter acceptance simulator (exact verify: a draft is kept while it equals the target's tokens).

A request = history tokens H (prompt + earlier turns) and the target's output O.
A drafter proposes d_1..d_k at output position p (history H + O[:p]); the verify
keeps a = common prefix of d and O[p:], emits a + 1 tokens (the bonus row), costs
T(k) (k = 0: the plain decode step).  T(k) includes the draft step (live table).
"""
from dataclasses import dataclass, field
import math

# Live T(k) (ms), k = 0..5 (rows 1..6), V3 production (knowledge.md 2026-10-26).
T_LIVE = [38.7, 46.1, 52.6, 56.8, 62.4, 64.8]
SLOPE = 4.5  # ms per extra row beyond 6 (rows 3..6 slope 4.1, 2..6 4.7)


def T(k):
    if k < len(T_LIVE):
        return T_LIVE[k]
    return T_LIVE[-1] + SLOPE * (k - len(T_LIVE) + 1)


NSET = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
MMAX = 64


class SuffixDrafter:
    """Longest-suffix match over history + output so far; draft = continuation of the most
    recent earlier occurrence. Keeps per-n the last two ends so the current suffix's own
    entry is skipped."""

    def __init__(self, nset=NSET, nmin=1):
        self.nset = nset
        self.nmin = nmin
        self.toks = []
        self.last = {n: {} for n in nset}   # gram -> most recent end
        self.prev = {n: {} for n in nset}   # gram -> the end before it

    def append(self, t):
        self.toks.append(t)
        end = len(self.toks) - 1
        for n in self.nset:
            if end + 1 >= n:
                g = tuple(self.toks[end + 1 - n:end + 1])
                old = self.last[n].get(g)
                if old is not None:
                    self.prev[n][g] = old
                self.last[n][g] = end

    def extend(self, ts):
        for t in ts:
            self.append(t)

    def match(self):
        L = len(self.toks)
        for n in reversed(self.nset):
            if n < self.nmin or L < n + 1:
                continue
            g = tuple(self.toks[L - n:L])
            e = self.last[n].get(g)
            if e == L - 1:
                e = self.prev[n].get(g)
            if e is None or e >= L - 1:
                continue
            # extend the match length backwards
            m = n
            while m < MMAX and e - m >= 0 and L - 1 - m >= 0 and self.toks[e - m] == self.toks[L - 1 - m]:
                m += 1
            return m, e
        return 0, -1

    def draft(self, k):
        m, e = self.match()
        if m == 0:
            return 0, []
        return m, self.toks[e + 1:e + 1 + k]


def bucket(m):
    if m <= 0:
        return 0
    if m <= 2:
        return m
    return min(7, 2 + int(math.log2(m - 1)))  # 3-4->3? (3:2+1=3, 5:2+2=4, 9:5, 17:6, 33+:7)


@dataclass
class Survival:
    """Online per-(match bucket, draft position) acceptance counts -> survival a_j."""
    K: int = 16
    tested: dict = field(default_factory=dict)
    accepted: dict = field(default_factory=dict)
    prior_a: float = 1.0
    prior_b: float = 1.0

    def p(self, b, j):
        t = self.tested.get((b, j), 0)
        a = self.accepted.get((b, j), 0)
        return (a + self.prior_a) / (t + self.prior_a + self.prior_b)

    def survival(self, b, k):
        out, s = [], 1.0
        for j in range(1, k + 1):
            s *= self.p(b, j)
            out.append(s)
        return out

    def observe(self, b, k, acc):
        for j in range(1, k + 1):
            self.tested[(b, j)] = self.tested.get((b, j), 0) + 1
            if j <= acc:
                self.accepted[(b, j)] = self.accepted.get((b, j), 0) + 1
            else:
                break


def best_k(surv, kcap, min_surv=0.1):
    best, rate, exp = 0, 1.0 / T(0), 1.0
    for k in range(1, min(kcap, len(surv)) + 1):
        if surv[k - 1] < min_surv:
            break
        exp += surv[k - 1]
        r = exp / T(k)
        if r > rate:
            best, rate = k, r
    return best, rate


def common(d, o):
    a = 0
    while a < len(d) and a < len(o) and d[a] == o[a]:
        a += 1
    return a


@dataclass
class Tally:
    tokens: int = 0
    ms: float = 0.0
    verifies: int = 0
    steps: int = 0          # plain steps
    k_hist: dict = field(default_factory=dict)
    suffix_steps: int = 0
    suffix_tokens: int = 0

    def add(self, other):
        self.tokens += other.tokens
        self.ms += other.ms
        self.verifies += other.verifies
        self.steps += other.steps
        self.suffix_steps += other.suffix_steps
        self.suffix_tokens += other.suffix_tokens
        for k, v in other.k_hist.items():
            self.k_hist[k] = self.k_hist.get(k, 0) + v

    @property
    def tok_s(self):
        return 1000.0 * self.tokens / self.ms if self.ms else 0.0

    @property
    def tpv(self):  # tokens per forward (verify or plain step)
        n = self.verifies + self.steps
        return self.tokens / n if n else 0.0


def run_suffix(out, drafter, surv, kcap, mode="rule", alpha=1.0, mmin=1, fallback=None):
    """Simulate one output with the suffix drafter (drafter already holds the history).

    mode: 'rule' (throughput rule on the online survival table), 'alpha' (k = min(kcap, alpha*m)).
    fallback(p) -> (tokens, ms) for positions where the suffix is not used (None: plain step),
    used by the hybrid; returns a Tally.
    """
    t = Tally()
    p = 0
    n = len(out)
    while p < n:
        m, cand = drafter.draft(kcap)
        b = bucket(m)
        k = 0
        rate = 0.0
        if m >= mmin and cand:
            if mode == "rule":
                k, rate = best_k(surv.survival(b, len(cand)), min(kcap, len(cand)))
            else:
                k = min(kcap, len(cand), max(1, int(alpha * m)))
                rate = None
        use_suffix = k > 0
        if use_suffix and fallback is not None and mode == "rule":
            use_suffix = rate > fallback.rate()
        if use_suffix:
            d = cand[:k]
            a = common(d, out[p:])
            # learn on the whole candidate (its true continuation is known a few steps later)
            surv.observe(b, len(cand), common(cand, out[p:]))
            e = min(a + 1, n - p)
            t.tokens += e
            t.ms += T(k)
            t.verifies += 1
            t.suffix_steps += 1
            t.suffix_tokens += e
            t.k_hist[k] = t.k_hist.get(k, 0) + 1
        elif fallback is not None:
            e, ms = fallback.step(p)
            e = min(e, n - p)
            t.tokens += e
            t.ms += ms
            t.verifies += 1
            if m >= mmin and cand:  # still learn the suffix table on what we did not use
                surv.observe(b, len(cand), common(cand, out[p:]))
        else:
            e = 1
            t.tokens += 1
            t.ms += T(0)
            t.steps += 1
            t.k_hist[0] = t.k_hist.get(0, 0) + 1
        drafter.extend(out[p:p + e])
        p += e
    return t
