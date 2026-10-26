"""Upper bounds for selection between suffix drafts and DSpark (hindsight)."""
from sim import T, Tally, common


def run_oracle(out, drafter, kcap, fallback):
    """At each step the option with the higher realized tokens/ms (truth known); suffix k chosen
    with hindsight (k = accepted drafts, cost T(k))."""
    t = Tally()
    p, n = 0, len(out)
    while p < n:
        m, cand = drafter.draft(kcap)
        e_d, ms_d = fallback.step(p)
        e_d = min(e_d, n - p)
        best = (e_d / ms_d, e_d, ms_d, False)
        if cand:
            a = common(cand, out[p:])
            if a > 0:
                e_s = min(a + 1, n - p)
                ms_s = T(a)
                if e_s / ms_s > best[0]:
                    best = (e_s / ms_s, e_s, ms_s, True)
        _, e, ms, s = best
        t.tokens += e
        t.ms += ms
        t.verifies += 1
        if s:
            t.suffix_steps += 1
            t.suffix_tokens += e
        drafter.extend(out[p:p + e])
        p += e
    return t
