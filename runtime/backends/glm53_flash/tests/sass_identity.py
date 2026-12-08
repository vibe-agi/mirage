#!/usr/bin/env python3
"""Memory M1, O-SASS-1 (docs/plans/glm-memory.md section 2.11): every base device function is byte-identical in the
candidate, and the candidate adds only the named functions.

Two cuobjdump -sass listings (a binary such as bin/glm_engine or a test binary, or one object) are split per function
("Function : name") and normalized: the path-derived 8-hex hash of an anonymous-namespace or internal-linkage name
(_GLOBAL__N__xxxxxxxx_, _INTERNAL_xxxxxxxx_) becomes H, in names and instruction text alike, and the per-cubin
"identifier =" lines (source paths) are not compared. Everything else of a function -- every instruction, address,
operand and encoding word -- must be equal. A name present several times (a linked binary holds one cubin per
translation unit) compares as a multiset of bodies. Modeled on main's sass_equiv.py (one function pair, PDL
instructions mapped) and coolidle's per-object check (whole normalized dumps).

  sass_identity.py [--new NAME ...] [--min-base N] BASE.sass CANDIDATE.sass
NAME: an identifier a new function's mangled name holds (as <length><NAME>, e.g. pool_key_ring). N: the fewest base
functions (bodies) the base listing must hold, default 1, so that an empty or unparsable base (a failed cuobjdump on
both sides) never passes (review fix, 2026-11-29); pass the expected count for a binary (169 for base glm_engine) and
0 only for a translation unit the base does not have. Exit 0 and "sass_identity: PASS" when the base holds at least N
functions, every base function is identical in the candidate and every function only the candidate has is named; 1
otherwise (the differences listed). The summary line prints the parsed counts of both listings.
"""
import argparse
import collections
import hashlib
import re
import sys

HASHED = [(re.compile(r"_GLOBAL__N__[0-9a-f]{8}_"), "_GLOBAL__N__H_"), (re.compile(r"_INTERNAL_[0-9a-f]{8}_"), "_INTERNAL_H_")]


def norm(text):
    for rx, sub in HASHED:
        text = rx.sub(sub, text)
    return text


def functions(path):
    """name -> list of bodies (each the function's normalized lines, joined)."""
    out = collections.defaultdict(list)
    name, body = None, []

    def flush():
        if name is not None:
            out[name].append("\n".join(body))

    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = re.match(r"\s*Function : (\S+)", line)
        if m:
            flush()
            name, body = norm(m.group(1)), []
            continue
        if re.match(r"\s*(identifier =|Fatbin |code for |=+$|arch =|code version|host =|compile_size)", line):
            flush()
            name, body = None, []
            continue
        if name is not None and line.strip():
            body.append(norm(line.strip()))
    flush()
    return out


def named(fn, names):
    return any(("%d%s" % (len(n), n)) in fn for n in names)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--new", action="append", default=[], help="an identifier new functions may hold")
    ap.add_argument("--min-base", type=int, default=1, help="the fewest base functions (bodies) required")
    ap.add_argument("base")
    ap.add_argument("candidate")
    a = ap.parse_args()
    base, cand = functions(a.base), functions(a.candidate)
    same = differ = missing = 0
    problems = []
    for fn, bodies in sorted(base.items()):
        got = cand.get(fn, [])
        hb = sorted(hashlib.sha256(b.encode()).hexdigest() for b in bodies)
        hc = sorted(hashlib.sha256(b.encode()).hexdigest() for b in got)
        if not got:
            missing += len(bodies)
            problems.append("MISSING %s" % fn)
        elif hb == hc:
            same += len(bodies)
        else:
            differ += len(bodies)
            problems.append("DIFFERENT %s (base %d, candidate %d copies)" % (fn, len(bodies), len(got)))
    extra = {fn: len(b) for fn, b in cand.items() if fn not in base}
    unnamed = sorted(fn for fn in extra if not named(fn, a.new))
    for fn in unnamed:
        problems.append("NEW, NOT NAMED %s" % fn)
    nbase, ncand = sum(len(b) for b in base.values()), sum(len(b) for b in cand.values())
    if nbase < a.min_base:
        problems.append("TOO FEW BASE FUNCTIONS: %d parsed, at least %d required" % (nbase, a.min_base))
    for p in problems[:40]:
        print("  " + p)
    ok = not problems
    print("sass_identity: %s (%d base functions identical, %d different, %d missing; %d new: %s; parsed: base %d, "
          "candidate %d)"
          % ("PASS" if ok else "FAIL", same, differ, missing, sum(extra.values()),
             ", ".join(sorted(set(n for n in a.new if any(named(f, [n]) for f in extra)))) or "none", nbase, ncand))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
