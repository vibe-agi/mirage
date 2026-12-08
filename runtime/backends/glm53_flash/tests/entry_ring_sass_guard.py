#!/usr/bin/env python3
"""Memory M1, O-SASS-2 (docs/plans/glm-memory.md section 2.11): the ring kernels' FP instruction mix.

entry_ring.cu's pool_key_ring must run step.cu pool_key_step's FP chain: the guard requires the two functions' FP
instruction multisets, opcodes with every modifier, to be equal -- FADD, FMUL, FFMA (so no new contraction), FMNMX,
MUFU, F2F / F2FP and the division's FCHK / FSETP / FSEL among them -- and indexer_entry_ring (a copy with an integer
tag) to hold no FP arithmetic, like step.cu's indexer_entry. An HFMA2 of -RZ by RZ plus an immediate is the
compiler's constant move, not arithmetic, and is left out. The FP order is gate K-M1's to prove (entry_ring_test on
the GPU: every pool key byte-equal); this is the build's tripwire for a compiler that would change the mix.
A listing the guard cannot read fails it (review fix, 2026-11-29): each of the four functions must have instructions
parsed, and pool_key_step's mix must hold its chain's families (CHAIN: the logit add, fmaxf, expf, the division,
bf16r's rounding and the products and sums), so that two empty or unparsed mixes never compare equal.

  entry_ring_sass_guard.py FILE.sass   (cuobjdump -sass of a binary or objects holding step.cu's and entry_ring.cu's
                                        kernels: bin/entry_ring_test)
Exit 0 and "entry_ring_sass_guard: PASS" when both checks pass; 1 otherwise.
"""
import collections
import re
import sys

INS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
FP = {"FADD", "FMUL", "FFMA", "FMNMX", "MUFU", "F2F", "F2FP", "FCHK", "FSETP", "FSEL", "FSET", "FRND", "F2I", "I2F",
      "HADD2", "HMUL2", "HFMA2", "HMNMX2", "HSETP2", "HSET2", "DADD", "DMUL", "DFMA", "DSETP"}
# pool_key_step's FP chain (step.cu:89-105) as nvcc 13.0.88 compiles it with build.sh's flags at sm_121a (FADD 80, FMUL
# 32, FFMA 121 plus 35 with modifiers, FMNMX 16, MUFU.EX2 16, MUFU.RCP 17, F2F.BF16.F32 32): each family present
CHAIN = ("FADD", "FMUL", "FFMA", "FMNMX", "MUFU.EX2", "MUFU.RCP", "F2F.BF16.F32")


def functions(text):
    out, cur = collections.OrderedDict(), None
    for line in text.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, [])
            continue
        if cur is None:
            continue
        m = INS.search(line)
        if m:
            out[cur].append((m.group(2), m.group(3)))
    return out


def pick(funcs, name):
    """The functions whose mangled name holds `name` as a whole identifier (<length><name>E: the end of its nested
    name), so indexer_entry does not match indexer_entry_ring."""
    token = "%d%sE" % (len(name), name)
    return [f for f in funcs if token in f]


def fp_mix(ins):
    mix = collections.Counter()
    for op, args in ins:
        if op.split(".")[0] not in FP:
            continue
        if op.startswith("HFMA2") and re.match(r"\s*R\d+,\s*-RZ,\s*RZ,", args):
            continue  # the constant move (-0 x 0 + immediate)
        mix[op] += 1
    return mix


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    funcs = functions(open(sys.argv[1], errors="replace").read())
    ok = True
    found = {}
    for name in ("pool_key_step", "pool_key_ring", "indexer_entry", "indexer_entry_ring"):
        names = pick(funcs, name)
        if len(names) != 1:
            print("  %s: %d functions match %s" % (name, len(names), names))
            ok = False
            continue
        found[name] = funcs[names[0]]
    for name, ins in found.items():
        if not ins:  # an unparsed listing (headers only, another address format): never a vacuous PASS
            print("  %s: no instruction parsed" % name)
            ok = False
    if ok:
        a, b = fp_mix(found["pool_key_step"]), fp_mix(found["pool_key_ring"])
        family = lambda mix, f: sum(v for k, v in mix.items() if k == f or k.startswith(f + "."))
        absent = [f for f in CHAIN if family(a, f) == 0]
        if absent:
            print("  pool_key_step: its FP chain's %s not found (%d instructions parsed)" % (", ".join(absent),
                                                                                          len(found["pool_key_step"])))
        same = a == b
        print("  pool_key_step: %d FP instructions %s" % (sum(a.values()), dict(sorted(a.items()))))
        print("  pool_key_ring: %d FP instructions %s" % (sum(b.values()), dict(sorted(b.items()))))
        if not same:
            print("  differ: step - ring %s, ring - step %s" % (dict(a - b), dict(b - a)))
        ffma = sum(v for k, v in a.items() if k.startswith("FFMA")), sum(v for k, v in b.items() if k.startswith("FFMA"))
        print("  pool_key_ring == pool_key_step (FFMA %d / %d): %s" % (ffma[0], ffma[1], "ok" if same else "DIFFERENT"))
        e, r = fp_mix(found["indexer_entry"]), fp_mix(found["indexer_entry_ring"])
        print("  indexer_entry: %s; indexer_entry_ring: %s -> %s" % (dict(e), dict(r), "ok" if not r else "FP ARITHMETIC"))
        ok = same and not r and not absent
    print("entry_ring_sass_guard: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
