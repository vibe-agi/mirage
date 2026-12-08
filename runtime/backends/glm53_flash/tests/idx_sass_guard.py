#!/usr/bin/env python3
"""Fast prefill phase 1, gate K's SASS guard: the indexer scorers' head-sum epilogues are not contracted.

indexer.cu's pool_scores and indexer_exact.cu's idx_score_exact sum the 32 heads' FP32 values in the same xor-butterfly
order; the exact kernel is bit-identical only while every add of that sum is a plain FADD. If the compiler fused a
product into a butterfly add (an FFMA whose addend is a shuffled value), the scores would change in the last bit. The
check: in both kernels' SASS, in listing order, no FFMA reads a register a SHFL.BFLY wrote (or a MOV / IMAD.MOV copied from one)
until that register is written again, and both kernels and their shuffles are present. It prints each kernel's FP
instruction mix for the record. A tripwire for compiler changes, not the proof: the proof of bit equality is gate K's
idx_exact_test on the GPU (a contracted epilogue in either kernel would break it on random data).

  idx_sass_guard.py FILE.sass      (cuobjdump -sass of a binary or object holding both kernels)
Exit 0 and "idx_sass_guard: PASS" when both kernels pass; 1 otherwise.
"""
import collections
import re
import sys

KERNELS = ("pool_scores", "idx_score_exact")
INS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
REG = re.compile(r"\bR(\d+)\b")


def functions(text):
    out, cur = collections.OrderedDict(), None
    for line in text.splitlines():
        m = re.search(r"Function : (\S+)", line)
        if m:
            cur = m.group(1)
            out[cur] = []
            continue
        if cur is None:
            continue
        m = INS.search(line)
        if m:
            out[cur].append((m.group(2), m.group(3)))
    return out


def operands(args):
    return [o.strip() for o in args.split(",") if o.strip()]


NO_DEST = ("ST", "STS", "STG", "STL", "RED", "ATOM", "ATOMS", "ATOMG", "BRA", "EXIT", "BAR", "RET", "CALL", "MEMBAR",
           "NOP", "DEPBAR", "WARPSYNC", "BSYNC", "BSSY", "YIELD")


def dest_of(base, ops):
    """The general register an instruction writes, or None: SHFL writes its second operand (the first is a
    predicate); stores / atomics / branches write none; a first operand that is a predicate (ISETP, FSETP, ...) is no
    register destination."""
    if base in NO_DEST or not ops:
        return None
    if base == "SHFL":
        return ops[1] if len(ops) > 1 and re.fullmatch(r"R\d+", ops[1]) else None
    return ops[0] if re.fullmatch(r"R\d+", ops[0]) else None


def check(name, ins):
    mix = collections.Counter(op.split(".")[0] for op, _ in ins)
    shfl_regs = set()  # registers holding a butterfly shuffle's result (or a MOV copy of one)
    bad = []
    for i, (op, args) in enumerate(ins):
        base = op.split(".")[0]
        ops = operands(args)
        dest = dest_of(base, ops)
        srcs = [r for o in (ops[1:] if dest else ops) for r in REG.findall(o)]
        if base == "FFMA" and any("R" + r in shfl_regs for r in srcs):
            bad.append((i, op, args))
        if dest is None:
            continue
        copy = base == "MOV" or op.startswith("IMAD.MOV")  # the compiler's two register moves
        if base == "SHFL" or (copy and any("R" + r in shfl_regs for r in srcs)):
            shfl_regs.add(dest)
        else:
            shfl_regs.discard(dest)  # overwritten: no longer a shuffle result
    fp = {k: mix[k] for k in ("FFMA", "FMUL", "FADD", "FMNMX", "SHFL") if mix[k]}
    ok = not bad and mix["SHFL"] > 0 and mix["FADD"] > 0
    print(f"  {name}: {fp} -> {'ok' if ok else 'CONTRACTED' if bad else 'NO EPILOGUE FOUND'}")
    for i, op, args in bad[:5]:
        print(f"    instruction {i}: {op} {args}")
    return ok


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    funcs = functions(open(sys.argv[1], errors="replace").read())
    ok = True
    for k in KERNELS:
        names = [f for f in funcs if k in f]
        if not names:
            print(f"  {k}: not found")
            ok = False
            continue
        for f in names:
            ok = check(k, funcs[f]) and ok
    print(f"idx_sass_guard: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
