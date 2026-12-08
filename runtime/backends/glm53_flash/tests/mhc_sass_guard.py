#!/usr/bin/env python3
"""Fast prefill phase 3 K1 (P3.2, MIRAGE_GLM53_MHC_TREE): SASS assertions on mhc_pre_partial_t.

mhc_pre_partial_t equals mhc_pre_partial bit for bit only while its leaves are the 100 products fmaf(f, x, +0) and every
tree add is a plain FADD (docs/plans/glm-prefill-phase3.md P3.2, "SASS guard"). If the compiler contracted a product
into a tree add (an FFMA whose addend is a shuffled or summed value), or folded the +0 addend away, the partials would
change. The checks, on the kernel's SASS in listing order:
  - FFMA count == 100 (4 rows x 24 dots + 4 sums of squares: one k per thread, no loop);
  - every FFMA's addend (its fourth operand) is RZ: a leaf, never a tree add;
  - no FFMA reads a register a SHFL wrote (or a MOV / IMAD.MOV copied from one) until it is written again;
  - SHFL count == 99 (the transposed schedule's 93 + 6) and the kernel is present;
  - the tree's shape (the level rule; straight-line dataflow in listing order, up to the kernel's first BAR, where the
    cross-warp sum begins). A leaf is level 0: a plain FFMA with an RZ addend that reads no tree value. A tree node is
    a plain, unpredicated FADD of a level-k value and a level-k value received by an unpredicated SHFL.BFLY with
    offset 16 >> k and clamp 0x1f (mhc_pre_partial's butterfly pairs lanes differing in bit 4, 3, 2, 1, 0, in that
    order), and it is level k + 1. FSEL / SEL / MOV / IMAD.MOV keep the level of the values they select or copy (all
    of one state); no other instruction reads a tree value, and no branch or EXIT lies between the first FFMA and the
    BAR. The nodes per (level, offset) are exactly 50 / 25 / 13 / 7 / 4 at (1, 16) / (2, 8) / (3, 4) / (4, 2) / (5, 1)
    (99), and the BAR is preceded by exactly 4 STS (3 octets' roots and the sums of squares'), each of a level-5 value.
    So a schedule that runs the levels in another order (xor 8 before xor 16, say) fails, although its counts pass.
    The rule proves the levels and their offsets, not which nodes are paired: that rests on mhc_tree_emul_test.
It prints the kernel's instruction mix (opcode -> count, NOP included) and the level histogram for the record. A
tripwire for compiler changes, not the proof: the proof is mhc_tree_emul_test (CPU) and gate K-mhc's mhc_chunk_test
with MHC_TREE on and off (GPU). engine/build.sh runs it on bin/mhc_chunk_test (gate K, beside idx_sass_guard.py).

  mhc_sass_guard.py FILE.sass      (cuobjdump -sass of an object or binary holding mhc.cu)
  mhc_sass_guard.py --self-test    (the schedule as a synthetic listing must PASS; negative controls, the levels
                                   reordered among them, must each FAIL)
Exit 0 and "mhc_sass_guard: PASS" when every check passes; 1 otherwise.
"""
import collections
import re
import sys

KERNEL = "mhc_pre_partial_t"
FFMA_WANT, SHFL_WANT = 100, 99
TREE_WANT = {(1, 16): 50, (2, 8): 25, (3, 4): 13, (4, 2): 7, (5, 1): 4}  # tree FADDs per (level, shuffle offset)
STS_WANT = 4  # the stores of red before the BAR: the 3 octets' roots and the sums of squares' (all level 5)
BRANCH = ("BRA", "BRX", "JMP", "JMX", "CALL", "RET", "EXIT", "BSSY", "BSYNC", "WARPSYNC", "YIELD", "BREAK", "KILL")
INS = re.compile(r"/\*[0-9a-f]{4,}\*/\s+(@!?U?P[T0-9]+\s+)?([A-Z][A-Z0-9_.]*)\s*(.*?);")
REG = re.compile(r"\bR(\d+)\b")
NO_DEST = ("ST", "STS", "STG", "STL", "RED", "ATOM", "ATOMS", "ATOMG", "BRA", "EXIT", "BAR", "RET", "CALL", "MEMBAR",
           "NOP", "DEPBAR", "WARPSYNC", "BSYNC", "BSSY", "YIELD")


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
            out[cur].append((m.group(2), m.group(3), (m.group(1) or "").strip()))
    return out


def operands(args):
    return [o.strip() for o in args.split(",") if o.strip()]


def dest_of(base, ops):
    """The general register an instruction writes, or None (idx_sass_guard.py's rule): SHFL writes its second operand
    (the first is a predicate); stores / branches write none; a predicate first operand is no register destination."""
    if base in NO_DEST or not ops:
        return None
    if base == "SHFL":
        return ops[1] if len(ops) > 1 and re.fullmatch(r"R\d+", ops[1]) else None
    return ops[0] if re.fullmatch(r"R\d+", ops[0]) else None


def plain(o):
    """'R12' or 'R12.reuse' -> 'R12'; anything else (RZ, an immediate, a constant, a predicate, '-R12', '|R12|') None."""
    m = re.fullmatch(r"(R\d+)(\.reuse)?", o)
    return m.group(1) if m else None


def written(op, dest):
    """The registers an instruction writes from its destination (a 64-bit result writes a pair, 128-bit four)."""
    n = int(dest[1:])
    w = 4 if ".128" in op else 2 if (".64" in op or ".WIDE" in op or op in ("CS2R", "CS2R.64")) else 1
    return [f"R{n + k}" for k in range(w)]


def levels(ins):
    """The level rule (see the module's docstring): returns (violations, histogram, stores)."""
    st = {}  # register -> ("v", level) | ("s", level, offset) | ("bad",)
    hist, stores, viol = collections.Counter(), [], []
    started = False
    for i, (op, args, pred) in enumerate(ins):
        base = op.split(".")[0]
        if base == "BAR":
            break
        ops = operands(args)
        started = started or base == "FFMA"
        if started and base in BRANCH:
            viol.append((i, op, args, "a branch or exit inside the tree"))
            continue
        dest = dest_of(base, ops)
        srcs = ops[2:] if base == "SHFL" else ops[1:] if dest else ops
        tree_srcs = [st[r] for r in map(plain, srcs) if r in st]
        modded = [o for o in srcs if plain(o) is None and re.search(r"\bR\d+\b", o) and
                  re.search(r"\bR\d+\b", o).group(0) in st]  # a negated / absolute tree operand
        new = None  # the destination's state (None: not a tree value)
        if base == "FFMA":
            if op != "FFMA" or pred or tree_srcs or modded:
                viol.append((i, op, args, "a leaf must be a plain, unpredicated FFMA of non-tree values"))
            new = ("v", 0) if len(ops) == 4 and ops[3] == "RZ" and not tree_srcs else ("bad",)
        elif base == "SHFL":
            src = st.get(plain(ops[2])) if len(ops) > 4 else None
            off = int(ops[3], 16) if len(ops) > 4 and re.fullmatch(r"0x[0-9a-f]+", ops[3]) else None
            if op == "SHFL.BFLY" and not pred and src and src[0] == "v" and off and ops[4] == "0x1f":
                new = ("s", src[1], off)
            else:
                viol.append((i, op, args, f"a shuffle must be an unpredicated SHFL.BFLY of a tree value (got {src})"))
                new = ("bad",)
        elif base == "FADD":
            a, b = (st.get(plain(o)) for o in ops[1:3]) if len(ops) == 3 else (None, None)
            v = [x for x in (a, b) if x and x[0] == "v"]
            sh = [x for x in (a, b) if x and x[0] == "s"]
            if (op == "FADD" and not pred and not modded and len(v) == 1 and len(sh) == 1 and v[0][1] == sh[0][1] < 5
                    and sh[0][2] == 16 >> v[0][1]):
                new = ("v", v[0][1] + 1)
                hist[(new[1], sh[0][2])] += 1
            else:
                viol.append((i, op, args, f"a tree node must add a level-k value and one shuffled by 16 >> k ({a}, {b})"))
                new = ("bad",)
        elif base in ("FSEL", "SEL", "MOV") or op.startswith("IMAD.MOV"):
            vals = ops[1:3] if base in ("FSEL", "SEL") else ops[3:4] if base == "IMAD" else ops[1:2]  # IMAD.MOV d, RZ, RZ, s
            regs = [plain(o) for o in vals if plain(o)]
            got = [st.get(r) for r in regs]
            if any(x is not None for x in got) or modded:
                if modded or None in got or len(set(got)) != 1 or len(regs) != len(vals):
                    viol.append((i, op, args, f"a select / copy of unequal states {got}"))
                    new = ("bad",)
                else:
                    new = got[0]
            if pred and dest and new is not None and st.get(dest) != new:
                new = ("bad",)  # a predicated select / copy of a tree value over another state
        elif base == "STS":
            data = plain(ops[-1]) if ops else None
            for r in written(op, data) if data else []:
                stores.append((i, st.get(r)))
            if any(r in st for r in re.findall(r"\bR\d+\b", ops[0] if ops else "")):
                viol.append((i, op, args, "a tree value as a shared-memory address"))
            continue
        elif tree_srcs or modded:
            viol.append((i, op, args, "an instruction outside the tree reads a tree value"))
        if dest:
            for r in written(op, dest):
                if r == dest and new is not None:
                    st[r] = new
                else:
                    st.pop(r, None)
    return viol, hist, stores


def check(name, ins):
    mix = collections.Counter(op.split(".")[0] for op, _, _ in ins)
    shfl_regs = set()
    tainted, not_rz = [], []
    for i, (op, args, _) in enumerate(ins):
        base = op.split(".")[0]
        ops = operands(args)
        dest = dest_of(base, ops)
        srcs = [r for o in (ops[1:] if dest else ops) for r in REG.findall(o)]
        if base == "FFMA":
            if any("R" + r in shfl_regs for r in srcs):
                tainted.append((i, op, args))
            if len(ops) != 4 or ops[3] != "RZ":
                not_rz.append((i, op, args))
        if dest is None:
            continue
        copy = base == "MOV" or op.startswith("IMAD.MOV")
        if base == "SHFL" or (copy and any("R" + r in shfl_regs for r in srcs)):
            shfl_regs.add(dest)
        else:
            shfl_regs.discard(dest)
    viol, hist, stores = levels(ins)
    tree = {k: hist[k] for k in sorted(hist)}
    roots = [s for _, s in stores]
    ok = True
    for cond, what in ((mix["FFMA"] == FFMA_WANT, f"FFMA {mix['FFMA']} (want {FFMA_WANT}: the products)"),
                       (not not_rz, f"{len(not_rz)} FFMA without an RZ addend"),
                       (not tainted, f"{len(tainted)} FFMA reading a shuffle result"),
                       (mix["SHFL"] == SHFL_WANT, f"SHFL {mix['SHFL']} (want {SHFL_WANT})"),
                       (not viol, f"{len(viol)} level-rule violations"),
                       (tree == TREE_WANT, f"tree FADDs by (level, offset) {tree} (want {TREE_WANT})"),
                       (len(roots) == STS_WANT and all(s == ("v", 5) for s in roots),
                        f"{len(roots)} STS before the BAR, of {roots} (want {STS_WANT}, each level 5)")):
        print(f"  {name}: {what}: {'ok' if cond else 'FAIL'}")
        ok = ok and cond
    for i, op, args in (tainted + not_rz)[:5]:
        print(f"    instruction {i}: {op} {args}")
    for i, op, args, why in viol[:5]:
        print(f"    instruction {i}: {op} {args}: {why}")
    total = sum(mix.values())
    print(f"  {name}: {total} instructions ({total - mix['NOP']} without NOP); mix: " +
          ", ".join(f"{k} {v}" for k, v in mix.most_common()))
    return ok


def guard(text):
    funcs = functions(text)
    names = [f for f in funcs if re.search(r"\d" + KERNEL + r"E", f)]
    if len(names) != 1:
        print(f"  {KERNEL}: {len(names)} matching functions (want 1)")
        return False
    return check(KERNEL, funcs[names[0]])


def synth(row=(16, 8), jl=(4, 2, 1), edit=None):
    """A synthetic listing of mhc_pre_partial_t's schedule as mhc.cu writes it (straight-line, fresh registers, non-tree
    inputs R3 / R4): per octet 32 leaves, the two row levels with offsets `row`, the three j levels with offsets `jl`
    (each lane's keep / send by FSEL), the root's STS; the sums of squares the same; then the BAR and a cross-warp sum.
    edit(lines) -> lines may change it (the negative controls)."""
    lines, n = ["S2R R0, SR_TID.X", "MOV R3, RZ", "MOV R4, RZ"], [100]

    def fresh():
        n[0] += 1
        return f"R{n[0]}"

    def emit(fmt):
        r = fresh()
        lines.append(fmt.format(r))
        return r

    def node(keep, send, off):
        t = emit("SHFL.BFLY PT, {}, " + send + f", {hex(off)}, 0x1f")
        return emit("FADD {}, " + keep + ", " + t)

    def jlevels(v):
        for off in jl:
            h = len(v) // 2
            v = [node(emit("FSEL {}, " + v[p + h] + ", " + v[p] + ", !P0"),
                      emit("FSEL {}, " + v[p] + ", " + v[p + h] + ", !P0"), off) for p in range(h)]
        return v[0]

    for o in range(3):
        a = [[emit("FFMA {}, R3, R4, RZ") for _ in range(8)] for _ in range(4)]
        top = [node(node(a[0][jj], a[2][jj], row[0]), node(a[1][jj], a[3][jj], row[0]), row[1]) for jj in range(8)]
        lines.append(f"STS [R5+{hex(0x20 * o)}], {jlevels(top)}")
    q = [emit("FFMA {}, R4, R4, RZ") for _ in range(4)]
    q0 = node(node(q[0], q[2], row[0]), node(q[1], q[3], row[0]), row[1])
    for off in jl:
        q0 = node(q0, q0, off)
    lines += [f"@!P0 STS [R6+0x60], {q0}", "BAR.SYNC.DEFER_BLOCKING 0x0", "@P1 EXIT", "LDS R7, [R8]",
              "FADD R9, RZ, R7"] + ["FADD R9, R9, R7"] * 7 + ["STG.E desc[UR4][R10.64], R9", "EXIT", "BRA 0x0"]
    return edit(lines) if edit else lines


def _first(lines, prefix):
    return next(k for k, ln in enumerate(lines) if ln.startswith(prefix))


def _contract(lines):  # the first tree add becomes an FFMA adding the shuffle result to a product
    k = _first(lines, "FADD")
    d, keep, t = operands(lines[k][5:])
    return lines[:k] + [f"FFMA {d}, {keep}, R4, {t}"] + lines[k + 1:]


def _mov_taint(lines):  # a shuffle result copied by MOV, then a later leaf reads the copy
    k = _first(lines, "SHFL")
    j = next(x for x in range(k, len(lines)) if lines[x].startswith("FFMA"))
    t = operands(lines[k][10:])[1]
    out = list(lines)
    out[j] = out[j].replace(", R3,", ", R900,") if ", R3," in out[j] else out[j].replace("R4, R4", "R900, R4")
    return out[:k + 1] + [f"MOV R900, {t}"] + out[k + 1:]


def _copies(lines):  # the first tree add's operands copied first (IMAD.MOV of the kept value, MOV of the shuffled one)
    k = _first(lines, "FADD")
    d, keep, t = operands(lines[k][5:])
    return lines[:k] + [f"IMAD.MOV.U32 R960, RZ, RZ, {keep}", f"MOV R961, {t}", f"FADD {d}, R960, R961"] + lines[k + 1:]


def _store_level4(lines):  # the first octet's STS stores its root's level-4 operand instead of the root
    k = _first(lines, "STS")
    keep = operands(lines[k - 1][5:])[1]
    return lines[:k] + [lines[k].rsplit(",", 1)[0] + ", " + keep] + lines[k + 1:]


def self_test():
    """Negative controls: synthetic listings that must each FAIL (and the schedule itself, which must PASS)."""
    def listing(lines):
        body = "\n".join(f"        /*{16 * k:04x}*/                   {ln} ;" for k, ln in enumerate(lines))
        return "\t\tFunction : _ZN38_GLOBAL__N__0_6_mhc_cu_017mhc_pre_partial_tEPK13__nv_bfloat16iiS2_PfPKi\n" + body
    rz = lambda ls: [ls[_first(ls, "FFMA")].replace("RZ", "R4")] + ls[:_first(ls, "FFMA")] + ls[_first(ls, "FFMA") + 1:]
    cases = {
        "the schedule": (synth(), True),
        "the schedule with a node's operands copied by IMAD.MOV and MOV": (synth(edit=_copies), True),
        "the row levels reordered (xor 8, then xor 16)": (synth(row=(8, 16)), False),
        "the j levels reordered (xor 2, then xor 4)": (synth(jl=(2, 4, 1)), False),
        "a contracted tree add (an FFMA adds a shuffle result)": (synth(edit=_contract), False),
        "a shuffle result copied by MOV, then an FFMA reads it": (synth(edit=_mov_taint), False),
        "an FFMA with a non-zero addend": (synth(edit=rz), False),
        "99 products": (synth(edit=lambda ls: ls[:_first(ls, "FFMA")] + ls[_first(ls, "FFMA") + 1:]), False),
        "100 shuffles": (synth(edit=lambda ls: ls[:_first(ls, "BAR")] + ["SHFL.BFLY PT, R950, R3, 0x1, 0x1f"] +
                                  ls[_first(ls, "BAR"):]), False),
        "an unfinished node stored (a level-4 STS)": (synth(edit=_store_level4), False),
        "a branch inside the tree": (synth(edit=lambda ls: ls[:200] + ["BRA 0x40"] + ls[200:]), False),
        "a predicated tree add": (synth(edit=lambda ls: [("@P2 " + ln if k == _first(ls, "FADD") else ln)
                                                          for k, ln in enumerate(ls)]), False),
    }
    ok = True
    for name, (lines, want) in cases.items():
        got = guard(listing(lines))
        print(f"self-test {name}: {'PASS' if got else 'FAIL'} (want {'PASS' if want else 'FAIL'})")
        ok = ok and got == want
    print(f"mhc_sass_guard self-test: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    if sys.argv[1] == "--self-test":
        return self_test()
    ok = guard(open(sys.argv[1], errors="replace").read())
    print(f"mhc_sass_guard: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
