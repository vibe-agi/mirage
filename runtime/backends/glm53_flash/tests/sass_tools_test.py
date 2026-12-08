#!/usr/bin/env python3
"""Memory M1: the two SASS tools' own test (entry_ring_sass_guard.py, O-SASS-2's build tripwire; sass_identity.py,
O-SASS-1), on small synthetic cuobjdump -sass listings. No GPU, no cuobjdump.

Each case runs the tool as `python3 -I TOOL ...` and compares its exit code with the expected one. The vacuous cases
must FAIL, so that a listing the tools cannot parse never passes:
  - entry_ring_sass_guard.py: a listing with the four functions' headers but no instruction lines; the same listing
    with cuobjdump's address comments written another way (`/* 0000 */`), so that no instruction parses; and a
    pool_key_step / pool_key_ring pair whose equal FP mixes lack pool_key_step's chain (no MUFU.EX2, no FFMA, ...);
  - sass_identity.py: an empty base (no function parsed: an empty or unreadable listing, a failed cuobjdump) and a
    base with fewer functions than --min-base asks for.
The other cases pin what the tools already did (a real difference, a new unnamed function, FP arithmetic in
indexer_entry_ring, an extra FFMA). The fixtures go to DIR (default: a new directory under $TMPDIR); nothing is
removed.

  sass_tools_test.py [DIR]
Exit 0 and "sass_tools_test: PASS" when every case gives its expected exit code; 1 otherwise.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
GUARD = os.path.join(HERE, "entry_ring_sass_guard.py")
IDENT = os.path.join(HERE, "sass_identity.py")
HEADER = """
Fatbin elf code:
================
arch = sm_121a
code version = [1,8]
host = linux
compile_size = 64bit
identifier = backend/cuda/{tu}

\tcode for sm_121a
\t.target\tsm_121a
"""
# pool_key_step's FP chain families as cuobjdump 13 prints them (the real listing's mix: FADD, FMUL, FFMA, FMNMX,
# MUFU.EX2 for expf, MUFU.RCP for the division, F2F.BF16.F32 for bf16r) plus integer and memory instructions
POOL = ["S2R R0, SR_TID.X", "LDG.E.U16 R2, desc[UR4][R4.64]", "FADD R3, R2, R5", "FMNMX R6, R3, R7, !PT",
        "FFMA.SAT R8, R3, R9, 0.5", "FFMA.RM R8, R8, R10, 12582913", "MUFU.EX2 R11, R8", "FADD R12, R11, R12",
        "MUFU.RCP R13, R12", "FFMA R14, -R12, R13, 1", "FCHK P0, R11, R12", "FMUL R15, R11, R13",
        "F2F.BF16.F32 R16, R15", "FMUL R17, R16, R2", "FADD R18, R17, R18", "F2FP.BF16.F32.PACK_AB R19, RZ, R18",
        "STG.E.U16 desc[UR4][R20.64], R19", "EXIT"]
ENTRY = ["S2R R0, SR_TID.X", "LDG.E.U16 R2, desc[UR4][R4.64]", "HFMA2 R3, -RZ, RZ, 1.875, 0",
         "STG.E.U16 desc[UR4][R6.64], R2", "STG.E desc[UR4][R8.64], R9", "EXIT"]


def function(name, ins, addr="/*{:04x}*/"):
    out = ["\t\tFunction : " + name, '\t.headerflags\t@"EF_CUDA_ACCELERATORS EF_CUDA_SM121"']
    for i, s in enumerate(ins):
        out.append("        " + addr.format(16 * i) + "                   " + s + " ;" + " " * 20 +
                   "/* 0x%016x */" % (0x1000 + i))
        out.append(" " * 96 + "/* 0x000fe20000000800 */")
    return "\n".join(out) + "\n"


def mangled(tu, name):
    tag = "_GLOBAL__N__0123abcd_%d_%s_cu_5f00aa01" % (len(tu) + 3, tu)
    return "_ZN%d%s%d%sEPKvS1_PKiPv" % (len(tag), tag, len(name), name)


def listing(funcs, addr="/*{:04x}*/"):  # funcs: [(tu, name, instructions)]
    text = ""
    for tu in sorted(set(f[0] for f in funcs)):
        text += HEADER.format(tu=tu + ".cu")
        for t, name, ins in funcs:
            if t == tu:
                text += function(mangled(tu, name), ins, addr)
    return text


def guard_set(step=POOL, ring=POOL, entry=ENTRY, entry_ring=ENTRY):
    return [("step", "pool_key_step", step), ("step", "indexer_entry", entry), ("entry_ring", "pool_key_ring", ring),
            ("entry_ring", "indexer_entry_ring", entry_ring)]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="sass_tools_test.")
    os.makedirs(d, exist_ok=True)
    print("fixtures: " + d)
    files = {}

    def put(name, text):
        p = os.path.join(d, name)
        with open(p, "w") as f:
            f.write(text)
        files[name] = p
        return p

    put("guard_ok.sass", listing(guard_set()))
    put("guard_headers_only.sass", listing(guard_set([], [], [], [])))
    put("guard_other_addr.sass", listing(guard_set(), addr="/* {:04x} */"))
    fp_ops = ("FADD", "FMUL", "FFMA", "FMNMX", "MUFU", "F2F", "F2FP", "FCHK")
    nofp = [s for s in POOL if s.split()[0].split(".")[0] not in fp_ops]
    put("guard_no_chain.sass", listing(guard_set(nofp, nofp)))
    no_ex2 = [s for s in POOL if not s.startswith("MUFU.EX2")]
    put("guard_no_ex2.sass", listing(guard_set(no_ex2, no_ex2)))
    put("guard_contracted.sass", listing(guard_set(ring=POOL[:-1] + ["FFMA R18, R16, R2, R18", "EXIT"])))
    put("guard_entry_fp.sass", listing(guard_set(entry_ring=ENTRY[:-1] + ["FADD R9, R9, 1", "EXIT"])))
    put("guard_missing.sass", listing(guard_set()[:3]))
    two = [("step", "alpha", POOL), ("step", "beta", ENTRY)]
    put("ident_empty.sass", "")
    put("ident_headers.sass", HEADER.format(tu="step.cu"))
    put("ident_base.sass", listing(two))
    put("ident_same.sass", listing(two))
    put("ident_diff.sass", listing([("step", "alpha", POOL[:-2] + ["NOP", "EXIT"]), ("step", "beta", ENTRY)]))
    put("ident_new.sass", listing(two + [("entry_ring", "pool_key_ring", POOL)]))
    cases = [  # (label, tool, args, expected exit code)
        ("guard: the four functions, equal chains", GUARD, ["guard_ok.sass"], 0),
        ("guard: headers only, no instruction parsed", GUARD, ["guard_headers_only.sass"], 1),
        ("guard: address comments '/* 0000 */', no instruction parsed", GUARD, ["guard_other_addr.sass"], 1),
        ("guard: equal mixes without pool_key_step's FP chain", GUARD, ["guard_no_chain.sass"], 1),
        ("guard: equal mixes without MUFU.EX2 (expf)", GUARD, ["guard_no_ex2.sass"], 1),
        ("guard: a contraction in pool_key_ring", GUARD, ["guard_contracted.sass"], 1),
        ("guard: FP arithmetic in indexer_entry_ring", GUARD, ["guard_entry_fp.sass"], 1),
        ("guard: indexer_entry_ring missing", GUARD, ["guard_missing.sass"], 1),
        ("identity: empty base and candidate", IDENT, ["ident_empty.sass", "ident_empty.sass"], 1),
        ("identity: headers only (no function)", IDENT, ["ident_headers.sass", "ident_headers.sass"], 1),
        ("identity: empty base, --min-base 0 (a new translation unit)", IDENT,
         ["--min-base", "0", "ident_empty.sass", "ident_empty.sass"], 0),
        ("identity: 2 functions identical", IDENT, ["ident_base.sass", "ident_same.sass"], 0),
        ("identity: 2 functions, --min-base 2", IDENT, ["--min-base", "2", "ident_base.sass", "ident_same.sass"], 0),
        ("identity: 2 functions, --min-base 3", IDENT, ["--min-base", "3", "ident_base.sass", "ident_same.sass"], 1),
        ("identity: a different body", IDENT, ["ident_base.sass", "ident_diff.sass"], 1),
        ("identity: base functions missing from an empty candidate", IDENT, ["ident_base.sass", "ident_empty.sass"], 1),
        ("identity: a new function, not named", IDENT, ["ident_base.sass", "ident_new.sass"], 1),
        ("identity: a new function, named", IDENT, ["--new", "pool_key_ring", "ident_base.sass", "ident_new.sass"], 0),
    ]
    bad = 0
    for label, tool, args, want in cases:
        argv = [a if a not in files else files[a] for a in args]
        r = subprocess.run([sys.executable, "-I", tool] + argv, capture_output=True, text=True)
        last = (r.stdout.strip().splitlines() or ["(no output)"])[-1]
        ok = r.returncode == want
        bad += not ok
        print("%s %s: rc %d (want %d): %s" % ("ok  " if ok else "BAD ", label, r.returncode, want, last))
    print("sass_tools_test: %s (%d cases, %d wrong)" % ("PASS" if not bad else "FAIL", len(cases), bad))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
