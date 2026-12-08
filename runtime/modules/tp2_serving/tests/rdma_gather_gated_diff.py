#!/usr/bin/env python3
"""coolidle U8 (docs/plans/glm-coolidle.md sections 5, 10 and 11): the ungated proxy loops are the base's loops.

rdma_gather.cu's two proxy loops (Ring's, then BulkRing's) are `template <bool Gated>` functions, and start() runs
proxy_loop<false>() unless the ring has an idle gate and a nonzero bound (only the GLM engine sets them). This
script strips from each loop what only proxy_loop<true> runs, then diffs it line for line against the same loop at
the base commit (default 97e3c50, the deployed source). Both loops must match. Not in ctest: it needs git and the
base commit.

A loop is the text from its line `  void proxy_loop() {` through the next line `  }`, plus the line just above it
when that line is the template header. Each file must hold exactly two. Inside a loop of the new file, the strip
rules are anchored, and any other line that names `Gated` or ends in `// gated` is an error. So a pass means that
proxy_loop<false> runs the base code: everything stripped sits under `if constexpr (Gated)`, except the template
header and one inert state declaration per loop.
  - A block runs from a line `<indent>if constexpr (Gated) {  // gated` through the next line `<indent>}  // gated`
    at the same indent. Blocks do not nest, and no marker may appear inside one.
  - A one-line statement is `<indent>if constexpr (Gated) <one statement>;`, on one line, with a single `;`.
  - The template header is `<indent>template <bool Gated>  // gated`.
  - The state declaration, at most one per loop, is exactly
    `<indent>[[maybe_unused]] auto park = idle_park_policy(config_, RdmaIdleRing::<ring>);  // gated`: an inert
    ParkPolicy (it stores scalars) that proxy_loop<false> builds and never uses.
  - A stripped statement must not become the body of a base line, so the code line above it must end in `;`, `{` or
    `}` (not an unbraced `for (...)`, `if (...)` or `else`). The line below it must not start with `else`.
Every stripped line is printed. Exit status: 0 when both loops match (PASS), 1 on a difference or a malformed
marker (FAIL), 2 on a usage error.

  rdma_gather_gated_diff.py [--base REV] [--file PATH | --rev REV] [--self-test]

--self-test runs the check on the base file against itself, which must pass with nothing stripped, and on the new
file, which must pass. It then runs mutants of the new file, each of which must fail: an original line altered, an
unmarked line added, a block left open, an ordinary statement marked `// gated`, a gated statement wrapped onto two
lines, two statements behind one `if constexpr (Gated)`, an unmarked block opener, a second state declaration,
another state declaration, a gated statement under an unbraced `for`, and a loop missing.
"""
from __future__ import annotations

import argparse
import difflib
import pathlib
import re
import subprocess
import sys

REL = "runtime/modules/tp2_serving/rdma_gather.cu"
LOOP_START = "  void proxy_loop() {"
LOOP_END = "  }"
LOOP_NAMES = ("Ring::proxy_loop", "BulkRing::proxy_loop")
BLOCK_OPEN = re.compile(r"^(\s*)if constexpr \(Gated\) \{  // gated$")
ONE_LINE = re.compile(r"^\s*if constexpr \(Gated\) [^{\s;][^;]*;$")
TEMPLATE = re.compile(r"^\s*template <bool Gated>  // gated$")
STATE = re.compile(r"^\s*\[\[maybe_unused\]\] auto park = idle_park_policy\(config_, RdmaIdleRing::(decode|bulk)\);"
                   r"  // gated$")


class Malformed(Exception):
    pass


def marked(line: str) -> bool:
    return "Gated" in line or line.endswith("// gated")


def code(line: str) -> bool:
    stripped = line.strip()
    return stripped != "" and not stripped.startswith("//")


def loops(lines: list[str], what: str) -> list[tuple[int, int]]:
    """The (first, last) line indices of each loop: the signature line through the closing brace."""
    starts = [i for i, line in enumerate(lines) if line == LOOP_START]
    if len(starts) != len(LOOP_NAMES):
        raise Malformed(f"{what}: {len(starts)} lines {LOOP_START.strip()!r}, expected {len(LOOP_NAMES)}")
    spans = []
    for start in starts:
        end = next((j for j in range(start + 1, len(lines)) if lines[j] == LOOP_END), None)
        if end is None:
            raise Malformed(f"{what}: the loop at line {start + 1} has no closing line {LOOP_END!r}")
        spans.append((start, end))
    return spans


def check_context(lines: list[str], first: int, last: int, start: int, end: int) -> None:
    """A stripped statement lines[first..last] must not change what the base lines around it control."""
    above = next((lines[i] for i in range(first - 1, start - 1, -1) if code(lines[i])), None)
    if above is not None and not above.rstrip().endswith((";", "{", "}", "// gated")):
        raise Malformed(f"line {first + 1}: a gated statement below a line that does not end a statement (it would "
                        f"become that line's body): {above.strip()!r}")
    below = next((lines[i] for i in range(last + 1, end + 1) if code(lines[i])), None)
    if below is not None and below.strip().startswith("else"):
        raise Malformed(f"line {last + 1}: a gated statement followed by an else: {below.strip()!r}")


def strip(lines: list[str], start: int, end: int) -> tuple[list[tuple[int, str]], list[tuple[int, str, str]]]:
    """Kept (index, line) and stripped (index, line, rule) of the new file's loop lines[start..end]."""
    kept, stripped = [], []
    if start > 0 and TEMPLATE.match(lines[start - 1]):
        stripped.append((start - 1, lines[start - 1], "template"))
    states = 0
    i = start
    while i <= end:
        line = lines[i]
        opened = BLOCK_OPEN.match(line)
        if opened:
            close = opened.group(1) + "}  // gated"
            j = i + 1
            while j < end and lines[j] != close:
                if marked(lines[j]):
                    raise Malformed(f"line {j + 1}: a marker inside the gated block opened at line {i + 1}: {lines[j]}")
                j += 1
            if j >= end:
                raise Malformed(f"line {i + 1}: the gated block never closes inside its loop (no {close!r})")
            check_context(lines, i, j, start, end)
            stripped.extend((k, lines[k], "block") for k in range(i, j + 1))
            i = j + 1
            continue
        if marked(line):
            if ONE_LINE.match(line):
                check_context(lines, i, i, start, end)
                stripped.append((i, line, "one-line"))
            elif STATE.match(line):
                states += 1
                if states > 1:
                    raise Malformed(f"line {i + 1}: a second state declaration in one loop: {line}")
                check_context(lines, i, i, start, end)
                stripped.append((i, line, "state"))
            else:
                raise Malformed(f"line {i + 1}: a gated marker in none of the allowed forms: {line}")
        else:
            kept.append((i, line))
        i += 1
    return kept, stripped


def compare(new: list[str], base: list[str], new_name: str, base_name: str, notes: list[str] | None = None) -> bool:
    """True when both loops match. Prints the stripped lines and any difference (into `notes` when given)."""
    say = print if notes is None else notes.append
    try:
        new_spans, base_spans = loops(new, new_name), loops(base, base_name)
        ok = True
        for name, (ns, ne), (bs, be) in zip(LOOP_NAMES, new_spans, base_spans):
            for i in range(bs, be + 1):
                if marked(base[i]):
                    raise Malformed(f"{base_name} line {i + 1}: the base loop holds a gated marker: {base[i]}")
            kept, stripped = strip(new, ns, ne)
            mine = [line for _, line in kept]
            theirs = base[bs:be + 1]
            say(f"{name}: {new_name} lines {ns + 1}-{ne + 1} ({ne - ns + 1}), {len(stripped)} stripped, "
                f"{len(mine)} kept; {base_name} lines {bs + 1}-{be + 1} ({be - bs + 1})")
            for i, line, rule in stripped:
                say(f"  stripped {i + 1:5d} [{rule}] {line}")
            if mine != theirs:
                ok = False
                say(f"  FAIL: {name} differs from the base after stripping:")
                for d in difflib.unified_diff(theirs, mine, base_name, new_name + " (stripped)", lineterm=""):
                    say("    " + d)
            else:
                say(f"  {name}: identical to the base after stripping")
        return ok
    except Malformed as error:
        say(f"FAIL (malformed): {error}")
        return False


def git(root: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def mutate(lines: list[str], kind: str) -> list[str]:
    """One mutant of the new file (see --self-test); each must fail."""
    out = list(lines)
    spans = loops(out, "mutant")
    if kind == "loop-missing":
        start, _ = spans[1]
        out[start] = "  void proxy_loop_renamed() {"
        return out
    # The mutation goes into the second loop, so the first loop still passes and the failure is the mutation's.
    start, end = spans[1]
    body = list(range(start + 1, end))
    plain = [i for i in body if not marked(out[i]) and out[i].strip() not in ("", "}")]
    if kind == "altered":
        i = plain[len(plain) // 2]
        out[i] = out[i] + " /* mutant */"
    elif kind == "unmarked-added":
        out.insert(start + 1, "    static_cast<void>(0);")
    elif kind == "block-open":
        closer = next(i for i in body if out[i].endswith("}  // gated"))
        del out[closer]
    elif kind == "marked-statement":
        i = plain[len(plain) // 2]
        out[i] = out[i] + "  // gated"
    elif kind == "wrapped":
        i = next(i for i in body if ONE_LINE.match(out[i]))
        head, statement = out[i].split("(Gated) ", 1)
        out[i:i + 1] = [head + "(Gated)", " " * (len(head) - len(head.lstrip()) + 2) + statement]
    elif kind == "two-statements":
        i = next(i for i in body if ONE_LINE.match(out[i]))
        out[i] = out[i] + " static_cast<void>(0);"
    elif kind == "unmarked-block":
        i = next(i for i in body if BLOCK_OPEN.match(out[i]))
        out[i] = out[i].replace("{  // gated", "{")
    elif kind == "second-state":
        i = next(i for i in body if STATE.match(out[i]))
        out.insert(i + 1, out[i])
    elif kind == "other-state":
        i = next(i for i in body if STATE.match(out[i]))
        out[i] = out[i].replace("idle_park_policy(", "make_policy(")
    elif kind == "braceless-parent":
        i = next(i for i in body if code(out[i]) and out[i].rstrip().endswith(")") and out[i].strip().startswith("for"))
        out.insert(i + 1, " " * (len(out[i]) - len(out[i].lstrip()) + 2) + "if constexpr (Gated) park.work();")
    else:
        raise ValueError(kind)
    return out


MUTANTS = ("altered", "unmarked-added", "block-open", "marked-statement", "wrapped", "two-statements",
           "unmarked-block", "second-state", "other-state", "braceless-parent", "loop-missing")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="97e3c50", help="the base commit (default 97e3c50)")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--file", help="the new rdma_gather.cu (default: the working tree's)")
    source.add_argument("--rev", help="read the new rdma_gather.cu from this commit instead")
    parser.add_argument("--self-test", action="store_true", help="also prove the check is not vacuous")
    args = parser.parse_args()
    root = pathlib.Path(git(pathlib.Path(__file__).resolve().parent, "rev-parse", "--show-toplevel").strip())
    base_name = f"{args.base}:{REL}"
    base = git(root, "show", base_name).split("\n")
    if args.rev:
        new_name = f"{args.rev}:{REL}"
        new = git(root, "show", new_name).split("\n")
    else:
        path = pathlib.Path(args.file) if args.file else root / REL
        new_name = str(path)
        new = path.read_text().split("\n")
    print(f"U8: {new_name} vs {base_name}")
    ok = compare(new, base, new_name, base_name)
    print(f"U8 {'PASS' if ok else 'FAIL'}: both proxy loops {'match' if ok else 'do not match'} the base")
    if not args.self_test:
        return 0 if ok else 1
    checks = []
    base_stripped = sum(len(strip(base, s, e)[1]) for s, e in loops(base, base_name))
    checks.append(("base vs base passes with nothing stripped",
                   compare(base, base, base_name, base_name, []) and base_stripped == 0, ""))
    checks.append(("new vs base passes", ok, ""))
    for kind in MUTANTS:
        notes: list[str] = []
        failed = not compare(mutate(new, kind), base, "mutant", base_name, notes)
        why = next((n.strip() for n in notes if "FAIL" in n), "")
        differs = next((n.strip() for n in notes
                        if n[:5] in ("    +", "    -") and n[:7] not in ("    +++", "    ---")), "")
        checks.append((f"mutant {kind} fails", failed, f": {why}{' ' + differs if differs else ''}"))
    for what, passed, why in checks:
        print(f"self-test {'ok  ' if passed else 'FAIL'} {what}{why}")
    good = all(passed for _, passed, _ in checks)
    print(f"U8 self-test {'PASS' if good else 'FAIL'}: {sum(p for _, p, _ in checks)} of {len(checks)}")
    return 0 if ok and good else 1


if __name__ == "__main__":
    sys.exit(main())
