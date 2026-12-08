#!/usr/bin/env python3
"""Memory M1: the indexer entries' call sites in engine.cu (docs/plans/glm-memory.md sections 2.3 item 3, 2.12, 11.5).

With MIRAGE_GLM53_IDX_RING=1 a slot has no [T][257] table: alloc_slots stores nullptr in SlotState::packed and bind()
copies it into Layer::packed, so a table pair called with l.packed writes through a null pointer. Every entry /
pool-key pair must therefore go through Engine::index_entries, which makes the table pair with the switch off
(argument for argument as before) and the ring pair with it on. This check reads the engine's source (comments and
string literals stripped) and requires
  - each call of mirage_glm53_indexer_entry_rows, mirage_glm53_pool_key_rows, mirage_glm53_indexer_entry_ring_rows
    and mirage_glm53_pool_key_ring_rows to sit inside index_entries' body, each of the four exactly once there;
  - index_entries to be called at least once outside its body (today: three sites).
A textual merge that adds a table pair elsewhere fails it until that pair is routed through index_entries: glm/prefill4's
B1 row-owner pass 1 (engine.cu:2251-2252 at 53a4606) calls the table pair with l.packed. build.sh runs this check.

  entry_ring_sites.py ENGINE.cu
Exit 0 and "entry_ring_sites: PASS" when both hold; 1 otherwise (each stray call listed with its line).
"""
import re
import sys

PAIR = ("mirage_glm53_indexer_entry_rows", "mirage_glm53_pool_key_rows", "mirage_glm53_indexer_entry_ring_rows",
        "mirage_glm53_pool_key_ring_rows")


def strip(src):
    """src with comments and string / character literals blanked (newlines kept, so offsets keep their lines)."""
    out, i, n = [], 0, len(src)
    while i < n:
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = n if j < 0 else j
            out.append(" " * (j - i))
            i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i + 2)
            j = n if j < 0 else j + 2
            out.append(re.sub(r"[^\n]", " ", src[i:j]))
            i = j
        elif c == '"' or c == "'":
            if c == '"' and i > 0 and src[i - 1] == "R":  # a raw string R"d(...)d"
                m = re.match(r'"([^(\s]*)\(', src[i:])
                end = src.find(")" + (m.group(1) if m else "") + '"', i)
                j = n if end < 0 else end + len(m.group(1) if m else "") + 2
            else:
                j = i + 1
                while j < n and src[j] != c:
                    j += 2 if src[j] == "\\" else 1
                j = min(j + 1, n)
            out.append(c + re.sub(r"[^\n]", " ", src[i + 1:j - 1]) + (c if j - i > 1 else ""))
            i = j
        else:
            out.append(c)
            i += 1
    return "".join(out)


def body(code, name):
    """(name, start, end) offsets of the one definition of `name` (a member function): its name and its body's
    braces; None unless exactly one definition exists."""
    spans = []
    for m in re.finditer(r"\b" + name + r"\s*\(", code):
        depth, j = 0, m.end() - 1
        while j < len(code):  # the parameter list
            depth += {"(": 1, ")": -1}.get(code[j], 0)
            j += 1
            if depth == 0:
                break
        k = j
        while k < len(code) and code[k] not in "{;":
            k += 1
        if k >= len(code) or code[k] == ";" or code[j:k].strip() not in ("", "const", "const noexcept", "noexcept"):
            continue  # a call, a declaration or an expression, not a definition
        depth, e = 0, k
        while e < len(code):
            depth += {"{": 1, "}": -1}.get(code[e], 0)
            e += 1
            if depth == 0:
                break
        spans.append((m.start(), k, e))
    return spans[0] if len(spans) == 1 else None


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    src = open(sys.argv[1], errors="replace").read()
    code = strip(src)
    line = lambda off: code.count("\n", 0, off) + 1
    span = body(code, "index_entries")
    ok = True
    if span is None:
        print("  no single definition of index_entries found")
        print("entry_ring_sites: FAIL")
        return 1
    d, a, b = span
    print("  index_entries: defined at line %d, body lines %d-%d" % (line(d), line(a), line(b)))
    for fn in PAIR:
        inside = outside = 0
        for m in re.finditer(r"\b" + fn + r"\s*\(", code):
            if a <= m.start() < b:
                inside += 1
            else:
                outside += 1
                print("  STRAY %s at line %d, outside index_entries" % (fn, line(m.start())))
        if inside != 1:
            print("  %s: %d calls inside index_entries (want 1)" % (fn, inside))
        ok = ok and inside == 1 and outside == 0
    calls = [line(m.start()) for m in re.finditer(r"\bindex_entries\s*\(", code)
             if m.start() != d and not a <= m.start() < b]
    print("  index_entries called at lines %s" % (", ".join(map(str, calls)) or "none"))
    ok = ok and len(calls) >= 1
    print("entry_ring_sites: %s" % ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
