#!/usr/bin/env python3
"""Per case: plain ms and the stages >= 0.5 ms (ms, achieved vs floor) from a --bench-attention log."""
import re, sys
for path in sys.argv[1:]:
    case = None
    for line in open(path):
        m = re.match(r"bench-attention layer\s+(\d+) p0=\s*(\d+) R=\d+ rank \d lists=(\S+): ([\d.]+) ms plain", line)
        if m:
            if case: print(case)
            case = f"L{m[1]:>2} p0={m[2]:>5} {m[3]:<9} {float(m[4]):6.2f} ms |"; continue
        s = re.match(r"\s+stage (\S+)\s+([\d.]+) ms\s+([\d.]+) %(?:.*floor\s+([\d.]+) ms)?", line)
        if s and case and float(s[2]) >= 0.5:
            case += f" {s[1]} {float(s[2]):.2f}" + (f"(fl {float(s[4]):.2f})" if s[4] else "")
    if case: print(case)
