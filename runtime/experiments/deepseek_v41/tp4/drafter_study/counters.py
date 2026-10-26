"""Rank-0 [v41-speculation] counter diffs per request (lines print every 64 verifies, so a
request's diff is coarse; class sums are what matter)."""
import json
import re
import sys

T = [38.7, 46.1, 52.6, 56.8, 62.4, 64.8]


def parse(line):
    if not line:
        return None
    out = {}
    for key in ("dspark_verifies", "dspark_kept", "verifies", "kept"):
        m = re.search(r"\b" + key + r"=(\d+)", line)
        out[key] = int(m.group(1)) if m else 0
    m = re.search(r"k_hist=\[([\d,]+)\]", line)
    out["k_hist"] = [int(x) for x in m.group(1).split(",")] if m else []
    m = re.search(r"T_ms=\[([\d.,]+)\]", line)
    out["T"] = [float(x) for x in m.group(1).split(",")] if m else T
    return out


agg = {}
for line in open(sys.argv[1]):
    r = json.loads(line)
    a, b = parse(r.get("spec_before")), parse(r.get("spec_after"))
    if not a or not b:
        continue
    d = {k: b[k] - a[k] for k in ("dspark_verifies", "dspark_kept")}
    kh = [y - x for x, y in zip(a["k_hist"], b["k_hist"])]
    for cls in (r["kind"], "all"):
        s = agg.setdefault(cls, {"dspark_verifies": 0, "dspark_kept": 0, "k_hist": [0] * len(kh), "T": b["T"]})
        s["dspark_verifies"] += d["dspark_verifies"]
        s["dspark_kept"] += d["dspark_kept"]
        s["k_hist"] = [x + y for x, y in zip(s["k_hist"], kh)]
        s["T"] = b["T"]
for cls, s in agg.items():
    n = sum(s["k_hist"])
    ms = sum(c * t for c, t in zip(s["k_hist"], s["T"])) / n if n else 0
    tpv = s["dspark_kept"] / s["dspark_verifies"] if s["dspark_verifies"] else 0
    print(f"{cls}: verifies {s['dspark_verifies']} kept {s['dspark_kept']} tokens/verify {tpv:.2f} "
          f"k_hist {s['k_hist']} T-weighted {ms:.1f} ms -> {1000 * tpv / ms if ms else 0:.1f} tok/s")
