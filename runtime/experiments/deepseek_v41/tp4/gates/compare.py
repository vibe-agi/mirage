#!/usr/bin/python3
"""Identity gate for a drafter change: the per-request output of a replay (record.py) must equal
the reference replay's (exact decoding: every token is the target's own), block by block.

usage: compare.py reference.jsonl candidate.jsonl [ID,ID,...]   (ids: compare only these, e.g. the reduced gate's five)
"""
import hashlib
import json
import sys


def outputs(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        if "error" in r:
            out[r["id"]] = ("error", r["error"])
            continue
        texts = [""] * len(r["blocks"])
        for _, idx, piece in r["events"]:
            texts[idx] += piece
        digest = hashlib.sha256(json.dumps([[b["type"], b.get("name"), t] for b, t in zip(r["blocks"], texts)])
                                .encode()).hexdigest()[:16]
        out[r["id"]] = (digest, r.get("stop_reason"), r["usage"].get("output_tokens"))
    return out


def main():
    ref, cand = outputs(sys.argv[1]), outputs(sys.argv[2])
    if len(sys.argv) > 3 and sys.argv[3]:
        only = set(sys.argv[3].split(","))
        missing_ids = only - set(ref)
        if missing_ids:
            print("not in the reference: " + ",".join(sorted(missing_ids)))
            sys.exit(1)
        ref = {k: v for k, v in ref.items() if k in only}
    same = differ = missing = 0
    for rid, value in ref.items():
        if rid not in cand:
            missing += 1
            continue
        if cand[rid] == value:
            same += 1
        else:
            differ += 1
            print(f"DIFFER {rid}: reference {value} candidate {cand[rid]}")
    print(f"identity: {same} equal, {differ} differ, {missing} missing")
    sys.exit(0 if differ == 0 and missing == 0 else 1)


if __name__ == "__main__":
    main()
