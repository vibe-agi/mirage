#!/usr/bin/python3
"""Seeded-sampling output identity probe (V2 coupled drafts; runs ON rank 0's host,
like probe.py, against the live TP4 frontend). Speculation must never change a
sampled request's tokens: the draw for the token at absolute position p is a
function of the logits, the request's sampling words and p only (sampler.hpp),
whether the token came from a one-row step or a verify row, and whatever the
drafter proposed (greedy or coupled drafts).

  record  : every (prompt, sampling, seed) case twice (a determinism check
            inside one configuration), fresh session each, streaming; writes
            the text, its sha256, output_tokens and the decode rate per case.
  compare : two recordings (e.g. MIRAGE_V41_SPECULATE=0 vs DSpark on, or
            DSPARK_COUPLED=0 vs 1): every case must have the same sha and
            output_tokens; prints the per-configuration decode rates.

  python3 seeded_identity_probe.py record --label spec-off --out GATES_DIR/spec-off.json
  python3 seeded_identity_probe.py record --label coupled  --out GATES_DIR/coupled.json
  python3 seeded_identity_probe.py compare GATES_DIR/spec-off.json GATES_DIR/coupled.json

The API key is read from the release's frontend-config.json and never printed.
`seed` is the frontend's sampling extension on /v1/messages (protocol.rs)."""
import argparse, hashlib, http.client, json, os, pathlib, statistics, sys, time, uuid

# Endpoint defaults from the environment (as gates/ar_probe.py: set from the cluster conf); --release,
# --host and --port override them.
RELEASE = os.environ.get("MIRAGE_TP4_RELEASE")
HOST, _, _PORT = os.environ.get("MIRAGE_TP4_SERVER_ADDR", "").rpartition(":")
PORT = int(_PORT) if _PORT.isdigit() else None
PROMPTS = {
    "code": "Write a Python function parse_iso_duration(s) that parses ISO-8601 durations like 'P3DT4H5M6S' "
            "into a datetime.timedelta, with input validation and three unit tests using pytest.",
    "prose": "Write a short essay on why standardized shipping containers changed world trade more than any "
             "single invention of the twentieth century.",
    "tool": "List the files of a small Rust CLI project you would create to count words in a file, then write "
            "its src/main.rs.",
}
# (temperature, top_p, top_k): the DeepSeek recipe default Claude CLI gets
# (temperature 1, top_p 0.95), a cooler setting with top-k, and no nucleus cut.
SAMPLINGS = [(1.0, 0.95, None), (0.8, 0.95, 40), (1.0, 1.0, None)]
SEEDS = [7, 1234567]


def headers(key):
    return {"content-type": "application/json", "x-api-key": key, "anthropic-version": "2023-06-01"}


def stream(key, body, timeout=900):
    h = headers(key)
    h["x-claude-code-session-id"] = str(uuid.uuid4())  # a fresh session per case
    c = http.client.HTTPConnection(HOST, PORT, timeout=timeout)
    t0 = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(body), h)
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError(f"HTTP {r.status}: {r.read()[:200]!r}")
    stamps, text, usage = [], [], {}
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        ev = json.loads(line[5:])
        if ev.get("type") == "content_block_delta":
            d = ev["delta"]
            piece = d.get("thinking") or d.get("text") or d.get("partial_json") or ""
            if piece:
                stamps.append(time.monotonic())
                text.append(piece)
        elif ev.get("type") == "message_start":
            usage.update(ev["message"].get("usage", {}))
        elif ev.get("type") == "message_delta":
            usage.update(ev.get("usage", {}))
    out = usage.get("output_tokens", len(stamps))
    joined = "".join(text)
    return {"output_tokens": out, "sha": hashlib.sha256(joined.encode()).hexdigest(),
            "decode_tok_s": round((out - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0.0,
            "total_s": round(time.monotonic() - t0, 3), "text": joined}


def record(a):
    global HOST, PORT
    HOST, PORT = a.host, a.port
    cfg = json.loads((pathlib.Path(a.release) / "frontend-config.json").read_text())
    ref = cfg["environment"]["MIRAGE_API_KEY"]
    key = pathlib.Path(ref["from_file"]).read_text().strip() if isinstance(ref, dict) else ref
    cases, unstable = {}, []
    for name, prompt in PROMPTS.items():
        for temperature, top_p, top_k in SAMPLINGS:
            for seed in SEEDS:
                case = f"{name}|T={temperature}|p={top_p}|k={top_k}|seed={seed}"
                body = dict(model="deepseek-v4.1-flash", max_tokens=a.max_tokens, temperature=temperature,
                            top_p=top_p, seed=seed, stream=True, messages=[dict(role="user", content=prompt)])
                if top_k is not None:
                    body["top_k"] = top_k
                runs = [stream(key, body) for _ in range(a.repeats)]
                if len({r["sha"] for r in runs}) != 1:
                    unstable.append(case)
                cases[case] = {"sha": runs[0]["sha"], "output_tokens": runs[0]["output_tokens"],
                               "decode_tok_s": [r["decode_tok_s"] for r in runs], "text": runs[0]["text"]}
                print(f"{case}: {runs[0]['output_tokens']} tokens sha {runs[0]['sha'][:16]} "
                      f"tok/s {[r['decode_tok_s'] for r in runs]}", file=sys.stderr)
    result = {"label": a.label, "max_tokens": a.max_tokens, "cases": cases, "unstable": unstable,
              "median_decode_tok_s": statistics.median(x for c in cases.values() for x in c["decode_tok_s"])}
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps({"label": a.label, "cases": len(cases), "unstable": unstable,
                      "median_decode_tok_s": result["median_decode_tok_s"]}))
    return 1 if unstable else 0


def compare(a):
    x, y = (json.loads(pathlib.Path(p).read_text()) for p in (a.a, a.b))
    differ = [c for c in x["cases"] if c not in y["cases"] or
              (x["cases"][c]["sha"], x["cases"][c]["output_tokens"]) !=
              (y["cases"][c]["sha"], y["cases"][c]["output_tokens"])]
    missing = [c for c in y["cases"] if c not in x["cases"]]
    rates = {}
    for r in (x, y):
        per_prompt = {}
        for c, v in r["cases"].items():
            per_prompt.setdefault(c.split("|")[0], []).extend(v["decode_tok_s"])
        rates[r["label"]] = {p: round(statistics.median(v), 2) for p, v in per_prompt.items()}
    ok = not differ and not missing and not x["unstable"] and not y["unstable"]
    print(json.dumps({"identical": ok, "differ": differ, "missing": missing,
                      "unstable": {x["label"]: x["unstable"], y["label"]: y["unstable"]},
                      "median_decode_tok_s": rates}, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record")
    r.add_argument("--label", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--max-tokens", type=int, default=160)
    r.add_argument("--repeats", type=int, default=2)
    r.add_argument("--release", default=RELEASE, required=RELEASE is None)
    r.add_argument("--host", default=HOST or None, required=not HOST)
    r.add_argument("--port", type=int, default=PORT, required=PORT is None)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    return record(a) if a.cmd == "record" else compare(a)


if __name__ == "__main__":
    sys.exit(main())
