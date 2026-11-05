#!/usr/bin/python3
"""Runs ON rank 0's host (sampled_runs.py copies and starts it): decode rates of the production sampling (Claude
CLI requests omit temperature: T 1.0, top_p 0.95, top_k off) at fixed seeds, so outputs are byte-identical from
run to run and from arm to arm (a second exactness guard next to harness.py's greedy sha256s), and timing repeats
to ~0.3 % in a warm state. Prints one JSON object: per case (prompt|seed) input tokens, output tokens, TTFT, decode
tok/s and the output's sha256 (16 hex). The API key is read from the release's frontend-config.json, never printed.

  sampled_probe.py PROMPTS.json SEED[,SEED..] [MAX_TOKENS]"""
import hashlib, http.client, json, os, pathlib, sys, time, uuid

RELEASE = pathlib.Path(os.environ["MIRAGE_TP4_RELEASE"])
HOST_, _, PORT = os.environ["MIRAGE_TP4_SERVER_ADDR"].rpartition(":")
cfg = json.loads((RELEASE / "frontend-config.json").read_text())
ref = cfg["environment"]["MIRAGE_API_KEY"]
KEY = pathlib.Path(ref["from_file"]).read_text().strip() if isinstance(ref, dict) else ref
HDR = {"content-type": "application/json", "x-api-key": KEY, "anthropic-version": "2023-06-01"}


def stream(body: dict) -> dict:
    c = http.client.HTTPConnection(HOST_, int(PORT), timeout=900)
    t0 = time.monotonic()
    c.request("POST", "/v1/messages", json.dumps(body), {**HDR, "x-claude-code-session-id": str(uuid.uuid4())})
    r = c.getresponse()
    if r.status != 200:
        raise RuntimeError("HTTP %d: %r" % (r.status, r.read()[:200]))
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
    return {"in": usage.get("input_tokens"), "out": out, "ttft_s": round(stamps[0] - t0, 3) if stamps else None,
            "decode_tok_s": round((out - 1) / (stamps[-1] - stamps[0]), 2) if len(stamps) > 1 else 0,
            "sha": hashlib.sha256("".join(text).encode()).hexdigest()[:16]}


def main() -> None:
    prompts = json.loads(pathlib.Path(sys.argv[1]).read_text())
    seeds = [int(s) for s in sys.argv[2].split(",")]
    max_tokens = int(sys.argv[3]) if len(sys.argv) > 3 else 384
    res = {}
    for name, prompt in prompts.items():
        for seed in seeds:
            res["%s|%d" % (name, seed)] = stream(dict(model="deepseek-v4.1-flash", max_tokens=max_tokens,
                                                      temperature=1.0, top_p=0.95, seed=seed, stream=True,
                                                      messages=[dict(role="user", content=prompt)]))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
