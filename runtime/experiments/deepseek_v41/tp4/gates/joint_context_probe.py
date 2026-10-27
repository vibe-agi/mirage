"""Long-context concurrency identity ON rank 0's host: the context_decode_probe 16K and 50K prompts, first each alone, then both
concurrently (joint verify with the indexer active); greedy 256-token digests must match."""
import sys, json, time, uuid, hashlib, threading, http.client
import ar_probe as p

def prompt(lines, tag):
    return (f"Project {tag}.\n\n" + "\n".join(f"def f_{tag}_{i}(x):\n    return (x * {i}) % 97\n" for i in range(lines)) +
            "\n\nWrite a careful review of this module: list problems and propose a refactoring with code.")

def run(text):
    body = dict(model="deepseek-v4.1-flash", max_tokens=256, temperature=0, stream=True, messages=[dict(role="user", content=text)])
    c = http.client.HTTPConnection(p.HOST, p.PORT, timeout=1800)
    c.request("POST", "/v1/messages", json.dumps(body), {**p.HDR, "X-Session-Id": str(uuid.uuid4())})
    r = c.getresponse(); stamps = []; parts = []
    for line in r:
        if not line.startswith(b"data:"): continue
        try: ev = json.loads(line[5:])
        except Exception: continue
        if ev.get("type") == "content_block_delta":
            stamps.append(time.time()); d = ev["delta"]; parts.append(d.get("text", "") + "\x1f" + d.get("thinking", ""))
    c.close()
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16], round((len(stamps) - 1) / (stamps[-1] - stamps[0]), 2)

cases = {"16k": prompt(820, "ctx16k"), "50k": prompt(2600, "ctx50k")}
alone = {k: run(v) for k, v in cases.items()}
together = {}
def w(k): together[k] = run(cases[k])
ts = [threading.Thread(target=w, args=(k,)) for k in cases]
for t in ts: t.start()
for t in ts: t.join()
print(json.dumps({"alone": alone, "concurrent": together, "identical": all(alone[k][0] == together[k][0] for k in cases)}))
