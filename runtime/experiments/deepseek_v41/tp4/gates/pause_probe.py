"""SSE-pause probe: stream the code prompt greedily; after 40 deltas stop reading for PAUSE seconds, then resume.
The full output digest must equal an unpaused run's (max_tokens 300). Prints both digests and rates."""
import sys, json, time, uuid, hashlib, http.client
import ar_probe as p
PAUSE = float(sys.argv[1]) if len(sys.argv) > 1 else 30.0
def run(pause):
    body = dict(model="deepseek-v4.1-flash", max_tokens=300, temperature=0, stream=True, messages=[dict(role="user", content=p.PROMPTS["code"])])
    c = http.client.HTTPConnection(p.HOST, p.PORT, timeout=1800)
    c.request("POST", "/v1/messages", json.dumps(body), {**p.HDR, "X-Session-Id": str(uuid.uuid4())})
    r = c.getresponse(); parts = []; n = 0; t0 = time.time(); paused = False
    for line in r:
        if not line.startswith(b"data:"): continue
        try: ev = json.loads(line[5:])
        except Exception: continue
        if ev.get("type") == "content_block_delta":
            n += 1; d = ev["delta"]; parts.append(d.get("text", "") + "\x1f" + d.get("thinking", ""))
            if pause and n == 40 and not paused:
                paused = True; time.sleep(pause)
    c.close()
    return hashlib.sha256("".join(parts).encode()).hexdigest()[:16], n, round(time.time() - t0, 1)
a = run(0); b = run(PAUSE)
print(json.dumps({"plain": a, "paused": b, "identical": a[0] == b[0]}))
