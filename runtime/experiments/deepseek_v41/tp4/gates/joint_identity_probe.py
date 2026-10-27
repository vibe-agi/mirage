"""Concurrency identity + throughput ON rank 0's host: 3 prompts greedy (and one seeded sampled) alone, then concurrently;
outputs must be byte-identical; prints per-session tok/s. Key handling via ar_probe (never printed)."""
import sys, json, time, uuid, threading, hashlib, http.client
import ar_probe as p

def run(prompt, sampling):
    body = dict(model="deepseek-v4.1-flash", max_tokens=200, stream=True, messages=[dict(role="user", content=prompt)], **sampling)
    c = http.client.HTTPConnection(p.HOST, p.PORT, timeout=1800)
    t0 = time.time(); c.request("POST", "/v1/messages", json.dumps(body), {**p.HDR, "X-Session-Id": str(uuid.uuid4())})
    r = c.getresponse(); text = []; stamps = []
    for line in r:
        if not line.startswith(b"data:"): continue
        try: ev = json.loads(line[5:])
        except Exception: continue
        if ev.get("type") == "content_block_delta":
            stamps.append(time.time()); d = ev["delta"]; text.append(d.get("text", "") + "\x1f" + d.get("thinking", ""))
    c.close()
    rate = (len(stamps) - 1) / (stamps[-1] - stamps[0]) if len(stamps) > 2 else 0
    return hashlib.sha256("".join(text).encode()).hexdigest()[:16], len(stamps), round(rate, 1)

cases = [("code", p.PROMPTS["code"], dict(temperature=0)), ("bptree", p.PROMPTS["bptree"], dict(temperature=0)),
         ("prose_sampled", p.PROMPTS["prose"], dict(temperature=1.0, top_p=0.95, seed=4242))]
alone = {n: run(pr, s) for n, pr, s in cases}
together = {}
def worker(n, pr, s): together[n] = run(pr, s)
ts = [threading.Thread(target=worker, args=c) for c in cases]
for t in ts: t.start()
for t in ts: t.join()
pair = {}
def worker2(n, pr, s): pair[n] = run(pr, s)
ts = [threading.Thread(target=worker2, args=c) for c in cases[:2]]
for t in ts: t.start()
for t in ts: t.join()
out = {"alone": alone, "three_concurrent": together, "two_concurrent": pair,
       "identical_three": all(alone[n][0] == together[n][0] for n in alone),
       "identical_two": all(alone[n][0] == pair[n][0] for n in pair)}
print(json.dumps(out))
