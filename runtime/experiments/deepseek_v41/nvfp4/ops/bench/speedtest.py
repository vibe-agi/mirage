"""Speed test of the deployed service with the reports' workloads; timings from the frontend log."""
import concurrent.futures, json, os, pathlib, re, time, urllib.request
B = pathlib.Path('/home/mirage/mirage-nvfp4-20261008')
cur = json.loads((B / 'first-model-smoke-current.json').read_text())
LOG = B / 'first-model-perf-owners-v3' / cur['generation_id'] / 'frontend.log'
H = {'x-api-key': (B / 'qualification-inputs-v1/api-token').read_text().strip(),
     'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'}
FIX = json.loads((B / 'perf-mixed-fixture.json').read_text())
PROMPTS = ["Write a detailed explanation of how a hash table handles collisions, at least 200 words.",
           "Explain how a B+ tree supports range queries and why databases use it, at least 200 words.",
           "Describe how an event loop schedules callbacks in a single-threaded runtime, at least 200 words.",
           "Explain how TCP congestion control reacts to packet loss, at least 200 words."]
def body(prompt, n=128):
    return {"model": "deepseek-v4.1-flash", "max_tokens": n, "temperature": 0, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": prompt}]}
def call(b):
    t = time.perf_counter()
    req = urllib.request.Request('http://127.0.0.1:18971/v1/messages', data=json.dumps(b).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=900) as r: resp = json.load(r)
    return resp['id'], time.perf_counter() - t, resp['usage']['output_tokens']
def line(mid):
    for l in reversed(LOG.read_text().splitlines()):
        if mid in l and ' anthropic ' in l:
            return {k: v for k, v in re.findall(r'(\w+)=(\S+)', l) if k in ('prompt', 'cached', 'prefill_ms', 'generated', 'decode_tok_s', 'total_ms')}
for i in range(int(os.environ.get('DECODE_RUNS','3'))):
    mid, s, n = call(body(PROMPTS[0]))
    print(json.dumps({'case': f'decode22-{i}', 'client_s': round(s, 3), **line(mid)}), flush=True)
for i in range(int(os.environ.get('PREFILL_RUNS','2'))):
    b = dict(FIX['prefill']); m = dict(b['messages'][0])
    m['content'] = f"Session nonce {os.urandom(8).hex()}. " + m['content']; b.update(messages=[m])
    mid, s, n = call(b)
    l = line(mid); tps = int(l['prompt']) / (float(l['prefill_ms']) / 1000)
    print(json.dumps({'case': f'prefill16k-{i}', 'client_s': round(s, 3), 'prefill_tok_s': round(tps), **l}), flush=True)
for i in range(int(os.environ.get('LONG_RUNS','2'))):
    b = dict(FIX['prefill']); m = dict(b['messages'][0])
    m['content'] = f"Session nonce {os.urandom(8).hex()}. " + m['content'] + "\n\nNow explain, in at least 300 words, how the deploy guard decides that a generation stopped."
    b.update(messages=[m], max_tokens=128)
    mid, s, n = call(b)
    l = line(mid)
    print(json.dumps({'case': f'long16k-decode128-{i}', 'client_s': round(s, 3), 'prefill_tok_s': round(int(l['prompt']) / (float(l['prefill_ms']) / 1000)), **l}), flush=True)
for i in range(int(os.environ.get('CONCURRENT_RUNS','2'))):
    t = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(4) as p: rs = list(p.map(lambda q: call(body(q)), PROMPTS))
    wall = time.perf_counter() - t; tot = sum(r[2] for r in rs)
    print(json.dumps({'case': f'concurrent4-{i}', 'wall_s': round(wall, 3), 'tokens': tot, 'aggregate_tok_s': round(tot / wall, 2)}), flush=True)
