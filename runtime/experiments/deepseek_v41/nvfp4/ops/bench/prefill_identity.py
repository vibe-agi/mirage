"""prefill_identity.py OUT: greedy outputs of fixed long prompts (fresh 16K prefills) and a short one."""
import json, pathlib, sys, urllib.request
B = pathlib.Path('/home/mirage/mirage-nvfp4-20261008')
H = {'x-api-key': (B / 'qualification-inputs-v1/api-token').read_text().strip(),
     'Content-Type': 'application/json', 'anthropic-version': '2023-06-01'}
FIX = json.loads((B / 'perf-mixed-fixture.json').read_text())
def ask(content, n=128):
    body = {"model": "deepseek-v4.1-flash", "max_tokens": n, "temperature": 0, "thinking": {"type": "disabled"},
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request('http://127.0.0.1:18971/v1/messages', data=json.dumps(body).encode(), headers=H)
    with urllib.request.urlopen(req, timeout=900) as r:
        resp = json.load(r)
    return {'text': ''.join(part.get('text', '') for part in resp['content']), 'usage': resp.get('usage')}
base = FIX['prefill']['messages'][0]['content']
results = {}
for nonce in ('identity-a-7f43', 'identity-b-91c2'):
    results[nonce] = ask(f"Session nonce {nonce}. " + base +
                         "\n\nNow explain, in at least 300 words, how the deploy guard decides that a generation stopped.")
results['short'] = ask("Explain how a B+ tree supports range queries and why databases use it, at least 200 words.")
pathlib.Path(sys.argv[1]).write_text(json.dumps(results, indent=1, sort_keys=True))
print({k: (v['usage'], len(v['text'])) for k, v in results.items()})
