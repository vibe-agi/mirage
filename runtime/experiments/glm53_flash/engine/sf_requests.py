#!/usr/bin/env python3
"""The GPU window of roadmap #6 (the GLM stack without sglang): one fixed request set through a real front + engine,
recorded so two arms -- the old image with the old front (sglang's parsers) and the new image with the new front
(glm_parsers.py), the same engine binary -- can be compared byte for byte (normalised only where the front is random:
id, created, call_* ids, and x-mirage-seed for an unseeded request; none are unseeded here).
  sf_requests.py run --base http://127.0.0.1:18975 --image shapes.png --label L --out X.json [--api-key-file F]
  sf_requests.py compare OLD.json NEW.json      exit 0 IDENTICAL, 1 DIFFER, 2 INCONCLUSIVE (the old arm produced no
                                                reasoning, no tool call or no multi-call: the parsers were not tested)
Requests: greedy text (thinking on / off, streamed, Chinese, code), seeded sampled (T 0.7 top_p 0.95; T 1.0 top_k 20;
streamed), tool calls (two cities -> two calls, a nested-object search, a tool-result turn, thinking off, a named
tool_choice; streamed and not), images (the corpus "shapes", thinking off and on), completions, /v1/models. Stdlib
only (runs with the host's python3); prints digests and counts, not the outputs."""
import argparse
import base64
import hashlib
import http.client
import json
import os
import sys
import time
import urllib.parse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from front_replay import coverage, parse_body  # noqa: E402

M = "red-snow-5.3-flash-fp8"
WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name, e.g. Paris"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}]
SEARCH = [{"type": "function", "function": {
    "name": "web_search", "description": "Search the web and return result titles.",
    "parameters": {"type": "object", "properties": {
        "query": {"type": "string"}, "max_results": {"type": "integer"},
        "filters": {"type": "object", "properties": {"site": {"type": "string"}, "recent": {"type": "boolean"}}}},
        "required": ["query"]}}}]
NOTHINK = {"enable_thinking": False}


def user(text):
    return [{"role": "user", "content": text}]


def requests(image_url):
    r = []

    def chat(name, messages, **kw):
        body = {"model": M, "messages": messages, "temperature": 0, "max_tokens": 256}
        body.update(kw)
        r.append((name, "POST", "/v1/chat/completions", body))
    chat("text-think", user("Explain in two sentences why the sky is blue."), max_tokens=512)
    chat("text-think-stream", user("Explain in two sentences why the sky is blue."), max_tokens=512, stream=True,
         stream_options={"include_usage": True})
    chat("text-nothink", user("List the first ten prime numbers, comma-separated."), chat_template_kwargs=NOTHINK)
    chat("text-zh-stream", user("用一句话介绍长城。"), max_tokens=320, stream=True)
    chat("code-nothink", user("Write a Python function fib(n) that returns the n-th Fibonacci number."),
         chat_template_kwargs=NOTHINK, max_tokens=200)
    chat("sampled-seed", user("Write a four-line poem about a lighthouse."), temperature=0.7, top_p=0.95, seed=1234,
         chat_template_kwargs=NOTHINK, max_tokens=160)
    chat("sampled-seed-stream", user("Write a four-line poem about a lighthouse."), temperature=0.7, top_p=0.95,
         seed=1234, chat_template_kwargs=NOTHINK, max_tokens=160, stream=True)
    chat("sampled-topk", user("Name three colors and a fruit for each."), temperature=1.0, top_k=20, seed=99,
         max_tokens=200)
    two = user("What is the weather in Paris and in Tokyo right now? Call the tool once for each city.")
    chat("tool-two-calls", two, tools=WEATHER, max_tokens=768)
    chat("tool-two-calls-stream", two, tools=WEATHER, max_tokens=768, stream=True)
    nested = user("Search example.com for recent news about GPU prices, at most 5 results.")
    chat("tool-nested", nested, tools=SEARCH, max_tokens=768)
    chat("tool-nested-stream", nested, tools=SEARCH, max_tokens=768, stream=True)
    turn = [{"role": "user", "content": "What is the weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "call_0", "type": "function", "function": {
                "name": "get_weather", "arguments": json.dumps({"city": "Oslo"})}}]},
            {"role": "tool", "tool_call_id": "call_0", "content": json.dumps({"temp_c": 4, "sky": "overcast"})}]
    chat("tool-result-turn", turn, tools=WEATHER, max_tokens=384)
    chat("tool-nothink", user("Weather in Lima, in fahrenheit?"), tools=WEATHER, chat_template_kwargs=NOTHINK)
    chat("tool-named", user("Tell me about Berlin."), tools=WEATHER + SEARCH, max_tokens=512,
         tool_choice={"type": "function", "function": {"name": "get_weather"}})
    img = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}},
                                        {"type": "text", "text": "List every shape in this image together with its "
                                                                 "color."}]}]
    chat("image-nothink", img, chat_template_kwargs=NOTHINK, max_tokens=128)
    chat("image-think-stream", img, max_tokens=512, stream=True)
    for stream in (False, True):
        r.append(("completion" + ("-stream" if stream else ""), "POST", "/v1/completions",
                  {"model": M, "prompt": "The capital of France is", "temperature": 0, "max_tokens": 32,
                   "stream": stream}))
    r.append(("models", "GET", "/v1/models", None))
    return r


def cmd_run(a):
    u = urllib.parse.urlparse(a.base)
    hdrs = {"Content-Type": "application/json"}
    if a.api_key_file:
        hdrs["Authorization"] = "Bearer " + open(a.api_key_file).read().strip()  # never printed
    with open(a.image, "rb") as fh:
        url = "data:image/png;base64," + base64.b64encode(fh.read()).decode()
    results = []
    for name, method, path, body in requests(url):
        t0 = time.time()
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=a.timeout)
        c.request(method, path, json.dumps(body) if body is not None else None, hdrs if body is not None else
                  {k: v for k, v in hdrs.items() if k != "Content-Type"})
        resp = c.getresponse()
        data = resp.read()
        h = {k.lower(): v for k, v in resp.getheaders()}
        c.close()
        rec = {"name": name, "status": resp.status, "content_type": h.get("content-type"),
               "seed": h.get("x-mirage-seed"), "body": parse_body(h, data)}
        rec["digest"] = hashlib.sha256(json.dumps(rec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:16]
        results.append(rec)
        print("%-24s %d %5.1f s %s" % (name, resp.status, time.time() - t0, rec["digest"]), flush=True)
    json.dump({"label": a.label, "base": a.base, "results": results}, open(a.out, "w"), ensure_ascii=False, indent=0)
    print("coverage: %s" % ", ".join("%s %d" % kv for kv in coverage(results).items()))
    return 0


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    ra, rb = A["results"], B["results"]
    diffs = [(x["name"], x["digest"], y["digest"]) for x, y in zip(ra, rb) if x != y]
    if len(ra) != len(rb):
        diffs.append(("count", len(ra), len(rb)))
    for d in diffs:
        print("DIFF %s: %s vs %s" % d)
    cov = coverage(ra)
    print("%s vs %s: %d requests, coverage (old arm) %s" % (A["label"], B["label"], len(ra),
                                                         ", ".join("%s %d" % kv for kv in cov.items())))
    if diffs:
        v, rc = "DIFFER (%d of %d)" % (len(diffs), len(ra)), 1
    elif not (cov["reasoning"] and cov["tool_calls"] and cov["multi_call"]) or cov["errors"]:
        v, rc = "INCONCLUSIVE (identical, but the old arm lacks reasoning / a tool call / a multi-call, or erred)", 2
    else:
        v, rc = "IDENTICAL", 0
    print("sf requests: %s" % v)
    return rc


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--base", required=True)
    p.add_argument("--image", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--api-key-file")
    p.add_argument("--timeout", type=float, default=600)
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
