"""Replay the same synthetic requests against two launches of one recipe.

Run once per launch. Compare only after checking the actual engine settings
in the startup log. No model switch, user prompt or tool execution here.
"""
from __future__ import annotations

import argparse
import ast
import http.client
import json
import math
import sys
from pathlib import Path
from urllib.parse import urlsplit


def cases():
    rows = [f"{i:04d} unit {25000+i} section {i%7}" for i in range(420)]
    table = "\n".join(rows)
    yield "arithmetic", "Give just the digits of the integer 123 times 456.", "56088"
    yield "retrieval", table + "\nGive only the unit number at row 0237.", "25237"
    yield "copy", table + "\nCopy the final 8 lines exactly in order, without fences.", "\n".join(rows[-8:])
    yield "tool", "Call read_row for row 804. Do not write a plain text answer.", {"row": 804}
    yield "trace", ("What does this Python code print? Only the digits.\n"
                    "a, b = 0, 1\nfor _ in range(10):\n    a, b = b, a + b\nprint(a)"), "55"
    yield "code", "Write a Python function fib(n) using iteration. Return just code.", None


def canonical_call(msg):
    calls = msg.get("tool_calls") or []
    result = []
    for call in calls:
        fn = call["function"]
        args = fn["arguments"]
        result.append([fn["name"], json.loads(args) if isinstance(args, str) else args])
    return result


def matches_code_structure(text):
    # Check structure without running model output.
    code = text.strip()
    if code.startswith("```") and code.endswith("```"):
        code = "\n".join(code.splitlines()[1:-1])
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    return any(isinstance(f, ast.FunctionDef) and f.name == "fib" and
               any(isinstance(n, (ast.For, ast.While)) for n in ast.walk(f)) and
               any(isinstance(n, ast.Return) for n in ast.walk(f)) for f in tree.body)


def check_output(expected, text, calls, finish):
    if isinstance(expected, dict):
        return (finish == "tool_calls" and not text.strip() and calls == [["read_row", expected]]
                and type(calls[0][1]["row"]) is int)
    if finish != "stop" or calls or not text.strip():
        return False
    return matches_code_structure(text) if expected is None else text.strip() == expected


def task_summary(rows):
    checked = [r["task_ok"] for r in rows if r["task_ok"] is not None]
    return dict(passed=sum(checked), checked=len(checked),
                unverified=[r["name"] for r in rows if r["task_ok"] is None])


def record(post, model, family, *, draft=None, cached=False):
    dgpp = family in ("deepseek", "ergo")
    if draft is not None and family != "kimi":
        raise ValueError("per-request speculative control is supported for Kimi only")
    if cached and not dgpp:
        raise ValueError("prefix_cache is a dgpp control")
    rows = []
    for name, prompt, expected in cases():
        req = dict(model=model, messages=[{"role": "user", "content": prompt}],
                   temperature=0, max_tokens=256, stream=False,
                   chat_template_kwargs={"enable_thinking": False})
        if dgpp:
            req.update(prefix_cache=cached, seed=42)
            if name != "tool":
                req.update(logprobs=True, top_logprobs=3)
        if draft is not None:
            req["speculative"] = draft
        if name == "tool":
            req["tools"] = [{"type": "function", "function": {
                "name": "read_row", "description": "Read a row by ID.",
                "parameters": {"type": "object", "properties": {"row": {"type": "integer"}},
                               "required": ["row"], "additionalProperties": False}}}]
            req["tool_choice"] = {"type": "function", "function": {"name": "read_row"}}
        response = post(req)
        choice = response["choices"][0]
        msg, usage = choice["message"], response["usage"]
        text, calls = msg.get("content") or "", canonical_call(msg)
        finish = choice.get("finish_reason")
        tokens = (choice.get("logprobs") or {}).get("content") or []
        hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        ok = check_output(expected, text, calls, finish)
        ok &= usage["completion_tokens"] > 0 and usage["prompt_tokens"] > 0
        if dgpp:
            ok &= type(hit) is int and 0 <= hit <= usage["prompt_tokens"]
            ok &= hit == 0 if not cached else (name not in ("retrieval", "copy") or bool(hit))
        if req.get("logprobs"):
            ok &= bool(tokens) and all(math.isfinite(t["logprob"]) for t in tokens)
            ok &= b"".join(bytes(t["bytes"]) for t in tokens) == text.encode()
        rows.append(dict(name=name, passed=ok, text=text, calls=calls, finish=finish,
                         check="structure" if expected is None else "answer",
                         task_ok=None if expected is None else ok,
                         answer_key=expected, prompt=prompt,
                         prompt_tokens=usage["prompt_tokens"], cached_tokens=hit,
                         generated_tokens=usage["completion_tokens"],
                         pieces=[t["bytes"] for t in tokens], logprobs=[t["logprob"] for t in tokens]))
    return dict(model=model, family=family, draft=draft, cached=cached, rows=rows, tasks=task_summary(rows))


SAMPLE_PREFIXES = ("One two three", "The first item is", "Hmm. Hmm. Hmm.", "结果是")
SAMPLE_SEEDS = (7, 41, 137, 991)


def check_sampled_scores(tokens, scores):
    if (not scores or len(scores) != len(tokens)
            or not all(isinstance(s, dict) and len(s) == 5 and
                       all(type(v) in (int, float) and math.isfinite(v) for v in s.values())
                       for s in scores)):
        raise ValueError("missing or invalid top-5 logprobs")


def sampled_prefixes(post, model):
    """Compare conditional scores only while the actual prefixes match."""
    result = []
    for prefix in SAMPLE_PREFIXES:
        for seed in SAMPLE_SEEDS:
            doc = post(dict(model=model, prompt=prefix, max_tokens=4, temperature=0.9,
                            top_p=1.0, logprobs=5, seed=seed, prefix_cache=False))
            choice = doc["choices"][0]
            lp = choice["logprobs"]
            scores, tokens = lp["top_logprobs"], lp["tokens"]
            # A first-token stop is hidden by the completions API. Keep the
            # other observations, but never count the missing scores as a match.
            if (tokens == scores == [] and choice.get("text") == "" and choice.get("finish_reason") == "stop"
                    and doc.get("usage", {}).get("completion_tokens") == 1):
                result.append(dict(prefix=prefix, seed=seed, tokens=[], scores=[], finish="stop"))
                continue
            check_sampled_scores(tokens, scores)
            result.append(dict(prefix=prefix, seed=seed, tokens=tokens, scores=scores))
    return result


def compare(a, b):
    names = [name for name, _, _ in cases()]
    for report in (a, b):
        if [r["name"] for r in report["rows"]] != names:
            raise ValueError("missing or reordered cases")
    if (a["family"], a["model"]) != (b["family"], b["model"]):
        raise ValueError("compare two launches of the same model and family")
    results = []
    for left, right, (_, prompt, expected) in zip(a["rows"], b["rows"], cases()):
        differences = [k for k in ("prompt", "answer_key", "prompt_tokens", "generated_tokens", "text", "calls", "finish", "pieces")
                       if left[k] != right[k]]
        lp, rp = left["logprobs"], right["logprobs"]
        if a["family"] in ("ergo", "deepseek") and left["name"] != "tool":
            if not lp or not rp or any(len(r["pieces"]) != len(r["logprobs"]) for r in (left, right)):
                differences.append("missing_logprobs")
        if lp != rp or not all(math.isfinite(v) for v in lp + rp):
            differences.append("logprobs")
        first = next((i for i, (x, y) in enumerate(zip(left["pieces"], right["pieces"])) if x != y), None)
        if first is None and len(left["pieces"]) != len(right["pieces"]):
            first = min(len(left["pieces"]), len(right["pieces"]))
        # Recheck the actual responses, including reports that predate the scope fields.
        ok = all(r["passed"] is True and r["prompt"] == prompt and r["answer_key"] == expected
                 and check_output(expected, r["text"], r["calls"], r["finish"]) for r in (left, right))
        results.append(dict(name=left["name"], check="structure" if expected is None else "answer",
                            check_passed=ok, task_ok=None if expected is None else ok,
                            differences=differences, first_piece_difference=first))
    passed = all(r["check_passed"] and not r["differences"] for r in results)
    report = {"passed": passed, "cases": results, "tasks": task_summary(results),
              "scope": "public_token_bytes_and_scores" if a["family"] in ("deepseek", "ergo") else "response_only"}
    if "sampled" in a or "sampled" in b:
        left, right = a.get("sampled", []), b.get("sampled", [])
        inputs = [(p, s) for p in SAMPLE_PREFIXES for s in SAMPLE_SEEDS]
        unscored = []
        for arm in (left, right):
            if [(row["prefix"], row["seed"]) for row in arm] != inputs:
                raise ValueError("missing or unpaired sampled inputs")
            for row in arm:
                if row.get("finish") == "stop" and row["tokens"] == row["scores"] == []:
                    continue
                check_sampled_scores(row["tokens"], row["scores"])
        positions = changed = 0
        prefixes, differing = set(), set()
        for x, y in zip(left, right):
            if not x["scores"] or not y["scores"]:
                unscored.append(dict(prefix=x["prefix"], seed=x["seed"]))
                continue
            for i, (p, q) in enumerate(zip(x["scores"], y["scores"])):
                # A seed changes the draw, not the input to the next-token distribution.
                key = (x["prefix"], tuple(x["tokens"][:i]))
                prefixes.add(key)
                positions += 1
                if p != q:
                    differing.add(key)
                    changed += 1
                if x["tokens"][i] != y["tokens"][i]:
                    break
        report.update(sampled_positions=positions, distinct_prefixes=len(prefixes),
                      changed_top5=changed, changed_prefixes=len(differing), unscored=unscored)
        report["passed"] &= changed == 0 and not unscored
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="op", required=True)
    cap = sub.add_parser("record")
    cap.add_argument("--base", required=True, help="HTTP server root, without /v1")
    cap.add_argument("--model", required=True)
    cap.add_argument("--family", choices=["deepseek", "ergo", "glm", "kimi"], required=True)
    cap.add_argument("--key-file", type=Path)
    cap.add_argument("--draft", choices=["on", "off"])
    cap.add_argument("--cached", action="store_true")
    cap.add_argument("--sample", action="store_true", help="also observe dgpp sampled prefix logprobs")
    diff = sub.add_parser("compare")
    diff.add_argument("reports", nargs=2, type=Path)
    args = ap.parse_args()
    if args.op == "compare":
        result = compare(*(json.loads(p.read_text()) for p in args.reports))
        print(json.dumps(result, indent=2))
        return 0 if result["passed"] else 1
    url = urlsplit(args.base)
    if url.scheme not in ("http", "https") or not url.hostname or url.path.strip("/"):
        ap.error("expected a server root")
    headers = {"Content-Type": "application/json"}
    if args.key_file:
        headers["Authorization"] = "Bearer " + args.key_file.read_text().strip()

    def post(req, path="/v1/chat/completions"):
        cls = http.client.HTTPSConnection if url.scheme == "https" else http.client.HTTPConnection
        conn = cls(url.hostname, url.port, timeout=300)
        try:
            conn.request("POST", path, json.dumps(req), headers)
            res = conn.getresponse()
            payload = json.load(res)
            if res.status != 200:
                raise RuntimeError(f"HTTP {res.status} {payload.get('error')}")
            return payload
        finally:
            conn.close()

    result = record(post, args.model, args.family, draft=None if args.draft is None else args.draft == "on",
                    cached=args.cached)
    if args.sample:
        if args.family not in ("deepseek", "ergo"):
            ap.error("--sample requires a dgpp engine")
        result["sampled"] = sampled_prefixes(lambda req: post(req, "/v1/completions"), args.model)
    print(json.dumps(result, allow_nan=False))
    passed = all(r["passed"] for r in result["rows"]) and all(r["scores"] for r in result.get("sampled", []))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
