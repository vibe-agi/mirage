"""Bounded HTTP control: raw token IDs, greedy, no EOS, no prefix reuse.

Provider/model/TP/KV identity belongs to the separately recorded server launch.
This client does not turn MTP or prefix caching off on behalf of the server.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
import urllib.request


def sample(url: str, tokens: int) -> dict:
    body = {"model": "deepseek-v4-flash", "prompt": [671],
            "max_tokens": tokens, "temperature": 0, "seed": 0,
            "ignore_eos": True, "stream": True, "return_token_ids": True}
    request = urllib.request.Request(
        url.rstrip("/") + "/v1/completions",
        data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    ids, times = [], []
    started = time.perf_counter()
    ended = False
    with urllib.request.urlopen(request, timeout=120) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                ended = True
                break
            chunk = json.loads(data)
            if "error" in chunk:
                raise RuntimeError(chunk["error"])
            for choice in chunk.get("choices", []):
                delta = choice.get("token_ids") or []
                if any(type(value) is not int or value < 0 for value in delta):
                    raise ValueError("server returned invalid token IDs")
                ids.extend(delta)
                times.extend([time.perf_counter()] * len(delta))
    if not ended or len(ids) != tokens:
        raise RuntimeError(f"incomplete stream: done={ended}, tokens={len(ids)}/{tokens}")
    encoded = json.dumps(ids, separators=(",", ":")).encode()
    return {"request": body, "token_ids": ids,
            "token_ids_json_sha256": hashlib.sha256(encoded).hexdigest(),
            "ttft_ms": (times[0] - started) * 1000,
            "steady_tok_s": (len(ids) - 1) / (times[-1] - times[0])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("--tokens", type=int, choices=(16, 256), default=256)
    args = parser.parse_args()
    warmup = sample(args.url, args.tokens)
    print(json.dumps({"warmup": warmup}), flush=True)
    runs = []
    for _ in range(3):
        value = sample(args.url, args.tokens)
        if value["token_ids"] != warmup["token_ids"]:
            raise RuntimeError("greedy sequence changed across identical requests")
        runs.append(value)
        print(json.dumps({"sample": value}), flush=True)
    print(json.dumps({"median_steady_tok_s": statistics.median(
        value["steady_tok_s"] for value in runs), "repeatable": True}), flush=True)


if __name__ == "__main__":
    main()
