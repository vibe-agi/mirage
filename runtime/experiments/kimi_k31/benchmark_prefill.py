"""Measure Kimi input handling through an idle Mirage gateway using Anthropic SSE."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
import urllib.request
from pathlib import Path


def fixture():
    lines = "".join(f"v{i} = ({i}+5) % 7\n" for i in range(110))
    text = f"Read the following synthetic Python source lines.\n{lines}What is v0? Just the number."
    return {"messages": [{"role": "user", "content": text}]}


def needle(raw):
    """16,384 tokens with unique records at three depths, including chat formatting."""
    from chat import Prompt
    from tokenizer import Tokenizer

    tok = Tokenizer(raw)
    rng = random.Random(816)
    rows = [(f"warehouse_{i:04}", rng.randrange(1000000, 9999999)) for i in range(2048)]
    indices = [47, 16384 // 28, 16384 // 14]
    wanted = " ".join(str(rows[i][1]) for i in indices)
    start = (
        "Read the following inventory records. Return only the numbers for the three IDs "
        "requested after the records, in the specified order, separated by spaces.\n"
    )
    end = (
        "\nFind "
        + ", ".join(rows[i][0] for i in indices)
        + ". No explanation. Output numbers only."
    )

    def payload(n, extra=""):
        text = start + "".join(f"{k} -> {v}\n" for k, v in rows[:n]) + extra + end
        return {"messages": [{"role": "user", "content": text}], "max_tokens": 30}

    def length(body):
        return len(Prompt(tok, body).ids)

    lo, hi = 1, len(rows)
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if length(payload(mid)) <= 16384:
            lo = mid
        else:
            hi = mid
    if lo > max(indices):
        for size in range(64):
            extra = "".join(" " + str((j * 7) % 10) for j in range(size // 2)) + (
                ":" if size % 2 else ""
            )
            body = payload(lo, extra)
            if length(body) == 16384:
                return body, wanted
        for size in range(64):
            body = payload(lo, " note" * size)
            if length(body) == 16384:
                return body, wanted
    raise RuntimeError("unexpected tokenizer for the 16K test")


def measure(url, key, request, *, cold_size=None):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }

    def metrics():
        req = urllib.request.Request(url + "/metrics", headers=headers)
        with opener.open(req, timeout=15) as r:
            return {
                line.split()[0].split("{")[0]: float(line.split()[1])
                for line in r.read().decode().splitlines()
                if line.startswith("mirage_")
            }

    before = metrics()
    if before.get("mirage_num_running_reqs") or before.get("mirage_num_queue_reqs"):
        raise RuntimeError("use an idle gateway for this comparison")
    payload = {
        **request,
        "model": os.environ.get("KIMI_MODEL", "kimi-k3.1-pro"),
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(
        url + "/v1/messages?beta=true",
        headers=headers,
        data=json.dumps(payload, ensure_ascii=False, allow_nan=False).encode(),
    )
    first = None
    parts = []
    ended = False
    start = time.monotonic()
    with opener.open(req, timeout=1850) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            ev = json.loads(line[6:])
            if ev["type"] == "error":
                raise RuntimeError(ev["error"])
            if ev["type"] == "message_stop":
                ended = True
            text = ev.get("delta", {}).get("text")
            if text:
                if first is None:
                    first = time.monotonic()
                parts.append(text)
    end = time.monotonic()
    if first is None or not ended:
        raise RuntimeError("expected a completed text response")
    after = metrics()

    def delta(key):
        return after.get("mirage_" + key, 0) - before.get("mirage_" + key, 0)

    if delta("num_requests_total") != 1:
        raise RuntimeError("metrics include other requests or the model was restarted")
    count, cached = map(
        int, [delta("prompt_tokens_total"), delta("cached_tokens_total")]
    )
    if cold_size and (
        "mirage_cached_tokens_total" not in before
        or "mirage_cached_tokens_total" not in after
        or cached
        or delta("k31_prefix_disk_tokens_total")
        or count != cold_size
    ):
        raise RuntimeError(
            f"invalid cold measurement: expected {cold_size}, got {count}, cached {cached}"
        )
    server = delta("time_to_first_token_seconds_sum")
    print(
        json.dumps(
            {
                "input": count,
                "cached": cached,
                "disk_cached": int(delta("k31_prefix_disk_tokens_total")),
                "computed": count - cached,
                "output": int(delta("generation_tokens_total")),
                "ttft_s": round(first - start, 3),
                "server_ttft_s": round(server, 3),
                "cold_client_tps": round(count / (first - start), 2)
                if not cached
                else None,
                "total_s": round(end - start, 3),
                "effective_prefill_tps": round((count - cached) / server, 2)
                if server and count - cached > 1
                else None,
                "answer": "".join(parts),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return "".join(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", required=True, help="Gateway origin without /v1")
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument(
        "--request",
        type=Path,
        help="Local Anthropic request JSON. No tools are executed.",
    )
    ap.add_argument("--follow-up", default="And v1? Just the number.")
    ap.add_argument("--max-tokens", type=int, default=12)
    ap.add_argument(
        "--needle",
        type=Path,
        metavar="RAW",
        help="Check a cold 16K retrieval through the gateway",
    )
    args = ap.parse_args()
    if args.needle:
        if args.request:
            ap.error("--needle does not use an external request")
        body, wanted = needle(args.needle)
        answer = measure(
            args.url.rstrip("/"),
            args.key_file.read_text().strip(),
            body,
            cold_size=16384,
        )
        if answer.strip() != wanted:
            raise RuntimeError(f"retrieval mismatch, expected {wanted}")
        print("16K retrieval PASS")
        raise SystemExit(0)
    body = json.loads(args.request.read_text()) if args.request else fixture()
    body["max_tokens"] = args.max_tokens
    origin = args.url.rstrip("/")
    secret = args.key_file.read_text().strip()
    answer = measure(origin, secret, body)
    if measure(origin, secret, body) != answer:
        raise RuntimeError("greedy replay mismatch")
    body["messages"].extend(
        [
            {"role": "assistant", "content": answer},
            {"role": "user", "content": args.follow_up},
        ]
    )
    measure(origin, secret, body)
