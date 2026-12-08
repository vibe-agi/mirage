#!/usr/bin/env python3
"""Unit tests for hf_parallel_fetch.py HTTP 429 Retry-After backoff, global cooldown,
and single-flight signed-CDN redirect refresh.
"""
from __future__ import annotations

import hashlib
import io
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hf_parallel_fetch as hpf


class FakeResp:
    def __init__(self, body: bytes, final_url: str, headers=None, status: int = 206):
        self._buf = io.BytesIO(body)
        self._url = final_url
        self.headers = headers or {}
        self.status = status

    def geturl(self):
        return self._url

    def read(self, n: int = -1):
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class TestHfParallelFetch(unittest.TestCase):
    def test_redirect_retries_on_429_with_retry_after_and_cooldown(self):
        clock = [1000.0]
        slept = []

        def fake_monotonic():
            return clock[0]

        def fake_sleep(s: float):
            slept.append(s)
            clock[0] += s

        calls = {"n": 0}

        def fake_urlopen(req, timeout=60):
            calls["n"] += 1
            if calls["n"] <= 2:
                raise urllib.error.HTTPError(
                    req.full_url, 429, "Too Many Requests", {"Retry-After": "12"}, None
                )
            return FakeResp(b"x", "https://cdn.example/blob1", {"Content-Range": "bytes 0-0/2048"}, 206)

        with mock.patch.object(hpf.urllib.request, "urlopen", side_effect=fake_urlopen), \
             mock.patch.object(hpf.time, "sleep", side_effect=fake_sleep), \
             mock.patch.object(hpf.time, "monotonic", side_effect=fake_monotonic):
            cd = hpf.RateLimitCooldown()
            url, total = hpf.resolve_redirect_url("https://hf-mirror.com/r/resolve/main/f", {}, cooldown=cd)

        self.assertEqual(url, "https://cdn.example/blob1")
        self.assertEqual(total, 2048)
        self.assertEqual(calls["n"], 3)
        self.assertEqual(len(slept), 2)
        self.assertGreaterEqual(slept[0], 15.0)
        self.assertGreaterEqual(slept[1], 30.0)

    def test_large_file_single_flight_refresh_on_403_and_sha_verify(self):
        payload = bytes(range(256)) * 64  # 16 KiB across 4 chunks of 4 KiB
        sha = hashlib.sha256(payload).hexdigest()
        clock = [2000.0]

        def fake_monotonic():
            return clock[0]

        def fake_sleep(s: float):
            clock[0] += s

        redirect_calls = {"n": 0}
        chunk_calls = {"n": 0}

        def fake_urlopen(req, timeout=60):
            rng = req.get_header("Range")
            if rng == "bytes=0-0":
                redirect_calls["n"] += 1
                return FakeResp(
                    b"x",
                    f"https://cdn.example/v{redirect_calls['n']}",
                    {"Content-Range": f"bytes 0-0/{len(payload)}"},
                    206,
                )
            chunk_calls["n"] += 1
            if req.full_url.endswith("/v1") and chunk_calls["n"] == 1:
                raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
            s, e = [int(x) for x in rng.split("=")[1].split("-")]
            return FakeResp(payload[s : e + 1], req.full_url, {}, 206)

        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "layer-025.safetensors"
            with mock.patch.object(hpf.urllib.request, "urlopen", side_effect=fake_urlopen), \
                 mock.patch.object(hpf.time, "sleep", side_effect=fake_sleep), \
                 mock.patch.object(hpf.time, "monotonic", side_effect=fake_monotonic):
                hpf.download_large_file(
                    "https://hf-mirror.com/r/resolve/main/layer-025.safetensors",
                    dst,
                    len(payload),
                    sha,
                    {},
                    workers=4,
                    progress_cb=lambda *a: None,
                    chunk_size=4096,
                )
            self.assertEqual(dst.read_bytes(), payload)
            self.assertEqual(redirect_calls["n"], 2)


if __name__ == "__main__":
    unittest.main()
