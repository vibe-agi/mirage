"""Exercise the real dual-owner backend with a 496-token C16 Prompt twice."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time


BLOCK = (671, 4787, 13769, 46012, 54994, 1060, 270, 41638,
         6397, 16, 56518, 705, 109029, 6319, 16846, 16)


def read_event(process: subprocess.Popen[str]) -> dict:
    line = process.stdout.readline()
    if not line:
        raise RuntimeError(f"backend closed its stream, exit={process.poll()}")
    return json.loads(line)


def run(backend: Path, activation: Path, reference: Path) -> dict:
    prompt = BLOCK * 31
    raw = (reference / "position-495" / "greedy_all_i64.bin").read_bytes()
    if len(raw) != 16 * 8:
        raise ValueError("official final C16 greedy trace differs")
    expected = struct.unpack_from("<q", raw, len(raw) - 8)[0]
    if expected == 0:
        raise ValueError("fixture EOS collides with expected completion")
    with backend.open("rb") as stream:
        binary_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    process = subprocess.Popen(
        [str(backend), str(activation), "--serve-stdio"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
    )
    try:
        ready = read_event(process)
        if (ready.get("schema_version") != 1 or
                ready.get("event") != "backend_ready" or
                ready.get("model") != "deepseek-ai/DeepSeek-V4.1-Flash" or
                ready.get("vocab_size") != 129280 or
                ready.get("max_positions") != 512):
            raise AssertionError(f"backend readiness differs: {ready}")
        samples = []
        for replay in range(2):
            request_id = f"long-prefill-{replay}"
            request = {"schema_version": 1, "request_id": request_id,
                       "prompt_ids": prompt, "eos_ids": [0], "max_new_tokens": 1}
            started = time.monotonic()
            process.stdin.write(json.dumps(request, separators=(",", ":")) + "\n")
            process.stdin.flush()
            events = []
            while True:
                event = read_event(process)
                if event.get("request_id") != request_id:
                    raise AssertionError("backend request identity differs")
                events.append(event)
                if event.get("event") in ("done", "error"):
                    break
            if ([event.get("event") for event in events] != ["token", "done"] or
                    events[0].get("token_id") != expected or
                    any(events[1].get(key) != value for key, value in {
                        "stop_reason": "max_new_tokens", "prompt_tokens": 496,
                        "completion_tokens": 1, "forward_steps": 31}.items())):
                raise AssertionError(f"long C16 service result differs: {events}")
            samples.append({"replay": replay, "seconds": time.monotonic() - started,
                            "token_id": expected, "forward_steps": 31})
        process.stdin.close()
        if process.wait(timeout=600) != 0:
            raise RuntimeError(f"backend exit differs: {process.returncode}")
        with backend.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != binary_sha:
                raise AssertionError("backend binary changed during the gate")
        return {"kind": "deepseek-v41-dual-owner-long-prefill-stdio",
                "backend_sha256": binary_sha,
                "reference_last_greedy_sha256": hashlib.sha256(raw).hexdigest(),
                "samples": samples}
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", type=Path)
    parser.add_argument("activation", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.backend, args.activation, args.reference), sort_keys=True))
