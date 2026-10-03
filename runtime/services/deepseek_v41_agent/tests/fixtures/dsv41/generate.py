#!/usr/bin/env python3
"""Fill the expected outputs of the DeepSeek-V4.1 encoding fixtures with the official encoding.py.

usage: generate.py ENCODING_PY FIXTURE_JSON [--out OUT_JSON]

ENCODING_PY is the pinned `encoding/encoding.py` of deepseek-ai/DeepSeek-V4.1-Flash revision
dba1be0a40aa45a94ad051997016db3960a90277 (SHA-256 checked). FIXTURE_JSON holds
{"cases": [...], "completions": [...]}:

- a case is {"name", "thinking_mode": "thinking"|"chat", "reasoning_effort": null|"low"|"high"|"max"|int,
  ["drop_thinking": bool], "messages": [...official OpenAI-format messages...]}; the generator sets
  "expected" to encode_messages(...) or "expected_error" to the exception it raises;
- a completion is {"name", "thinking_mode", "text"} (model output up to and including EOS); the generator
  sets "expected" to parse_message_from_completion_text(text, thinking_mode) or "expected_error".

The Rust tests (tests/dsv41_fixtures.rs) render the same messages with src/dsv41.rs and parse the same
completions with the service's stream processor, and must match byte for byte. The generator never
changes "messages" or "text", so the file stays a faithful record of what the official code produced.
"""
import argparse
import hashlib
import importlib.util
import json
import sys

PINNED_SHA256 = "502bdaec8a3fd88ebc24c4721a7038fbe42f2063c664638127056107920035c1"
SOURCE = "hf://deepseek-ai/DeepSeek-V4.1-Flash@dba1be0a40aa45a94ad051997016db3960a90277/encoding/encoding.py"


def load_encoding(path):
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    if digest != PINNED_SHA256:
        sys.exit("encoding.py SHA-256 %s differs from the pinned %s" % (digest, PINNED_SHA256))
    spec = importlib.util.spec_from_file_location("dsv41_encoding", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def error_text(exc):
    return "%s: %s" % (type(exc).__name__, exc)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("encoding_py")
    ap.add_argument("fixture")
    ap.add_argument("--out")
    a = ap.parse_args()
    enc = load_encoding(a.encoding_py)
    with open(a.fixture, encoding="utf-8") as f:
        data = json.load(f)
    for case in data.get("cases", []):
        case.pop("expected", None)
        case.pop("expected_error", None)
        try:
            case["expected"] = enc.encode_messages(
                case["messages"], thinking_mode=case["thinking_mode"],
                drop_thinking=case.get("drop_thinking", True), reasoning_effort=case.get("reasoning_effort"))
        except Exception as exc:  # noqa: BLE001 - the fixture records what encoding.py raises
            case["expected_error"] = error_text(exc)
    for completion in data.get("completions", []):
        completion.pop("expected", None)
        completion.pop("expected_error", None)
        try:
            completion["expected"] = enc.parse_message_from_completion_text(
                completion["text"], completion["thinking_mode"])
        except Exception as exc:  # noqa: BLE001
            completion["expected_error"] = error_text(exc)
    data["encoding"] = {"source": SOURCE, "sha256": PINNED_SHA256, "python": sys.version.split()[0]}
    with open(a.out or a.fixture, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
        f.write("\n")
    rendered = sum(1 for c in data.get("cases", []) if "expected" in c)
    parsed = sum(1 for c in data.get("completions", []) if "expected" in c)
    print("rendered %d/%d cases, parsed %d/%d completions (encoding.py %s, Python %s)" % (
        rendered, len(data.get("cases", [])), parsed, len(data.get("completions", [])), PINNED_SHA256[:8],
        data["encoding"]["python"]))


if __name__ == "__main__":
    main()
