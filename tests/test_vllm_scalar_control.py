import importlib.util
import io
import json
from pathlib import Path

import pytest


def test_scalar_control_requires_complete_valid_token_stream(monkeypatch):
    path = (Path(__file__).resolve().parents[1] /
            "runtime/experiments/deepseek_v4/vllm_scalar_control.py")
    spec = importlib.util.spec_from_file_location("v4_control", path)
    control = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(control)

    def serve(chunks, done=True):
        body = b"".join(b"data: " + json.dumps(chunk).encode() + b"\n\n"
                        for chunk in chunks)
        if done:
            body += b"data: [DONE]\n\n"
        monkeypatch.setattr(control.urllib.request, "urlopen",
                            lambda *args, **kwargs: io.BytesIO(body))

    chunks = [{"choices": [{"token_ids": [value]}]} for value in range(16)]
    serve(chunks)
    assert control.sample("http://fixture", 16)["token_ids"] == list(range(16))
    serve(chunks, done=False)
    with pytest.raises(RuntimeError, match="incomplete stream"):
        control.sample("http://fixture", 16)
    serve(chunks[:-1])
    with pytest.raises(RuntimeError, match="tokens=15/16"):
        control.sample("http://fixture", 16)
    serve([{"choices": [{"token_ids": [True]}]}])
    with pytest.raises(ValueError, match="invalid token IDs"):
        control.sample("http://fixture", 16)
    serve([{"error": "fixture failure"}])
    with pytest.raises(RuntimeError, match="fixture failure"):
        control.sample("http://fixture", 16)
