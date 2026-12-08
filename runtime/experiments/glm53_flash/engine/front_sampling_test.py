#!/usr/bin/env python3
"""CPU tests of glm_front.py's decoding parameters (no GPU, no sglang): the heavy imports (uvicorn, fastapi,
transformers, the parsers -- glm_parsers.py, which needs pydantic, and sglang's for an older front) are stubbed in
sys.modules, so this runs anywhere with a plain Python 3 (the parsers are tested by parser_parity.py / front_replay.py,
in the image).

  front_sampling_test.py            -> "front sampling: ALL PASS" (exit 0) or the failures (exit 1)

Covers sampling_of (greedy / model defaults, chat vs completions, validation, seeds, top_k forms, unsupported
parameters with and without --strict-sampling), the float32 echo check, and EngineClient against a fake cursor-protocol
engine on loopback: a greedy request carries no "sampling" field (the wire is byte-for-byte what it was), a sampled one
carries exactly the mapped parameters, the done echo round-trips, and an engine without the capability is refused."""
import importlib.util
import json
import os
import socket
import sys
import threading
import types

HERE = os.path.dirname(os.path.abspath(__file__))


def stub_modules():
    def mod(name, **attrs):
        m = types.ModuleType(name)
        for k, v in attrs.items():
            setattr(m, k, v)
        sys.modules[name] = m
        return m

    class Dummy:
        def __init__(self, *a, **k):
            pass

    mod("uvicorn", run=lambda *a, **k: None)
    mod("fastapi", FastAPI=Dummy, HTTPException=type("HTTPException", (Exception,), {}), Request=Dummy)
    mod("fastapi.responses", JSONResponse=Dummy, PlainTextResponse=Dummy, StreamingResponse=Dummy)
    mod("transformers", AutoTokenizer=Dummy)
    for name in ("sglang", "sglang.srt", "sglang.srt.entrypoints", "sglang.srt.entrypoints.openai",
                 "sglang.srt.function_call", "sglang.srt.parser"):
        mod(name)
    mod("sglang.srt.entrypoints.openai.protocol", Tool=Dummy)
    mod("sglang.srt.function_call.function_call_parser", FunctionCallParser=Dummy)
    mod("sglang.srt.parser.reasoning_parser", ReasoningParser=Dummy)
    # glm_parsers.py (the vendored parsers, roadmap #6) imports pydantic, absent from a plain Python: stubbed like the
    # rest -- this test never reaches a parser (parser_parity.py and front_replay.py test them, in the image)
    mod("glm_parsers", Tool=Dummy, FunctionCallParser=Dummy, ReasoningParser=Dummy)
    print("note: uvicorn, fastapi, transformers and the parsers (glm_parsers, sglang) are stubbed (tests only)",
          flush=True)


stub_modules()
spec = importlib.util.spec_from_file_location("glm_front", os.path.join(HERE, "glm_front.py"))
front = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front)

failures = []


def expect(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL", what)


GEN = {"eos_token_id": [154820, 154827, 154829], "pad_token_id": 154820, "temperature": 0.7, "top_p": 0.95}
fixed = lambda bits: 0x1234_5678_9ABC_DEF0  # a deterministic "fresh" seed


def so(body, mode="greedy", chat=True, strict=False):
    return front.sampling_of(body, GEN, mode, chat, strict, randbits=fixed)


def raises(body, mode="greedy", chat=True, strict=False):
    try:
        so(body, mode, chat, strict)
    except front.SamplingError:
        return True
    return False


# --- greedy defaults (the deployed setting): an omitted temperature decodes greedily, as before sampling existed
expect(so({}) == (None, []), "greedy: {} -> greedy")
expect(so({"temperature": 0}) == (None, []), "greedy: T 0 -> greedy")
expect(so({"temperature": 0.0, "top_p": 0.5, "seed": 3}) == (None, []), "greedy: T 0 with other params -> greedy")
expect(so({"temperature": 9e-6}) == (None, []), "T below 1e-5 -> greedy")
expect(so({"temperature": 1e-5})[0] is not None, "T 1e-5 samples")
s, ig = so({"temperature": 0.7})
expect(s == {"temperature": 0.7, "top_p": 0.95, "top_k": 0, "seed": 0x123456789ABCDEF0} and ig == [],
       "chat T 0.7: top_p from generation_config, fresh seed: %s" % s)
s, _ = so({"temperature": 0.7}, chat=False)
expect(s["top_p"] == 1.0 and s["top_k"] == 0, "completions T 0.7: top_p 1.0 (sglang's request default)")
s, _ = so({"temperature": 1.0, "top_p": 0.9, "top_k": 40, "seed": 7})
expect(s == {"temperature": 1.0, "top_p": 0.9, "top_k": 40, "seed": 7}, "explicit parameters pass through")
expect(so({"temperature": 1, "seed": -1})[0]["seed"] == (1 << 64) - 1, "negative seed masked to 64 bits")
expect(so({"temperature": 1, "seed": (1 << 64) + 3})[0]["seed"] == 3, "seed above 64 bits masked")
expect(so({"temperature": 1, "seed": 0})[0]["seed"] == 0, "seed 0 is an ordinary seed")
expect(so({"temperature": 1, "seed": 5.0})[0]["seed"] == 5, "integral float seed accepted")
for k_in, k_out in ((-1, 0), (0, 0), (1, 1), (20, 20), (20.0, 20), (1 << 40, 0xFFFFFFFF)):
    expect(so({"temperature": 1, "top_k": k_in})[0]["top_k"] == k_out, "top_k %r -> %r" % (k_in, k_out))
expect(so({"temperature": 1, "top_p": 1})[0]["top_p"] == 1.0, "top_p 1 accepted")
# --- model defaults: as the sglang service (chat from generation_config, completions 1.0 / 1.0)
s, _ = so({}, mode="model")
expect(s == {"temperature": 0.7, "top_p": 0.95, "top_k": 0, "seed": 0x123456789ABCDEF0}, "model: chat {} -> 0.7/0.95")
s, _ = so({}, mode="model", chat=False)
expect(s["temperature"] == 1.0 and s["top_p"] == 1.0, "model: completions {} -> 1.0/1.0")
expect(so({"temperature": 0}, mode="model") == (None, []), "model: explicit T 0 -> greedy")
# --- validation (HTTP 400)
for bad in ({"temperature": -0.1}, {"temperature": 1001}, {"temperature": "hot"}, {"temperature": True},
            {"temperature": float("nan")}, {"temperature": float("inf")}, {"temperature": 1, "top_p": 0},
            {"temperature": 1, "top_p": 1.5}, {"temperature": 1, "top_p": -0.5}, {"temperature": 1, "top_k": -2},
            {"temperature": 1, "top_k": "x"}, {"temperature": 1, "top_k": 2.5}, {"temperature": 1, "seed": "x"},
            {"temperature": 1, "seed": 1.5}, {"temperature": 1, "seed": True}):
    expect(raises(bad), "rejected: %r" % (bad,))
expect(not raises({"temperature": 1, "top_p": None, "top_k": None, "seed": None}), "explicit nulls = omitted")
# --- unsupported parameters: ignored and counted, or rejected when strict
expect(so({"temperature": 1, "min_p": 0.1})[1] == ["min_p"], "min_p ignored")
expect(so({"min_p": 0.0, "repetition_penalty": 1.0, "presence_penalty": 0, "frequency_penalty": 0})[1] == [],
       "neutral values are not counted")
expect(so({"presence_penalty": 0.5, "frequency_penalty": 0.2, "repetition_penalty": 1.1})[1] ==
       ["presence_penalty", "frequency_penalty", "repetition_penalty"], "penalties counted (also when greedy)")
expect(raises({"temperature": 1, "min_p": 0.1}, strict=True), "strict rejects min_p")
expect(not raises({"temperature": 1, "min_p": 0}, strict=True), "strict accepts neutral min_p")
# --- the float32 echo check
sent = {"temperature": 0.7, "top_p": 0.95, "top_k": 0, "seed": 5}
echo = {"temperature": front.f32(0.7), "top_p": front.f32(0.95), "top_k": 0, "seed": 5}
expect(front.f32(0.7) != 0.7 and abs(front.f32(0.7) - 0.699999988079071) < 1e-15, "f32 rounds 0.7")
expect(front.sampling_echo_ok(sent, echo), "echo of the float32 values matches")
expect(not front.sampling_echo_ok(sent, dict(echo, seed=6)), "echo with another seed differs")
expect(not front.sampling_echo_ok(sent, dict(echo, temperature=0.71)), "echo with another temperature differs")
expect(not front.sampling_echo_ok(sent, None) and not front.sampling_echo_ok(sent, {}), "missing echo differs")
expect(front.sampling_label(None) == "greedy" and front.sampling_label(sent) == "t=0.7/p=0.95/k=0/seed=5", "labels")


# --- EngineClient against a fake engine (loopback)
def fake_engine(caps_sampling, seen):
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)

    def serve():
        c, _ = srv.accept()
        f = c.makefile("rwb", buffering=0)

        def send(doc):
            f.write((json.dumps(doc) + "\n").encode())

        send({"event": "backend_ready", "capabilities": {"sampling": caps_sampling, "max_output_tokens": 16}})
        begin = None
        while True:
            line = f.readline()
            if not line:
                return
            doc = json.loads(line)
            if doc["op"] == "hello":
                send({"event": "hello_ack"})
            elif doc["op"] == "begin":
                begin = doc
                seen.append(doc)
                send({"event": "accepted"})
            elif doc["op"] == "advance":
                for t in (11, 12, 13):
                    send({"event": "token", "token": t})
                done = {"event": "done", "position": begin["keep"] + len(begin["append"]) + 2, "stop": "max_new_tokens",
                        "reused": begin["keep"], "forward_steps": 2}
                if "sampling" in begin:  # the engine echoes static_cast<double>(float)
                    s = begin["sampling"]
                    done["sampling"] = {"temperature": front.f32(s["temperature"]), "top_p": front.f32(s["top_p"]),
                                        "top_k": s["top_k"], "seed": s["seed"]}
                send(done)

    threading.Thread(target=serve, daemon=True).start()
    return srv.getsockname()[1]


seen = []
ec = front.EngineClient(fake_engine(True, seen))
cancel = threading.Event()
out, stop, reused, steps, echo = ec.generate([1, 2, 3, 4], 3, [99], lambda t: None, cancel)
expect(out == [11, 12, 13] and echo is None, "greedy generate: tokens, no echo")
expect("sampling" not in seen[-1], "greedy begin carries no sampling field")
s, _ = so({"temperature": 1.0, "top_p": 0.95, "seed": 42})
out, stop, reused, steps, echo = ec.generate([1, 2, 3, 4, 5], 3, [99], lambda t: None, cancel, (), s)
expect(seen[-1].get("sampling") == {"temperature": 1.0, "top_p": 0.95, "top_k": 0, "seed": 42}, "sampled begin")
expect(front.sampling_echo_ok(s, echo), "echo round-trips through the wire")
expect(json.loads(json.dumps(seen[-1]["sampling"]))["seed"] == 42, "64-bit seed as a JSON integer")
ec2 = front.EngineClient(fake_engine(False, []))
try:
    ec2.generate([1, 2], 1, [99], lambda t: None, cancel, (), s)
    expect(False, "sampling sent to an engine without the capability")
except RuntimeError:
    pass

print("front sampling: %s (%d failures)" % ("ALL PASS" if not failures else "FAILED", len(failures)))
sys.exit(1 if failures else 0)
