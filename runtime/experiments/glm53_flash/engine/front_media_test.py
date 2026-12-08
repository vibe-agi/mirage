#!/usr/bin/env python3
"""CPU tests of the front's image path (roadmap #4 phase 0/1) without torch, numpy, Pillow, pydantic or sglang (their
imports are stubbed -- glm_parsers.py, which needs pydantic, included -- or never reached), so this runs anywhere with a
plain Python 3:

  front_media_test.py            -> "front media: ALL PASS" (exit 0) or the failures (exit 1)

  1. token-count math (glm_media.smart_resize / canvas_plan, a literal port of transformers' Glm5NextImageProcessor):
     the design's examples, 10,000 random sizes in [1, 8192]^2 (inside the budget: no resize and exactly
     ceil(H/28) * ceil(W/28) tokens; outside: within [16, 8000], 28-aligned, aspect kept), the binary search against a
     brute-force scan on smaller budgets, the upscale of tiny images, per-request lower caps;
  2. prompt expansion: placeholder count check (a literal <|image|> in text), spans, rollback points after image
     ends, identity filling;
  3. message conversion: image parts -> {"type": "image"}, text-only requests returned unchanged (same object), video
     and malformed parts refused; data URL decoding bounds;
  4. the media key equals the C++ media_core.h vector (media_core_test.cpp);
  5. EngineClient against fake_engine.py (loopback): one upload per connection and image (file in the engine's
     directory only during the put, the command line small for a large payload), identity tokens in the history,
     a follow-up keeps the image prefix (sent after another image request: only the text before the image, the
     front's one slot), a same-size different image keeps nothing past the image start, a new
     connection re-uploads and gets the same base (cached), an evicted item is uploaded again and the request
     retried, an epoch mismatch is refused, embed_bf16 rows from an oracle directory, and an engine without the
     capability: images refused, text requests' begin fields exactly as before."""
import faulthandler
import importlib.util
import json
import math
import os
import random
import socket
import subprocess
import sys
import tempfile
import threading
import time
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


faulthandler.dump_traceback_later(240, exit=True)  # a hang fails loudly instead of blocking
stub_modules()
spec = importlib.util.spec_from_file_location("glm_front", os.path.join(HERE, "glm_front.py"))
front = importlib.util.module_from_spec(spec)
spec.loader.exec_module(front)
gm = front.glm_media

failures = []


def expect(ok, what):
    if not ok:
        failures.append(what)
        print("FAIL", what, flush=True)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


# ---------------------------------------------------------------------------------------------- 1. token math
def token_math():
    examples = {(448, 448): 256, (768, 1024): 1036, (1080, 1920): 2691, (720, 1280): 1196, (64, 64): 16,
                (112, 112): 16, (28, 28 * 16): 16}
    for (h, w), t in examples.items():
        expect(gm.image_tokens(h, w) == t, "tokens of %dx%d = %d (got %d)" % (h, w, t, gm.image_tokens(h, w)))
    th, tw, ch, cw = gm.canvas_plan(3024, 4032)
    expect((ch, cw) != (3024, 4032) and (th // 28) * (tw // 28) <= 8000 and (th // 28) * (tw // 28) >= 7800,
           "a 12 MP photo is downscaled near the 8000 budget (%d)" % ((th // 28) * (tw // 28)))
    th, tw, ch, cw = gm.canvas_plan(100, 100)  # 2 * 100 * 100 < 25,088: upscaled although 112 x 112 is 16 tokens
    expect((th, tw, ch, cw) == (112, 112, 112, 112), "a 100 x 100 image is upscaled into its 112 x 112 canvas")
    th, tw, ch, cw = gm.canvas_plan(1, 1)
    expect(th % 28 == 0 and tw % 28 == 0 and (th // 28) * (tw // 28) >= 16, "1 x 1 reaches the minimum")
    rng = random.Random(11)
    inside = outside = 0
    for _ in range(10000):
        h, w = rng.randint(1, 8192), rng.randint(1, 8192)
        th, tw, ch, cw = gm.canvas_plan(h, w)
        t = (th // 28) * (tw // 28)
        aligned = math.ceil(h / 28) * math.ceil(w / 28)
        ok = th % 28 == 0 and tw % 28 == 0 and 1 <= ch <= th and 1 <= cw <= tw
        if 16 <= aligned <= 8000 and h * w >= 12544:
            inside += 1
            ok = ok and t == aligned and (ch, cw) == (h, w) and (th, tw) == (28 * math.ceil(h / 28), 28 * math.ceil(w / 28))
        else:
            outside += 1
            ok = ok and 16 <= t <= 8000
            if aligned > 8000:  # downscaled, aspect kept within the floor rounding of the binary search
                ok = ok and ch <= h and cw <= w and abs(cw - w * ch / h) <= max(2.0, 0.02 * cw) + 1
        if not ok:
            expect(False, "canvas plan of %d x %d: canvas %dx%d content %dx%d tokens %d" % (h, w, th, tw, ch, cw, t))
            break
    expect(inside > 1000 and outside > 1000, "random sizes cover both sides of the budget (%d / %d)" % (inside, outside))

    # the binary search equals a brute-force scan (the predicate is monotone in the content height)
    def brute(h, w, max_tokens):
        budget = max_tokens * 1568
        for c in range(h, 0, -1):
            cw = max(1, math.floor(w * c / h))
            ah, aw = 28 * math.ceil(c / 28), 28 * math.ceil(cw / 28)
            if 2 * ah * aw <= budget:
                return ah, aw
        return 28, 28
    for _ in range(1500):
        h, w, m = rng.randint(1, 1500), rng.randint(1, 1500), rng.randint(16, 400)
        if 2 * (28 * math.ceil(h / 28)) * (28 * math.ceil(w / 28)) <= m * 1568:
            continue  # within the budget: not the search path
        if 2 * 28 * math.ceil(h / 28) * 28 * math.ceil(w / 28) < 16 * 1568:
            continue
        got = gm.smart_resize(2, h, w, 2, 28, 16, m)
        if got != brute(h, w, m):
            expect(False, "binary search %dx%d budget %d: %s vs brute force %s" % (h, w, m, got, brute(h, w, m)))
            break
    # a lower per-request budget only ever lowers the tokens
    for h, w in ((768, 1024), (1080, 1920), (3024, 4032)):
        expect(gm.image_tokens(h, w, max_tokens=1024) <= 1024 <= gm.image_tokens(h, w) + 1024,
               "max_image_tokens lowers %dx%d" % (h, w))
    expect(gm.grid_thw(784, 1036) == [1, 56, 74], "grid of a 784 x 1036 canvas")


# ---------------------------------------------------------------------------------------------- 2. prompt expansion
def expansion():
    ids = [1, 2, gm.BEGIN_IMAGE, gm.IMAGE_TOKEN, gm.END_IMAGE, 5, gm.BEGIN_IMAGE, gm.IMAGE_TOKEN, gm.END_IMAGE, 7]
    out, spans = gm.expand_prompt(ids, [300, 4])
    expect(len(out) == len(ids) - 2 + 304 and spans == [(3, 300), (306, 4)], "expanded spans %s" % (spans,))
    expect(out[2] == gm.BEGIN_IMAGE and out[303] == gm.END_IMAGE and out[305] == gm.BEGIN_IMAGE and out[310] == gm.END_IMAGE,
           "begin / end tokens around the rows")
    expect(gm.image_end_points(out, spans) == [304], "a rollback point after a >= 256-row image only")
    expect(gm.image_end_points(out, spans, min_tokens=1) == [304, 311], "rollback points after every image")
    filled = gm.fill_identity(out, spans, [0, 300])
    expect(filled[3] == 1 << 31 and filled[302] == (1 << 31) + 299 and filled[306] == (1 << 31) + 300 and
           filled[309] == (1 << 31) + 303 and filled[:3] == out[:3] and filled[303] == gm.END_IMAGE,
           "identity tokens fill the spans")
    expect(raises(lambda: gm.expand_prompt(ids, [3]), gm.MediaError), "placeholder count mismatch refused")
    expect(raises(lambda: gm.expand_prompt([1, gm.IMAGE_TOKEN, gm.IMAGE_TOKEN], [3]), gm.MediaError),
           "a literal <|image|> in the text refused")
    expect(raises(lambda: gm.expand_prompt([1, gm.VIDEO_TOKEN], []), gm.MediaError), "video placeholders refused")
    expect(gm.expand_prompt([1, 2, 3], []) == ([1, 2, 3], []), "no images: unchanged")


# ---------------------------------------------------------------------------------------------- 3. messages, URLs
def messages():
    text = [{"role": "user", "content": [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]},
            {"role": "assistant", "content": "hello"}]
    conv, images = gm.convert_messages(text)
    expect(conv is text and images == [], "a text-only request is returned unchanged (same object)")
    odd = [{"role": "user", "content": [{"type": "something_new", "x": 1}]}]
    expect(gm.convert_messages(odd)[0] is odd, "unknown part types pass through as before")
    url = "data:image/png;base64,iVBORw0KGgo="
    msgs = [{"role": "system", "content": "s"},
            {"role": "user", "content": [{"type": "text", "text": "what is this"},
                                         {"type": "image_url", "image_url": {"url": url, "max_image_tokens": 512}},
                                         {"type": "input_image", "image_url": url}]}]
    conv, images = gm.convert_messages(msgs)
    expect(conv[1]["content"] == [{"type": "text", "text": "what is this"}, {"type": "image"}, {"type": "image"}] and
           images == [(url, 512), (url, None)] and conv[0] is msgs[0] and msgs[1]["content"][1]["type"] == "image_url",
           "image parts converted, the request itself untouched")
    for bad in ([{"type": "video_url", "video_url": {"url": url}}],
                [{"type": "image_url", "image_url": {"url": ""}}],
                [{"type": "image_url", "image_url": {"url": url, "max_image_tokens": 4}}],
                [{"type": "image_url", "image_url": {"url": url, "max_image_tokens": True}}]):
        expect(raises(lambda: gm.convert_messages([{"role": "user", "content": bad}]), gm.MediaError),
               "refused part %s" % bad[0]["type"])
    import base64
    png = b"\x89PNG\r\n\x1a\n" + b"x" * 100
    good = "data:image/png;base64," + base64.b64encode(png).decode()
    expect(gm.decode_data_url(good, 1000) == png, "data URL decoded")
    expect(raises(lambda: gm.decode_data_url(good, 50), gm.MediaError), "data URL over the byte cap refused")
    for bad in ("http://example.invalid/x.png", "file:///etc/passwd", "data:text/plain;base64,aGk=",
                "data:image/png,rawbytes", "data:image/png;base64,***"):
        expect(raises(lambda: gm.decode_data_url(bad, 1000), gm.MediaError), "refused URL %s" % bad[:24])


# ---------------------------------------------------------------------------------------------- 4. the media key
def keys():
    payload = bytes((i * 37 + 11) & 0xFF for i in range(16 * 8 * 2))
    expect(gm.media_key("embed_bf16", 16, 112, 112, [1, 8, 8], payload) ==
           "4b7c93396116d96e900b671095e99c5ebf6a171bf641a248cfc460c70bb3de01", "media key equals media_core.h's")
    expect(gm.canvas_key(28, 28, b"\0" * 2352) != gm.canvas_key(28, 28, b"\1" + b"\0" * 2351),
           "canvas keys differ with the pixels")


# ---------------------------------------------------------------------------------------------- 5. EngineClient
class Rgb:
    def __init__(self, data):
        self.data = data

    def tobytes(self):
        return self.data


class FakeCanvas:  # glm_media.Canvas without numpy: the attributes MediaItem reads
    def __init__(self, h28, w28, seed):
        self.height, self.width = 28 * h28, 28 * w28
        self.tokens = h28 * w28
        self.grid = [1, 2 * h28, 2 * w28]
        data = bytes((i * seed + 7) & 0xFF for i in range(self.height * self.width * 3))
        self.rgb = Rgb(data)
        self.key = gm.canvas_key(self.height, self.width, data)


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Engine:
    def __init__(self, **env):
        self.dir = tempfile.mkdtemp(prefix="front-media-")
        self.log = os.path.join(self.dir, "engine.jsonl")
        self.media_dir = os.path.join(self.dir, "media")
        self.port = free_port()
        e = dict(os.environ, FAKE_MEDIA_DIR=self.media_dir, **env)
        self.proc = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "fake_engine.py"), "--port",
                                      str(self.port), "--log", self.log], env=e, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.DEVNULL)
        for _ in range(100):
            try:
                socket.create_connection(("127.0.0.1", self.port)).close()
                break
            except OSError:
                time.sleep(0.05)

    def client(self):
        c = front.EngineClient(self.port)
        c.sock.settimeout(30)
        c.lines = []
        send = c.send

        def recording(doc):  # the cursor lines this client writes (framing checks)
            c.lines.append((doc.get("op"), len(json.dumps(dict(doc, schema_version=3, sequence=c.seq + 1),
                                                          separators=(",", ":")))))
            send(doc)
        c.send = recording
        return c

    def records(self):
        try:
            return [json.loads(l) for l in open(self.log)]
        except OSError:
            return []

    def stop(self):
        self.proc.terminate()
        self.proc.wait(timeout=10)


def gen(c, ids, items, max_new=4):
    expanded, spans = gm.expand_prompt(ids, [it.tokens for it in items])
    out, stop, reused, steps, echo = c.generate(expanded, max_new, [999], lambda t: None, threading.Event(), (), None,
                                                (spans, items) if items else None)
    return expanded, spans, out, reused


BASE_IDS = [10, 11, gm.BEGIN_IMAGE, gm.IMAGE_TOKEN, gm.END_IMAGE, 12, 13]


def client_media():
    e = Engine(FAKE_MEDIA="1")
    try:
        os.makedirs(e.media_dir, exist_ok=True)  # a crashed front's leftovers, and a file that is not ours
        for name in ("a" * 64, "b" * 64 + ".tmp-77", "keep-me.txt"):
            open(os.path.join(e.media_dir, name), "w").close()
        c = e.client()
        expect(sorted(os.listdir(e.media_dir)) == ["keep-me.txt"], "stale payload files removed at connect, others kept")
        os.unlink(os.path.join(e.media_dir, "keep-me.txt"))
        expect(c.media is not None and c.media_formats() == {"embed_bf16", "rgb8"}, "media capability seen")
        a, b = gm.MediaItem(FakeCanvas(16, 16, 3)), gm.MediaItem(FakeCanvas(16, 16, 5))  # same size, other pixels
        expanded, spans, out, reused = gen(c, BASE_IDS, [a])
        puts = [r for r in e.records() if r.get("op") == "media_put"]
        expect(len(puts) == 1 and puts[0]["format"] == "rgb8" and puts[0]["tokens"] == 256 and not puts[0]["cached"]
               and puts[0]["rejected"] is None, "one rgb8 upload: %s" % puts)
        put_lines = [n for op, n in c.lines if op == "media_put"]
        expect(put_lines and max(put_lines) < 600, "media_put lines stay small for a 602 KB canvas (%s B)" % put_lines)
        expect(os.listdir(e.media_dir) == [], "the payload file is removed after the answer")
        expect(c.history[3:3 + 256] == list(range(1 << 31, (1 << 31) + 256)) and c.history[:3] == BASE_IDS[:3],
               "the history holds the identity tokens")
        first = list(c.history)
        # follow-up turn: the conversation extended -> no upload, the whole previous history kept
        expanded2 = first + [20, 21]
        spans2 = [(3, 256)]
        prompt2 = list(expanded2)
        prompt2[3:3 + 256] = [gm.IMAGE_TOKEN] * 256  # what the front renders: placeholders again
        out2, stop2, reused2, _, _ = c.generate(prompt2, 3, [999], lambda t: None, threading.Event(), (), None,
                                                (spans2, [a]))
        puts = [r for r in e.records() if r.get("op") == "media_put"]
        expect(len(puts) == 1 and c.upload_hits == 1, "a follow-up does not upload again")
        expect(reused2 == len(first), "a follow-up keeps the image prefix (%d of %d)" % (reused2, len(first)))
        # same text, another image of the same size: reuse stops at the image start
        _, _, out3, reused3 = gen(c, BASE_IDS, [b])
        puts = [r for r in e.records() if r.get("op") == "media_put"]
        expect(len(puts) == 2 and reused3 == 3, "a same-size different image keeps nothing past its start (%d)" % reused3)
        expect(c.history[3] == (1 << 31) + 256, "the second image takes the next base")
        # the first conversation's follow-up now, after another image request (the quality gate's order in run
        # 1117-2151: the follow-up after every other case): the front keeps the longest common prefix with its one
        # slot's history, so only the text before the image is kept -- the image prefix needs the follow-up next
        out5, _, reused5, _, _ = c.generate(prompt2, 3, [999], lambda t: None, threading.Event(), (), None,
                                            (spans2, [a]))
        expect(reused5 == 3 and len(prompt2) - 1 > 3 + 256,
               "a follow-up after another image request keeps only the prefix before the image (%d)" % reused5)
        # a new connection (the engine serves one client at a time: the first one leaves): the map is gone, the
        # engine returns the same base (cached, no file read)
        c.f.close()
        c.sock.close()
        c2 = e.client()
        _, _, out4, reused4 = gen(c2, BASE_IDS, [a])
        puts = [r for r in e.records() if r.get("op") == "media_put"]
        expect(len(puts) == 3 and puts[-1]["cached"] and c2.history[3] == 1 << 31,
               "a reconnect re-uploads and gets the same base (cached)")
        expect(out4 == out, "the same image and prompt draw the same tokens again")
        # the begin wire: exactly today's fields plus nothing new
        begins = [r for r in e.records() if "request_id" in r]
        expect(all(r["fields"] == ["append", "eos_ids", "keep", "keep_digest", "max_new_tokens", "op", "request_id",
                                   "schema_version", "sequence", "slot"] for r in begins), "begin fields unchanged")
    finally:
        e.stop()


def client_eviction_and_epoch():
    e = Engine(FAKE_MEDIA="1", FAKE_MEDIA_FORGET="1")
    try:
        c = e.client()
        a = gm.MediaItem(FakeCanvas(4, 4, 9))
        _, _, out, reused = gen(c, BASE_IDS, [a])
        recs = e.records()
        puts = [r for r in recs if r.get("op") == "media_put"]
        begins = [r for r in recs if "request_id" in r]
        expect(len(puts) == 2 and not puts[1]["cached"] and len(begins) == 2 and
               begins[0]["rejected"] == "token is outside the vocabulary" and begins[1]["rejected"] is None and out,
               "an evicted item is uploaded again and the request retried")
    finally:
        e.stop()
    e = Engine(FAKE_MEDIA="1", FAKE_MEDIA_BAD_EPOCH="1")
    try:
        c = e.client()
        a = gm.MediaItem(FakeCanvas(4, 4, 9))
        expect(raises(lambda: gen(c, BASE_IDS, [a]), RuntimeError) and not c.media_bases,
               "an ack of another epoch is refused and nothing is kept")
    finally:
        e.stop()


def client_embed_rows():
    e = Engine(FAKE_MEDIA="1", FAKE_MEDIA_FORMATS="embed_bf16")
    oracle = tempfile.mkdtemp(prefix="oracle-")
    try:
        c = e.client()
        canvas = FakeCanvas(4, 6, 13)
        item = gm.MediaItem(canvas, oracle)
        expect(raises(lambda: item.check(c.media_formats()), gm.MediaError), "missing reference rows refused (400)")
        expect(raises(lambda: gm.MediaItem(canvas).check(c.media_formats()), gm.MediaError),
               "embed_bf16 without an oracle directory refused")
        rows = bytes((i * 31) & 0xFF for i in range(canvas.tokens * gm.HIDDEN * 2))
        with open(os.path.join(oracle, canvas.key + ".bf16"), "wb") as f:
            f.write(rows)
        expect(item.check(c.media_formats()) == "embed_bf16", "reference rows found")
        _, _, out, _ = gen(c, BASE_IDS, [item])
        puts = [r for r in e.records() if r.get("op") == "media_put"]
        expect(len(puts) == 1 and puts[0]["format"] == "embed_bf16" and puts[0]["bytes"] == len(rows) and
               puts[0]["rejected"] is None and out, "embed_bf16 rows uploaded and verified by the engine")
        with open(os.path.join(oracle, canvas.key + ".bf16"), "wb") as f:
            f.write(rows[:-2])
        expect(raises(lambda: gm.MediaItem(canvas, oracle).check(c.media_formats()), gm.MediaError),
               "reference rows of the wrong size refused")
    finally:
        e.stop()


def client_without_media():
    e = Engine()
    try:
        c = e.client()
        expect(c.media is None and c.media_formats() == set(), "no media capability")
        a = gm.MediaItem(FakeCanvas(4, 4, 9))
        expect(raises(lambda: gen(c, BASE_IDS, [a]), RuntimeError), "images refused by a client of such an engine")
        ids = [10, 11, 12]
        _, _, out, _ = gen(c, ids, [])
        begins = [r for r in e.records() if "request_id" in r]
        expect(out and begins and begins[-1]["fields"] == ["append", "eos_ids", "keep", "keep_digest",
                                                          "max_new_tokens", "op", "request_id", "schema_version",
                                                          "sequence", "slot"] and
               not any(r.get("op") == "media_put" for r in e.records()), "text requests' wire unchanged")
    finally:
        e.stop()


token_math()
expansion()
messages()
keys()
client_media()
client_eviction_and_epoch()
client_embed_rows()
client_without_media()
if failures:
    print("front media: %d FAILED" % len(failures))
    sys.exit(1)
print("front media: ALL PASS")
