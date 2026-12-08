#!/usr/bin/env python3
"""Smoke test of the real glm_front.py (FastAPI, the model's tokenizer and template, sglang's parsers) against
fake_engine.py, CPU only, in the image the service runs (red-snow-sglang:v0.5.23-gb10-f07b6da). Runs before a deploy:
  docker run --rm --network host --user 1000:1000 -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -v MODEL:/model:ro \
    -v DIR:/t:ro --entrypoint python3 IMAGE -I /t/front_smoke.py --model /model --front /t/glm_front.py \
    --engine /t/fake_engine.py [--port 18977] [--engine-port 18998]
Each configuration starts the fake engine on loopback and the front as glm_service.sh does (no LD_PRELOAD,
CUDA_VISIBLE_DEVICES empty, offline Hugging Face), on 127.0.0.1 ports other than the service's 18971 / 18999:
  1 default flags (--sampling-defaults greedy): greedy chat / completions send no `sampling` field, stream and not;
    sampled chat and completions carry temperature / top_p / top_k / seed exactly, the x-mirage-seed header, the
    float32 echo (0 mismatches), a fresh seed when none is given, repeatability, invalid parameters -> 400, min_p
    ignored and counted, the mirage:* metrics
  2 --sampling-defaults model: an omitted temperature takes generation_config.json's (chat) or 1.0 (completions)
  3 --strict-sampling: min_p -> 400
  4 an engine whose echo differs: the front counts mirage:sampling_mismatches_total
  5 the kill switch (the engine advertises no sampling): sampled requests decode greedily, counted as fallbacks
  6 images (the engine advertises media, rgb8): one upload per image and connection through the media directory, the
    identity tokens' prefix reused by a repeat, a same-size different image not reused past its start, two images,
    a part's max_image_tokens, --max-images, refusals (a literal <|image|> in the text, video, a non-data URL),
    streaming, image metrics, text requests unchanged
  7 embed_bf16 (test mode): rows from --media-oracle-dir under the canvas key; an image without rows -> 400
  8 an engine without media: an image request -> 400, nothing sent
Prints one line per check and "front smoke: PASS|FAIL (n checks, m failed)"; exit 0 iff PASS. Logs nothing of a
rendered prompt (the fake engine records prompt lengths only)."""
import argparse, http.client, json, os, subprocess, sys, tempfile, time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--front", required=True)
ap.add_argument("--engine", required=True)
ap.add_argument("--port", type=int, default=18977)
ap.add_argument("--engine-port", type=int, default=18998)
ap.add_argument("--python", default=sys.executable)
ap.add_argument("--health-timeout", type=float, default=240.0)
a = ap.parse_args()
GEN = json.load(open(os.path.join(a.model, "generation_config.json")))
NAME = "red-snow-5.3-flash-fp8"
work = tempfile.mkdtemp(prefix="front-smoke-")
results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok)))
    print("%s %s%s" % ("ok  " if ok else "FAIL", name, "" if ok and not detail else "  -- %s" % detail), flush=True)


def f32(x):
    import struct
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


class Run:
    """One configuration: the fake engine + the front, stopped on exit."""

    def __init__(self, tag, front_args=(), engine_env=None):
        self.tag, self.log = tag, os.path.join(work, tag + ".engine.jsonl")
        env = dict(os.environ, **(engine_env or {}))
        self.engine = subprocess.Popen([a.python, "-I", a.engine, "--port", str(a.engine_port), "--log", self.log],
                                       env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        fenv = {k: v for k, v in os.environ.items() if k != "LD_PRELOAD"}  # as glm_service.sh: env -u LD_PRELOAD
        fenv.update(CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        self.front_out = open(os.path.join(work, tag + ".front.log"), "w")
        self.front = subprocess.Popen([a.python, a.front, "--model", a.model, "--engine-port", str(a.engine_port),
                                       "--host", "127.0.0.1", "--port", str(a.port), "--served-model-name", NAME,
                                       "--max-context", "32768"] + list(front_args),
                                      env=fenv, stdout=self.front_out, stderr=subprocess.STDOUT)

    def wait_healthy(self):
        t0 = time.time()
        while time.time() - t0 < a.health_timeout:
            if self.front.poll() is not None:
                break
            try:
                st, _, body = req("GET", "/health")
                if st == 200:
                    return True
            except OSError:
                pass
            time.sleep(1)
        return False

    def stop(self):
        for p in (self.front, self.engine):
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        self.front_out.close()

    def begins(self):
        return [r for r in self.records() if r.get("op") != "media_put"]

    def puts(self):
        return [r for r in self.records() if r.get("op") == "media_put"]

    def records(self):
        try:
            return [json.loads(l) for l in open(self.log)]
        except OSError:
            return []

    def front_tail(self, n=15):
        try:
            return "".join(open(self.front_out.name, errors="replace").readlines()[-n:])
        except OSError:
            return ""


def req(method, path, body=None, timeout=120):
    c = http.client.HTTPConnection("127.0.0.1", a.port, timeout=timeout)
    c.request(method, path, json.dumps(body) if body is not None else None,
              {"Content-Type": "application/json"} if body is not None else {})
    r = c.getresponse()
    data = r.read()
    hdr = {k.lower(): v for k, v in r.getheaders()}
    c.close()
    return r.status, hdr, data


def chat(extra=None, stream=False, content="Say hi in three words."):
    body = {"model": NAME, "messages": [{"role": "user", "content": content}], "max_tokens": 12, "stream": stream}
    body.update(extra or {})
    st, hdr, data = req("POST", "/v1/chat/completions", body)
    return st, hdr, (sse_text(data) if stream and st == 200 else data)


def completion(extra=None, stream=False):
    body = {"model": NAME, "prompt": "The capital of France is", "max_tokens": 12, "stream": stream}
    body.update(extra or {})
    st, hdr, data = req("POST", "/v1/completions", body)
    return st, hdr, (sse_text(data) if stream and st == 200 else data)


def sse_text(data):
    """(text of the deltas, saw [DONE])"""
    text, done = "", False
    for line in data.decode(errors="replace").splitlines():
        if not line.startswith("data:"):
            continue
        p = line[5:].strip()
        if p == "[DONE]":
            done = True
            continue
        ev = json.loads(p)
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            text += (d.get("reasoning_content") or "") + (d.get("content") or "") + (ch.get("text") or "")
    return text, done


def body_text(data):
    d = json.loads(data)
    ch = d["choices"][0]
    if "message" in ch:
        return (ch["message"].get("reasoning_content") or "") + (ch["message"].get("content") or "")
    return ch.get("text") or ""


def metrics():
    st, _, data = req("GET", "/metrics")
    out = {}
    for ln in data.decode().splitlines():
        if (ln.startswith("mirage:") or ln.startswith("sglang:")) and "{" in ln:
            out[ln.split("{")[0]] = float(ln.rsplit(" ", 1)[1])
    return out


def last(run):
    b = run.begins()
    return b[-1] if b else {}


def sent(run):
    """The sampling object of the last begin, with f32 floats for comparison (None: greedy, no field)."""
    s = last(run).get("sampling")
    return None if s is None else (f32(s["temperature"]), f32(s.get("top_p", 1.0)), s.get("top_k", 0), s.get("seed"))


def run_config(tag, front_args, engine_env, body):
    r = Run(tag, front_args, engine_env)
    try:
        healthy = r.wait_healthy()
        check("%s: the front starts and reports healthy" % tag, healthy, "" if healthy else "front log:\n" + r.front_tail())
        if healthy:
            body(r)
    except Exception as ex:  # a crash of the smoke itself is a failure, with the front's log
        check("%s: no exception" % tag, False, "%r\n%s" % (ex, r.front_tail()))
    finally:
        r.stop()


def config_default(r):
    T, P = 0.7, 0.9
    # greedy: nothing sent
    st, hdr, data = chat()
    check("greedy chat 200, no sampling field, no seed header",
          st == 200 and last(r).get("has_sampling") is False and "x-mirage-seed" not in hdr, "%s %s" % (st, last(r)))
    g_text = body_text(data) if st == 200 else None
    st, hdr, (txt, done) = chat(stream=True)
    check("greedy chat stream ends with [DONE], same text, no sampling field",
          st == 200 and done and txt == g_text and last(r).get("has_sampling") is False, "%s %r %r" % (st, txt, g_text))
    st, hdr, data = completion()
    check("greedy completion 200, no sampling field", st == 200 and last(r).get("has_sampling") is False)
    st, hdr, data = chat({"temperature": 1e-6})
    check("temperature 1e-6 decodes greedily (no sampling field)", st == 200 and last(r).get("has_sampling") is False)
    # sampled: the parameters reach the engine exactly
    m0 = metrics()
    st, hdr, data = chat({"temperature": T, "top_p": P, "top_k": 40, "seed": 42})
    check("sampled chat 200 with x-mirage-seed 42", st == 200 and hdr.get("x-mirage-seed") == "42", "%s %s" % (st, hdr))
    check("sampled chat sends temperature / top_p / top_k / seed", sent(r) == (f32(T), f32(P), 40, 42), str(sent(r)))
    s_text = body_text(data) if st == 200 else None
    st, hdr, data = chat({"temperature": T, "top_p": P, "top_k": 40, "seed": 42})
    check("the same seeded request repeats its text", st == 200 and body_text(data) == s_text)
    check("sampled text differs from greedy", s_text is not None and s_text != g_text)
    st, hdr, (txt, done) = chat({"temperature": T, "top_p": P, "top_k": 40, "seed": 42}, stream=True)
    check("sampled chat stream: header, [DONE], same text as non-stream",
          st == 200 and hdr.get("x-mirage-seed") == "42" and done and txt == s_text, "%s %s %r" % (st, hdr.get("x-mirage-seed"), txt))
    m1 = metrics()
    check("metrics: 3 sampled, 0 echo mismatches",
          m1.get("mirage:sampled_requests_total", 0) - m0.get("mirage:sampled_requests_total", 0) == 3 and
          m1.get("mirage:sampling_mismatches_total", -1) == 0, str({k: v for k, v in m1.items() if "mirage" in k}))
    st, hdr, data = chat({"temperature": 1.0})
    seed = hdr.get("x-mirage-seed", "")
    check("no seed: a fresh 64-bit seed, sent and returned", st == 200 and seed.isdigit() and int(seed) < 2 ** 64
          and sent(r) is not None and str(sent(r)[3]) == seed, "%s %s" % (seed, sent(r)))
    st, hdr, data = chat({"temperature": 1.0, "seed": -1})
    check("seed -1 is masked to 2^64 - 1", st == 200 and sent(r) is not None and sent(r)[3] == 2 ** 64 - 1, str(sent(r)))
    st, hdr, data = chat({"temperature": 0.7})
    check("explicit temperature, no top_p: generation_config top_p on chat",
          sent(r) is not None and sent(r)[1] == f32(GEN.get("top_p", 1.0)), str(sent(r)))
    st, hdr, data = completion({"temperature": 1.0, "seed": 5})
    check("sampled completion: top_p 1.0, seed 5, header", st == 200 and sent(r) == (1.0, 1.0, 0, 5) and
          hdr.get("x-mirage-seed") == "5", "%s %s" % (sent(r), hdr.get("x-mirage-seed")))
    st, hdr, (txt, done) = completion({"temperature": 1.0, "seed": 5}, stream=True)
    check("sampled completion stream: header and [DONE]", st == 200 and done and hdr.get("x-mirage-seed") == "5")
    for bad in ({"temperature": -1}, {"temperature": 1, "top_p": 0}, {"temperature": 1, "top_k": -2},
                {"temperature": 1, "seed": "x"}, {"temperature": "hot"}):
        n = len(r.begins())
        st, _, _ = chat(bad)
        check("invalid %s -> 400, nothing sent" % json.dumps(bad), st == 400 and len(r.begins()) == n, str(st))
    m0 = metrics()
    st, hdr, data = chat({"temperature": 1.0, "min_p": 0.1, "repetition_penalty": 1.2})
    m1 = metrics()
    check("min_p / repetition_penalty ignored (200) and counted",
          st == 200 and m1.get("mirage:sampling_ignored_params_total", 0) -
          m0.get("mirage:sampling_ignored_params_total", 0) == 2, str(st))
    check("metrics expose every mirage:* counter", all(k in m1 for k in (
        "mirage:sampled_requests_total", "mirage:greedy_requests_total", "mirage:sampling_ignored_params_total",
        "mirage:sampling_mismatches_total", "mirage:sampling_greedy_fallbacks_total", "sglang:num_requests_total")))


def config_model(r):
    st, hdr, data = chat()
    s = sent(r)
    check("model defaults: chat without temperature samples at generation_config's values",
          st == 200 and s is not None and s[0] == f32(GEN.get("temperature", 1.0)) and s[1] == f32(GEN.get("top_p", 1.0))
          and hdr.get("x-mirage-seed", "").isdigit(), str(s))
    st, hdr, data = completion()
    check("model defaults: completion without temperature samples at 1.0 / 1.0",
          st == 200 and sent(r) is not None and sent(r)[:3] == (1.0, 1.0, 0), str(sent(r)))
    st, hdr, data = chat({"temperature": 0})
    check("model defaults: explicit temperature 0 stays greedy", st == 200 and last(r).get("has_sampling") is False)


def config_strict(r):
    st, _, _ = chat({"temperature": 1.0, "min_p": 0.1})
    check("--strict-sampling rejects min_p (400)", st == 400, str(st))
    st, _, _ = chat({"temperature": 1.0, "min_p": 0})
    check("--strict-sampling accepts neutral min_p", st == 200, str(st))


def config_bad_echo(r):
    m0 = metrics()
    st, hdr, data = chat({"temperature": 0.7, "seed": 9})
    m1 = metrics()
    check("an engine echo that differs is counted", st == 200 and m1.get("mirage:sampling_mismatches_total", 0) -
          m0.get("mirage:sampling_mismatches_total", 0) == 1, str({k: v for k, v in m1.items() if "mismatch" in k}))


def config_kill_switch(r):
    m0 = metrics()
    st, hdr, data = chat({"temperature": 1.0, "seed": 3})
    m1 = metrics()
    check("kill switch: a sampled request decodes greedily (no field sent, no seed header)",
          st == 200 and last(r).get("has_sampling") is False and "x-mirage-seed" not in hdr, "%s %s" % (st, last(r)))
    check("kill switch: counted as a greedy fallback", m1.get("mirage:sampling_greedy_fallbacks_total", 0) -
          m0.get("mirage:sampling_greedy_fallbacks_total", 0) == 1)
    st, hdr, data = chat()
    check("kill switch: greedy requests unaffected", st == 200 and last(r).get("has_sampling") is False)


# ---------------------------------------------------------------------------------------------- images
sys.path.insert(0, os.path.dirname(os.path.abspath(a.front)))
import base64, io  # noqa: E402,E401


def png_url(w, h, color, mark=(0, 0, 0)):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), color)
    ImageDraw.Draw(im).rectangle([w // 4, h // 4, w // 2, h // 2], fill=mark)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def img_chat(urls, text="What is in this image?", extra=None, stream=False, part_extra=None):
    parts = []
    for u in urls:
        p = {"type": "image_url", "image_url": {"url": u}}
        if part_extra:
            p["image_url"].update(part_extra)
        parts.append(p)
    parts.append({"type": "text", "text": text})
    body = {"model": NAME, "messages": [{"role": "user", "content": parts}], "max_tokens": 8, "stream": stream,
            "temperature": 0}
    body.update(extra or {})
    st, hdr, data = req("POST", "/v1/chat/completions", body)
    return st, hdr, (sse_text(data) if stream and st == 200 else data)


RED = png_url(448, 448, (220, 30, 30))
BLUE = png_url(448, 448, (30, 70, 210))


def config_images(r):
    m0 = metrics()
    st, hdr, data = img_chat([RED])
    puts, b = r.puts(), last(r)
    usage = json.loads(data).get("usage", {}) if st == 200 else {}
    check("an image request: 200, one rgb8 upload of 256 rows, 256 identity tokens in the begin",
          st == 200 and len(puts) == 1 and puts[0]["format"] == "rgb8" and puts[0]["tokens"] == 256 and
          not puts[0]["rejected"] and b.get("media_tokens") == 256, "%s %s %s" % (st, puts, b))
    check("usage counts the image's tokens", usage.get("prompt_tokens", 0) > 256, str(usage))
    first_len = usage.get("prompt_tokens", 0)
    st, hdr, data = img_chat([RED])
    b = last(r)
    check("the same image again: no upload, the prefix kept through the image",
          st == 200 and len(r.puts()) == 1 and b.get("keep", 0) >= 256, "%s keep %s" % (len(r.puts()), b.get("keep")))
    st, hdr, data = img_chat([BLUE])
    b = last(r)
    check("a same-size different image: uploaded, nothing reused past the image start",
          st == 200 and len(r.puts()) == 2 and b.get("keep", 999) < 256 and b.get("media_tokens") == 256,
          "%s keep %s" % (len(r.puts()), b.get("keep")))
    st, hdr, data = img_chat([RED, BLUE], "Compare the two images.")
    b = last(r)
    check("two images: both rows sent (512 identity tokens), no new upload", st == 200 and b.get("media_tokens") == 512
          and len(r.puts()) == 2, "%s %s" % (b, len(r.puts())))
    big = png_url(1024, 768, (240, 240, 240))
    st, hdr, data = img_chat([big], part_extra={"max_image_tokens": 64})
    puts = r.puts()
    check("a part's max_image_tokens lowers the budget", st == 200 and puts[-1]["tokens"] <= 64, str(puts[-1:]))
    n = len(r.begins())
    for what, args in (("a literal <|image|> in the text", ([RED], "Look: <|image|>")),
                       ("a non-data URL", (["http://example.invalid/a.png"],))):
        st, _, _ = img_chat(*args)
        check("%s -> 400, nothing sent" % what, st == 400 and len(r.begins()) == n, str(st))
    body = {"model": NAME, "messages": [{"role": "user", "content": [
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}, {"type": "text", "text": "hi"}]}],
        "max_tokens": 4}
    st, _, _ = req("POST", "/v1/chat/completions", body)
    check("a video part -> 400", st == 400 and len(r.begins()) == n, str(st))
    st, _, _ = img_chat([RED, BLUE, RED])
    check("--max-images 2: three images -> 400", st == 400 and len(r.begins()) == n, str(st))
    st, hdr, (txt, done) = img_chat([RED], stream=True)
    check("an image request streams to [DONE]", st == 200 and done)
    m1 = metrics()
    check("image metrics count images and tokens", m1.get("mirage:images_total", 0) - m0.get("mirage:images_total", 0)
          >= 6 and m1.get("mirage:image_tokens_total", 0) > m0.get("mirage:image_tokens_total", 0) and
          m1.get("mirage:media_uploads_total", 0) >= 3, str({k: v for k, v in m1.items() if "image" in k or "media" in k}))
    st, hdr, data = chat()
    b = last(r)
    check("a text request with media on: no upload, no identity tokens", st == 200 and b.get("media_tokens") == 0)


def config_embed(r, oracle):
    import glm_media
    canvas = glm_media.canvas_of(glm_media.load_image(base64.b64decode(RED.split(",", 1)[1]), 10 ** 7))
    with open(os.path.join(oracle, canvas.key + ".bf16"), "wb") as f:
        f.write(bytes(range(256)) * (canvas.tokens * glm_media.HIDDEN * 2 // 256))
    st, hdr, data = img_chat([RED])
    puts = r.puts()
    check("embed_bf16: the oracle rows uploaded under the canvas key", st == 200 and len(puts) == 1 and
          puts[0]["format"] == "embed_bf16" and puts[0]["bytes"] == canvas.tokens * 8192 and not puts[0]["rejected"],
          "%s %s" % (st, puts))
    n = len(r.begins())
    st, _, data = img_chat([BLUE])
    check("embed_bf16: an image without oracle rows -> 400, nothing sent", st == 400 and len(r.begins()) == n,
          "%s %s" % (st, data[:200]))


def config_no_media(r):
    n = len(r.begins())
    st, _, _ = img_chat([RED])
    check("an engine without media: an image request -> 400, nothing sent", st == 400 and len(r.begins()) == n, str(st))


run_config("default", [], None, config_default)
run_config("model", ["--sampling-defaults", "model"], None, config_model)
run_config("strict", ["--strict-sampling"], None, config_strict)
run_config("bad-echo", [], {"FAKE_BAD_ECHO": "1"}, config_bad_echo)
run_config("kill-switch", [], {"FAKE_NO_SAMPLING": "1"}, config_kill_switch)
media_dir = tempfile.mkdtemp(prefix="front-smoke-media-")
run_config("images", ["--max-images", "2"], {"FAKE_MEDIA": "1", "FAKE_MEDIA_DIR": media_dir}, config_images)
oracle = tempfile.mkdtemp(prefix="front-smoke-oracle-")
run_config("embed-oracle", ["--media-oracle-dir", oracle],
           {"FAKE_MEDIA": "1", "FAKE_MEDIA_DIR": media_dir, "FAKE_MEDIA_FORMATS": "embed_bf16"},
           lambda r: config_embed(r, oracle))
run_config("no-media", [], None, config_no_media)
failed = [n for n, ok in results if not ok]
print("front smoke: %s (%d checks, %d failed)%s" % ("PASS" if not failed else "FAIL", len(results), len(failed),
                                                     "" if not failed else ": " + "; ".join(failed)), flush=True)
sys.exit(0 if not failed else 1)
