#!/usr/bin/env python3
"""The GLM front's environment, old image against new (roadmap #6): digests only, never a rendered prompt or decoded
text. Run it in each image (CPU only, --network none), then compare:
  env_parity.py run --model /model --front-dir D --out X.json [--images DIR]
  env_parity.py compare A.json B.json [--allow python]     exit 0 iff IDENTICAL
Items (each a SHA-256 over JSON):
  tok.*        the model's tokenizer: encode (no specials / the front's completions call), decode (skip specials or
               not) and the front's Detok deltas, over parser_parity.py's texts plus multilingual / whitespace / special
               token strings
  tmpl.*       the front's chat_prompt call: glm_media.convert_messages, then apply_chat_template(messages, tools,
               chat_template = chat_template.jinja read as the front reads it (the default encoding),
               add_generation_prompt, tokenize, enable_thinking default true) -> token ids; tools, tool history,
               images, thinking on / off, non-ASCII; an exception's type when it raises
  media.*      glm_media's canvases: decode_data_url, load_image, canvas_of, the rgb8 payload (bytes, tokens, grid)
               for synthetic images (PNG, JPEG, RGBA, palette, EXIF-rotated, tiny, huge-aspect) and DIR's files
  pkgver/rec   per distribution of the image lock (requirements.glm.txt): its version, and the digest of its RECORD
               (installed files and their hashes; the installer's bookkeeping and the console scripts, whose
               shebang names the interpreter, excluded)
  py.*         interpreter version, UTF-8 mode, the default / filesystem encodings, the time zone
D holds the glm_front.py (Detok) and glm_media.py under test; parser_parity.py comes from this file's directory."""
import argparse
import base64
import hashlib
import importlib.util
import io
import json
import locale
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DISTS = ["annotated-doc", "annotated-types", "anyio", "certifi", "click", "fastapi", "filelock", "fsspec", "h11",
         "hf-xet", "httpcore", "httpx", "huggingface-hub", "idna", "jinja2", "markdown-it-py", "markupsafe", "mdurl",
         "numpy", "opentelemetry-api", "packaging", "pillow", "pydantic", "pydantic-core", "pygments", "pyyaml",
         "regex", "rich", "safetensors", "shellingham", "starlette", "tokenizers", "tqdm", "transformers", "typer",
         "typing-extensions", "typing-inspection", "uvicorn", "uvloop", "websockets"]
BOOKKEEPING = ("INSTALLER", "REQUESTED", "RECORD", "direct_url.json", "uv_cache.json", "uv_build.json")


def h(x):
    return hashlib.sha256(json.dumps(x, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:24]


def load_front(front_dir):
    sys.path.insert(0, front_dir)
    import glm_media
    spec = importlib.util.spec_from_file_location("glm_front_under_test", os.path.join(front_dir, "glm_front.py"))
    gf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gf)
    return gf, glm_media


def texts():
    sys.path.insert(0, HERE)
    import parser_parity as pp
    out = {"pp:" + k: v[0] for k, v in sorted(pp.TEXTS.items())}
    out.update({
        "ml:zh": "你好，世界！今天天气怎么样？", "ml:ja": "こんにちは、世界。カタカナ・ひらがな", "ml:ko": "안녕하세요 세계",
        "ml:ar": "مرحبا بالعالم", "ml:ru": "Привет, мир", "ml:emoji": "👍🏽 👨‍👩‍👧 🇯🇵 ❤️", "ml:math": "∑ᵢ xᵢ² ≤ ∞, √2 ≈ 1.414",
        "ws:spaces": "  leading and trailing  ", "ws:tabs": "\tindent\n\n\nnewlines\r\n", "ws:empty": "",
        "code": "def f(x):\n    return {'a': [1, 2, 3]}  # comment\n", "special": "<|user|>hi<|assistant|><|endoftext|>",
        "special2": "[gMASK]<sop><|system|>sys<|observation|><|image|>", "json": '{"k": "v\\n", "n": -1.5e3}',
        "long": "word " * 600})
    return out


MESSAGES = {
    "user": [{"role": "user", "content": "What is 2 + 2?"}],
    "system-user": [{"role": "system", "content": "You are terse."}, {"role": "user", "content": "Hi"}],
    "multi-turn": [{"role": "user", "content": "Name a prime."}, {"role": "assistant", "content": "7"},
                   {"role": "user", "content": "Another one?"}],
    "reasoning-history": [{"role": "user", "content": "Q1"},
                          {"role": "assistant", "content": "A1", "reasoning_content": "thought about Q1"},
                          {"role": "user", "content": "Q2"}],
    "tool-history": [{"role": "user", "content": "Weather in Paris?"},
                     {"role": "assistant", "content": "", "tool_calls": [
                         {"id": "call_1", "type": "function",
                          "function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}}]},
                     {"role": "tool", "tool_call_id": "call_1", "content": '{"temp": 18}'},
                     {"role": "user", "content": "And tomorrow?"}],
    "tool-history-dict-args": [{"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [
        {"id": "c", "type": "function", "function": {"name": "f_types", "arguments": {"i": 3, "s": "é"}}}]},
        {"role": "tool", "content": "ok"}],
    "non-ascii": [{"role": "user", "content": "请用中文回答：天空为什么是蓝色的？😀"}],
    "parts": [{"role": "user", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "two"}]}],
    "empty": [{"role": "user", "content": ""}],
    "long": [{"role": "user", "content": "lorem ipsum " * 500}],
}


def images():
    """name -> data URL bytes of synthetic images (made here with Pillow: encoder parity is part of what is tested)."""
    from PIL import Image, ImageDraw
    out = {}

    def enc(img, fmt, **kw):
        b = io.BytesIO()
        img.save(b, fmt, **kw)
        return b.getvalue()

    img = Image.new("RGB", (320, 200), (250, 250, 250))
    d = ImageDraw.Draw(img)
    d.ellipse((20, 20, 120, 120), fill=(220, 30, 30))
    d.rectangle((150, 40, 230, 120), fill=(30, 60, 220))
    d.polygon([(260, 150), (300, 60), (310, 170)], fill=(30, 160, 60))
    out["shapes.png"] = ("image/png", enc(img, "PNG"))
    out["shapes.jpg"] = ("image/jpeg", enc(img, "JPEG", quality=90))
    rgba = Image.new("RGBA", (97, 61), (0, 0, 0, 0))
    ImageDraw.Draw(rgba).ellipse((5, 5, 90, 55), fill=(255, 128, 0, 160))
    out["rgba.png"] = ("image/png", enc(rgba, "PNG"))
    out["palette.png"] = ("image/png", enc(img.convert("P", palette=Image.ADAPTIVE, colors=16), "PNG"))
    out["gray.png"] = ("image/png", enc(img.convert("L"), "PNG"))
    exif = Image.Exif()
    exif[0x0112] = 6  # orientation: rotate 90
    out["exif6.jpg"] = ("image/jpeg", enc(img, "JPEG", quality=85, exif=exif.tobytes()))
    out["tiny.png"] = ("image/png", enc(Image.new("RGB", (3, 3), (9, 99, 199)), "PNG"))
    out["wide.png"] = ("image/png", enc(Image.new("RGB", (2400, 40), (120, 10, 200)), "PNG"))
    big = Image.new("RGB", (1600, 1200))
    big.putdata([((x * 7) % 256, (y * 3) % 256, (x + y) % 256) for y in range(1200) for x in range(1600)])
    out["big.png"] = ("image/png", enc(big, "PNG"))
    out["big.jpg"] = ("image/jpeg", enc(big, "JPEG", quality=95))
    return out


def dist_record(name):
    from importlib import metadata
    try:
        d = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return {"missing": True}
    rows = []
    for f in d.files or []:
        p = str(f)
        if "__pycache__" in p or p.split("/")[-1] in BOOKKEEPING or p.endswith(".pyc") or p.startswith("../"):
            continue  # bookkeeping, bytecode, and files outside site-packages (console scripts: their shebang names
            #           the interpreter's path, which differs between images by design)
        rows.append([p, f.hash.value if f.hash else None])
    return {"version": d.version, "files": len(rows), "record": h(sorted(rows))}


def cmd_run(a):
    from transformers import AutoTokenizer
    gf, gm = load_front(a.front_dir)
    tok = AutoTokenizer.from_pretrained(a.model)
    with open(os.path.join(a.model, "chat_template.jinja")) as fh:  # as glm_front.py: the default encoding
        template = fh.read()
    items = {}
    for name, t in texts().items():
        try:
            ids = tok.encode(t, add_special_tokens=False)
            full = tok(t)["input_ids"]
            items["tok.encode:" + name] = h(ids)
            items["tok.call:" + name] = h(list(full))
            items["tok.decode-skip:" + name] = h(tok.decode(ids, skip_special_tokens=True))
            items["tok.decode-keep:" + name] = h(tok.decode(ids, skip_special_tokens=False))
            for skip in (True, False):
                d = gf.Detok(tok, skip)
                items["tok.detok-%s:%s" % ("skip" if skip else "keep", name)] = h([d.push(x) for x in ids])
        except Exception as ex:  # noqa: BLE001
            items["tok.error:" + name] = type(ex).__name__
    sys.path.insert(0, HERE)
    import parser_parity as pp
    tool_sets = {"none": None, "weather": pp.TOOLSETS["weather"], "multi": pp.TOOLSETS["multi"],
                 "schemas": pp.TOOLSETS["schemas"]}
    imgs = images()
    url = lambda k: "data:%s;base64,%s" % (imgs[k][0], base64.b64encode(imgs[k][1]).decode())  # noqa: E731
    msgs = dict(MESSAGES)
    msgs["image"] = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url("shapes.png")}},
                                                  {"type": "text", "text": "List the shapes."}]}]
    msgs["two-images"] = [{"role": "user", "content": [{"type": "text", "text": "Compare"},
                                                       {"type": "image_url", "image_url": {"url": url("tiny.png")}},
                                                       {"type": "image_url", "image_url": {"url": url("rgba.png")}}]}]
    for mname, m in msgs.items():
        for tname, tools in tool_sets.items():
            for kw in ({}, {"enable_thinking": False}, {"enable_thinking": True}):
                key = "tmpl:%s|tools=%s|%s" % (mname, tname, json.dumps(kw, sort_keys=True))
                kwargs = dict(kw)
                kwargs.setdefault("enable_thinking", True)  # glm_front.py DEFAULT_TEMPLATE_KWARGS
                try:
                    messages, image_list = gm.convert_messages(m)
                    ids = tok.apply_chat_template(messages, tools=tools, chat_template=template,
                                                  add_generation_prompt=True, tokenize=True, **kwargs)
                    ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
                    items[key] = h([ids, len(image_list)])
                except Exception as ex:  # noqa: BLE001
                    items[key] = "raised " + type(ex).__name__
    extra = {}
    if a.images:
        for f in sorted(os.listdir(a.images)):
            p = os.path.join(a.images, f)
            if os.path.isfile(p) and f.lower().endswith((".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp")):
                extra["dir:" + f] = ("image/" + f.rsplit(".", 1)[1].lower(), open(p, "rb").read())
    for name, (mime, data) in list(imgs.items()) + list(extra.items()):
        items["media.input:" + name] = hashlib.sha256(data).hexdigest()[:24]
        for cap in (gm.MAX_TOKENS, 256, 16):
            key = "media.canvas:%s|cap=%d" % (name, cap)
            try:
                u = "data:%s;base64,%s" % (mime, base64.b64encode(data).decode())
                image = gm.load_image(gm.decode_data_url(u, 32 << 20), 64_000_000)
                item = gm.MediaItem(gm.canvas_of(image, cap), None)
                fmt, payload = item.payload({"rgb8"})
                items[key] = h([fmt, item.tokens, item.height, item.width, list(item.grid),
                                hashlib.sha256(payload).hexdigest()])
            except Exception as ex:  # noqa: BLE001
                items[key] = "raised " + type(ex).__name__
    for name in DISTS:  # the version must match; the RECORD digest (the wheel build) is reported (compare --allow)
        r = dist_record(name)
        items["pkgver:" + name] = r.get("version", "missing")
        items["pkgrec:" + name] = r.get("record", "missing")
    info = {"python": sys.version, "utf8_mode": sys.flags.utf8_mode,
            "preferred_encoding": locale.getpreferredencoding(False), "fs_encoding": sys.getfilesystemencoding(),
            "tz": [time.tzname, time.timezone, os.environ.get("TZ")]}
    items["py.version"] = sys.version.split()[0]
    for k in ("utf8_mode", "preferred_encoding", "fs_encoding", "tz"):
        items["py." + k] = h(info[k])
    pkgs = {n: dist_record(n) for n in DISTS}
    json.dump({"info": info, "packages": pkgs, "items": items}, open(a.out, "w"), indent=0, sort_keys=True)
    groups = {}
    for k in items:
        g = k.split(":")[0].split(".")[0]
        groups[g] = groups.get(g, 0) + 1
    print("env parity: %d items (%s) -> %s" % (len(items), ", ".join("%s %d" % kv for kv in sorted(groups.items())),
                                               a.out))
    return 0


def cmd_compare(a):
    A, B = json.load(open(a.a)), json.load(open(a.b))
    ia, ib = A["items"], B["items"]
    allow = set(a.allow or [])
    diff = sorted(k for k in set(ia) | set(ib) if ia.get(k) != ib.get(k))
    hard = [k for k in diff if not any(k.startswith(p) for p in allow)]
    for k in diff:
        print("%s %s: %s vs %s" % ("DIFF" if k in hard else "diff (allowed)", k, ia.get(k), ib.get(k)))
        if k.startswith("pkgrec:") or k.startswith("pkgver:"):
            n = k.split(":", 1)[1]
            print("    A %s\n    B %s" % (A["packages"].get(n), B["packages"].get(n)))
    print("A python %s, B python %s" % (A["info"]["python"], B["info"]["python"]))
    v = "env parity: %s (%d items, %d differ%s)" % ("IDENTICAL" if not hard else "DIFFER", len(set(ia) | set(ib)),
                                                   len(hard), ", %d allowed" % (len(diff) - len(hard)) if diff != hard
                                                   else "")
    print(v)
    return 0 if not hard else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", required=True)
    p.add_argument("--front-dir", default=HERE)
    p.add_argument("--out", required=True)
    p.add_argument("--images")
    p = sub.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--allow", action="append", help="item prefixes allowed to differ (reported), e.g. pkgrec:")
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
