#!/usr/bin/env python3
"""Serving checks of the GLM media path over the cursor protocol (schema 3), greedy, against glm_engine
--serve-session started by serve_tp4.sh (stdin / stdout; MIRAGE_GLM53_MEDIA_EMBED_INPUT=1 on every rank) or any
SERVE_CMD (e.g. fake_engine.py with FAKE_MEDIA=1 for a local run). Images are the reference tower rows (embed_bf16) of
vision_prompts.py's entries; a payload file goes to the engine's media directory (STAGE_HOST=host: through ssh, the
engine runs there with --ipc=host; else locally) and is removed after the answer.

  serve_media_client.py PROMPTS.json ROWS_DIR OUT.json [serve_tp4.sh args...]

MEDIA_FORMAT=rgb8 (phase 2: the engine's native tower, MIRAGE_GLM53_MEDIA=1 on every rank): images are their uint8
canvases instead, ROWS_DIR/canvas/<canvas key>.rgb (vision_ref.py --rows-only --write-canvases / vision_prompts.py
--canvas-out); the capability must list rgb8.

Turns (vision-design §7.2 G6) and the checks they print as "CHECK name: PASS|FAIL":
  a  follow-up: shapes, then its whole history + more tokens: the second turn reuses everything (past the image)
  b  same-size images: swap-red, then swap-blue (same 448 x 448 layout and text): nothing is reused past the image
     start, and the answers differ
  c  restore across an image: count (a rollback point before the image), then count's image with another question:
     the engine restores the snapshot before the image and replays the image; that turn equals a recompute (keep 0)
  d  cancel inside an image prefill: text (1,196-row image) cancelled after one 64-token advance, then the same
     prompt equals its recompute
  e  a prompt that ends inside an image (its last token is an image row run alone): served, no error
  p  protocol: a re-upload is cached with the same base, a payload whose key differs is refused, an unregistered
     identity token is refused at begin; the connection stays usable after each
  i  IDLE_S=N (optional): N seconds idle with images in the history, then text again equals its first answer
OUT.json: {"results": [{"turn", "entry", "tokens", "reused", "keep", "prompt_len", ...}], "checks": {...}};
"entry" names the vision_prompts entry a fresh turn ran (vision_tf.py analyze --serve compares the batch argmax)."""
import hashlib
import json
import os
import subprocess
import sys
import time

if len(sys.argv) < 4:
    sys.exit(__doc__)
prompts = json.load(open(sys.argv[1]))
rows_dir, out_path = sys.argv[2], sys.argv[3]
here = os.path.dirname(os.path.abspath(__file__))
cmd = os.environ["SERVE_CMD"].split() if os.environ.get("SERVE_CMD") else [here + "/serve_tp4.sh"] + sys.argv[4:]
NEW = int(os.environ.get("NEW", "32"))
STAGE_HOST = os.environ.get("STAGE_HOST", "")
IDLE_S = int(os.environ.get("IDLE_S", "0"))
EOS = [154820, 154827, 154829]
IDENTITY_BASE = 1 << 31
IMAGE_TOKEN, END_IMAGE = 154854, 154831
entries = {e["id"]: e for e in prompts["entries"]}
images = prompts["images"]

proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
seq = 0
results, checks = [], {}


def send(doc):
    global seq
    seq += 1
    proc.stdin.write((json.dumps(dict(doc, schema_version=3, sequence=seq), separators=(",", ":")) + "\n").encode())


def recv():
    line = proc.stdout.readline()
    if not line:
        raise SystemExit("backend closed")
    return json.loads(line)


def check(name, ok, detail=""):
    checks[name] = bool(ok)
    print("CHECK %s: %s%s" % (name, "PASS" if ok else "FAIL", "" if ok and not detail else "  -- %s" % detail),
          flush=True)


def digest_of(tokens):
    d = 0xCBF29CE484222325
    for t in tokens:
        v = t & 0xFFFFFFFF
        for shift in (0, 8, 16, 24):
            d ^= (v >> shift) & 0xFF
            d = (d * 0x100000001B3) & ((1 << 64) - 1)
    return "%016x" % d


ready = recv()
assert ready.get("event") == "backend_ready", ready
caps = ready["capabilities"]
send({"op": "hello", "capabilities": caps})
assert recv().get("event") == "hello_ack"
multi = caps.get("max_output_tokens", 0)
media = caps.get("media")
FORMAT = os.environ.get("MEDIA_FORMAT", "embed_bf16")
if FORMAT not in ("embed_bf16", "rgb8"):
    sys.exit("MEDIA_FORMAT must be embed_bf16 or rgb8")
check("capability", media and FORMAT in media.get("formats", []), "media capability: %s" % media)
if not media:
    sys.exit(1)


def stage(key, payload):
    path = os.path.join(media["dir"], key)
    if STAGE_HOST:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "mirage@" + STAGE_HOST,
                        "umask 077 && mkdir -p %s && cat > %s.tmp && mv %s.tmp %s" % (media["dir"], path, path, path)],
                       input=payload, check=True)
    else:
        os.makedirs(media["dir"], mode=0o700, exist_ok=True)
        with open(path + ".tmp", "wb") as f:
            f.write(payload)
        os.replace(path + ".tmp", path)
    return path


def unstage(path):
    if STAGE_HOST:
        subprocess.run(["ssh", "-o", "BatchMode=yes", "mirage@" + STAGE_HOST, "rm -f %s" % path], check=False)
    else:
        try:
            os.unlink(path)
        except OSError:
            pass


def media_key(fmt, tokens, h, w, grid, payload):  # glm_media.media_key / media_core.h key_header
    m = hashlib.sha256(b"mirage-media-v1|%s|%d|%d|%d|%d|%d|%d|" % (fmt.encode(), tokens, h, w, grid[0], grid[1], grid[2]))
    m.update(payload)
    return m.hexdigest()


bases = {}


def put(name, corrupt=False):
    """media_put of an image's rows -> the ack / rejection event."""
    info = images[name]
    rel = info["rows"] if FORMAT == "embed_bf16" else "canvas/%s.rgb" % info["canvas_key"]
    with open(os.path.join(rows_dir, rel), "rb") as f:
        payload = f.read()
    if corrupt:  # a key the engine does not know (of a modified payload) over a file that does not hash to it
        key = media_key(FORMAT, info["tokens"], info["height"], info["width"], info["grid"],
                        payload[:-1] + bytes([payload[-1] ^ 1]))
    else:
        key = media_key(FORMAT, info["tokens"], info["height"], info["width"], info["grid"], payload)
    path = stage(key, payload)
    try:
        send({"op": "media_put", "media": {"sha256": key, "format": FORMAT, "tokens": info["tokens"],
                                           "height": info["height"], "width": info["width"],
                                           "grid_thw": info["grid"], "bytes": len(payload)}})
        ev = recv()
    finally:
        unstage(path)
    if ev.get("event") == "media_ack" and not corrupt:
        bases[name] = ev["base"]
    return ev


def filled(entry_id):
    e = entries[entry_id]
    ids = list(e["ids"])
    for (start, n), name in zip(e["spans"], e["images"]):
        if name not in bases:
            ev = put(name)
            if ev.get("event") != "media_ack":
                raise SystemExit("media_put of %s refused: %s" % (name, ev))
        ids[start:start + n] = range(IDENTITY_BASE + bases[name], IDENTITY_BASE + bases[name] + n)
    return ids


history = []


def turn(name, prompt, keep=None, points=(), entry=None, cancel_after=0, budget=4096, expect_reject=False):
    """One request; keep None = the longest common prefix with the history (as the front)."""
    global history
    if keep is None:
        keep = 0
        while keep < len(history) and keep < len(prompt) - 1 and history[keep] == prompt[keep]:
            keep += 1
    rid = name
    doc = {"op": "begin", "request_id": rid, "slot": 0, "keep": keep, "keep_digest": digest_of(prompt[:keep]),
           "append": prompt[keep:], "eos_ids": EOS, "max_new_tokens": NEW}
    pts = sorted({p for p in points if keep <= p < len(prompt)})[:16]
    if pts:
        doc["rollback_points"] = pts
    send(doc)
    ev = recv()
    if ev.get("event") != "accepted":
        if expect_reject:
            return None
        raise SystemExit("turn %s rejected: %s" % (name, ev))
    toks, done, advances, t0 = [], None, 0, time.time()
    while done is None:
        if cancel_after and advances >= cancel_after:
            send({"op": "cancel", "request_id": rid})
        else:
            adv = {"op": "advance", "request_id": rid, "max_input_tokens": budget}
            if multi:
                adv["max_output_tokens"] = multi
            send(adv)
        advances += 1
        while True:
            ev = recv()
            e = ev.get("event")
            if e == "token":
                toks.append(ev["token"])
            elif e == "yield":
                break
            elif e == "done":
                done = ev
                break
            elif e in ("rejected", "error"):
                raise SystemExit("turn %s: %s" % (name, ev))
    pos = done.get("position")
    history = (prompt + toks)[:pos] if isinstance(pos, int) else []
    r = {"turn": name, "entry": entry, "tokens": toks, "reused": done.get("reused"), "keep": keep,
         "prompt_len": len(prompt), "stop": done.get("stop"), "position": pos, "seconds": round(time.time() - t0, 2)}
    results.append(r)
    print("turn %-16s prompt %5d keep %5d reused %5s -> %d tokens (%s) %.1f s  %s" % (
        name, len(prompt), keep, done.get("reused"), len(toks), done.get("stop"), r["seconds"], toks[:12]), flush=True)
    return r


def end_of_image(entry_id):
    e = entries[entry_id]
    start, n = e["spans"][0]
    return start + n  # the <|end_of_image|> position


# a: follow-up reuse
p1 = filled("shapes")
r1 = turn("a1-shapes", p1, entry="shapes")
r2 = turn("a2-followup", p1 + r1["tokens"] + list(entries["bars"]["reference_ids"] or [11, 12, 13]))
check("a_followup_reuses_the_image", r2["reused"] >= len(p1) + len(r1["tokens"]) - 1 and
      r2["reused"] > end_of_image("shapes"), "reused %s of %d" % (r2["reused"], len(p1) + len(r1["tokens"])))
# b: same-size different images
pr, pb = filled("swap-red"), filled("swap-blue")
start_b = entries["swap-blue"]["spans"][0][0]
rr = turn("b1-red", pr, entry="swap-red")
rb = turn("b2-blue", pb, entry="swap-blue")
check("b_same_size_images_share_nothing_past_the_image_start", rb["reused"] <= start_b and pr[:start_b] == pb[:start_b]
      and pr[start_b] != pb[start_b], "reused %s, image start %d" % (rb["reused"], start_b))
check("b_answers_differ", rr["tokens"] != rb["tokens"], "red %s / blue %s" % (rr["tokens"][:6], rb["tokens"][:6]))
# c: restore below an image, replay through it == recompute
pc = filled("count")
c_start, c_end = entries["count"]["spans"][0][0], end_of_image("count")
# keep 0: the point before the image lies in the appended prompt, so the engine snapshots there (a point below the kept
# prefix would be ignored and the next turn would recompute from 0, which proves nothing)
rc = turn("c1-count", pc, keep=0, points=[c_start - 1], entry="count")
tail = entries["tiny-red"]["ids"][end_of_image("tiny-red") + 1:]
pc2 = pc[:c_end + 1] + tail
rc2 = turn("c2-new-question", pc2)
rc3 = turn("c3-recompute", pc2, keep=0)
check("c_restore_lands_on_the_point_before_the_image", rc2["reused"] == c_start - 1,
      "restored to %s, the point before the image is %d" % (rc2["reused"], c_start - 1))
check("c_restore_across_an_image_equals_recompute", rc2["tokens"] == rc3["tokens"],
      "%s vs %s" % (rc2["tokens"][:8], rc3["tokens"][:8]))
# d: cancel inside an image prefill, then the same prompt == its recompute
pt = filled("text")
rd = turn("d1-cancelled", pt, budget=64, cancel_after=1)
rd2 = turn("d2-again", pt, entry="text")
rd3 = turn("d3-recompute", pt, keep=0)
check("d_cancel_inside_an_image_then_repeat_equals_recompute",
      rd["stop"] == "cancelled" and rd2["tokens"] == rd3["tokens"] and rd2["tokens"],
      "stop %s; %s vs %s" % (rd["stop"], rd2["tokens"][:8], rd3["tokens"][:8]))
# e: a prompt whose last token is an image row that runs alone (1,025 tokens: 1,024 + 1)
t_start = entries["text"]["spans"][0][0]
if t_start < 1024 < end_of_image("text"):
    re_ = turn("e1-ends-in-image", pt[:1025], keep=0)
    check("e_prompt_ending_inside_an_image_is_served", re_["tokens"] and re_["stop"] in ("eos", "max_new_tokens"),
          "%s" % re_["tokens"][:8])
# p: protocol
ev = put("shapes")
check("p_reupload_is_cached_with_the_same_base", ev.get("event") == "media_ack" and ev.get("cached") is True and
      ev.get("base") == bases["shapes"], "%s" % ev)
ev = put("count", corrupt=True)
check("p_a_payload_whose_key_differs_is_refused", ev.get("event") == "media_rejected", "%s" % ev)
bogus = [10, 11, IDENTITY_BASE + 100_000_000, 12]
check("p_unregistered_identity_token_refused", turn("p1-bogus", bogus, keep=0, expect_reject=True) is None)
rp = turn("p2-after-refusals", pr, entry=None)
check("p_connection_usable_after_refusals", rp["tokens"] == rr["tokens"], "%s vs %s" % (rp["tokens"][:6], rr["tokens"][:6]))


def write_out():
    with open(out_path, "w") as f:
        json.dump({"results": results, "checks": checks, "bases": bases}, f, indent=1)


# i: idle with images in the history. OUT.json is written first, so a failure here keeps every earlier result (the
# window's self-consistency batch reads them); a backend that dies in the idle gap fails this check, not the script.
if IDLE_S > 0:
    write_out()
    print("idle %d s with images in the history" % IDLE_S, flush=True)
    time.sleep(IDLE_S)
    try:
        ri = turn("i1-after-idle", pt, keep=0)
        check("i_after_idle_equals_before", ri["tokens"] == rd3["tokens"],
              "%s vs %s" % (ri["tokens"][:8], rd3["tokens"][:8]))
    except (SystemExit, OSError, ValueError) as ex:  # recv: SystemExit("backend closed"); send: BrokenPipeError
        check("i_after_idle_equals_before", False, "the turn after the idle gap failed: %s" % (ex,))
write_out()
failed = [k for k, v in checks.items() if not v]
print("serve_media_client: %s (%d checks, %d failed)" % ("PASS" if not failed else "FAIL", len(checks), len(failed)),
      flush=True)
try:
    proc.stdin.close()
except OSError:
    pass
try:
    proc.wait(timeout=120)
except subprocess.TimeoutExpired:
    proc.kill()
sys.exit(0 if not failed else 1)
