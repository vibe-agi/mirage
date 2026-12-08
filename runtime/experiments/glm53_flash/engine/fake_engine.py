#!/usr/bin/env python3
"""A stand-in for glm_engine --serve-session (cursor protocol, schema 3) for testing its clients without GPUs:
glm_front.py (TCP, as --serve-socket), serve_client.py / serve_paths.py (stdio, as serve_tp4.sh). One slot whose history
is a token list: a request keeps a prefix (digest-checked), appends its prompt and generates. The next token is a pure
function of (prefix, sampling, absolute position) -- the SamplingParams contract -- so the clients' reproducibility,
path, continuation and recompute checks hold. Sampling fields are validated like the engine's wire parser
(session_wire_fields.hpp) and a sampled begin is rejected when the capability is off, as SessionEngine::begin does.

  fake_engine.py                       stdio (backend_ready first, as glm_engine on stdin / stdout)
  fake_engine.py --port P [--log F]    loopback TCP, one client at a time, the history kept across connections; F gets
                                       one JSON line per begin (keep, prompt length, max_new_tokens, sampling): no token
                                       ids, so nothing of a rendered prompt is recorded
Env: FAKE_NO_SAMPLING=1 (the kill switch: no capability), FAKE_BAD_ECHO=1 (done echoes another temperature: the front's
echo check must count it), FAKE_BREAK=continuation (the draw depends on the request's start: breaks the contract).
Media (roadmap #4): FAKE_MEDIA=1 advertises the media capability (FAKE_MEDIA_FORMATS, default embed_bf16,rgb8;
FAKE_MEDIA_DIR, default a fresh temporary directory) and answers media_put like glm_engine: the payload file
DIR/<sha256> is read and its key recomputed here independently (the media_core.h header), an item keeps one base for
the process lifetime (a re-upload is cached), and a begin admits a token >= 2^31 only as a row of a registered item.
FAKE_MEDIA_FORGET=1: the first begin that uses media is refused as an evicted item would be (the front must upload
again and retry); FAKE_MEDIA_BAD_EPOCH=1: acks carry another epoch than the capability. FAKE_SALT=N: another
deterministic token function (a stand-in for a regressed build).
Slots (roadmap #3): FAKE_SLOTS=N advertises N slots (capabilities max_active and slots, as glm_engine --slots N), each
with its own history, and serves up to N live cursors at once (begin names the slot; advance / cancel the request);
unset, the capabilities are exactly as before (one slot). Like the engine's cursor service, the fake ends the connection
on a protocol failure: a sequence or schema that differs, an advance / cancel of a request that is not live, a begin
while max_active cursors are live or with a live request's ID, an advance whose fields or budgets differ (D3:
max_output_tokens in [1, 16] required). FAKE_RUN_TOKENS=K: an advance consumes at most K prompt tokens (the engine's
max_run_tokens, 1,024); FAKE_ADVANCE_DELAY=S: each advance takes S seconds; FAKE_DIE_AT_ADVANCE=N: the process exits
(the connection drops) on its N-th advance; FAKE_REJECT_AT_ADVANCE=N: the N-th advance ends its request with a terminal
rejection (the cursor service's rejected event after a safe RequestRejected); FAKE_LOG_ADVANCES=1: the log also gets one
line per advance and cancel ("op" advance / cancel: request, slot, budgets, prompt tokens consumed and left, tokens
emitted, done)."""
import hashlib, json, math, os, random, socket, struct, sys, tempfile, time

V = 1000          # generated tokens are drawn below this
VOCAB = 154880    # prompt tokens: the GLM vocabulary (the engine's begin check)
BREAK = os.environ.get("FAKE_BREAK", "")
NO_SAMPLING = os.environ.get("FAKE_NO_SAMPLING") == "1"
BAD_ECHO = os.environ.get("FAKE_BAD_ECHO") == "1"
MEDIA = os.environ.get("FAKE_MEDIA") == "1"
SALT = int(os.environ.get("FAKE_SALT", "0"))  # another "model": every draw changes (rehearsals of a failing gate)"
SLOTS = int(os.environ.get("FAKE_SLOTS", "0"))  # 0: the legacy capabilities (one slot, no slots / max_active fields)
MAX_ACTIVE = max(1, SLOTS)
RUN_TOKENS = int(os.environ.get("FAKE_RUN_TOKENS", "0"))  # 0: an advance consumes up to its max_input_tokens
ADVANCE_DELAY = float(os.environ.get("FAKE_ADVANCE_DELAY", "0"))
DIE_AT_ADVANCE = int(os.environ.get("FAKE_DIE_AT_ADVANCE", "0"))
REJECT_AT_ADVANCE = int(os.environ.get("FAKE_REJECT_AT_ADVANCE", "0"))
LOG_ADVANCES = os.environ.get("FAKE_LOG_ADVANCES") == "1"
MULTI = 16        # capabilities.max_output_tokens (D3)
MAX_POSITIONS = 32768
IDENTITY_BASE = 1 << 31
MEDIA_CAPS = None
if MEDIA:
    MEDIA_CAPS = {"formats": [f for f in os.environ.get("FAKE_MEDIA_FORMATS", "embed_bf16,rgb8").split(",") if f],
                  "max_tokens_per_item": 16384, "identity_base": IDENTITY_BASE,
                  "epoch": "%016x" % random.getrandbits(64),
                  "dir": os.environ.get("FAKE_MEDIA_DIR") or tempfile.mkdtemp(prefix="fake-media-")}


def media_key(m, payload):  # media_core.h key_header + payload, written out independently of glm_media.py
    hdr = "mirage-media-v1|%s|%d|%d|%d|%d|%d|%d|" % (m["format"], m["tokens"], m["height"], m["width"],
                                                     m["grid_thw"][0], m["grid_thw"][1], m["grid_thw"][2])
    return hashlib.sha256(hdr.encode() + payload).hexdigest()


def fnv(words, h=0xCBF29CE484222325):
    for w in words:
        for s in (0, 8, 16, 24):
            h ^= (w >> s) & 0xFF
            h = (h * 0x100000001B3) & ((1 << 64) - 1)
    return h


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def wire_sampling(v):
    """session_wire_fields.hpp sampling_field: temperature required; top_p, top_k, seed optional; no other keys."""
    if not isinstance(v, dict) or "temperature" not in v or set(v) - {"temperature", "top_p", "top_k", "seed"}:
        return None, "sampling differs"
    t = v["temperature"]
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t) or not 0 <= t <= 1000:
        return None, "sampling.temperature must be in [0, 1000]"
    p = v.get("top_p", 1.0)
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 < p <= 1:
        return None, "sampling.top_p must be in (0, 1]"
    k, s = v.get("top_k", 0), v.get("seed", 0)
    for name, x, top in (("top_k", k, 2 ** 32 - 1), ("seed", s, 2 ** 64 - 1)):
        if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= top:
            return None, "sampling.%s differs" % name
    return {"temperature": f32(t), "top_p": f32(p), "top_k": k, "seed": s}, None


def next_token(prefix, sampling, start):
    h = fnv(prefix + ([SALT] if SALT else []))
    if sampling is None or not sampling["temperature"] > 0:
        return h % V
    key = [int(sampling["temperature"] * 1e6), int(sampling["top_p"] * 1e6), sampling["top_k"],
           sampling["seed"] & 0xFFFFFFFF, sampling["seed"] >> 32, len(prefix)]  # the drawn token's absolute position
    if BREAK == "continuation":
        key.append(start)
    return fnv(key, h) % V


class ProtocolError(ValueError):
    """A cursor-protocol failure: the engine's cursor service ends the connection (its protocol() checks)."""


class Slot:
    """The engine (the name is from when it had one slot): each slot's history, the live cursors (request ID -> its
    state; req: the last one begun), the media registry, the connection's command sequence."""

    def __init__(self, log_path=None):
        self.histories = [[] for _ in range(MAX_ACTIVE)]
        self.live, self.req, self.log_path = {}, None, log_path
        self.seq, self.advances = 0, 0
        self.items, self.next_base, self.forget = {}, 0, os.environ.get("FAKE_MEDIA_FORGET") == "1"
        self.forgotten = set()

    def connected(self):
        """A new client: its sequence starts at 1 and no cursor is live (the engine retires live cursors at EOF;
        the histories keep what they committed)."""
        self.seq = 0
        self.live.clear()

    def log(self, rec):
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps(rec) + "\n")

    def media_put(self, doc, out):
        m = doc.get("media") or {}
        need = {"sha256", "format", "tokens", "height", "width", "grid_thw", "bytes"}
        if set(m) != need or set(doc) - {"op", "schema_version", "sequence", "media"}:
            raise ValueError("media_put fields differ")  # a protocol failure: the connection ends, as the engine's
        key, err, cached = m["sha256"], None, False
        if m["format"] not in MEDIA_CAPS["formats"]:
            err = "media format is not accepted"
        elif key in self.items and key not in self.forgotten:
            cached = True
        else:
            path = os.path.join(MEDIA_CAPS["dir"], key)
            try:
                with open(path, "rb") as f:
                    payload = f.read()
            except OSError:
                payload = None
            if payload is None:
                err = "media file missing"
            elif len(payload) != m["bytes"]:
                err = "media file size differs"
            elif media_key(m, payload) != key:
                err = "media sha256 differs from the payload"
        if err is None and key not in self.items:
            self.items[key] = (self.next_base, m["tokens"])
            self.next_base += m["tokens"]
        self.forgotten.discard(key)
        self.log({"op": "media_put", "sha256": key[:16], "format": m["format"], "tokens": m["tokens"],
                  "bytes": m["bytes"], "cached": cached, "rejected": err})
        if err:
            out({"event": "media_rejected", "sha256": key, "message": err})
            return
        epoch = MEDIA_CAPS["epoch"] if os.environ.get("FAKE_MEDIA_BAD_EPOCH") != "1" else "%016x" % 7
        out({"event": "media_ack", "sha256": key, "base": self.items[key][0], "tokens": m["tokens"], "epoch": epoch,
             "cached": cached})

    def admits(self, t):  # a prompt token: vocabulary, or a row of a registered (not forgotten) item
        if 0 <= t < VOCAB:
            return True
        if not MEDIA or t < IDENTITY_BASE:
            return False
        for key, (base, n) in self.items.items():
            if IDENTITY_BASE + base <= t < IDENTITY_BASE + base + n:
                return key not in self.forgotten
        return False

    def handle(self, doc, out):
        if doc.get("schema_version") != 3 or doc.get("sequence") != self.seq + 1:
            raise ProtocolError("cursor envelope or sequence differs")
        self.seq += 1
        op = doc.get("op")
        if op == "hello":
            out({"event": "hello_ack"})
        elif op == "media_put":
            if not MEDIA:
                raise ValueError("cursor ID required")  # glm_engine without the capability: a protocol failure
            self.media_put(doc, out)
        elif op == "begin":
            rid = doc["request_id"]
            if rid in self.live:
                raise ProtocolError("duplicate live cursor ID")
            if len(self.live) >= MAX_ACTIVE:
                raise ProtocolError("cursor active count exceeded")
            slot = doc.get("slot")
            hist = self.histories[slot] if isinstance(slot, int) and 0 <= slot < MAX_ACTIVE else None
            sampling, err = (None, None) if "sampling" not in doc else wire_sampling(doc["sampling"])
            if err is None and hist is None:
                err = "slot does not exist"
            if err is None and any(r["slot"] == slot for r in self.live.values()):
                err = "slot is busy"
            if err is None and sampling is not None and sampling["temperature"] > 0 and NO_SAMPLING:
                err = "sampling is not supported by this model"
            keep = doc.get("keep", 0)
            if err is None and (keep > len(hist) or "%016x" % fnv(hist[:keep]) != doc["keep_digest"]):
                err = "kept history digest differs"
            media_tokens = sum(1 for t in doc.get("append", []) if t >= VOCAB)
            if err is None and media_tokens and self.forget and self.items:
                self.forget = False  # once: every item is "evicted"; the front must upload again
                self.forgotten = set(self.items)
            if err is None and not all(self.admits(t) for t in doc.get("append", [])):
                err = "token is outside the vocabulary"
            self.log({"request_id": rid, "slot": slot, "keep": keep, "append_len": len(doc.get("append", [])),
                      "media_tokens": media_tokens, "max_new": doc.get("max_new_tokens"),
                      "has_sampling": "sampling" in doc, "sampling": doc.get("sampling"), "rejected": err,
                      "fields": sorted(doc)})
            if err:
                out({"event": "rejected", "request_id": rid, "message": err})
                return
            # the prompt is consumed by the advances (max_input_tokens each), as the engine prefills it
            del hist[keep:]
            self.req = {"id": rid, "slot": slot, "left": doc["max_new_tokens"], "sampling": sampling,
                        "eos": set(doc["eos_ids"]), "keep": keep, "start": keep + len(doc["append"]), "steps": 0,
                        "last": None, "pending": list(doc["append"])}
            self.live[rid] = self.req
            out({"event": "accepted", "request_id": rid, "slot": slot})
        elif op in ("advance", "cancel"):
            want = {"schema_version", "op", "sequence", "request_id"} | (
                {"max_input_tokens", "max_output_tokens"} if op == "advance" else set())
            if set(doc) != want:
                raise ProtocolError("cursor %s fields differ" % op)
            r = self.live.get(doc["request_id"])
            if r is None:
                raise ProtocolError("unknown live cursor ID")
            hist = self.histories[r["slot"]]
            if op == "cancel":
                del self.live[r["id"]]
                if LOG_ADVANCES:
                    self.log({"op": "cancel", "request_id": r["id"], "slot": r["slot"], "pending": len(r["pending"])})
                out({"event": "done", "request_id": r["id"], "slot": r["slot"], "position": len(hist),
                     "stop": "cancelled", "reused": r["keep"], "forward_steps": r["steps"]})
                return
            budget, outputs = doc["max_input_tokens"], doc["max_output_tokens"]
            if not (isinstance(budget, int) and 1 <= budget <= 32768 and isinstance(outputs, int)
                    and 1 <= outputs <= MULTI):
                raise ProtocolError("cursor advance budget differs")
            self.advances += 1
            if DIE_AT_ADVANCE and self.advances >= DIE_AT_ADVANCE:
                os._exit(3)  # the engine is gone: the connection drops mid-request
            if REJECT_AT_ADVANCE and self.advances == REJECT_AT_ADVANCE:  # before any observation, as the engine's
                del self.live[r["id"]]
                if LOG_ADVANCES:
                    self.log({"op": "rejected", "request_id": r["id"], "slot": r["slot"]})
                out({"event": "rejected", "request_id": r["id"], "slot": r["slot"], "terminal": True,
                     "message": "fake refusal", "position": len(hist), "digest": "%016x" % fnv(hist)})
                return
            if ADVANCE_DELAY:
                time.sleep(ADVANCE_DELAY)
            emitted, consumed = 0, 0
            if r["pending"]:
                take = min(budget, RUN_TOKENS) if RUN_TOKENS else budget
                consumed = min(take, len(r["pending"]))
                hist += r["pending"][:take]
                r["pending"] = r["pending"][take:]
            if not r["pending"]:
                # D3: min(max_output_tokens, max_input_tokens) tokens per advance (SessionEngine::advance)
                while r["left"] > 0 and emitted < min(outputs, budget):
                    if r["last"] is not None:
                        hist.append(r["last"])
                    t = next_token(hist, r["sampling"], r["start"])
                    r["steps"] += 1
                    r["left"] -= 1
                    r["last"] = t
                    emitted += 1
                    out({"event": "token", "request_id": r["id"], "slot": r["slot"], "token": t})
                    if t in r["eos"]:
                        r["left"] = 0
            finished = not r["pending"] and r["left"] == 0
            if LOG_ADVANCES:
                self.log({"op": "advance", "request_id": r["id"], "slot": r["slot"], "max_input_tokens": budget,
                          "max_output_tokens": outputs, "consumed": consumed, "pending": len(r["pending"]),
                          "emitted": emitted, "done": finished})
            if finished:
                del self.live[r["id"]]
                done = {"event": "done", "request_id": r["id"], "slot": r["slot"], "position": len(hist),
                        "stop": "max_new_tokens", "reused": r["keep"], "forward_steps": r["steps"],
                        "digest": "%016x" % fnv(hist)}
                if r["sampling"] is not None and r["sampling"]["temperature"] > 0:
                    s = dict(r["sampling"])
                    if BAD_ECHO:
                        s["temperature"] = f32(s["temperature"] + 0.25)
                    done["sampling"] = s
                out(done)
            else:
                out({"event": "yield", "request_id": r["id"], "slot": r["slot"]})
        else:
            raise ProtocolError("unknown cursor operation")


def ready(out):
    caps = {"sampling": not NO_SAMPLING, "max_output_tokens": MULTI, "fork": False}
    if SLOTS:  # as glm_engine --slots N (the cursor service's max_active and slots)
        caps["max_active"] = SLOTS
        caps["slots"] = [{"max_positions": MAX_POSITIONS}] * SLOTS
    if MEDIA_CAPS:
        caps["media"] = MEDIA_CAPS
    out({"event": "backend_ready", "capabilities": caps})


def main():
    args = sys.argv[1:]
    log_path = args[args.index("--log") + 1] if "--log" in args else None
    slot = Slot(log_path)
    if "--port" not in args:
        def out(doc):
            sys.stdout.write(json.dumps(doc) + "\n")
            sys.stdout.flush()
        ready(out)
        for line in sys.stdin:
            slot.handle(json.loads(line), out)
        return
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", int(args[args.index("--port") + 1])))
    srv.listen(1)
    while True:
        c, _ = srv.accept()
        f = c.makefile("rwb", buffering=0)
        slot.connected()

        def out(doc):
            f.write((json.dumps(doc) + "\n").encode())

        try:
            ready(out)
            for line in f:
                slot.handle(json.loads(line), out)
        except OSError:
            pass
        except Exception as ex:  # a protocol failure (or a malformed command): the connection ends, as the engine's
            print("fake_engine: connection ended: %r" % ex, file=sys.stderr, flush=True)
        c.close()


if __name__ == "__main__":
    main()
