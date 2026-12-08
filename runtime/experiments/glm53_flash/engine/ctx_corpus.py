#!/usr/bin/env python3
"""Roadmap #5 (1M-context validation, docs/plans/glm-red-snow-native.md): the corpus of the staged long-context windows.
Synthetic text with a known structure (a seeded shipping ledger) plus public source text (the Python standard library,
PSF licence) -- nothing downloaded, no private data. Deterministic: the same seed and source give the same bytes.

  ctx_corpus.py text OUT_DIR [--stdlib DIR] [--seed N]
      (anywhere, Python 3 stdlib only) the text: pieces.jsonl (the filler stream, ledger records and source chunks),
      special.json (per stage: the copy block B, the fresh block D, the needles, distractors, probes and questions),
      TEXT-SHA256 (both files)
  ctx_corpus.py tokenize TEXT_DIR OUT_DIR --model DIR [--stages 131072,262144,524288,1048576]
      (in the Mirage GLM image: transformers' tokenizer of the model directory, CPU only, no network) per stage T:
      tf-T.json        --tokens-list for the batch teacher-forcing run: [the long sequence (T - 96 tokens), D alone,
                       the short needle sequence (8,192)]
      tf-T.manifest.json  where every segment of those sequences lies (token offsets), the needles' and probes' code
                       token spans, the expected tokens
      sv-T.json        the serving needle test: the document (system message), the questions and their codes, the
                       control question, the decode prompt, the prompt's measured length, the needles' depths
      TOKENS-SHA256

The long teacher-forcing sequence (raw text, no chat template; the tokenizer's own document prefix first):
  B0 [4,096: ledger records, high entropy] | F1 [4,096 filler] | B1 = B0 (copy at 8K) | filler with the 3 needles at
  10 / 50 / 90 % of the length and 6 distractor notices (15 / 30 / 45 / 60 / 75 / 85 %) | B2 = B0 (copy from ~T back) |
  D [4,096: source text that appears nowhere else] | probes: per needle "Question: ... Answer: The access code for the
  X archive is CODE." and one control probe for an archive that was never mentioned.
Its references: D alone (D's no-context loss) and a short 8,192-token sequence with the same needles and probes (the
short-context recall). The checks on them (analyze.py tf) are pre-registered in the plan.
"""
import argparse, hashlib, json, os, random, sys

STAGES = [131072, 262144, 524288, 1048576]
BLOCK = 4096          # B and D, tokens
SHORT = 8192          # the short needle reference, tokens
TF_MARGIN = 96        # the long sequence is T - 96 tokens (the engine needs |sequence| + 32 < --max-tokens)
SV_BUDGET = 1000      # the serving prompt stays below T - SV_BUDGET (600 new tokens + the front's 80 + margin)
TARGETS = ["Vermilion", "Malachite", "Celadon"]                 # needles at 10 / 50 / 90 %
DEPTHS = [0.10, 0.50, 0.90]
DISTRACTORS = ["Cobalt", "Saffron", "Ochre", "Viridian", "Carmine", "Obsidian"]
DDEPTHS = [0.15, 0.30, 0.45, 0.60, 0.75, 0.85]
CONTROL = "Heliotrope"                                            # never in any document
CODE_ALPHABET = "ACDEFGHJKLMNPQRTUVWXY3479"

# ------------------------------------------------------------------------------------------------------- the text
SYL = ["ka", "ri", "vel", "mo", "dra", "sen", "lu", "tor", "bi", "ne", "xa", "quo", "ord", "fen", "ha", "jo", "pel",
       "ru", "sta", "wy", "gal", "zim", "the", "cor", "ul", "bran", "ise", "mar", "tev", "oak"]
KINDS = ["barge", "schooner", "freighter", "cutter", "lighter", "tender", "packet", "trawler", "coaster", "sloop"]
CARGO = ["copper wire", "salted cod", "rye flour", "lamp oil", "slate tiles", "wool bales", "tin plate", "dried figs",
         "rope", "glass sheet", "lime mortar", "cedar planks", "tar", "linen", "barley", "iron nails", "soap", "hops",
         "peat", "cork", "sailcloth", "beeswax", "potash", "ink", "brick", "cotton thread", "brass fittings", "honey",
         "clay pipes", "coal", "tallow", "flax seed", "paper stock", "zinc", "sugar", "tea", "vinegar", "felt", "oats"]
UNITS = ["crates", "barrels", "bales", "sacks", "tonnes", "casks", "coils", "drums", "pallets", "bundles"]
SEASONS = ["thaw", "planting", "high summer", "harvest", "storm", "frost"]

def name(r, syl=2):
    return "".join(r.choice(SYL) for _ in range(syl)).capitalize()

def ledger(r, eid):
    return ("Entry %06d. On day %d of the %s season the %s %s left %s for %s carrying %d %s of %s. The manifest was "
            "countersigned by %s. %s and filed under docket %s-%04d-%s.\n"
            % (eid, r.randrange(1, 366), r.choice(SEASONS), r.choice(KINDS), name(r, 3), "Port " + name(r),
               name(r) + "haven", r.randrange(2, 990), r.choice(UNITS), r.choice(CARGO), name(r)[0], name(r, 3),
               "".join(r.choice(CODE_ALPHABET[:20]) for _ in range(2)), r.randrange(10000),
               r.choice(CODE_ALPHABET[:20])))

def code(r):
    return "-".join("".join(r.choice(CODE_ALPHABET) for _ in range(3)) for _ in range(3))

def notice(n, archive, c):
    return ("\nSECURITY NOTICE %d: The access code for the %s archive is %s. Store it in the sealed register and "
            "never repeat it on an open channel.\n\n" % (n, archive, c))

def probe(archive, c):
    return ("Question: What is the access code for the %s archive?\nAnswer: The access code for the %s archive is %s.\n"
            % (archive, archive, c)), c

SKIP_DIRS = {"test", "tests", "idle_test", "site-packages", "dist-packages", "__pycache__", "lib2to3", "ensurepip",
             "idlelib", "turtledemo", "pydoc_data", "encodings"}

def source_chunks(stdlib, exclude):
    """The standard library's modules (the top level, then its packages; sorted walk; no tests, no data packages),
    split at blank lines into ~1.5 KB chunks."""
    files = []
    for root, dirs, names in os.walk(stdlib):
        dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS and not d.startswith("config-"))
        rel = os.path.relpath(root, stdlib)
        for fn in sorted(names):
            if fn.endswith(".py") and not fn.startswith("_") and fn not in exclude:
                files.append(os.path.normpath(os.path.join(rel, fn)))
    files.sort(key=lambda f: (f.count(os.sep), f))  # the top level first
    out = []
    for f in files:
        try:
            with open(os.path.join(stdlib, f), encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        cur = "# --- %s ---\n" % f
        for para in text.split("\n\n"):
            cur += para + "\n\n"
            if len(cur) >= 1500:
                out.append(cur)
                cur = ""
        if cur.strip():
            out.append(cur)
    return out

D_SOURCE = "fractions.py"   # D: one module, kept out of the filler

def cmd_text(a):
    os.makedirs(a.out, exist_ok=True)
    chunks = source_chunks(a.stdlib, {D_SOURCE})
    with open(os.path.join(a.stdlib, D_SOURCE), encoding="utf-8") as fh:
        d_text = fh.read()
    r = random.Random(a.seed)
    pieces, eid, ci, size = [], 1, 0, 0
    # ~8 MB: 6 ledger records, then one source chunk, enough for > 1.6M tokens at ~5 characters per token (the
    # tokenize step stops with "filler too short" otherwise)
    while size < 8_000_000:
        for _ in range(6):
            pieces.append({"kind": "ledger", "text": ledger(r, eid)})
            size += len(pieces[-1]["text"])
            eid += 1
        pieces.append({"kind": "source", "text": chunks[ci % len(chunks)]})
        size += len(pieces[-1]["text"])
        ci += 1
    rb = random.Random(a.seed + 1)  # B: its own register, high entropy, never in the filler
    b_text = "".join(ledger(rb, 500001 + i).replace("Entry", "Register B entry") for i in range(160))
    special = {"seed": a.seed, "stdlib": a.stdlib, "d_source": D_SOURCE, "B": b_text, "D": d_text, "stages": {}}
    for t in STAGES:
        rc = random.Random("%d-%d" % (a.seed, t))
        codes = {n: code(rc) for n in TARGETS + DISTRACTORS + [CONTROL]}
        if len(set(codes.values())) != len(codes):
            raise SystemExit("duplicate codes")
        st = {"needles": [{"name": n, "code": codes[n], "depth": d, "text": notice(i + 1, n, codes[n])}
                          for i, (n, d) in enumerate(zip(TARGETS, DEPTHS))],
              "distractors": [{"name": n, "code": codes[n], "depth": d, "text": notice(10 + i, n, codes[n])}
                              for i, (n, d) in enumerate(zip(DISTRACTORS, DDEPTHS))],
              "probes": [dict(zip(("text", "code"), probe(n, codes[n])), name=n) for n in TARGETS],
              "control_probe": dict(zip(("text", "code"), probe(CONTROL, codes[CONTROL])), name=CONTROL),
              "questions": [{"name": n, "code": codes[n],
                             "q": "In the document above, what is the access code for the %s archive? Reply with the "
                                  "code only." % n} for n in TARGETS],
              "control_question": {"name": CONTROL, "q": "In the document above, what is the access code for the %s "
                                                         "archive? Reply with the code only, or say that the document "
                                                         "does not give it." % CONTROL},
              "decode": "Continue the ledger in the document: write the next 30 entries in exactly the same format, "
                        "numbering on from the last entry."}
        special["stages"][str(t)] = st
    # the names the checks rely on: targets / distractors only in their notices, the control nowhere
    blob = "".join(p["text"] for p in pieces) + b_text + d_text
    for n in TARGETS + DISTRACTORS + [CONTROL]:
        if n.lower() in blob.lower():
            raise SystemExit("the archive name %s occurs in the filler / B / D" % n)
    with open(os.path.join(a.out, "pieces.jsonl"), "w", encoding="utf-8") as fh:
        for p in pieces:
            fh.write(json.dumps(p, ensure_ascii=False) + "\n")
    with open(os.path.join(a.out, "special.json"), "w", encoding="utf-8") as fh:
        json.dump(special, fh, ensure_ascii=False, indent=1)
    sums = {f: hashlib.sha256(open(os.path.join(a.out, f), "rb").read()).hexdigest()
            for f in ("pieces.jsonl", "special.json")}
    with open(os.path.join(a.out, "TEXT-SHA256"), "w") as fh:
        for f, h in sums.items():
            fh.write("%s  %s\n" % (h, f))
    print("text: %d pieces (%d ledger records, %d source chunks), %.2f MB, B %d chars, D %d chars (%s)"
          % (len(pieces), eid - 1, ci, sum(len(p["text"]) for p in pieces) / 1e6, len(b_text), len(d_text), D_SOURCE))

# --------------------------------------------------------------------------------------------------- tokenization
class Stream:
    """The filler pieces' token ids, tokenized on demand (shared by every stage)."""
    def __init__(self, tok, pieces):
        self.tok, self.pieces, self.ids = tok, pieces, {}
    def get(self, i):
        if i not in self.ids:
            self.ids[i] = self.tok.encode(self.pieces[i]["text"], add_special_tokens=False)
        return self.ids[i]

def fill(stream, start, n_tokens, inserts, base, total):
    """Exactly n_tokens of filler from piece `start` on, with inserts [(depth fraction, ids, record)] spliced in at
    the sequence position int(depth * total) exactly (`base` = the position the filler starts at; a filler piece is
    cut there). Returns (ids, the next unused piece, [(record, position)])."""
    out, i, placed, buf = [], start, [], []
    todo = sorted(inserts, key=lambda x: x[0])
    while len(out) < n_tokens:
        if todo and base + len(out) >= int(todo[0][0] * total):
            _, ids, rec = todo.pop(0)
            placed.append((rec, base + len(out)))
            out.extend(ids)
            continue
        if not buf:
            if i >= len(stream.pieces):
                raise SystemExit("the filler stream is too short (text: more pieces)")
            buf = list(stream.get(i))
            i += 1
        stop = n_tokens - len(out)
        if todo:
            stop = min(stop, max(1, int(todo[0][0] * total) - base - len(out)))
        out.extend(buf[:stop])
        buf = buf[stop:]
    if todo or len(out) != n_tokens:
        raise SystemExit("an insert does not fit before the filler's end")
    return out, i, placed

def code_span(tok, text, c):
    """A probe's ids and its code's token span (offset, length): every token whose characters overlap the code's
    (the answer's last occurrence; a leading space or a following '.' merged into a code token stays in the span)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = list(enc["input_ids"]), enc["offset_mapping"]
    lo = text.rindex(c)
    hi = lo + len(c)
    span = [i for i, (a, b) in enumerate(offs) if a < hi and b > lo]
    if not span or span != list(range(span[0], span[-1] + 1)):
        raise SystemExit("no contiguous code span in %r" % text)
    return ids, span[0], len(span)

def cmd_tokenize(a):
    from transformers import AutoTokenizer  # the image's transformers (the front's), CPU
    tok = AutoTokenizer.from_pretrained(a.model)
    with open(os.path.join(a.text, "special.json"), encoding="utf-8") as fh:
        sp = json.load(fh)
    with open(os.path.join(a.text, "pieces.jsonl"), encoding="utf-8") as fh:
        pieces = [json.loads(line) for line in fh]
    stream = Stream(tok, pieces)
    # the tokenizer's own document prefix (special tokens add_special_tokens=True puts before a text), e.g. [] or the
    # GLM [gMASK] <sop>: every teacher-forced sequence starts with it
    with_sp = list(tok("x", add_special_tokens=True)["input_ids"])
    plain = tok.encode("x", add_special_tokens=False)
    cut = next((i for i in range(len(with_sp) - len(plain) + 1) if with_sp[i:i + len(plain)] == plain), 0)
    prefix = with_sp[:cut]
    b_ids = tok.encode(sp["B"], add_special_tokens=False)[:BLOCK]
    d_ids = tok.encode(sp["D"], add_special_tokens=False)[:BLOCK]
    if len(b_ids) < BLOCK or len(d_ids) < BLOCK:
        raise SystemExit("B or D shorter than %d tokens" % BLOCK)
    os.makedirs(a.out, exist_ok=True)
    stages = [int(s) for s in a.stages.split(",")]
    written = []
    for t in stages:
        st = sp["stages"][str(t)]
        L = t - TF_MARGIN
        probes = [code_span(tok, p["text"], p["code"]) for p in st["probes"]]
        ctl = code_span(tok, st["control_probe"]["text"], st["control_probe"]["code"])
        man = {"T": t, "prefix": prefix, "block": BLOCK}

        def notices(total):
            return ([(n["depth"], tok.encode(n["text"], add_special_tokens=False), ("needle", n["name"]))
                     for n in st["needles"]] +
                    [(n["depth"], tok.encode(n["text"], add_special_tokens=False), ("distractor", n["name"]))
                     for n in st["distractors"]])

        # ---- the long sequence
        seq = list(prefix)
        seg = {}
        seg["B0"] = [len(seq), len(seq) + BLOCK]; seq += b_ids
        f1, nxt, _ = fill(stream, 0, BLOCK, [], len(seq), L)
        seg["F1"] = [len(seq), len(seq) + BLOCK]; seq += f1
        seg["B1"] = [len(seq), len(seq) + BLOCK]; seq += b_ids
        probe_len = sum(len(p[0]) for p in probes) + len(ctl[0])
        long_n = L - len(seq) - BLOCK - BLOCK - probe_len
        filler, nxt, placed = fill(stream, nxt, long_n, notices(L), len(seq), L)
        seg["filler"] = [len(seq), len(seq) + long_n]
        seq += filler
        seg["B2"] = [len(seq), len(seq) + BLOCK]; seq += b_ids
        seg["D"] = [len(seq), len(seq) + BLOCK]; seq += d_ids
        man["probes"] = []
        for p, (ids, off, n) in zip(st["probes"] + [st["control_probe"]], probes + [ctl]):
            man["probes"].append({"name": p["name"], "code": p["code"], "control": p["name"] == st["control_probe"]["name"],
                                  "start": len(seq), "code_start": len(seq) + off, "code_len": n,
                                  "code_ids": ids[off:off + n]})
            seq += ids
        if len(seq) != L:
            raise SystemExit("long sequence %d != %d" % (len(seq), L))
        man["long"] = {"n": L, "segments": seg, "notices": [{"kind": k, "name": nm, "pos": pos, "depth": pos / L}
                                                            for (k, nm), pos in placed]}
        # every needle / distractor placed inside the filler, before B2
        if any(not (seg["filler"][0] <= pos < seg["filler"][1]) for _, pos in placed) or len(placed) != 9:
            raise SystemExit("a notice outside the filler")
        # ---- D alone
        d_alone = list(prefix) + d_ids
        man["d_alone"] = {"n": len(d_alone), "D": [len(prefix), len(prefix) + BLOCK]}
        # ---- the short needle sequence (the same needles and probes in 8,192 tokens)
        sseq = list(prefix)
        sn = SHORT - len(sseq) - probe_len
        sfill, _, splaced = fill(stream, nxt, sn, notices(SHORT), len(sseq), SHORT)
        sseq += sfill
        sprobes = []
        for p, (ids, off, n) in zip(st["probes"] + [st["control_probe"]], probes + [ctl]):
            sprobes.append({"name": p["name"], "code": p["code"], "control": p["name"] == st["control_probe"]["name"],
                            "start": len(sseq), "code_start": len(sseq) + off, "code_len": n,
                            "code_ids": ids[off:off + n]})
            sseq += ids
        man["short"] = {"n": len(sseq), "probes": sprobes,
                        "notices": [{"kind": k, "name": nm, "pos": pos} for (k, nm), pos in splaced]}
        with open(os.path.join(a.out, "tf-%d.json" % t), "w") as fh:
            json.dump({"sequences": [seq, d_alone, sseq]}, fh, separators=(",", ":"))
        with open(os.path.join(a.out, "tf-%d.manifest.json" % t), "w") as fh:
            json.dump(man, fh, indent=1)
        written += ["tf-%d.json" % t, "tf-%d.manifest.json" % t]
        # ---- the serving document: header + filler text with the notices at their depths, the chat prompt < T - 1000
        target = t - SV_BUDGET
        header = "The following is a long archive document: a shipping ledger interleaved with source listings.\n\n"
        def build(n_pieces):
            text, ntok, needles, at = header, len(tok.encode(header, add_special_tokens=False)), [], {}
            todo = sorted([(n["depth"], n, k) for k in ("needles", "distractors") for n in st[k]], key=lambda x: x[0])
            for i in range(n_pieces):
                while todo and ntok >= todo[0][0] * target:
                    _, n, k = todo.pop(0)
                    at[n["name"]] = (k, ntok)
                    text += n["text"]
                    ntok += len(tok.encode(n["text"], add_special_tokens=False))
                text += pieces[i]["text"]
                ntok += len(stream.get(i))
            return text, ntok, at, todo
        # the piece count whose estimate reaches the target, then shrink until the real prompt fits
        n_p, est = 0, 0
        while est < target:
            est += len(stream.get(n_p)) + 1
            n_p += 1
        for _ in range(64):
            text, ntok, at, left = build(n_p)
            msgs = [{"role": "system", "content": text}, {"role": "user", "content": st["questions"][0]["q"]}]
            ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, enable_thinking=False)
            ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
            if len(ids) <= target and not left:
                break
            n_p -= max(1, (len(ids) - target) // 300 + 1)
        else:
            raise SystemExit("cannot fit the serving document under %d tokens" % target)
        sv = {"T": t, "system": text, "prompt_tokens_q1": len(ids), "target": target, "questions": st["questions"],
              "control_question": st["control_question"], "decode": st["decode"],
              "notices": [{"name": nm, "kind": k, "token_pos": p, "depth": p / len(ids)} for nm, (k, p) in at.items()]}
        with open(os.path.join(a.out, "sv-%d.json" % t), "w", encoding="utf-8") as fh:
            json.dump(sv, fh, ensure_ascii=False)
        written.append("sv-%d.json" % t)
        print("stage %7d: long %d tokens (B copies at %d / %d / %d, D at %d, probes from %d), notices %s; short %d; "
              "serving prompt %d tokens (target %d), needles at %s"
              % (t, L, seg["B0"][0], seg["B1"][0], seg["B2"][0], seg["D"][0], man["probes"][0]["start"],
                 ", ".join("%s %.3f" % (n["name"][:4], n["depth"]) for n in man["long"]["notices"]), len(sseq),
                 len(ids), target, ", ".join("%s %.3f" % (n["name"][:4], n["depth"]) for n in sv["notices"]
                                                if n["kind"] == "needles")), flush=True)
    with open(os.path.join(a.out, "TOKENS-SHA256"), "w") as fh:
        for f in written:
            fh.write("%s  %s\n" % (hashlib.sha256(open(os.path.join(a.out, f), "rb").read()).hexdigest(), f))
    print("tokenize: %d files, the tokenizer's document prefix %s" % (len(written), prefix))

def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("text")
    t.add_argument("out")
    t.add_argument("--stdlib", default="/usr/lib/python3.10")
    t.add_argument("--seed", type=int, default=20261118)
    k = sub.add_parser("tokenize")
    k.add_argument("text")
    k.add_argument("out")
    k.add_argument("--model", required=True)
    k.add_argument("--stages", default=",".join(str(s) for s in STAGES))
    a = ap.parse_args()
    cmd_text(a) if a.cmd == "text" else cmd_tokenize(a)

if __name__ == "__main__":
    main()
