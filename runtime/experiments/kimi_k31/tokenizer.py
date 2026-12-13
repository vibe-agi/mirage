"""K3 byte BPE from tiktoken.model. Structural tokens never come from plain text."""

from __future__ import annotations

import base64
import heapq
import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

BOS, EOS, END, OPEN, CLOSE, SEP = range(163584, 163590)
MEDIA_BEGIN, MEDIA_CONTENT, MEDIA_END, MEDIA_PAD = range(163602, 163606)

# Map one codepoint to one category marker. Keep ASCII letters for contractions.
# This lets Python's standard re implement the checkpoint's Han-first split.
_HAN = re.compile(
    "[\u2e80-\u2e99\u2e9b-\u2ef3\u2f00-\u2fd5\u3005\u3007\u3021-\u3029"
    "\u3038-\u303b\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufa6d\ufa70-\ufad9"
    "\U00016fe2\U00016fe3\U00016ff0\U00016ff1\U00020000-\U0002a6df"
    "\U0002a700-\U0002b81d\U0002b820-\U0002cead\U0002ceb0-\U0002ebe0"
    "\U0002ebf0-\U0002ee5d\U0002f800-\U0002fa1d\U00030000-\U0003134a"
    "\U00031350-\U00033479]"
)
_SUFFIX = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
_PREFIX = r"[^\r\nA-Za-z%#0]?"
_SPLIT = re.compile(
    "#+|"
    + _PREFIX
    + r"[A-Z%!]*[a-z%!]+"
    + _SUFFIX
    + "|"
    + _PREFIX
    + r"[A-Z%!]+[a-z%!]*"
    + _SUFFIX
    + r"|0{1,3}| ?[^\sA-Za-z%#0]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class _Classes(dict):
    def __missing__(self, index):
        ch = chr(index)
        kind = unicodedata.category(ch)
        if ch.isascii() and (ch.isalpha() or ch in "'\r\n "):
            label = ch
        elif _HAN.fullmatch(ch):
            label = "#"
        elif kind.startswith("L"):
            label = {"Lu": "A", "Lt": "A", "Ll": "a"}.get(kind, "%")
        elif kind.startswith("N"):
            label = "0"
        elif kind.startswith("M"):
            label = "!"
        elif ch.isspace():
            label = "\t"
        else:
            label = "."
        self[index] = label
        return label


class Tokenizer:
    def __init__(self, root):
        path = Path(root)
        self.rank = {}
        self.pieces = []
        self.classes = _Classes()
        with (path / "tiktoken.model").open("rb") as model:
            for line in model:
                key, rank = line.split()
                tok = base64.b64decode(key, validate=True)
                if int(rank) != len(self.pieces) or tok in self.rank:
                    raise ValueError("invalid K3 merge table")
                self.rank[tok] = int(rank)
                self.pieces.append(tok)
        if len(self.rank) != BOS:
            raise ValueError("wrong tokenizer vocabulary size")
        specials = json.loads((path / "tokenizer_config.json").read_text())[
            "added_tokens_decoder"
        ]
        for tok, tag in [
            (END, "end_of_msg"),
            (OPEN, "open"),
            (CLOSE, "close"),
            (SEP, "sep"),
            (MEDIA_PAD, "media_pad"),
        ]:
            if specials[str(tok)]["content"] != f"<|{tag}|>":
                raise ValueError("wrong K3 control tokens")
        self.max_len = max(map(len, self.pieces))
        self._short = lru_cache(maxsize=8192)(self._merge)

    def encode(self, text):
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) <= 25000:
            return self._encode(text)
        ids = []
        for off in range(0, len(text), 400000):
            chunk = text[off : off + 400000]
            start = 0
            for run in re.finditer(r"\s+|\S+", chunk):
                for i in range(run.start() + 25000, run.end(), 25000):
                    ids.extend(self._encode(chunk[start:i]))
                    start = i
            ids.extend(self._encode(chunk[start:]))
        return ids

    def _encode(self, text):
        out = []
        for match in _SPLIT.finditer(text.translate(self.classes)):
            part = text[match.start() : match.end()].encode()
            token = self.rank.get(part)
            if token is not None:
                out.append(token)
            elif len(part) <= 128:
                out.extend(self._short(part))
            else:
                out.extend(self._merge(part))
        return out

    def _merge(self, s):
        n = len(s)
        nxt = list(range(1, n + 2))
        prev = list(range(-1, n))
        heap = []

        def offer(i):
            if i < 0 or nxt[i] >= n:
                return
            j = nxt[i]
            end = nxt[j]
            if end - i <= self.max_len:
                rank = self.rank.get(s[i:end])
                if rank is not None:
                    heapq.heappush(heap, (rank, i, j, end))

        for i in range(n - 1):
            offer(i)
        while heap:
            _, i, j, end = heapq.heappop(heap)
            if nxt[i] != j or nxt[j] != end:
                continue
            nxt[i], prev[end], nxt[j] = end, i, -1
            offer(prev[i])
            offer(i)
        out = []
        i = 0
        while i < n:
            out.append(self.rank[s[i : nxt[i]]])
            i = nxt[i]
        return tuple(out)
