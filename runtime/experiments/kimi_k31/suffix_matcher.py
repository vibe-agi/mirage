"""O(1) 4-gram hash-chain Suffix / Prompt Lookup matcher for Kimi K3.1 V2."""

from __future__ import annotations

from array import array

_VOCAB_BITS = 18
_VOCAB_LIMIT = 1 << _VOCAB_BITS
_NGRAM = 4


def _pack4(a: int, b: int, c: int, d: int) -> int:
    return (a << (3 * _VOCAB_BITS)) | (b << (2 * _VOCAB_BITS)) | (c << _VOCAB_BITS) | d


class SuffixMatcher:
    """Fast O(1) 4-gram hash-chain prompt/output suffix matcher (< 10 us/step).

    Tracks the active conversation token sequence (storing non-int visual markers as -1),
    finds the strongest backward-matching suffix occurrence in O(max_chain), and applies an
    adaptive cooldown guard so low-match prose falls back seamlessly to DFlash2.
    """

    def __init__(
        self,
        *,
        max_chain: int = 16,
        max_back: int = 32,
        min_match_r5: int = 4,
        min_match_r9: int = 6,
    ):
        self.max_chain = max_chain
        self.max_back = max_back
        self.min_match_r5 = min_match_r5
        self.min_match_r9 = min_match_r9
        self.tokens = array("i")
        self.prev = array("i")
        self.head: dict[int, int] = {}
        self.cooldown = 0
        self.hits = 0
        self.rounds_r5 = 0
        self.rounds_r9 = 0

    def reset(self) -> None:
        self.tokens = array("i")
        self.prev = array("i")
        self.head.clear()
        self.cooldown = 0

    def _to_id(self, tok) -> int:
        if isinstance(tok, int) and 0 <= tok < _VOCAB_LIMIT:
            return tok
        return -1

    def _index_pos(self, pos: int) -> None:
        toks = self.tokens
        if pos < _NGRAM - 1:
            return
        a, b, c, d = toks[pos - 3], toks[pos - 2], toks[pos - 1], toks[pos]
        if a < 0 or b < 0 or c < 0 or d < 0:
            return
        key = _pack4(a, b, c, d)
        self.prev[pos] = self.head.get(key, -1)
        self.head[key] = pos

    def extend(self, seq) -> None:
        toks = self.tokens
        prev = self.prev
        for item in seq:
            tid = self._to_id(item)
            pos = len(toks)
            toks.append(tid)
            prev.append(-1)
            if pos >= _NGRAM - 1 and tid >= 0:
                a, b, c = toks[pos - 3], toks[pos - 2], toks[pos - 1]
                if a >= 0 and b >= 0 and c >= 0:
                    key = _pack4(a, b, c, tid)
                    prev[pos] = self.head.get(key, -1)
                    self.head[key] = pos

    def truncate(self, new_len: int) -> None:
        n = len(self.tokens)
        if new_len <= 0:
            self.reset()
            return
        if new_len >= n:
            return
        toks = self.tokens
        prev = self.prev
        head = self.head
        for pos in range(n - 1, new_len - 1, -1):
            if pos >= _NGRAM - 1:
                a, b, c, d = toks[pos - 3], toks[pos - 2], toks[pos - 1], toks[pos]
                if a >= 0 and b >= 0 and c >= 0 and d >= 0:
                    key = _pack4(a, b, c, d)
                    old = prev[pos]
                    if old >= 0:
                        head[key] = old
                    else:
                        head.pop(key, None)
        del toks[new_len:]
        del prev[new_len:]
        self.cooldown = 0

    def sync(self, history: list) -> None:
        """Keep matcher aligned with Pipeline.history without unnecessary rebuilds."""
        cur = len(self.tokens)
        target = len(history)
        if target == 0:
            if cur:
                self.reset()
            return
        if cur == target:
            # Fast spot check on last token (covers reset+refill of equal length).
            if self.tokens[-1] == self._to_id(history[-1]) and (
                cur < 2 or self.tokens[0] == self._to_id(history[0])
            ):
                return
            self.reset()
            self.extend(history)
            return
        if target > cur:
            if cur == 0 or (
                self.tokens[-1] == self._to_id(history[cur - 1])
                and self.tokens[0] == self._to_id(history[0])
            ):
                self.extend(history[cur:])
                return
            self.reset()
            self.extend(history)
            return
        # target < cur
        if self.tokens[target - 1] == self._to_id(history[-1]) and (
            self.tokens[0] == self._to_id(history[0])
        ):
            self.truncate(target)
        else:
            self.reset()
            self.extend(history)

    def match(self, anchor: int, max_drafts: int = 8) -> tuple[list[int], int]:
        """Find best suffix continuation after [history[-3:], anchor].

        Returns (draft_tokens, match_len), where match_len == 0 if no >=4-draft match exists.
        """
        toks = self.tokens
        n = len(toks)
        if n < _NGRAM - 1 or not (0 <= anchor < _VOCAB_LIMIT):
            return [], 0
        a, b, c = toks[n - 3], toks[n - 2], toks[n - 1]
        if a < 0 or b < 0 or c < 0:
            return [], 0
        key = _pack4(a, b, c, anchor)
        p = self.head.get(key, -1)
        if p < 0:
            return [], 0

        best_score = (-1, -1, -1)
        best_pos = -1
        best_avail = 0
        best_back = 0
        prev = self.prev
        max_back = self.max_back
        steps = 0
        while p >= 0 and steps < self.max_chain:
            steps += 1
            avail_cap = min(max_drafts, n - (p + 1))
            if avail_cap >= 4:
                avail = 0
                while avail < avail_cap and toks[p + 1 + avail] >= 0:
                    avail += 1
                if avail >= 4:
                    back = _NGRAM
                    lim = min(max_back, p + 1, n + 1)
                    while back < lim:
                        t_prev = toks[p - back]
                        if t_prev < 0 or t_prev != toks[n - back]:
                            break
                        back += 1
                    score = (back, avail, p)
                    if score > best_score:
                        best_score = score
                        best_pos = p
                        best_avail = avail
                        best_back = back
                        if back >= max_back and avail >= max_drafts:
                            break
            p = prev[p]

        if best_pos < 0:
            return [], 0
        drafts = [int(toks[best_pos + 1 + j]) for j in range(best_avail)]
        return drafts, best_back

    def propose(
        self,
        anchor: int,
        steps: int,
        remaining_ctx: int,
        *,
        temp: float = 0.0,
    ) -> tuple[int, list[int], int]:
        """Select external verify size R in {0, 5, 9} and draft tokens.

        Returns (R, drafts, match_len). R == 0 means fall back to DFlash2.
        """
        if steps < 2 or remaining_ctx < 5:
            return 0, [], 0
        drafts, match_len = self.match(anchor, max_drafts=8)
        if match_len == 0:
            if self.cooldown > 0:
                self.cooldown -= 1
            return 0, [], 0

        # Cooldown guard: after a low-accept suffix round, require a rock-solid >=8 match
        # until DFlash2 handles `cooldown` rounds.
        if self.cooldown > 0 and match_len < 8:
            self.cooldown -= 1
            return 0, [], 0

        # At high sampling temperature, Dirac q shines only on verbatim/strong matches (L >= 6).
        min_r5 = max(self.min_match_r5, 6) if temp > 0.7 else self.min_match_r5
        min_r9 = max(self.min_match_r9, 6)

        if (
            match_len >= min_r9
            and len(drafts) >= 6
            and steps >= 6
            and remaining_ctx >= 9
        ):
            self.hits += 1
            self.rounds_r9 += 1
            return 9, drafts[:8], match_len
        if match_len >= min_r5 and len(drafts) >= 4:
            self.hits += 1
            self.rounds_r5 += 1
            return 5, drafts[:4], match_len
        if self.cooldown > 0:
            self.cooldown -= 1
        return 0, [], 0

    def record_result(self, accepted: int) -> None:
        if accepted >= 2:
            self.cooldown = 0
        else:
            self.cooldown = min(self.cooldown + 2, 6)
