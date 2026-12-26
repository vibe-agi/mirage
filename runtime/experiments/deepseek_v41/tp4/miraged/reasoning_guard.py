"""Exact contiguous reasoning cycles, shared by streaming and buffered generation."""
from __future__ import annotations

import os
from typing import Any

ENABLED = os.environ.get("MIRAGE_LOOP_GUARD", "1").strip().lower() not in ("0", "false", "off", "no")
LOOP_ERROR = ("reasoning_loop: Mirage stopped repetitive reasoning. Discard this partial response. "
              "Start a new turn with the last confirmed result and the remaining task.")


class RepetitionGuard:
    """Stop only a sustained exact cycle within one contiguous reasoning block."""

    MIN_SPAN = 1024
    MIN_REPEATS = 20
    CHECK_STRIDE_CHARS = 256
    WINDOW_CHARS = 1 << 18  # At most 1 MiB of retained Unicode data per stream.

    def __init__(self) -> None:
        self.triggered_reason: str | None = None
        self.reset_block()

    def reset_block(self) -> None:
        self._tail = ""
        self._pending: list[str] = []
        self._until_check = self.CHECK_STRIDE_CHARS

    def observe(self, channel: str, text: Any) -> str | None:
        if channel != "thinking":
            self.reset_block()
            return None
        if self.triggered_reason or not isinstance(text, str) or not text:
            return self.triggered_reason
        # Anchor checks to character offsets. A single large delta may contain
        # both a whole loop and a nonrepeating suffix.
        pos = 0
        while pos < len(text):
            size = min(self._until_check, len(text) - pos)
            self._pending.append(text[pos:pos + size])
            pos += size
            self._until_check -= size
            if not self._until_check:
                # Copy the window once per check, not once per token.
                self._tail = (self._tail + "".join(self._pending))[-self.WINDOW_CHARS:]
                self._pending.clear()
                self._until_check = self.CHECK_STRIDE_CHARS
                self.triggered_reason = self._cycle()
                if self.triggered_reason:
                    break
        return self.triggered_reason

    def _cycle(self) -> str | None:
        tail = self._tail
        if len(tail) < self.MIN_SPAN:
            return None
        limit = len(tail) // self.MIN_REPEATS
        # Once the suffix spans a full primitive unit, its nearest previous
        # occurrence is exactly one period back. Doubling covers all periods
        # with enough evidence, including overlapping matches.
        # Search forward on the reversed suffix. Python's forward find
        # avoids repeatedly scanning near-identical long runs backwards.
        suffix = tail[-2 * limit:][::-1]
        width = min(self.CHECK_STRIDE_CHARS, limit)
        previous = -1
        while True:
            period = suffix.find(suffix[:width], 1, 2 * width)
            if period > 0 and period != previous:
                previous = period
                unit = tail[-period:]
                repeats = max(self.MIN_REPEATS, (self.MIN_SPAN + period - 1) // period)
                if tail.endswith(unit * repeats) and any(ch.isalnum() for ch in unit):
                    return f"thinking:p={period}:r={repeats}"
            if width >= limit:
                return None
            width = min(width * 2, limit)
