"""KV2 (docs/plans/2026-10-28-kv-cache.md): one checkpoint count per resident bank.

The Python Rule H term, the serve's resident default and the native admission must
agree: the serve allocates ``banks x checkpoints`` buffers when
MIRAGE_SESSION_CHECKPOINTS is unset, and ``admit_resident_checkpoints`` fails closed
when that exceeds the budget's "checkpoints" term.
"""
from __future__ import annotations

import re
from pathlib import Path

from mirage.adapters import deepseek_v41_budget as budget

REPO = Path(__file__).resolve().parents[1]
SERVE = REPO / "runtime/experiments/deepseek_v41/serve"
STATE = REPO / "runtime/experiments/deepseek_v4/v4_session_state.hpp"
CHECKPOINT_BYTES = 5_267_456


def test_resident_checkpoints_match_the_serve_default():
    source = (SERVE / "resident_session.hpp").read_text()
    match = re.search(r"inline constexpr std::size_t resident_checkpoints_default = (\d+);", source)
    assert match and int(match.group(1)) == budget.RESIDENT_CHECKPOINTS == 10
    anchors = re.search(r"static const std::vector<std::uint64_t> anchors\{([^}]*)\};", source)
    assert anchors and [int(x) for x in anchors.group(1).split(",")] == [4096, 16384, 65536, 262144]


def test_native_admission_counts_banks_times_checkpoints():
    source = (SERVE / "resident_session.hpp").read_text()
    assert "deepseek_v4_state::resident_checkpoint_buffers(count,config)" in source
    state = STATE.read_text()
    assert "return banks * config.checkpoints;" in state
    assert "state.limit = config_.checkpoints;" in state  # every resident bank alike
    serve = (SERVE / "v41_serve.cpp").read_text()
    assert "resident ? prefill::resident_checkpoints_default : 8" in serve
    assert "config.anchors = prefill::checkpoint_anchors();" in serve


def test_budget_term_per_rank():
    # Production: three resident 1M banks -> 30 checkpoints of 5,267,456 B.
    assert budget.RESIDENT_CHECKPOINTS * 3 * CHECKPOINT_BYTES == 158_023_680
    # The pre-KV2 term: 8 + 4 x 2.
    assert (budget.MAIN_CHECKPOINTS + budget.SIDE_CHECKPOINTS * 2) * CHECKPOINT_BYTES == 84_279_296
    assert 158_023_680 - 84_279_296 == 73_744_384  # +70.3 MiB of Rule H per rank
