"""Gate the V4.1 long-context kernels against the official torch arithmetic.

Loads libmirage_deepseek_v41_long_context.so (ctypes) and the pinned official
inference/model.py (only its pure functions are executed: precompute_freqs_cis,
get_window_topk_idxs and select_candidate_blocks, extracted with ast; the
Indexer.forward lines this script transcribes are asserted to be in the file).
Everything official runs in torch on the CUDA device, as the official code does.

Checks (all must be exact):
  scores     the index score of both ranks after the BF16 all-reduce, official
             ops (relu_, * weights * 2^-6, sum(dim=2), a + b) applied to the
             pinned logits == mirage partial scores + add_partials, and ==
             the fused two-rank scorer (S5; dense and candidate rows)
  rows       S5 prefill: one fused M-row call over T consecutive queries ==
             the official decode step of every query (its own c_s), up to
             p = 1,048,000
  candidates select_candidate_blocks(index_score, c, 2048, 8) == mirage blocks
  topk       topk(min(512, c), sorted=False).indices.sort() (layer 24/28/32/36:
             after masked_fill(~candidates, -inf)) == mirage_v41_index_topk
  list       cat(get_window_topk_idxs(128, 1, 1, p), topk + offset) == the
             mirage attention list (window offset 0, compressed offset 128)
  ties       the same selection checks on tie-heavy synthetic score vectors
             (few distinct values, -inf runs, NaN, +inf)
  rope       precompute_freqs_cis(64, N, ...) (kind 0: YaRN theta 160000; kind
             1: theta 10000) == mirage_v41_rope_table, byte for byte, N = 2^20
Reported (not gated): pinned logits vs torch.einsum differences (the R-idx
substitution).
Index-key policy: every ratio-2 source scores its own index keys at every
position ("R-own"); the official decode reads layer 20's keys at even p (the
last published cache), which the scorer can reproduce by being given that
cache instead.

usage: python3 check_official.py --library LIB --official MODEL_PY [--quick]
"""

from __future__ import annotations

import argparse
import ast
import ctypes
import functools
import hashlib
import math
import sys
import time

import torch
import torch.nn.functional as F

OFFICIAL_SHA256 = "4e9ae23620edc8028ccc5d5fef552ab7fdc7dcd6f79608754fe9f67644056f65"
OFFICIAL_LINES = (
    "self.softmax_scale = self.index_head_dim**-0.5",
    "weights = self.weights_proj(x) * (self.softmax_scale * self.n_heads**-0.5)",
    'index_score = torch.einsum("bshd,btd->bsht", q, index_k)',
    "index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)",
    "dist.all_reduce(index_score)",
    "index_score = index_score.masked_fill(~shared_attn.candidates, -torch.inf)",
    "topk = min(self.index_topk, end_pos // ratio)",
    "idxs = index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values",
    "return torch.where(idxs < compress_lens, idxs + offset, -1).int()",
)
DEV = "cuda"
failures = 0


def check(ok: bool, what: str) -> None:
    global failures
    if not ok:
        failures += 1
        print("FAIL", what, flush=True)


def load_official(path: str) -> dict:
    source = open(path, "rb").read()
    digest = hashlib.sha256(source).hexdigest()
    if digest != OFFICIAL_SHA256:
        sys.exit(f"official model.py sha256 {digest} != pinned {OFFICIAL_SHA256}")
    text = source.decode()
    for line in OFFICIAL_LINES:
        if line not in text:
            sys.exit(f"official model.py no longer contains: {line}")
    tree = ast.parse(text)
    wanted = {"precompute_freqs_cis", "get_window_topk_idxs", "select_candidate_blocks"}
    module = ast.Module(
        body=[
            n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in wanted
        ],
        type_ignores=[],
    )
    namespace = {"torch": torch, "math": math, "F": F, "lru_cache": functools.lru_cache}
    exec(compile(module, path, "exec"), namespace)
    return namespace


class Lib:
    def __init__(self, path: str):
        self.lib = ctypes.CDLL(path)
        vp, i32, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        u64 = ctypes.c_ulonglong
        L = self.lib
        L.mirage_v41_indexer_contract.restype = ctypes.c_char_p
        L.mirage_v41_indexer_score.argtypes = [vp, vp, vp, i32, i32, i32, vp]
        L.mirage_v41_indexer_partial_scores.argtypes = [
            vp,
            vp,
            i32,
            vp,
            i32,
            i32,
            vp,
            i64,
            i32,
            i32,
            vp,
            i32,
            vp,
        ]
        L.mirage_v41_indexer_partial_scores_candidates.argtypes = [
            vp,
            vp,
            i32,
            vp,
            i32,
            i32,
            vp,
            i64,
            vp,
            i32,
            vp,
            i32,
            vp,
            i32,
            vp,
        ]
        L.mirage_v41_indexer_add_partials.argtypes = [vp, vp, vp, i64, vp]
        L.mirage_v41_indexer_scores.argtypes = [
            vp,
            vp,
            vp,
            vp,
            i32,
            vp,
            i32,
            i32,
            vp,
            i64,
            i32,
            i32,
            vp,
            i32,
            vp,
        ]
        L.mirage_v41_indexer_scores_candidates.argtypes = [
            vp,
            vp,
            vp,
            vp,
            i32,
            vp,
            i32,
            i32,
            vp,
            i64,
            vp,
            i32,
            vp,
            i32,
            vp,
            i32,
            vp,
        ]
        L.mirage_v41_candidate_scratch_bytes.argtypes = [i32, i32]
        L.mirage_v41_candidate_scratch_bytes.restype = u64
        L.mirage_v41_candidate_blocks.argtypes = [
            vp,
            i32,
            i32,
            i32,
            i32,
            vp,
            i64,
            vp,
            u64,
            vp,
            i32,
            vp,
            vp,
        ]
        L.mirage_v41_index_topk_scratch_bytes.argtypes = [i32, i32]
        L.mirage_v41_index_topk_scratch_bytes.restype = u64
        L.mirage_v41_index_topk.argtypes = [
            vp,
            i32,
            vp,
            i32,
            vp,
            i32,
            i32,
            i32,
            vp,
            i64,
            vp,
            u64,
            vp,
            i32,
            vp,
            vp,
        ]
        L.mirage_v41_attention_list.argtypes = [
            vp,
            i32,
            vp,
            i32,
            vp,
            i64,
            i64,
            i64,
            vp,
            i32,
            vp,
            i32,
            vp,
        ]
        L.mirage_v41_rope_table.argtypes = [vp, i64, i64, i32, vp]
        for name in (
            "mirage_v41_indexer_partial_scores",
            "mirage_v41_indexer_add_partials",
            "mirage_v41_indexer_partial_scores_candidates",
            "mirage_v41_indexer_scores",
            "mirage_v41_indexer_scores_candidates",
            "mirage_v41_candidate_blocks",
            "mirage_v41_index_topk",
            "mirage_v41_attention_list",
            "mirage_v41_rope_table",
            "mirage_v41_indexer_score",
        ):
            getattr(L, name).restype = ctypes.c_int

    def __getattr__(self, name):
        fn = getattr(self.lib, "mirage_v41_" + name)

        def call(*args):
            status = fn(*args)
            if status != 0:
                raise RuntimeError(f"mirage_v41_{name} -> cudaError {status}")

        return call


def ptr(t: torch.Tensor):
    return ctypes.c_void_p(t.data_ptr())


def stream():
    return ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)


E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_device_gen: torch.Generator | None = None


def fp4_grid(rows: int, gen: torch.Generator, e0: int) -> torch.Tensor:
    """bf16 [rows, 128] on the FP4 grid (E2M1 x 2^e per 32 values), like fp4_act_quant output."""
    global _device_gen
    if _device_gen is None:
        _device_gen = torch.Generator(device=DEV).manual_seed(
            int(torch.randint(0, 2**31, (1,), generator=gen))
        )
    table = torch.tensor(E2M1, device=DEV)
    codes = torch.randint(
        0, 8, (rows, 128), generator=_device_gen, device=DEV, dtype=torch.int32
    )
    sign = (
        torch.randint(
            0, 2, (rows, 128), generator=_device_gen, device=DEV, dtype=torch.int32
        )
        * 2
        - 1
    )
    exps = (
        torch.randint(
            0, 3, (rows, 4), generator=_device_gen, device=DEV, dtype=torch.int32
        )
        + e0
    )
    scale = torch.pow(2.0, exps.float()).repeat_interleave(32, dim=1)
    return (table[codes] * sign * scale).to(torch.bfloat16)


class Indexer:
    """Both ranks' inputs of one index-source layer at one position."""

    def __init__(self, gen, rows: int, keys: torch.Tensor | None = None):
        self.keys = keys if keys is not None else fp4_grid(rows, gen, -3)
        self.q = [fp4_grid(16, gen, -2).view(1, 1, 16, 128) for _ in range(2)]
        self.w = [
            (torch.randn(1, 1, 16, generator=gen) * 4).to(torch.bfloat16).to(DEV)
            for _ in range(2)
        ]


def official_scores(lib: Lib, ix: Indexer, c: int) -> torch.Tensor:
    """Indexer.forward decode lines (per rank, 16 local heads, n_heads = 32), einsum -> R-idx."""
    softmax_scale, n_heads = 128**-0.5, 32
    total = None
    for r in range(2):
        weights = ix.w[r] * (softmax_scale * n_heads**-0.5)
        index_score = torch.empty(1, 1, 16, c, dtype=torch.bfloat16, device=DEV)
        lib.indexer_score(
            ptr(ix.q[r]), ptr(ix.keys), ptr(index_score), 1, 16, c, stream()
        )
        index_score = (index_score.relu_() * weights.unsqueeze(-1)).sum(dim=2)
        total = index_score if total is None else total + index_score  # dist.all_reduce
    return total  # [1, 1, c]


def mirage_scores(
    lib: Lib, ix: Indexer, position: int, ratio: int, c: int
) -> torch.Tensor:
    parts = [torch.empty(c, dtype=torch.bfloat16, device=DEV) for _ in range(2)]
    for r in range(2):
        lib.indexer_partial_scores(
            ptr(ix.q[r]),
            ptr(ix.w[r]),
            1,
            ptr(ix.keys),
            ix.keys.shape[0],
            ratio,
            None,
            position,
            0,
            c,
            ptr(parts[r]),
            0,
            stream(),
        )
    out = torch.empty(c, dtype=torch.bfloat16, device=DEV)
    lib.indexer_add_partials(ptr(parts[0]), ptr(parts[1]), ptr(out), c, stream())
    return out


def fused_scores(
    lib: Lib, ix: Indexer, position: int, ratio: int, c: int
) -> torch.Tensor:
    """S5: both ranks' 16 heads in one pass (mirage_v41_indexer_scores)."""
    out = torch.empty(c, dtype=torch.bfloat16, device=DEV)
    lib.indexer_scores(
        ptr(ix.q[0]),
        ptr(ix.w[0]),
        ptr(ix.q[1]),
        ptr(ix.w[1]),
        1,
        ptr(ix.keys),
        ix.keys.shape[0],
        ratio,
        None,
        position,
        0,
        c,
        ptr(out),
        0,
        stream(),
    )
    return out


def mirage_candidates(lib: Lib, scores: torch.Tensor, position: int, c: int):
    nbytes = lib.lib.mirage_v41_candidate_scratch_bytes(1, c)
    scratch = torch.empty(nbytes, dtype=torch.uint8, device=DEV)
    blocks = torch.empty(2048, dtype=torch.int32, device=DEV)
    count = torch.empty(1, dtype=torch.int32, device=DEV)
    lib.candidate_blocks(
        ptr(scores),
        c,
        1,
        c,
        1,
        None,
        position,
        ptr(scratch),
        nbytes,
        ptr(blocks),
        2048,
        ptr(count),
        stream(),
    )
    return blocks, count


def mirage_topk(
    lib: Lib,
    scores: torch.Tensor,
    position: int,
    ratio: int,
    rows: int,
    blocks=None,
    count=None,
):
    nbytes = lib.lib.mirage_v41_index_topk_scratch_bytes(1, max(rows, 1))
    scratch = torch.empty(nbytes, dtype=torch.uint8, device=DEV)
    topk = torch.empty(512, dtype=torch.int32, device=DEV)
    counts = torch.empty(1, dtype=torch.int32, device=DEV)
    lib.index_topk(
        ptr(scores),
        scores.numel(),
        None if blocks is None else ptr(blocks),
        2048,
        None if count is None else ptr(count),
        1,
        rows,
        ratio,
        None,
        position,
        ptr(scratch),
        nbytes,
        ptr(topk),
        512,
        ptr(counts),
        stream(),
    )
    return topk, counts


def mirage_list(lib: Lib, topk, counts, position: int, offset: int):
    lst = torch.empty(640, dtype=torch.int32, device=DEV)
    length = torch.empty(1, dtype=torch.int32, device=DEV)
    lib.attention_list(
        None if topk is None else ptr(topk),
        512,
        None if counts is None else ptr(counts),
        1,
        None,
        position,
        0,
        offset,
        ptr(lst),
        640,
        ptr(length),
        0,
        stream(),
    )
    n = int(length.item())
    return lst[:n]


def official_topk(index_score: torch.Tensor, c: int) -> torch.Tensor:
    topk = min(512, c)
    return index_score.topk(topk, dim=-1, sorted=False).indices.sort(dim=-1).values


def official_list(off: dict, idxs: torch.Tensor | None, position: int) -> torch.Tensor:
    window = off["get_window_topk_idxs"](128, 1, 1, position).view(-1).to(DEV)
    if idxs is None:
        return window
    offset = window.numel()  # kv.size(1): 1 at position 0 (prefill branch), else 128
    return torch.cat([window, (idxs.view(-1) + offset).int()])


def run_layers(lib: Lib, off: dict, positions, gen) -> None:
    for position in positions:
        t0 = time.time()
        # Layer 2 (ratio 2, dense index source) and layer 3 (reuse).
        c2 = (position + 1) // 2
        if c2 > 0:
            ix2 = Indexer(gen, c2)
            ref = official_scores(lib, ix2, c2)
            got = mirage_scores(lib, ix2, position, 2, c2)
            check(
                torch.equal(ref.view(-1).view(torch.int16), got.view(torch.int16)),
                f"layer 2 scores p={position}",
            )
            check(
                torch.equal(
                    ref.view(-1).view(torch.int16),
                    fused_scores(lib, ix2, position, 2, c2).view(torch.int16),
                ),
                f"layer 2 fused (S5) scores p={position}",
            )
            ref_idx = official_topk(ref, c2)
            topk, counts = mirage_topk(lib, got, position, 2, c2)
            check(
                torch.equal(ref_idx.view(-1).int(), topk[: int(counts.item())]),
                f"layer 2 top-k p={position}",
            )
            for layer in (2, 3):
                check(
                    torch.equal(
                        official_list(off, ref_idx, position),
                        mirage_list(
                            lib, topk, counts, position, 1 if position == 0 else 128
                        ),
                    ),
                    f"layer {layer} list p={position}",
                )
        else:
            check(
                torch.equal(
                    official_list(off, None, position),
                    mirage_list(lib, None, None, position, 1),
                ),
                f"layer 2 window-only list p={position}",
            )
        # Layer 20 (ratio 1, candidate source), 21 (reuse), 24 (candidates).
        c20 = position + 1
        ix20 = Indexer(gen, c20)
        ref20 = official_scores(lib, ix20, c20)
        got20 = mirage_scores(lib, ix20, position, 1, c20)
        check(
            torch.equal(ref20.view(-1).view(torch.int16), got20.view(torch.int16)),
            f"layer 20 scores p={position}",
        )
        check(
            torch.equal(
                ref20.view(-1).view(torch.int16),
                fused_scores(lib, ix20, position, 1, c20).view(torch.int16),
            ),
            f"layer 20 fused (S5) scores p={position}",
        )
        candidates = off["select_candidate_blocks"](ref20, c20, 2048, 8)
        blocks, count = mirage_candidates(lib, got20, position, c20)
        ref_blocks = candidates.view(-1)[::8].nonzero().view(-1).int()
        check(
            torch.equal(ref_blocks, blocks[: int(count.item())]),
            f"layer 20 candidates p={position}",
        )
        ref_idx20 = official_topk(ref20, c20)
        topk20, counts20 = mirage_topk(lib, got20, position, 1, c20)
        check(
            torch.equal(ref_idx20.view(-1).int(), topk20[: int(counts20.item())]),
            f"layer 20 top-k p={position}",
        )
        for layer in (20, 21):
            check(
                torch.equal(
                    official_list(off, ref_idx20, position),
                    mirage_list(
                        lib, topk20, counts20, position, 1 if position == 0 else 128
                    ),
                ),
                f"layer {layer} list p={position}",
            )
        ix24 = Indexer(gen, c20, keys=ix20.keys)  # layer 24 reads layer 20's index keys
        ref24 = official_scores(lib, ix24, c20).masked_fill(~candidates, -torch.inf)
        ref_idx24 = official_topk(ref24, c20)
        n_blocks = int(count.item())
        parts = [
            torch.empty(2048 * 8, dtype=torch.bfloat16, device=DEV) for _ in range(2)
        ]
        for r in range(2):
            lib.indexer_partial_scores_candidates(
                ptr(ix24.q[r]),
                ptr(ix24.w[r]),
                1,
                ptr(ix24.keys),
                c20,
                1,
                None,
                position,
                ptr(blocks),
                2048,
                ptr(count),
                max(n_blocks, 1),
                ptr(parts[r]),
                2048 * 8,
                stream(),
            )
        compact = torch.empty(2048 * 8, dtype=torch.bfloat16, device=DEV)
        lib.indexer_add_partials(
            ptr(parts[0]), ptr(parts[1]), ptr(compact), 2048 * 8, stream()
        )
        # Compact entries equal the official masked scores at the candidate positions.
        pos = blocks[:n_blocks].long().repeat_interleave(8) * 8 + torch.arange(
            8, device=DEV
        ).repeat(n_blocks)
        live = pos < c20
        check(
            torch.equal(
                compact[: n_blocks * 8][live].view(torch.int16),
                ref24.view(-1)[pos[live]].view(torch.int16),
            ),
            f"layer 24 candidate scores p={position}",
        )
        fused24 = torch.empty(2048 * 8, dtype=torch.bfloat16, device=DEV)
        lib.indexer_scores_candidates(
            ptr(ix24.q[0]),
            ptr(ix24.w[0]),
            ptr(ix24.q[1]),
            ptr(ix24.w[1]),
            1,
            ptr(ix24.keys),
            c20,
            1,
            None,
            position,
            ptr(blocks),
            2048,
            ptr(count),
            max(n_blocks, 1),
            ptr(fused24),
            2048 * 8,
            stream(),
        )
        check(
            torch.equal(
                fused24[: n_blocks * 8][live].view(torch.int16),
                ref24.view(-1)[pos[live]].view(torch.int16),
            ),
            f"layer 24 fused (S5) candidate scores p={position}",
        )
        topk24, counts24 = mirage_topk(lib, compact, position, 1, c20, blocks, count)
        check(
            torch.equal(ref_idx24.view(-1).int(), topk24[: int(counts24.item())]),
            f"layer 24 top-k p={position}",
        )
        check(
            torch.equal(
                official_list(off, ref_idx24, position),
                mirage_list(
                    lib, topk24, counts24, position, 1 if position == 0 else 128
                ),
            ),
            f"layer 24 list p={position}",
        )
        torch.cuda.synchronize()
        print(
            f"p={position}: c2={c2} c20={c20} blocks={n_blocks} ({time.time() - t0:.1f} s)",
            flush=True,
        )


def run_rows(lib: Lib, spans, gen) -> None:
    """S5 prefill: T consecutive queries scored by one fused M-row call (both ranks'
    16 heads) == the official decode step of each query (its own c_s, per-rank
    relu * weights * 2^-6 sum(dim=2), then the two-rank sum), entries >= c_s -inf."""
    softmax_scale, n_heads = 128**-0.5, 32
    for ratio, last, t in spans:
        t0 = time.time()
        first = last - t + 1
        rows = (last + 1) // ratio
        stride = (rows + 7) // 8 * 8
        keys = fp4_grid(rows, gen, -3)
        q = [fp4_grid(t * 16, gen, -2).view(t, 16, 128) for _ in range(2)]
        w = [
            (torch.randn(t, 16, generator=gen) * 4).to(torch.bfloat16).to(DEV)
            for _ in range(2)
        ]
        out = torch.empty(t, stride, dtype=torch.bfloat16, device=DEV)
        lib.indexer_scores(
            ptr(q[0]),
            ptr(w[0]),
            ptr(q[1]),
            ptr(w[1]),
            t,
            ptr(keys),
            rows,
            ratio,
            None,
            first,
            0,
            rows,
            ptr(out),
            stride,
            stream(),
        )
        bad = 0
        for s in range(t):
            c = (first + s + 1) // ratio
            total = None
            for r in range(2):
                weights = w[r][s].view(1, 1, 16) * (softmax_scale * n_heads**-0.5)
                logits = torch.empty(1, 1, 16, c, dtype=torch.bfloat16, device=DEV)
                lib.indexer_score(
                    ptr(q[r][s].contiguous()),
                    ptr(keys),
                    ptr(logits),
                    1,
                    16,
                    c,
                    stream(),
                )
                part = (logits.relu_() * weights.unsqueeze(-1)).sum(dim=2)
                total = part if total is None else total + part  # dist.all_reduce
            row = out[s].view(torch.int16)
            bad += int(not torch.equal(total.view(-1).view(torch.int16), row[:c]))
            bad += int((row[c:rows] != -128).any().item())  # 0xff80 = -inf
        check(bad == 0, f"S5 M-row fused scores ratio {ratio} p={first}..{last}")
        torch.cuda.synchronize()
        print(
            f"rows: ratio {ratio} p={first}..{last} ({t} queries, c<={rows}): "
            f"{t - bad if bad <= t else 0} of {t} rows exact ({time.time() - t0:.1f} s)",
            flush=True,
        )


def tie_scores(gen, c: int, kind: int) -> torch.Tensor:
    if kind == 0:
        v = torch.randint(0, 3, (c,), generator=gen).float() - 1
    elif kind == 1:
        v = torch.full((c,), 0.5)
    elif kind == 2:
        v = torch.randint(0, 9, (c,), generator=gen).float() * 0.25
        v[torch.randint(0, 5, (c,), generator=gen) == 0] = -math.inf
    else:
        v = torch.randint(0, 7, (c,), generator=gen).float()
        v[torch.randint(0, 97, (c,), generator=gen) == 0] = math.nan
        v[torch.randint(0, 89, (c,), generator=gen) == 0] = math.inf
        v[: min(c, 64)] = -math.inf
    return v.to(torch.bfloat16).to(DEV)


def run_ties(lib: Lib, off: dict, counts, gen) -> None:
    for c in counts:
        for kind in range(4):
            s = tie_scores(gen, c, kind)
            position = c - 1
            ref_idx = official_topk(s.view(1, 1, c), c)
            topk, n = mirage_topk(lib, s, position, 1, c)
            check(
                torch.equal(ref_idx.view(-1).int(), topk[: int(n.item())]),
                f"tie top-k c={c} kind={kind}",
            )
            cand = off["select_candidate_blocks"](s.view(1, 1, c), c, 2048, 8)
            blocks, count = mirage_candidates(lib, s, position, c)
            ref_blocks = cand.view(-1)[::8].nonzero().view(-1).int()
            check(
                torch.equal(ref_blocks, blocks[: int(count.item())]),
                f"tie blocks c={c} kind={kind}",
            )
            # candidate-masked top-k on the same tie-heavy vector
            n_blocks = int(count.item())
            if n_blocks:
                pos = blocks[:n_blocks].long().repeat_interleave(8) * 8 + torch.arange(
                    8, device=DEV
                ).repeat(n_blocks)
                compact = torch.full(
                    (2048 * 8,), -math.inf, dtype=torch.bfloat16, device=DEV
                )
                live = pos < c
                compact[: n_blocks * 8][live] = s[pos[live]]
                ref24 = official_topk(s.view(1, 1, c).masked_fill(~cand, -torch.inf), c)
                topk24, n24 = mirage_topk(lib, compact, position, 1, c, blocks, count)
                check(
                    torch.equal(ref24.view(-1).int(), topk24[: int(n24.item())]),
                    f"tie candidate top-k c={c} kind={kind}",
                )
        print(f"ties c={c} done", flush=True)


def run_rope(lib: Lib, off: dict, n: int) -> None:
    torch.set_default_device(DEV)
    try:
        for kind, (orig, base) in enumerate(((65536, 160000), (0, 10000))):
            freqs = off["precompute_freqs_cis"](64, n, orig, base, 16, 32, 1)
            ref = torch.view_as_real(freqs).contiguous()
            got = torch.empty(n, 32, 2, dtype=torch.float32, device=DEV)
            lib.rope_table(ptr(got), 0, n, kind, stream())
            torch.cuda.synchronize()
            diff = (ref.view(torch.int32) != got.view(torch.int32)).sum().item()
            check(diff == 0, f"rope kind {kind}: {diff} differing words")
            print(
                f"rope kind {kind} (orig {orig}, theta {base}): {n} rows, differing words {diff}",
                flush=True,
            )
    finally:
        torch.set_default_device("cpu")


def report_logits(lib: Lib, gen, counts) -> None:
    for c in counts:
        q = fp4_grid(16, gen, -2).view(1, 1, 16, 128)
        k = fp4_grid(c, gen, -3).view(1, c, 128)
        pinned = torch.empty(1, 1, 16, c, dtype=torch.bfloat16, device=DEV)
        lib.indexer_score(ptr(q), ptr(k), ptr(pinned), 1, 16, c, stream())
        ref = torch.einsum("bshd,btd->bsht", q, k)
        diff = (ref.view(torch.int16) != pinned.view(torch.int16)).sum().item()
        print(
            f"logits c={c}: pinned vs torch.einsum differ in {diff} of {16 * c}",
            flush=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", required=True)
    ap.add_argument("--official", required=True)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    off = load_official(args.official)
    lib = Lib(args.library)
    print(lib.lib.mirage_v41_indexer_contract().decode())
    print("torch", torch.__version__, torch.cuda.get_device_name(0), flush=True)
    gen = torch.Generator().manual_seed(20260930)
    positions = [
        0,
        1,
        2,
        3,
        4,
        126,
        127,
        128,
        511,
        512,
        513,
        1025,
        1026,
        16392,
        65540,
        131000,
        1048000,
    ]
    if args.quick:
        positions = [0, 1, 2, 3, 128, 1026, 16392]
    run_layers(lib, off, positions, gen)
    run_rows(
        lib,
        [(2, 16392, 64), (1, 16392, 64)]
        + (
            []
            if args.quick
            else [(2, 131000, 48), (1, 131000, 48), (2, 1048000, 24), (1, 1048000, 24)]
        ),
        gen,
    )
    run_ties(
        lib,
        off,
        [1, 2, 9, 513, 1000, 16384, 16392, 65540]
        + ([] if args.quick else [131000, 1048001]),
        gen,
    )
    run_rope(lib, off, 1 << 20)
    report_logits(
        lib, gen, [1, 2, 64, 511, 513, 1026, 16392] + ([] if args.quick else [131000])
    )
    print("PASSED" if failures == 0 else f"FAILED ({failures})")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
