"""Official DeepSeek-V4.1-Flash stepwise TP-N reference on one GPU (Mirage contract R).

Runs the pinned official ``inference/model.py`` (see official_source.py) exactly as the
official ``world_size = N`` deployment computes it (``--world``, N = 2 by default, or 4) --
every rank's arithmetic on one GPU (tpn.py: EP owners [384/N r, +384/N), column/row splits
and per-rank attn_sink as convert.py shards them, BF16 and FP32 all-reduces with their
value+0 normalisation, FP32 all-gather of the LM head) -- for a token schedule:

  stepwise      prompt token p is one official decode call (start_pos = p, one token);
                this is contract R's reference (default).
  aligned-c16   the bring-up's legacy aligned-C16 prefix (16-token chunks through an
                offline position/cache/mask adapter), then stepwise tokens; only to
                reproduce the frozen p513 Oracle (aligned_c16.py).

The September source revision remains the default. To select authenticated 1017
source explicitly (source verification does not authenticate checkpoint payloads):

    python3 runtime/experiments/deepseek_v41/official_reference/reference.py \\
      /path/to/authenticated-1017 /path/to/new-reference-output \\
      --source-revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \\
      --tokens 0,1 --decode 0

Every SUM all-reduce is R4, the rank-ordered left fold fl(fl(fl(x0 + x1) + x2) + x3) in the
tensor's dtype (BF16: rounded after every add); at N = 2 it is x0 + x1, the TP2 arithmetic of
every frozen Oracle.  World 4 is the TP4 rebuild's definition (plan
docs/plans/deepseek-v41-tp4-dspark.md sections 1 and 3): 16 attention heads, 8 index heads,
2 wo_a groups, a wo_b K quarter, vocab quarters and experts [96 r, 96 r + 96) per rank; the
index score is each rank's official 8-head sum (indexer_order.py), then R4 in BF16; the
routed MoE output is R4 of the ranks' ascending-expert FP32 partials, which are colsplit4's
group sums (tpn.expert_group_sums), then + shared.

Execution is layer-major with exact token-major semantics (engine.py).  Contract R-own
(default ``--index-k-policy owner``): every index-key owner (layers 2/8/14/20) scores against
its OWN index keys, as the official start_pos == 0 prefill does.  ``--index-k-policy
official`` reproduces model.py's stepwise-decode read of the last *published* cache (layer
20's at even positions of ratio-2 owners) for diagnostics only.  That stale read exists in
the September source only: the 1017 ``Indexer.forward`` publishes every owner's own keys on
every call, so with 1017 the official decode IS R-own and both policies give the same bits
(the pass split of ``official`` remains, harmlessly).

Layer subsets (``--layers A-B``, A = 0 or a KV source 2/8/14/20) start from the token
embeddings or from ``--input-hidden``/``--input-pre-mix`` rows; with ``--start-position P``
and ``--inject-state`` they start from a deterministic synthetic or a loaded history, so
long-position (up to 1M) layer references cost seconds.

Contract R-idx (``--indexer-score-lib``): the Indexer score einsum "bshd,btd->bsht" -- the
only decode-path cuBLAS call whose shape grows with the context -- is replaced by one
pinned kernel (C ABI below; a .py file with ``score(q, kv)`` is accepted for CPU tests).
It is called per rank with that rank's 32/N index heads (16 at TP2, 8 at TP4); relu, the
weights, the head sum, the BF16 all-reduce, masks, candidates and top-k stay official.

    const char* mirage_v41_indexer_contract(void);
    int mirage_v41_indexer_score(const void* q,   // bf16 [queries][heads][128], contiguous
                                 const void* kv,  // bf16 [rows][128], row stride 128
                                 void* out,       // bf16 [queries][heads][rows]
                                 int queries, int heads, int rows,
                                 void* cuda_stream);  // 0 = success; empty problems -> 0
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tpn  # noqa: E402
from engine import Layout, Runner, Step, plan_passes  # noqa: E402
from official_source import (  # noqa: E402
    Checkpoint,
    REVISION,
    SOURCE_REVISIONS,
    environment,
    file_sha256,
    install_gb10_sparse_attention,
    load_official,
    official_args,
    require,
    set_globals,
    sha256,
)
from tables import demand_row_classes  # noqa: E402

KIND = "deepseek-v41-official-stepwise-tp-reference"
ATTENTION_KV_LIMIT = 4096  # record the whole sparse_attn KV only below this many rows
SYNTHETIC_CHUNK = 65536  # rows generated per call when injecting synthetic history


# ------------------------------------------------------------------ helpers
def raw(value: torch.Tensor) -> bytes:
    flat = torch.empty(value.numel(), dtype=value.dtype, device="cpu")
    flat.copy_(value.detach().reshape(-1))
    return flat.view(torch.uint8).numpy().tobytes()


def parse_range(text: str, limit: int) -> list[int]:
    if text in ("all", ""):
        return list(range(limit))
    if text == "none":
        return []
    values: list[int] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            values.extend(range(int(a), int(b) + 1))
        else:
            values.append(int(part))
    require(all(0 <= v < limit for v in values), f"range {text} outside [0, {limit})")
    return sorted(set(values))


class IndexerScore:
    """Contract R-idx: the pinned Indexer score kernel in place of the einsum."""

    EQUATION = "bshd,btd->bsht"

    def __init__(self, path: Path):
        self.path, self.sha256, self.calls, self.contract = (
            path,
            file_sha256(path),
            0,
            None,
        )
        if path.suffix == ".py":
            spec = importlib.util.spec_from_file_location("indexer_score_impl", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            self.fn = module.score
            self.contract = getattr(module, "CONTRACT", "python score(q, kv)")
        else:
            library = ctypes.CDLL(str(path))
            function = library.mirage_v41_indexer_score
            function.restype = ctypes.c_int
            function.argtypes = (
                [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
            )
            contract = getattr(library, "mirage_v41_indexer_contract", None)
            if contract is not None:  # optional: a one-line statement for the receipt
                contract.restype = ctypes.c_char_p
                contract.argtypes = []
                self.contract = contract().decode()
            self.fn = lambda q, kv: self._library(function, q, kv)

    @staticmethod
    def _library(function, q: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        batch, queries, heads, dim = q.shape
        require(
            batch == 1 and kv.size(0) == 1 and dim == 128 and kv.size(-1) == 128,
            "pinned Indexer score takes one sequence with 128-wide rows",
        )
        require(
            q.dtype == kv.dtype == torch.bfloat16 and q.is_cuda, "BF16 CUDA operands"
        )
        qc, kvc = q.contiguous(), kv[0].contiguous()
        rows = kvc.size(0)
        out = torch.empty(
            (1, queries, heads, rows), dtype=torch.bfloat16, device=q.device
        )
        if out.numel() == 0:
            return out
        stream = ctypes.c_void_p(torch.cuda.current_stream().cuda_stream)
        status = function(
            qc.data_ptr(), kvc.data_ptr(), out.data_ptr(), queries, heads, rows, stream
        )
        require(status == 0, f"mirage_v41_indexer_score failed with status {status}")
        return out

    def einsum(self, equation: str, *operands):
        if equation != self.EQUATION:
            return torch.einsum(equation, *operands)
        self.calls += 1
        return self.fn(*operands)


class OfficialTorch:
    """model.py's module-global ``torch``: only the Indexer einsum is intercepted -- routed
    to the pinned R-idx kernel when one is given, and its operands recorded (--detail)."""

    def __init__(self, score: IndexerScore | None):
        self._score = score
        self.runner = None

    def __getattr__(self, name: str):
        return getattr(torch, name)

    def einsum(self, equation: str, *operands):
        if equation != IndexerScore.EQUATION:
            return torch.einsum(equation, *operands)
        runner = self.runner
        capture = runner._capture() if runner is not None and runner.detail else None
        if capture is not None:
            capture.values["index_q"] = operands[0].detach().clone()
            capture.values["index_rows"] = operands[1].size(1)
        if self._score is not None:
            return self._score.einsum(equation, *operands)
        return torch.einsum(equation, *operands)


# ------------------------------------------------------------------ traces
ROW_ROLES = (
    "hidden_in",
    "attn_input",
    "attn_output",
    "attn_hidden",
    "ffn_input",
    "ffn_output",
    "hidden_out",
    "pre_mix_out",
    "window_kv",
)


class TraceWriter:
    """Per-layer, position-ordered traces (see the report's oracle layout).

    ``layers/Lxx/<role>.sha256``  SHA-256 per row (32 B), position order;
    ``layers/Lxx/<role>.bin``     full rows [N, *shape] (always for small roles, the large
                                  ones only for --dump-layers);
    ragged roles add ``<role>.offsets.bin`` (int64 [N + 1] element offsets).
    """

    def __init__(
        self,
        root: Path,
        dump_layers: set,
        record_scores: bool,
        detail: bool,
        dump_roles: set | None = None,
    ):
        self.root, self.dump_layers = root, dump_layers
        self.record_scores, self.detail = record_scores, detail
        self.dump_roles = dump_roles  # None: every role of a dump layer
        self.digests: dict[tuple[int, str], list[bytes]] = {}
        self.streams: dict[tuple[int, str], object] = {}
        self.meta: dict[tuple[int, str], dict] = {}
        self.offsets: dict[tuple[int, str], list[int]] = {}

    def _stream(self, layer: int, role: str, value: torch.Tensor, kind: str):
        key = (layer, role)
        stream = self.streams.get(key)
        if stream is None:
            path = self.root / "layers" / f"L{layer:02d}" / f"{role}.bin"
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("wb")
            self.streams[key] = stream
            self.meta[key] = {
                "kind": kind,
                "dtype": str(value.dtype).removeprefix("torch."),
                "row_shape": list(value.shape[1:]),
                "rows": 0,
            }
            if kind == "ragged":
                self.offsets[key] = [0]
        return key, stream

    def full(self, layer: int, role: str) -> bool:
        """Whether a large role is written in full (--dump-layers / --dump-roles)."""
        return layer in self.dump_layers and (
            self.dump_roles is None or role in self.dump_roles
        )

    def rows(self, layer: int, role: str, value: torch.Tensor, *, full: bool) -> None:
        """value: [rows, ...] (one row per position)."""
        value = value.detach().contiguous().cpu()
        data = value.reshape(value.size(0), -1).view(torch.uint8).numpy()
        self.digests.setdefault((layer, role), []).extend(
            hashlib.sha256(data[i].tobytes()).digest() for i in range(data.shape[0])
        )
        if full:
            key, stream = self._stream(layer, role, value, "rows")
            stream.write(raw(value))
            self.meta[key]["rows"] += value.size(0)

    def ragged(self, layer: int, role: str, items: list, *, full: bool = True) -> None:
        """items: one tensor per position (any leading length)."""
        for item in items:
            item = item.detach().contiguous().cpu()
            self.digests.setdefault((layer, role), []).append(
                hashlib.sha256(raw(item)).digest()
            )
            if full:
                key, stream = self._stream(
                    layer, role, item.reshape(-1, *item.shape[1:]), "ragged"
                )
                stream.write(raw(item))
                self.meta[key]["rows"] += 1
                self.offsets[key].append(self.offsets[key][-1] + item.numel())

    def write(self) -> tuple[dict, dict]:
        meta = {}
        for (layer, role), chunks in sorted(self.digests.items()):
            path = self.root / "layers" / f"L{layer:02d}" / f"{role}.sha256"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = b"".join(chunks)
            path.write_bytes(payload)
            meta[f"L{layer:02d}/{role}.sha256"] = {
                "kind": "row_sha256",
                "rows": len(payload) // 32,
            }
        for (layer, role), stream in sorted(self.streams.items()):
            stream.close()
            info = self.meta[(layer, role)]
            entry = {"kind": info["kind"], "dtype": info["dtype"]}
            if info["kind"] == "rows":
                entry["shape"] = [info["rows"], *info["row_shape"]]
            else:
                offsets = np.asarray(self.offsets[(layer, role)], dtype=np.int64)
                path = self.root / "layers" / f"L{layer:02d}" / f"{role}.offsets.bin"
                path.write_bytes(offsets.tobytes())
                entry["rows"] = info["rows"]
                entry["element_shape"] = info["row_shape"]
            meta[f"L{layer:02d}/{role}.bin"] = entry
        files = {}
        for path in sorted(self.root.rglob("*")):
            if path.is_file() and path.name != "receipt.json":
                files[str(path.relative_to(self.root))] = file_sha256(path)
        return files, meta


def canonical_indices(
    topk: torch.Tensor,
    start: int,
    rows: int,
    window: int,
    kv_rows: int,
    window_rows: int,
) -> list[np.ndarray]:
    """Sparse-attention index rows -> int32 [n_window, n_compressed, positions..., rows...].

    Window entries address the call's KV: decode (start > 0, one row) the 128-slot ring
    (slot = position % window); prefill (start == 0) absolute positions; an aligned chunk
    its chronological window of ``window_rows`` rows ending at start + rows - 1.
    Compressed entries are offset by ``window_rows``.
    """
    idx = topk.reshape(rows, -1).cpu().numpy().astype(np.int64)
    positions = start + np.arange(rows, dtype=np.int64)[:, None]
    if start == 0:
        window_value = idx
    elif rows == 1:
        window_value = positions - ((positions - idx) % window)
    else:
        window_value = idx + (start + rows - window_rows)
    valid = idx >= 0
    is_window = valid & (idx < window_rows)
    mapped = np.where(is_window, window_value, idx - window_rows)
    counts = (is_window.sum(1), (valid & ~is_window).sum(1))
    return [
        np.concatenate(([counts[0][r], counts[1][r]], mapped[r][valid[r]])).astype(
            np.int32
        )
        for r in range(rows)
    ]


class StepRecorder:
    """Turns each (layer, step) capture into trace rows."""

    def __init__(self, writer: TraceWriter, runner: Runner, margs):
        self.writer, self.runner, self.margs = writer, runner, margs
        self.layout = runner.layout
        self.row_layers = 0

    def __call__(self, layer: int, step: Step, x_in: torch.Tensor, captures) -> None:
        w, lay, runner = self.writer, self.layout, self.runner
        cap0 = captures[0]
        v = cap0.values
        rows = step.rows
        require(
            len(cap0.hc_post) == 2 and len(cap0.sparse) == 1,
            "capture inventory differs",
        )
        self.row_layers += rows
        w.rows(
            layer,
            "positions",
            torch.arange(step.start, step.start + rows, dtype=torch.int64),
            full=True,
        )
        roles = {
            "hidden_in": x_in[0],
            "attn_input": v["attn_input"][0],
            "attn_output": v["attn_output"][0],
            "attn_hidden": cap0.hc_post[0][0],
            "ffn_input": v["ffn_input"][0],
            "ffn_output": v["ffn_output"][0],
            "hidden_out": cap0.hc_post[1][0],
        }
        for role, value in roles.items():
            w.rows(layer, role, value, full=w.full(layer, role))
        w.rows(layer, "route_ids", v["route_ids"].reshape(rows, -1), full=True)
        w.rows(layer, "route_weights", v["route_weights"].reshape(rows, -1), full=True)
        state = runner.states[layer][0]
        ring = state["attn.window_kv_cache"][0]
        slots = [(step.start + r) % lay.window for r in range(rows)]
        w.rows(layer, "window_kv", ring[slots], full=w.full(layer, "window_kv"))
        q, kv, topk, out = cap0.sparse[0]
        window_rows = (
            kv.size(1) - lay.compress_len(layer, step)
            if lay.ratios[layer]
            else kv.size(1)
        )
        canonical = canonical_indices(
            topk, step.start, rows, lay.window, kv.size(1), window_rows
        )
        w.ragged(layer, "indices", [torch.from_numpy(c) for c in canonical], full=True)
        # the KV rows each query attends to, in index-list order (<= 640 rows)
        index_rows = topk.reshape(rows, -1)
        w.ragged(
            layer,
            "attended_kv",
            [kv[0, index_rows[r][index_rows[r] >= 0].long()] for r in range(rows)],
            full=w.full(layer, "attended_kv"),
        )
        if kv.size(1) <= ATTENTION_KV_LIMIT:
            # the whole KV tensor handed to sparse_attn (window + compressed prefix), per call
            w.ragged(
                layer,
                "attention_kv",
                [kv[0]] + [kv[0][:0]] * (rows - 1),
                full=w.full(layer, "attention_kv"),
            )
        ratio = lay.ratios[layer]
        if layer in lay.kv_sources:
            begin, end = step.start // ratio, (step.start + rows) // ratio
            w.ragged(
                layer, "compressed_kv", [state["attn.compress_kv_cache"][0, begin:end]]
            )
            if layer in lay.owners:
                w.ragged(
                    layer, "index_k", [state["attn.indexer.k_cache"][0, begin:end]]
                )
        if "engram_kv" in v:
            w.rows(
                layer, "engram_kv", v["engram_kv"][0], full=w.full(layer, "engram_kv")
            )
        if w.record_scores:
            scores = [
                after for scope, _, after in cap0.reductions if scope == "index_score"
            ]
            if scores and (layer, step.index) in runner.unscored:
                # stale read against keys not produced yet: selection exact, scores not
                w.ragged(
                    layer, "index_score", [scores[-1][0, r][:0] for r in range(rows)]
                )
            elif scores:
                w.ragged(layer, "index_score", [scores[-1][0, r] for r in range(rows)])
            if layer == lay.candidate_source:
                mask = runner.records[(layer, step.index)][0]["candidates"]
                block = self.margs.candidate_block_size
                w.ragged(
                    layer,
                    "candidate_blocks",
                    [
                        torch.nonzero(mask[0, r, ::block]).flatten().int()
                        for r in range(rows)
                    ],
                )
        if w.detail:
            for rank, cap in enumerate(captures):
                for scope, before, _after in cap.reductions:
                    w.rows(
                        layer,
                        f"rank{rank}_{scope}_partial",
                        before.reshape(rows, -1),
                        full=True,
                    )
                qr, _, _, outr = cap.sparse[0]
                w.rows(layer, f"rank{rank}_sparse_out", outr[0], full=True)
                if qr is not None:
                    w.rows(layer, f"rank{rank}_q", qr[0], full=True)
                if "index_q" in cap.values:
                    w.rows(
                        layer,
                        f"rank{rank}_index_q",
                        cap.values["index_q"][0],
                        full=True,
                    )
                    w.rows(
                        layer,
                        f"rank{rank}_index_weights",
                        cap.values["index_weights"].reshape(rows, -1),
                        full=True,
                    )
            if "index_rows" in cap0.values:
                w.rows(
                    layer,
                    "index_rows",
                    torch.full((rows,), cap0.values["index_rows"], dtype=torch.int64),
                    full=True,
                )
            for which, mixes in zip(("attn", "ffn"), cap0.hc_mixes):
                for name, value in zip(("pre", "post", "comb"), mixes):
                    w.rows(layer, f"{which}_{name}", value[0], full=True)


# ------------------------------------------------------------------ schedule/state
def load_tokens(args) -> list[int]:
    if args.tokens:
        return [int(t) for t in args.tokens.split(",")]
    if args.tokens_file:
        value = json.loads(Path(args.tokens_file).read_text())
        return [int(t) for t in (value["tokens"] if isinstance(value, dict) else value)]
    require(args.synthetic > 0, "provide --tokens, --tokens-file or --synthetic N")
    generator = torch.Generator().manual_seed(args.seed)
    return torch.randint(
        1000, 128000, (args.synthetic,), generator=generator, device="cpu"
    ).tolist()


def build_steps(mode: str, start: int, count: int, first_index: int = 0) -> list[Step]:
    if mode == "stepwise":
        return [Step(first_index + i, start + i, 1) for i in range(count)]
    require(
        mode == "aligned-c16" and start == 0,
        "aligned-c16 schedules start at position 0",
    )
    prefix = (count // 16) * 16
    steps = [Step(first_index + i, 16 * i, 16) for i in range(prefix // 16)]
    steps += [
        Step(first_index + len(steps) + i, prefix + i, 1) for i in range(count - prefix)
    ]
    return steps


def synthetic_states(
    runner: Runner, layers: list[int], start: int, seed: int, tie_fraction: float
) -> dict:
    """Deterministic plausible state for positions [0, start) of each layer (all ranks).

    Window slots, compressed rows and index keys pass through the official fake quantizers
    (FP8 1x32 over the whole window row; FP4 E2M1/16 + E4M3 compressed rows; FP4/32 + E8M0
    index keys), so they are in the image of the official computation; compressor tails
    hold raw FP32 kv / score rows.  ``tie_fraction`` duplicates index-key rows so equal
    Indexer scores (top-k ties) are guaranteed.  With ``--index-k-policy official`` layer 20's
    synthetic keys double as the published cache read by owners at even positions when
    layer 20 is not in the run.
    """
    official, m, lay = runner.official, runner.margs, runner.layout
    device = runner.device
    injected = {}

    def generator(layer):
        return torch.Generator(device=device).manual_seed(seed * 1000003 + layer)

    def randn(gen, shape, scale=1.0):
        value = torch.randn(shape, generator=gen, device=device, dtype=torch.float32)
        return (value * scale).bfloat16()

    def fill(targets, rows, width, gen, scale, quantize):
        """rows [0, rows) of every target, generated SYNTHETIC_CHUNK rows at a time."""
        for begin in range(0, rows, SYNTHETIC_CHUNK):
            end = min(rows, begin + SYNTHETIC_CHUNK)
            chunk = randn(gen, (1, end - begin, width), scale)
            quantize(chunk)
            for target in targets:
                target[:, begin:end] = chunk

    def keys_into(targets, gen, rows):
        fill(
            targets,
            rows,
            m.index_head_dim,
            gen,
            1.0,
            lambda x: official.fp4_act_quant(x, official.fp4_block_size, True),
        )
        duplicates = int(rows * tie_fraction)
        if duplicates:
            source = torch.randint(
                0, rows, (duplicates,), generator=gen, device=device
            ).cpu()
            target = torch.randint(
                0, rows, (duplicates,), generator=gen, device=device
            ).cpu()
            # One write per target row (its first draw): CUDA index_put_ with repeated
            # indices is order-nondeterministic, so repeats must not reach it.
            target, first_draw = np.unique(target.numpy(), return_index=True)
            source = torch.from_numpy(source.numpy()[first_draw]).to(device)
            target = torch.from_numpy(target).to(device)
            first = targets[0]
            first[0, target] = first[0, source]
            for other in targets[1:]:
                if other is not first:
                    other[:, :rows] = first[:, :rows]

    for layer in layers:
        gen = generator(layer)
        ratio = lay.ratios[layer]
        states = [runner.states[layer][rank] for rank in range(runner.size)]
        window = randn(gen, (1, m.window_size, m.head_dim), 0.5)
        official.act_quant(
            window,
            official.fp8_block_size,
            official.scale_fmt,
            official.scale_dtype,
            True,
        )
        for state in states:
            state["attn.window_kv_cache"].copy_(window)
        # The ring and the compressor tails are rewritten in place by the run: snapshot them.
        # The caches only grow, so their injected leading rows can stay views.
        values = {"attn.window_kv_cache": window.clone()}
        if layer in lay.kv_sources:
            rows = start // ratio
            fill(
                [s["attn.compress_kv_cache"] for s in states],
                rows,
                m.head_dim,
                gen,
                0.5,
                lambda x: official.fp4_act_quant(
                    x, 16, True, scale_dtype=torch.float8_e4m3fn
                ),
            )
            values["attn.compress_kv_cache"] = states[0]["attn.compress_kv_cache"][
                :, :rows
            ]
            if ratio > 1:
                tail = (1, ratio, m.head_dim)
                for name in ("attn.compressor.kv_state", "attn.compressor.score_state"):
                    value = torch.randn(
                        tail, generator=gen, device=device, dtype=torch.float32
                    )
                    for state in states:
                        state[name].copy_(value)
                    values[name] = value
            if layer in lay.owners:
                keys_into([s["attn.indexer.k_cache"] for s in states], gen, rows)
                values["attn.indexer.k_cache"] = states[0]["attn.indexer.k_cache"][
                    :, :rows
                ]
        injected[layer] = values
    publisher = lay.owners[-1] if lay.owners else None
    if (
        runner.policy == "official"
        and publisher is not None
        and publisher not in layers
    ):
        rows = start // lay.ratios[publisher]
        full = torch.zeros(
            (1, m.max_seq_len // lay.ratios[publisher], m.index_head_dim),
            dtype=torch.bfloat16,
            device=device,
        )
        keys_into([full], generator(publisher), rows)
        runner.published = [full] * runner.size  # read-only: the ranks may share it
        runner.published_rows = rows
        injected["published_index_k"] = full[:, :rows]
    return injected


def load_state(runner: Runner, layers: list[int], source: Path) -> dict:
    injected = {}
    for layer in layers:
        directory = source / f"L{layer:02d}"
        values = {}
        for name in runner.states[layer][0]:
            data = (directory / f"{name}.bin").read_bytes()
            target = runner.states[layer][0][name]
            value = torch.frombuffer(bytearray(data), dtype=target.dtype)
            # caches may hold only their leading rows (injected_state/ layout)
            value = (
                value.view(1, -1, target.size(-1))
                if value.numel() != target.numel()
                else value.view(target.shape)
            )
            require(value.size(1) <= target.size(1), f"state {layer}/{name} too long")
            for rank in range(runner.size):
                runner.states[layer][rank][name][:, : value.size(1)] = value.to(
                    runner.device
                )
            values[name] = value
        injected[layer] = values
    published = source / "published_index_k.bin"
    if published.exists():
        meta = json.loads((source / "published_index_k.json").read_text())
        value = torch.frombuffer(
            bytearray(published.read_bytes()), dtype=torch.bfloat16
        )
        value = value.view(meta["shape"]).to(runner.device)
        runner.published = [value] + [value.clone() for _ in range(runner.size - 1)]
        runner.published_rows = meta["rows"]
    return injected


def cached_token_map(engram_module, cache_dir: Path | None, tokenizer_sha: str):
    """engram.build_compressed_token_map, cached by tokenizer SHA (it decodes 129k ids)."""
    original = engram_module.build_compressed_token_map

    def cached(tokenizer):
        if cache_dir is None:
            return original(tokenizer)
        path = cache_dir / f"engram-token-map-{tokenizer_sha[:16]}.json"
        if path.exists():
            value = json.loads(path.read_text())
            return value["lookup"], value["vocab_size"]
        lookup, size = original(tokenizer)
        cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"lookup": lookup, "vocab_size": size}))
        return lookup, size

    engram_module.build_compressed_token_map = cached


# ------------------------------------------------------------------ main flow
def run(args) -> None:
    started = time.time()
    device = torch.device(args.device)
    require(not args.output.exists(), "output must be new")
    torch.set_default_dtype(torch.bfloat16)
    if device.type == "cuda":
        torch.cuda.set_device(0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    official, kernel, provenance = load_official(
        args.model,
        kernel_override=args.kernel_override,
        source_revision=getattr(args, "source_revision", REVISION),
    )
    install_gb10_sparse_attention(official, torch)
    set_globals(official, torch, world=args.world, rank=0)
    indexer_score = None
    if args.indexer_score_lib:
        indexer_score = IndexerScore(Path(args.indexer_score_lib))  # contract R-idx
    official_torch = OfficialTorch(indexer_score)
    official.torch = official_torch
    embedding_cls, engram_cls = demand_row_classes(official)
    official.ParallelEngramEmbedding = engram_cls
    tokens = load_tokens(args)
    prompt = len(tokens)
    start_position = args.start_position
    end_position = start_position + prompt + args.decode
    max_seq = args.max_seq_len or int(math.ceil(max(end_position, 128) / 128) * 128)
    require(max_seq >= end_position, "--max-seq-len below the schedule")
    overrides = {"max_batch_size": 1, "max_seq_len": max_seq, "temperature": 0.0}
    if args.config_override:
        overrides.update(json.loads(args.config_override))
    margs = official_args(official, args.model, **overrides)
    layout = Layout(margs)
    layers = parse_range(args.layers, margs.n_layers)
    layout.check_subset(layers)
    full_model = layers[0] == 0 and layers[-1] == margs.n_layers - 1
    has_head = layers[-1] == margs.n_layers - 1 and (
        layers[0] == 0 or args.input_hidden
    )
    require(
        start_position == 0 or not full_model, "--start-position needs a layer subset"
    )
    require(args.decode == 0 or full_model, "greedy decode needs the full model")
    require(
        args.prompt_mode == "stepwise"
        or (start_position == 0 and (layers[0] == 0 or args.input_hidden)),
        "aligned-c16 runs start at position 0 (layer 0, or a chained --input-hidden segment)",
    )
    ckpt = Checkpoint(args.model, args.weights)
    steps = build_steps(args.prompt_mode, start_position, prompt)
    if args.prompt_mode == "aligned-c16":
        import aligned_c16

        provenance["aligned_c16_adapter"] = aligned_c16.install(official)
    world = tpn.RankWorld(torch, device, size=args.world)
    tpn.install(official, world)
    engram_layers = [x for x in margs.engram_layer_ids if x in layers]
    engram_layout = official.EngramLayout.from_args(margs)
    runner = Runner(
        official,
        kernel,
        ckpt,
        margs,
        device,
        world,
        layers=layers,
        steps=steps,
        policy=args.index_k_policy,
        engram_layout=engram_layout,
        detail=args.detail,
    )
    official_torch.runner = runner
    try:
        with torch.device(device), torch.inference_mode():
            runner.prepare_states()
            injected = {}
            if start_position:
                if args.inject_state == "synthetic":
                    injected = synthetic_states(
                        runner,
                        layers,
                        start_position,
                        args.state_seed,
                        args.tie_fraction,
                    )
                else:
                    injected = load_state(runner, layers, Path(args.inject_state))
            hash_state = None
            history = []
            if engram_layers:
                import engram as engram_module
                from transformers import AutoTokenizer

                tokenizer_path = args.tokenizer or args.model
                tokenizer_sha = file_sha256(Path(tokenizer_path) / "tokenizer.json")
                cached_token_map(engram_module, args.cache_dir, tokenizer_sha)
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_path, local_files_only=True
                )
                hash_state = official.NgramHashState(
                    margs, engram_layout, tokenizer
                ).to(device)
                if start_position:
                    count = min(start_position, margs.engram_max_ngram_size - 1)
                    generator = torch.Generator().manual_seed(
                        args.state_seed * 7919 + 17
                    )
                    history = torch.randint(
                        1000, 128000, (count,), generator=generator, device="cpu"
                    ).tolist()
                    hash_state(
                        torch.tensor([history], device=device), start_position - count
                    )
            token_tensor = torch.tensor([tokens], dtype=torch.int64, device=device)
            hashes = {}
            if hash_state is not None:
                for step in steps:
                    offset = step.start - start_position
                    hashes[step.index] = hash_state(
                        token_tensor[:, offset : offset + step.rows], step.start
                    )
            inputs = prepare_inputs(
                args,
                runner,
                margs,
                embedding_cls,
                ckpt,
                steps,
                token_tensor,
                start_position,
            )
            writer_root = args.output
            writer_root.mkdir(parents=True)
            dump_layers = set(parse_range(args.dump_layers, margs.n_layers))
            dump_roles = set(args.dump_roles.split(",")) if args.dump_roles else None
            writer = TraceWriter(
                writer_root, dump_layers, args.record_scores, args.detail, dump_roles
            )
            recorder = StepRecorder(writer, runner, margs)
            injected_rows = start_position
            passes = plan_passes(
                layout,
                steps,
                layers,
                policy=args.index_k_policy,
                exact_scores=args.exact_scores,
                injected_rows=injected_rows,
            )
            layer_seconds = {}
            runner.final_rows = {
                o: start_position // layout.ratios[o] for o in layout.owners
            }
            cone_plan = None
            if args.cone:
                import cone

                require(
                    full_model
                    and args.prompt_mode == "stepwise"
                    and not start_position
                    and not args.decode,
                    "--cone needs a full-model stepwise prompt from 0",
                )
                cone_plan = cone.plan(
                    [int(t) for t in args.cone.split(",")],
                    prompt,
                    n_layers=margs.n_layers,
                    source=max(layout.kv_sources),
                    window=margs.window_size,
                )
            recorder.row_layers = 0
            for schedule in passes:
                for layer in layers:
                    began = time.time()
                    selected, project = schedule, frozenset()
                    if cone_plan is not None:
                        rows = cone_plan[layer]
                        keep = set(rows["full"]) | set(rows["project"])
                        selected = [s for s in schedule if s.start in keep]
                        project = frozenset(
                            s.index for s in selected if s.start in set(rows["project"])
                        )
                    runner.run_layer(layer, selected, inputs, hashes, recorder, project)
                    runner.forget_records(layer + 1)
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    layer_seconds.setdefault(layer, 0.0)
                    layer_seconds[layer] += time.time() - began
                runner.records.clear()
                mark_final_rows(runner, schedule[-1])
            final, generated, step_log, heads_info = finish(
                args,
                runner,
                margs,
                ckpt,
                steps,
                inputs,
                hashes,
                hash_state,
                token_tensor,
                tokens,
                embedding_cls,
                writer,
                recorder,
                has_head,
                start_position,
                layers,
                cone_plan,
            )
            if cone_plan is not None:
                heads_info["cone"] = {
                    "targets": sorted(cone_plan[margs.n_layers - 1]["out"]),
                    "source": max(layout.kv_sources),
                    "plan": {
                        str(k): {
                            "out": v["out"],
                            "full_calls": len(v["full"]),
                            "projection_calls": len(v["project"]),
                        }
                        for k, v in cone_plan.items()
                    },
                }
            write_outputs(
                args,
                runner,
                writer,
                provenance,
                margs,
                tokens,
                generated,
                final,
                step_log,
                heads_info,
                injected,
                layers,
                full_model,
                has_head,
                indexer_score,
                passes,
                layer_seconds,
                started,
                max_seq,
                start_position,
                end_position,
                history,
                recorder.row_layers,
            )
    finally:
        world.close()


def mark_final_rows(runner, last: Step) -> None:
    """Owners in the run have final key rows through ``last``."""
    lay = runner.layout
    for owner in lay.owners:
        if owner in runner.layers:
            runner.final_rows[owner] = max(
                runner.final_rows.get(owner, 0), lay.compress_len(owner, last)
            )


def prepare_inputs(
    args, runner, margs, embedding_cls, ckpt, steps, token_tensor, start_position
) -> dict:
    """(h, pre_mix) per step for the first layer of the run."""
    official, device = runner.official, runner.device
    inputs = {}
    if args.input_hidden:
        data = bytearray(Path(args.input_hidden).read_bytes())
        hidden = torch.frombuffer(data, dtype=torch.bfloat16).view(
            1, -1, margs.hc_mult, margs.dim
        )
        require(
            hidden.size(1) == token_tensor.size(1),
            "--input-hidden rows differ from the prompt",
        )
        hidden = hidden.to(device)
        if args.input_pre_mix:
            data = bytearray(Path(args.input_pre_mix).read_bytes())
            pre = (
                torch.frombuffer(data, dtype=torch.float32)
                .view(1, -1, margs.hc_mult)
                .to(device)
            )
        else:
            pre = official.make_identity_pre_mix(hidden, margs.hc_mult)
        for step in steps:
            offset = step.start - start_position
            rows = slice(offset, offset + step.rows)
            inputs[step.index] = (
                hidden[:, rows].contiguous(),
                pre[:, rows].contiguous(),
            )
        return inputs
    embeds = build_embeddings(runner, embedding_cls, ckpt, margs)
    for step in steps:
        offset = step.start - start_position
        ids = token_tensor[:, offset : offset + step.rows]
        h = embed_step(runner, embeds, ids, margs)
        inputs[step.index] = (h, official.make_identity_pre_mix(h, margs.hc_mult))
    return inputs


def build_embeddings(runner, embedding_cls, ckpt, margs):
    official = runner.official
    embeds = []
    for rank in range(runner.size):
        official.world_size, official.rank = runner.size, rank
        module = embedding_cls(margs.vocab_size, margs.dim)
        module.bind(ckpt, "embed.weight")
        embeds.append(module)
    return embeds


def embed_step(runner, embeds, ids, margs):
    """Transformer.forward head: ParallelEmbedding, then hc_mult copies."""

    def task(rank):
        h = embeds[rank](ids.clone())
        return h.unsqueeze(2).repeat(1, 1, margs.hc_mult, 1)

    hs = runner.world.run(*[lambda r=r: task(r) for r in range(runner.size)])
    require(
        all(torch.equal(hs[0].view(torch.uint8), h.view(torch.uint8)) for h in hs[1:]),
        f"TP{runner.size} embedding diverged",
    )
    return hs[0]


def build_head(runner, ckpt, margs):
    official, device = runner.official, runner.device
    norms, heads = [], []
    for rank in range(runner.size):
        official.world_size, official.rank = runner.size, rank
        with torch.device(device):
            norm = official.RMSNorm(margs.dim, margs.norm_eps)
            head = official.ParallelHead(
                margs.vocab_size, margs.dim, margs.norm_eps, margs.hc_eps
            )
        norm.weight.data.copy_(ckpt.tensor("norm.weight").to(device))
        part = margs.vocab_size // runner.size
        rows = ckpt.tensor("head.weight")[rank * part : (rank + 1) * part]
        head.weight.data.copy_(rows.to(device=device, dtype=torch.float32))
        norms.append(norm)
        heads.append(head)
    return norms, heads


def finish(
    args,
    runner,
    margs,
    ckpt,
    steps,
    inputs,
    hashes,
    hash_state,
    token_tensor,
    tokens,
    embedding_cls,
    writer,
    recorder,
    has_head,
    start_position,
    layers,
    cone_plan=None,
):
    """Head over the prompt (last row, or every row with --all-logits), then greedy decode."""
    final, generated, step_log, heads_info = {}, [], [], {}
    last = steps[-1]
    if not has_head:
        for step in steps:
            h, pre = inputs[step.index]
            writer.rows(layers[-1], "final_hidden", h[0], full=True)
            writer.rows(layers[-1], "final_pre_mix", pre[0], full=True)
        return final, generated, step_log, heads_info
    norms, heads = build_head(runner, ckpt, margs)

    def head_step(step, key):
        h, pre = inputs[step.index]
        collapsed, normed, logits = runner.head(norms, heads, h, pre)
        final[key] = {
            "collapsed": collapsed[:, -1],
            "norm": normed[:, -1],
            "logits": logits.float(),
        }
        return int(logits.argmax(dim=-1).item())

    if args.chunk_head:
        # Legacy validation (frozen p513): ParallelHead over every row of each call (M = rows).
        for step in steps:
            h, pre = inputs[step.index]
            _, normed, logits = runner.head(norms, heads, h, pre, full_logits=True)
            for r in range(step.rows):
                final[f"row-{step.start + r:07d}"] = {
                    "norm": normed[0, r],
                    "logits": logits[0, r].float(),
                }
    targets = None
    if cone_plan is not None:
        targets = set(cone_plan[margs.n_layers - 1]["out"])
    teacher = []
    if args.all_logits:
        for step in steps[:-1]:
            if targets is not None and step.start + step.rows - 1 not in targets:
                continue  # rows outside the cone have no final hidden

            token = head_step(step, f"prompt-{step.start + step.rows - 1:07d}")
            nxt = tokens[step.start + step.rows - start_position]
            teacher.append(
                {
                    "position": step.start + step.rows - 1,
                    "argmax": token,
                    "next_prompt_token": nxt,
                }
            )
    generated.append(head_step(last, "step-00000"))
    step_log.append(
        {
            "kind": "prompt",
            "start": start_position,
            "tokens": len(tokens),
            "mode": args.prompt_mode,
            "greedy": generated[-1],
        }
    )
    if teacher:
        step_log[-1]["teacher_forced"] = teacher
    if args.batched_head:
        # Diagnostic only: the frozen generation16 driver evaluated ParallelHead once over
        # every prompt row (M = N), which is not the decode path's M = 1 GEMM.
        hs = torch.cat([inputs[s.index][0] for s in steps], dim=1)
        pres = torch.cat([inputs[s.index][1] for s in steps], dim=1)
        _, normed, logits = runner.head(norms, heads, hs, pres, full_logits=True)
        heads_info["batched_head"] = {"rows": int(hs.size(1))}
        final["batched-head"] = {"norm": normed[0], "logits": logits[0].float()}
    position = last.start + last.rows
    for step_number in range(1, args.decode + 1):
        step = Step(last.index + step_number, position, 1)
        runner.steps.append(step)
        ids = torch.tensor([[generated[-1]]], dtype=torch.int64, device=runner.device)
        if hash_state is not None:
            hashes[step.index] = hash_state(ids, step.start)
        embeds = build_embeddings(runner, embedding_cls, ckpt, margs)
        h = embed_step(runner, embeds, ids, margs)
        inputs[step.index] = (
            h,
            runner.official.make_identity_pre_mix(h, margs.hc_mult),
        )
        for layer in layers:
            runner.run_layer(layer, [step], inputs, hashes, recorder)
        runner.records.clear()
        mark_final_rows(runner, step)
        generated.append(head_step(step, f"step-{step_number:05d}"))
        step_log.append(
            {
                "kind": "decode",
                "start": position,
                "tokens": 1,
                "input": int(ids.item()),
                "greedy": generated[-1],
            }
        )
        position += 1
    return final, generated, step_log, heads_info


def write_outputs(
    args,
    runner,
    writer,
    provenance,
    margs,
    tokens,
    generated,
    final,
    step_log,
    heads_info,
    injected,
    layers,
    full_model,
    has_head,
    indexer_score,
    passes,
    layer_seconds,
    started,
    max_seq,
    start_position,
    end_position,
    history,
    row_layers,
):
    output = args.output
    cone_info = heads_info.pop("cone", None)
    (output / "tokens.json").write_text(
        json.dumps({"prompt": tokens, "generated": generated})
    )
    final_dir = output / "final"
    final_dir.mkdir(exist_ok=True)
    for key, value in final.items():
        for role, tensor in value.items():
            (final_dir / f"{key}.{role}.bin").write_bytes(raw(tensor))

    def write_published(directory: Path) -> None:
        if runner.published[0] is None:
            return
        directory.mkdir(parents=True, exist_ok=True)
        value = runner.published[0]
        (directory / "published_index_k.bin").write_bytes(raw(value))
        (directory / "published_index_k.json").write_text(
            json.dumps(
                {
                    "shape": list(value.shape),
                    "rows": runner.published_rows,
                    "meaning": "index keys the last owner (layer 20) published; read by ratio-2 "
                    "owners at even positions when layer 20 is not in the run",
                }
            )
        )

    if args.dump_state:
        for layer in layers:
            directory = output / "state" / f"L{layer:02d}"
            directory.mkdir(parents=True, exist_ok=True)
            for name, value in runner.states[layer][0].items():
                (directory / f"{name}.bin").write_bytes(raw(value))
        write_published(output / "state")
    for layer, values in sorted(
        (k, v) for k, v in injected.items() if isinstance(k, int)
    ):
        directory = output / "injected_state" / f"L{layer:02d}"
        directory.mkdir(parents=True, exist_ok=True)
        for name, value in values.items():
            (directory / f"{name}.bin").write_bytes(raw(value))
    if "published_index_k" in injected:
        write_published(output / "injected_state")
    files, roles = writer.write()
    receipt = {
        "schema_version": 1,
        "kind": KIND,
        "contract": "official",
        "engine": f"tp{runner.size}-emulated-single-gpu-layer-major",
        "world": runner.size,
        "ranks": list(range(runner.size)),
        "all_reduce": "R4: rank-ordered left fold in the tensor dtype (BF16 rounded "
        "after every add); all_gather in rank order",
        "rank_roles": "rank{r}_<scope>_partial: rank r's operand of the all-reduce in "
        "scope wo_b / moe / index_score / engram_rows (--detail)",
        "model": "deepseek-ai/DeepSeek-V4.1-Flash",
        "index_sha256": file_sha256(runner.ckpt.index_path),
        **provenance,
        "script_sha256": {
            p.name: file_sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))
        },
        "environment": environment(torch),
        "prompt_mode": args.prompt_mode,
        "index_k_policy": args.index_k_policy,
        "layers": layers,
        "full_model": full_model,
        "has_head": bool(has_head),
        "indexer_score": (
            {
                "kind": "pinned (R-idx)",
                "library": str(indexer_score.path),
                "sha256": indexer_score.sha256,
                "contract": indexer_score.contract,
                "calls": indexer_score.calls,
            }
            if indexer_score is not None
            else {"kind": "official einsum"}
        ),
        "input_hidden_sha256": file_sha256(Path(args.input_hidden))
        if args.input_hidden
        else None,
        "input_pre_mix": (
            "file " + file_sha256(Path(args.input_pre_mix))
            if args.input_pre_mix
            else "identity (make_identity_pre_mix)"
        ),
        "start_position": start_position,
        "prompt_tokens": len(tokens),
        "decode_steps": args.decode,
        "max_seq_len": max_seq,
        "tokens_sha256": sha256(json.dumps(tokens).encode()),
        "generated": generated,
        "steps": step_log,
        "passes": [
            [s.start for s in schedule[:1]] + [schedule[-1].start + schedule[-1].rows]
            for schedule in passes
            if schedule
        ],
        "dump_layers": sorted(writer.dump_layers),
        "inject_state": args.inject_state if start_position else None,
        "state_seed": args.state_seed if start_position else None,
        "tie_fraction": args.tie_fraction if start_position else None,
        "engram_history": history,
        "synthetic_seed": args.seed if args.synthetic else None,
        "compress_ratios": [margs.compress_ratios[x] for x in layers],
        "row_positions": [start_position, end_position],
        "row_layers": row_layers,
        "cone": cone_info,
        "heads": heads_info,
        "roles": roles,
        "files": files,
        "timing_noncanonical": {
            "wall_seconds": round(time.time() - started, 1),
            "layer_seconds": {str(k): round(v, 3) for k, v in layer_seconds.items()},
            "expert_loads": runner.expert_loads,
            "expert_bytes": runner.expert_bytes,
            "checkpoint_bytes": runner.ckpt.bytes_read,
            "collectives": runner.world.collectives,
            "peak_memory_bytes": (
                torch.cuda.max_memory_allocated()
                if runner.device.type == "cuda"
                else None
            ),
        },
    }
    (output / "receipt.json").write_text(
        json.dumps(receipt, indent=1, sort_keys=True) + "\n"
    )
    print(
        json.dumps(
            {
                "generated": generated,
                "receipt_sha256": file_sha256(output / "receipt.json"),
                "wall_seconds": receipt["timing_noncanonical"]["wall_seconds"],
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "model",
        type=Path,
        help="official root: inference/, model.safetensors.index.json, tokenizer",
    )
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument(
        "--weights", type=Path, help="directory of the safetensors shards"
    )
    parser.add_argument(
        "--tokenizer", type=Path, help="tokenizer directory (default: model)"
    )
    parser.add_argument("--cache-dir", type=Path, help="cache for the Engram token map")
    parser.add_argument("--tokens", help="comma-separated prompt token ids")
    parser.add_argument(
        "--tokens-file", help="JSON list (or {'tokens': [...]}) of prompt ids"
    )
    parser.add_argument(
        "--synthetic", type=int, default=0, help="seeded synthetic prompt length"
    )
    parser.add_argument("--seed", type=int, default=671)
    parser.add_argument(
        "--decode", type=int, default=0, help="greedy steps after the prompt"
    )
    parser.add_argument(
        "--prompt-mode", choices=("stepwise", "aligned-c16"), default="stepwise"
    )
    parser.add_argument(
        "--index-k-policy",
        choices=("owner", "official"),
        default="owner",
        help="owner = contract R-own (default; every index-key owner reads its "
        "own keys); official = model.py's stepwise-decode read of the last "
        "published cache (diagnostics)",
    )
    parser.add_argument(
        "--exact-scores",
        action="store_true",
        help="plan passes so even stale-read index scores are exact",
    )
    parser.add_argument(
        "--record-scores",
        action="store_true",
        help="record all-reduced Indexer scores and layer-20 candidate blocks",
    )
    parser.add_argument("--layers", default="all")
    parser.add_argument(
        "--input-hidden", help="bf16 [N,4,dim] rows fed to the first layer"
    )
    parser.add_argument(
        "--input-pre-mix", help="fp32 [N,4] pre-mix rows (default identity)"
    )
    parser.add_argument("--start-position", type=int, default=0)
    parser.add_argument(
        "--inject-state",
        default="synthetic",
        help="'synthetic' or a previous output's state/ directory",
    )
    parser.add_argument("--state-seed", type=int, default=1)
    parser.add_argument("--tie-fraction", type=float, default=0.0)
    parser.add_argument("--max-seq-len", type=int, default=0)
    parser.add_argument(
        "--dump-layers", default="none", help="layers with full per-row tensors"
    )
    parser.add_argument(
        "--dump-roles",
        help="comma list restricting which large roles "
        "--dump-layers writes in full (default: all)",
    )
    parser.add_argument(
        "--dump-state", action="store_true", help="write final per-layer state"
    )
    parser.add_argument(
        "--detail",
        action="store_true",
        help="per-rank TP partials, q, sparse outputs and HC coefficients",
    )
    parser.add_argument(
        "--all-logits",
        action="store_true",
        help="decode-path prediction (M = 1 head) after every prompt row",
    )
    parser.add_argument(
        "--batched-head",
        action="store_true",
        help="diagnostic: one M = N head GEMM over all prompt rows",
    )
    parser.add_argument(
        "--chunk-head",
        action="store_true",
        help="legacy validation: ParallelHead over every row of each call",
    )
    parser.add_argument(
        "--cone",
        help="CED harness: comma list of target positions; decoder "
        "layers run only their cone rows (cone.py)",
    )
    parser.add_argument(
        "--world",
        type=int,
        choices=(2, 4),  # tpn.WORLD_SIZES
        default=2,
        help="official world_size emulated on the device (2 = TP2, 4 = TP4)",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--kernel-override", type=Path, help="CPU unit tests only")
    parser.add_argument("--source-revision", choices=SOURCE_REVISIONS, default=REVISION)
    parser.add_argument(
        "--indexer-score-lib",
        help="contract R-idx: .so with mirage_v41_indexer_score, or .py score(q, kv)",
    )
    parser.add_argument(
        "--config-override", help="JSON ModelArgs overrides (unit tests only)"
    )
    args = parser.parse_args()
    args.weights = args.weights or args.model
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    run(args)


if __name__ == "__main__":
    main()
