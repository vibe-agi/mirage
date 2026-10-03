"""Byte audit: a rank Package's Resident views against the official TP2 rank shard.

The expected rank shard is derived here from the checkpoint's safetensors
header entries (name, dtype, shape) and the official ``inference/model.py``
parallel classes, independently of the Plan compiler:

* ``ParallelEmbedding``/``ParallelHead``: vocab rows split.
* ``ColumnParallelLinear``: ``attn.wq_b``, ``attn.wo_a``, ``indexer.wq_b``,
  ``indexer.weights_proj``; output rows split (FP8 block scales split with them).
* Storage pair: every view keeps the checkpoint's dtype - ``wo_a`` stays FP8 with
  its UE8M0 scales (not convert.py's BF16) and the head stays BF16 (not the
  official FP32); both conversions are exact and replayed by the kernels.
* S5 (docs/plans/deepseek-v41-long-context.md §10): every rank Package holds the
  Indexer's ``wq_b`` (+ scale) and ``weights_proj`` whole, i.e. its official
  half plus the other rank's half; the audit reports those other halves as
  ``index_replication_bytes`` on top of the official rank shard.
* ``RowParallelLinear``: ``attn.wo_b``; input columns split.
* ``Attention.attn_sink``: ``n_local_heads`` rows.
* ``Compressor``: ``wkv``/``wgate`` FP32 when ``compress_ratio > 1``.
* Everything else in the text backbone is replicated in its checkpoint dtype.

Excluded by construction (not Resident in any rank Package): routed Experts
(owner Expert pools), both Engram tables (random-access artifacts on rank 0),
``gate.bias_vl`` (vision routing), and the DSpark/MTP and vision scopes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

from ..errors import MirageError

_WORLD = 2
_ELEMENT = {
    "BF16": ("bf16", 2),
    "F32": ("fp32", 4),
    "F8_E4M3": ("fp8_e4m3", 1),
    "F8_E8M0": ("uint8", 1),
    "I8": ("int8", 1),
}
_WIDTH = {"bf16": 2, "fp32": 4, "fp8_e4m3": 1, "uint8": 1, "int32": 4, "int64": 8}
_LAYER = r"layers\.(?P<layer>\d+)\."
_ROWS = re.compile(
    r"embed\.weight|head\.weight|"
    + _LAYER
    + r"attn\.(?:wq_b\.(?:weight|scale)|attn_sink|wo_a\.(?:weight|scale))"
)
# Officially ColumnParallel (rows split), replicated whole in every rank Package (S5).
_INDEX_REPLICATED = re.compile(
    _LAYER + r"attn\.indexer\.(?:wq_b\.(?:weight|scale)|weights_proj\.weight)"
)
_COLUMNS = re.compile(_LAYER + r"attn\.wo_b\.(?:weight|scale)")
_COMPRESSOR_FP32 = re.compile(_LAYER + r"attn\.compressor\.(?:wkv|wgate)\.weight")
_EXCLUDED = re.compile(
    r"(?:mtp|vision|aligner)\..*|image_(?:start|end|newline)|"
    + _LAYER
    + r"(?:ffn\.experts\.\d+\..*|engram\.embed\.(?:weight|scale)|ffn\.gate\.bias_vl)"
)
GENERATED_VIEWS = frozenset(
    (
        "resident.engram.token_map",
        "resident.engram.primes",
        "resident.engram.offsets",
        "resident.engram.multipliers",
        "resident.rope.compressed",
    )
)


def _require(value: bool, reason: str) -> None:
    if not value:
        raise MirageError("DeepSeek rank byte audit: " + reason)


def official_rank_shard(
    headers: Iterable[tuple[str, str, tuple[int, ...]]],
    *,
    tp_rank: int,
    compress_ratios: tuple[int, ...],
) -> tuple[dict[str, tuple[str, tuple[int, ...]]], dict[str, int]]:
    """Return ``{view_id: (dtype, local_shape)}`` and excluded byte totals."""
    _require(type(tp_rank) is int and 0 <= tp_rank < _WORLD, "rank must be 0 or 1")
    expected: dict[str, tuple[str, tuple[int, ...]]] = {}
    excluded = {
        "routed_experts": 0,
        "engram_tables": 0,
        "vision_router_bias": 0,
        "dspark_and_vision_scopes": 0,
    }
    for name, dtype, shape in headers:
        _require(
            dtype in _ELEMENT and all(type(item) is int and item > 0 for item in shape),
            f"header entry differs: {name}",
        )
        stored, width = _ELEMENT[dtype]
        size = math.prod(shape) * width
        if _EXCLUDED.fullmatch(name):
            if name.startswith(("mtp.", "vision.", "aligner.", "image_")):
                excluded["dspark_and_vision_scopes"] += size
            elif ".ffn.experts." in name:
                excluded["routed_experts"] += size
            elif ".engram.embed." in name:
                excluded["engram_tables"] += size
            else:
                excluded["vision_router_bias"] += size
            continue
        target, local = stored, tuple(shape)
        rows, columns = _ROWS.fullmatch(name), _COLUMNS.fullmatch(name)
        if _INDEX_REPLICATED.fullmatch(name):
            _require(shape[0] % _WORLD == 0, f"row split is uneven: {name}")
        if rows:
            _require(shape[0] % _WORLD == 0, f"row split is uneven: {name}")
            local = (shape[0] // _WORLD, *shape[1:])
        elif columns:
            _require(
                len(shape) == 2 and shape[1] % _WORLD == 0,
                f"column split is uneven: {name}",
            )
            local = (shape[0], shape[1] // _WORLD)
        else:
            promote = _COMPRESSOR_FP32.fullmatch(name)
            if promote and compress_ratios[int(promote.group("layer"))] > 1:
                _require(
                    stored == "bf16", f"compressor checkpoint dtype differs: {name}"
                )
                target = "fp32"
        view_id = (
            f"resident.{name}.rank{tp_rank}" if rows or columns else f"resident.{name}"
        )
        _require(view_id not in expected, f"header repeats {name}")
        expected[view_id] = (target, local)
    return expected, excluded


def audit_rank_resident(
    headers: Iterable[tuple[str, str, tuple[int, ...]]],
    views: Iterable[Mapping[str, object]],
    *,
    tp_rank: int,
    compress_ratios: tuple[int, ...],
) -> dict[str, object]:
    """Compare every Resident view (Plan operand or published Resident view).

    ``views`` rows carry ``view_id``, ``dtype``, ``shape`` and ``bytes`` (Plan
    operand) or ``length`` (published Resident index view).
    """
    expected, excluded = official_rank_shard(
        headers, tp_rank=tp_rank, compress_ratios=compress_ratios
    )
    observed: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for row in views:
        view_id = row.get("view_id")
        size = row.get("bytes", row.get("length"))
        _require(
            isinstance(view_id, str) and view_id not in observed and type(size) is int,
            f"view row differs: {view_id}",
        )
        observed[view_id] = (str(row.get("dtype")), tuple(row.get("shape", ())), size)
    generated = set(observed) - set(expected)
    _require(
        generated <= GENERATED_VIEWS,
        "Package has views outside the official rank shard: "
        + ", ".join(sorted(generated - GENERATED_VIEWS)[:4]),
    )
    missing = set(expected) - set(observed)
    _require(
        not missing,
        "Package misses official rank tensors: " + ", ".join(sorted(missing)[:4]),
    )
    checkpoint_bytes = 0
    for view_id, (dtype, shape) in expected.items():
        size = math.prod(shape) * _WIDTH[dtype]
        _require(
            observed[view_id] == (dtype, shape, size),
            f"view differs from the official rank shard: {view_id}",
        )
        checkpoint_bytes += size
    literal_bytes = sum(observed[view_id][2] for view_id in generated)
    split = sum(1 for view_id in expected if view_id.endswith(f".rank{tp_rank}"))
    index = {
        view_id: math.prod(shape) * _WIDTH[dtype]
        for view_id, (dtype, shape) in expected.items()
        if _INDEX_REPLICATED.fullmatch(view_id.removeprefix("resident."))
    }
    index_replication = sum(size // _WORLD for size in index.values())
    return {
        "tp_rank": tp_rank,
        "official_rank_shard_views": len(expected),
        "official_rank_shard_bytes": checkpoint_bytes - index_replication,
        "split_views": split,
        "index_replicated_views": len(index),
        "index_replication_bytes": index_replication,
        "replicated_views": len(expected) - split - len(index),
        "replicated_bytes": sum(
            math.prod(shape) * _WIDTH[dtype]
            for view_id, (dtype, shape) in expected.items()
            if not view_id.endswith(f".rank{tp_rank}") and view_id not in index
        ),
        "generated_literal_views": sorted(generated),
        "generated_literal_bytes": literal_bytes,
        "package_resident_bytes": checkpoint_bytes + literal_bytes,
        "excluded_bytes": excluded,
        "byte_exact": True,
    }
