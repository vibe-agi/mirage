"""Byte audit: a TP4 rank Package's Resident views against the world-4 shard.

Derived from safetensors header entries (name, dtype, shape) independently of
the Plan compiler, using the official ``inference/convert.py`` ``mapping``
(split key -> dim) at ``mp=4`` plus Mirage's declared, exact substitutions
(docs/plans/deepseek-v41-tp4-dspark.md §3):

* official split: ``embed``/``head`` (dim 0), ``wq_b`` (dim 0), ``wo_a``
  (dim 0), ``wo_b`` (dim 1), ``attn_sink`` (dim 0); FP8 block scales split
  with their weights (convert.py keys a ``.scale`` by the same name);
* S5 ``index32``: Indexer ``wq_b`` (+ scale) and ``weights_proj`` whole on every
  rank (convert.py splits them; the other three quarters are reported as
  ``index_replication_bytes``);
* shared expert W1/W2/W3 (+ scales) column split on dim 0 (officially
  replicated; reported as ``shared_split_bytes`` saved against the official
  replicated shard);
* compressor ``wkv``/``wgate`` widened to FP32 at ratio 2; checkpoint dtypes kept.

Excluded: routed experts (colsplit4 pools), Engram tables, ``gate.bias_vl``,
DSpark/MTP and vision scopes.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping

from ..errors import MirageError

WORLD = 4
_ELEMENT = {"BF16": ("bf16", 2), "F32": ("fp32", 4), "F8_E4M3": ("fp8_e4m3", 1),
            "F8_E8M0": ("uint8", 1), "I8": ("int8", 1)}
_WIDTH = {"bf16": 2, "fp32": 4, "fp8_e4m3": 1, "uint8": 1, "int32": 4, "int64": 8}
CONVERT_MAPPING = {"embed": 0, "wq_b": 0, "wo_a": 0, "wo_b": 1, "head": 0,
                   "attn_sink": 0, "weights_proj": 0}
_LAYER = r"layers\.(?P<layer>\d+)\."
_INDEX = re.compile(_LAYER + r"attn\.indexer\.(?:wq_b\.(?:weight|scale)|weights_proj\.weight)")
_SHARED = re.compile(_LAYER + r"ffn\.shared_experts\.w[123]\.(?:weight|scale)")
_COMPRESSOR = re.compile(_LAYER + r"attn\.compressor\.(?:wkv|wgate)\.weight")
_EXCLUDED = re.compile(
    r"(?:mtp|vision|aligner)\..*|image_(?:start|end|newline)|" + _LAYER +
    r"(?:ffn\.experts\.\d+\..*|engram\.embed\.(?:weight|scale)|ffn\.gate\.bias_vl)")
GENERATED_VIEWS = frozenset(("resident.engram.token_map", "resident.engram.primes",
                             "resident.engram.offsets", "resident.engram.multipliers",
                             "resident.rope.compressed"))


def _require(value: bool, reason: str) -> None:
    if not value:
        raise MirageError("DeepSeek TP4 byte audit: " + reason)


def convert_split_dim(name: str) -> int | None:
    """convert.py's split dim for a checkpoint name (None: replicated)."""
    if any(x in name for x in ("hc", "attn_sink", "tie2eid", "tid2eid", "ape", "image_")):
        key = name.split(".")[-1]
    else:
        key = name.split(".")[-2]
    return CONVERT_MAPPING.get(key)


def official_tp4_rank_shard(headers: Iterable[tuple[str, str, tuple[int, ...]]], *,
                            tp_rank: int, compress_ratios: tuple[int, ...]):
    """``{view_id: (dtype, shape, kind)}``; kind in official/index/shared/replicated."""
    _require(type(tp_rank) is int and 0 <= tp_rank < WORLD, "rank must be 0..3")
    expected: dict[str, tuple[str, tuple[int, ...], str]] = {}
    for name, dtype, shape in headers:
        _require(dtype in _ELEMENT and all(type(i) is int and i > 0 for i in shape),
                 f"header entry differs: {name}")
        if _EXCLUDED.fullmatch(name):
            continue
        stored = _ELEMENT[dtype][0]
        dim = convert_split_dim(name)
        kind = "official" if dim is not None else "replicated"
        if _INDEX.fullmatch(name):
            _require(dim == 0 and shape[0] % WORLD == 0, f"index split differs: {name}")
            dim, kind = None, "index"
        elif _SHARED.fullmatch(name):
            _require(dim is None, f"shared expert is officially split: {name}")
            dim, kind = 0, "shared"
        compressor = _COMPRESSOR.fullmatch(name)
        if compressor and compress_ratios[int(compressor.group("layer"))] > 1:
            _require(stored == "bf16", f"compressor checkpoint dtype differs: {name}")
            stored = "fp32"
        if dim is None:
            view_id, local = f"resident.{name}", tuple(shape)
        else:
            _require(dim < len(shape) and shape[dim] % WORLD == 0, f"split is uneven: {name}")
            local = list(shape)
            local[dim] //= WORLD
            view_id, local = f"resident.{name}.rank{tp_rank}", tuple(local)
        _require(view_id not in expected, f"header repeats {name}")
        expected[view_id] = (stored, local, kind)
    return expected


def audit_tp4_rank_resident(headers: Iterable[tuple[str, str, tuple[int, ...]]],
                            views: Iterable[Mapping[str, object]], *, tp_rank: int,
                            compress_ratios: tuple[int, ...]) -> dict[str, object]:
    """Compare every Resident view (Plan operand ``bytes`` or published ``length``)."""
    headers = list(headers)
    expected = official_tp4_rank_shard(headers, tp_rank=tp_rank, compress_ratios=compress_ratios)
    observed: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for row in views:
        view_id, size = row.get("view_id"), row.get("bytes", row.get("length"))
        _require(isinstance(view_id, str) and view_id not in observed and type(size) is int,
                 f"view row differs: {view_id}")
        observed[view_id] = (str(row.get("dtype")), tuple(row.get("shape", ())), size)
    generated = set(observed) - set(expected)
    _require(generated <= GENERATED_VIEWS, "Package has views outside the TP4 rank shard: " +
             ", ".join(sorted(generated - GENERATED_VIEWS)[:4]))
    missing = set(expected) - set(observed)
    _require(not missing, "Package misses TP4 rank tensors: " + ", ".join(sorted(missing)[:4]))
    totals = {"official": 0, "index": 0, "shared": 0, "replicated": 0}
    for view_id, (dtype, shape, kind) in expected.items():
        size = math.prod(shape) * _WIDTH[dtype]
        _require(observed[view_id] == (dtype, shape, size),
                 f"view differs from the TP4 rank shard: {view_id}")
        totals[kind] += size
    literal = sum(observed[v][2] for v in generated)
    index_replication = totals["index"] * (WORLD - 1) // WORLD
    return {
        "tp_world": WORLD, "tp_rank": tp_rank,
        "views": len(observed), "official_split_views": sum(
            1 for _, _, kind in expected.values() if kind == "official"),
        # convert.py mp=4 rank shard in checkpoint dtypes (index projections at
        # their official quarter, shared expert replicated as officially).
        "official_rank_shard_bytes": (totals["official"] + totals["index"] - index_replication +
                                      totals["replicated"] + WORLD * totals["shared"]),
        "official_split_bytes": totals["official"],
        "index_replication_bytes": index_replication,
        "index_whole_bytes": totals["index"],
        "shared_split_bytes": totals["shared"],
        "shared_split_saving_bytes": (WORLD - 1) * totals["shared"],
        "replicated_bytes": totals["replicated"],
        "generated_literal_views": sorted(generated),
        "generated_literal_bytes": literal,
        "package_resident_bytes": sum(totals.values()) + literal,
        "byte_exact": True,
    }
