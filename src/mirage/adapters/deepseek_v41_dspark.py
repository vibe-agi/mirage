"""DeepSeek-V4.1-Flash-1017 DSpark drafter: tensor inventory and the TP-N drafter layout.

Source of truth: the official ``inference/model.py`` (``DSparkBlock``, ``DSparkAttention``,
``DSparkMarkovHead``, ``DSparkConfidenceHead``, ``MoE`` with ``get_moe_config``) and the HF
``config.json``. The checkpoint stores the drafter under ``mtp.{0,1,2}`` (layer ids 40..42);
it shares the target's ``embed.weight`` and ``head.weight`` (``Transformer.__init__`` sets
``mtp[i].embed = self.embed`` and ``mtp[i].head = self.head``; convert.py drops any
``mtp.*.embed/head``).

Everything fails closed: a missing or unexpected ``mtp.*`` name, a shape or dtype that differs
from the official parameter, or a geometry this layout does not cover raises ``MirageError``.

The TP-N layout (plan docs/plans/deepseek-v41-tp4-dspark.md §3, §6 and the design note
docs/plans/deepseek-v41-dspark-drafter.md §3) follows the target at world N: heads, wo_a groups
and the wo_b K range split like ``ColumnParallelLinear``/``RowParallelLinear``; routed experts
in colsplit-N (W1/W3 rows in whole 128-row tiles, 5/5/4/4 at N = 4; W2 rows N-way); the
shared expert split N ways in 32-row blocks; the embedding is the target's vocab shard (no
drafter bytes) and the LM head is the drafter's OWN copy of the target's vocab shard in the
checkpoint's BF16 (M12: the target holds the same rows widened to FP32 for its bit-exact cuBLAS
head; the drafter's head reads half those bytes). Mirage-specific choices for the rest are documented on
``_PLACEMENT``. Drafts never change an output byte, so none of these placements is bit-gated.
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from ..errors import MirageError

ELEMENT_BYTES = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}
FP8_BLOCK = 32
EXPERT_TILE_ROWS = 128
SHARED_TARGET_TENSORS = ("embed.weight", "head.weight")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise MirageError("DeepSeek-V4.1 DSpark " + message)


def _int(values: Mapping, name: str) -> int:
    value = values.get(name)
    _require(type(value) is int and value > 0, f"{name} must be a positive integer")
    return value


@dataclass(frozen=True)
class DsparkGeometry:
    """The config fields the drafter uses (HF text_config names in comments)."""

    hidden: int            # hidden_size
    intermediate: int      # moe_intermediate_size
    heads: int             # num_attention_heads
    head_dim: int          # head_dim
    rope_dim: int          # qk_rope_head_dim
    q_rank: int            # q_lora_rank
    o_rank: int            # o_lora_rank
    o_groups: int          # o_groups
    vocab: int             # vocab_size
    target_layers: int     # num_hidden_layers (drafter layer ids follow: 40, 41, 42)
    stages: int            # num_nextn_predict_layers
    experts: int           # dspark_n_routed_experts
    topk: int              # dspark_num_experts_per_tok
    markov_rank: int       # dspark_markov_rank
    hidden_sources: tuple[int, ...]  # dspark_target_layer_ids
    block_size: int        # dspark_block_size
    noise_token_id: int    # dspark_noise_token_id
    window: int            # sliding_window
    hc_mult: int           # hc_mult

    @property
    def main_hidden_width(self) -> int:
        return self.hidden * len(self.hidden_sources)

    @property
    def mix_hc(self) -> int:
        return (2 + self.hc_mult) * self.hc_mult


def geometry(config: Mapping) -> DsparkGeometry:
    """Parse the HF config (``text_config``) and check the drafter relationships."""
    text = config.get("text_config", config)
    _require(isinstance(text, Mapping), "text_config is required")
    layers = _int(text, "num_hidden_layers")
    stages = _int(text, "num_nextn_predict_layers")
    sources = text.get("dspark_target_layer_ids")
    ratios = text.get("compress_ratios")
    _require(type(sources) is list and sources and all(type(s) is int and 0 <= s < layers
                                                       for s in sources), "target layers differ")
    _require(type(ratios) is list and len(ratios) == layers + stages, "compress_ratios differ")
    _require(all(ratio == 0 for ratio in ratios[layers:]),
             "drafter layers must be window-only (compress ratio 0)")
    _require(text.get("n_shared_experts") == 1, "needs exactly one shared expert")
    noise = text.get("dspark_noise_token_id")
    geo = DsparkGeometry(
        hidden=_int(text, "hidden_size"), intermediate=_int(text, "moe_intermediate_size"),
        heads=_int(text, "num_attention_heads"), head_dim=_int(text, "head_dim"),
        rope_dim=_int(text, "qk_rope_head_dim"), q_rank=_int(text, "q_lora_rank"),
        o_rank=_int(text, "o_lora_rank"), o_groups=_int(text, "o_groups"),
        vocab=_int(text, "vocab_size"), target_layers=layers, stages=stages,
        experts=_int(text, "dspark_n_routed_experts"), topk=_int(text, "dspark_num_experts_per_tok"),
        markov_rank=_int(text, "dspark_markov_rank"), hidden_sources=tuple(sources),
        block_size=_int(text, "dspark_block_size"),
        noise_token_id=noise if type(noise) is int else -1,
        window=_int(text, "sliding_window"), hc_mult=_int(text, "hc_mult"))
    _require(0 <= geo.noise_token_id < geo.vocab, "noise token id differs")
    _require(geo.topk <= geo.experts and geo.heads % geo.o_groups == 0 and
             geo.rope_dim <= geo.head_dim and geo.hidden % FP8_BLOCK == 0 and
             geo.intermediate % EXPERT_TILE_ROWS == 0, "geometry relationships differ")
    return geo


@dataclass(frozen=True)
class DsparkTensor:
    """One checkpoint tensor of the drafter (or a target tensor it shares)."""

    name: str
    dtype: str                 # safetensors dtype
    shape: tuple[int, ...]
    stage: int | None          # mtp stage 0..2; None for shared target tensors
    component: str             # attention | mhc | norm | router | shared_expert | routed_expert
                               # | main_proj | markov | confidence | target_embed | target_head
    role: str                  # Mirage role name
    official: str              # the official parameter it loads into
    expert_id: int | None = None
    used: bool = True          # False: loaded by the official model, never read by drafts

    @property
    def bytes(self) -> int:
        return math.prod(self.shape) * ELEMENT_BYTES[self.dtype]


def _fp8(base: str, rows: int, columns: int, **kw) -> list[DsparkTensor]:
    scale = (-(-rows // FP8_BLOCK), -(-columns // FP8_BLOCK))
    role, official = kw.pop("role"), kw.pop("official")
    return [DsparkTensor(base + ".weight", "F8_E4M3", (rows, columns), role=role + ".weight",
                         official=official + ".weight (FP8 Linear)", **kw),
            DsparkTensor(base + ".scale", "F8_E8M0", scale, role=role + ".scale",
                         official=official + ".scale (UE8M0 32x32 blocks)", **kw)]


def tensor_specs(geo: DsparkGeometry) -> tuple[DsparkTensor, ...]:
    """Every ``mtp.*`` tensor the official model loads, in checkpoint-family order."""
    specs: list[DsparkTensor] = []
    h, inter = geo.hidden, geo.intermediate
    for stage in range(geo.stages):
        p = f"mtp.{stage}"
        o = f"mtp[{stage}]"
        attn = dict(stage=stage, component="attention")

        def add(name, dtype, shape, component, role, official, **extra):
            specs.append(DsparkTensor(f"{p}.{name}", dtype, tuple(shape), stage, component, role,
                                      f"{o}.{official}", **extra))

        add("attn.attn_sink", "F32", (geo.heads,), "attention", "attention.sink",
            "attn.attn_sink (DSparkAttention, per head)")
        specs += _fp8(f"{p}.attn.wq_a", geo.q_rank, h, role="attention.wq_a",
                      official=f"{o}.attn.wq_a", **attn)
        add("attn.q_norm.weight", "BF16", (geo.q_rank,), "attention", "attention.q_norm",
            "attn.q_norm.weight (RMSNorm)")
        specs += _fp8(f"{p}.attn.wq_b", geo.heads * geo.head_dim, geo.q_rank,
                      role="attention.wq_b", official=f"{o}.attn.wq_b (ColumnParallel)", **attn)
        specs += _fp8(f"{p}.attn.wkv", geo.head_dim, h, role="attention.wkv",
                      official=f"{o}.attn.wkv (main_kv and block kv)", **attn)
        add("attn.kv_norm.weight", "BF16", (geo.head_dim,), "attention", "attention.kv_norm",
            "attn.kv_norm.weight (RMSNorm)")
        specs += _fp8(f"{p}.attn.wo_a", geo.o_groups * geo.o_rank,
                      geo.heads * geo.head_dim // geo.o_groups, role="attention.wo_a",
                      official=f"{o}.attn.wo_a (ColumnParallel BF16 after the convert.py fold)",
                      **attn)
        specs += _fp8(f"{p}.attn.wo_b", h, geo.o_groups * geo.o_rank, role="attention.wo_b",
                      official=f"{o}.attn.wo_b (RowParallel)", **attn)
        for name in ("attn_norm", "ffn_norm"):
            add(f"{name}.weight", "BF16", (h,), "norm", name, f"{name}.weight (RMSNorm)")
        for side in ("attn", "ffn"):
            add(f"hc_{side}_fn", "F32", (geo.mix_hc, geo.hc_mult * h), "mhc", f"hc.{side}.fn",
                f"hc_{side}_fn (Block.hc_mixes)")
            add(f"hc_{side}_base", "F32", (geo.mix_hc,), "mhc", f"hc.{side}.base",
                f"hc_{side}_base (hc_split_sinkhorn)")
            add(f"hc_{side}_scale", "F32", (3,), "mhc", f"hc.{side}.scale",
                f"hc_{side}_scale (hc_split_sinkhorn)")
        add("ffn.gate.weight", "BF16", (geo.experts, h), "router", "router.weight",
            "ffn.gate.weight (Gate, 128 experts via get_moe_config)")
        add("ffn.gate.bias", "F32", (geo.experts,), "router", "router.bias",
            "ffn.gate.bias (Gate selection bias)")
        add("ffn.gate.bias_vl", "F32", (geo.experts,), "router", "router.bias_vl",
            "ffn.gate.bias_vl (DSparkBlock.forward passes image_mask=None: never read)",
            used=False)
        for proj, rows, cols in (("w1", inter, h), ("w2", h, inter), ("w3", inter, h)):
            specs += _fp8(f"{p}.ffn.shared_experts.{proj}", rows, cols,
                          role=f"shared.{proj}", official=f"{o}.ffn.shared_experts.{proj}",
                          stage=stage, component="shared_expert")
        for expert in range(geo.experts):
            for proj, rows, cols in (("w1", inter, h), ("w3", inter, h), ("w2", h, inter)):
                base = f"ffn.experts.{expert}.{proj}"
                add(f"{base}.weight", "I8", (rows, cols // 2), "routed_expert",
                    f"expert.{proj}.weight", f"{base}.weight (float4_e2m1fn_x2, 2 per byte)",
                    expert_id=expert)
                add(f"{base}.scale", "F8_E8M0", (rows, cols // 32), "routed_expert",
                    f"expert.{proj}.scale", f"{base}.scale (UE8M0 per 32 along K)",
                    expert_id=expert)
        if stage == 0:
            specs += _fp8(f"{p}.main_proj", h, geo.main_hidden_width, role="main_proj",
                          official=f"{o}.main_proj (cat of mean_hc(h) at layers "
                                   f"{','.join(map(str, geo.hidden_sources))})",
                          stage=stage, component="main_proj")
            add("main_norm.weight", "BF16", (h,), "main_proj", "main_norm",
                "main_norm.weight (RMSNorm of main_x)")
        if stage == geo.stages - 1:
            add("norm.weight", "BF16", (h,), "norm", "draft_norm",
                "norm.weight (RMSNorm before the shared LM head)")
            add("markov_head.embed.weight", "BF16", (geo.vocab, geo.markov_rank), "markov",
                "markov.embedding", "markov_head.embed.weight (ParallelEmbedding)")
            add("markov_head.head.weight", "BF16", (geo.vocab, geo.markov_rank), "markov",
                "markov.head", "markov_head.head.weight (ParallelHead, FP32 math)")
            add("confidence_head.proj.weight", "BF16", (1, h + geo.markov_rank), "confidence",
                "confidence.weight", "confidence_head.proj.weight (FP32 Linear)")
    return tuple(specs)


def shared_specs(geo: DsparkGeometry) -> tuple[DsparkTensor, ...]:
    return (
        DsparkTensor("embed.weight", "BF16", (geo.vocab, geo.hidden), None, "target_embed",
                     "embedding.weight", "embed.weight (target ParallelEmbedding; the block "
                     "rows [t, noise x4])"),
        DsparkTensor("head.weight", "BF16", (geo.vocab, geo.hidden), None, "target_head",
                     "lm_head.weight", "head.weight (target ParallelHead over the five rows)"),
    )


# D4 (H8): how the drafter's own head reads its vocab quarter. "bf16": the checkpoint's BF16 rows
# (M12); "fp8": the same rows as E4M3 values + one UE8M0 scale per 32 x 32 block
# (deepseek_v41_dspark_head_fp8; two more views per rank). The BF16 quarter stays in both: the
# target's decode and span heads read it (D2 shared head). Drafts are not bit-gated.
HEAD_NUMERICS = ("bf16", "fp8")


def head_quarter_bytes(geo: "DsparkGeometry", world: int, numerics: str) -> int:
    """Bytes of one rank's head quarter in ``numerics`` (values + scales for fp8)."""
    _require(numerics in HEAD_NUMERICS, f"head numerics differ: {numerics}")
    rows = geo.vocab // world
    if numerics == "bf16":
        return rows * geo.hidden * 2
    _require(rows % FP8_BLOCK == 0 and geo.hidden % FP8_BLOCK == 0, "FP8 head blocks do not tile")
    return rows * geo.hidden + rows // FP8_BLOCK * (geo.hidden // FP8_BLOCK)


@dataclass(frozen=True)
class DsparkInventory:
    geometry: DsparkGeometry
    tensors: tuple[DsparkTensor, ...]
    shared: tuple[DsparkTensor, ...]
    shards: Mapping[str, str]          # name -> safetensors file (from the index)
    headers_checked: bool
    head_numerics: str = "bf16"        # D4: HEAD_NUMERICS (dataclasses.replace to select fp8)

    @property
    def total_bytes(self) -> int:
        return sum(t.bytes for t in self.tensors)

    @property
    def owned(self) -> tuple[DsparkTensor, ...]:
        """The tensors the drafter package holds bytes of: every ``mtp.*`` tensor, then the
        shared target tensors whose placement is not ``target`` (M12: ``head.weight``)."""
        return self.tensors + tuple(t for t in self.shared if placement(t) != "target")

    def bytes_by_component(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for tensor in self.tensors:
            out[tensor.component] = out.get(tensor.component, 0) + tensor.bytes
        return out

    def summary(self) -> dict:
        return {
            "tensors": len(self.tensors),
            "bytes": self.total_bytes,
            "unused_tensors": [t.name for t in self.tensors if not t.used],
            "bytes_by_component": self.bytes_by_component(),
            "shared_target_tensors": {t.name: t.bytes for t in self.shared},
            "files": sorted(set(self.shards[t.name] for t in self.tensors)),
            "headers_checked": self.headers_checked,
        }


def inventory(config: Mapping, weight_map: Mapping[str, str],
              headers: Mapping[str, tuple[str, list[int] | tuple[int, ...]]] | None = None
              ) -> DsparkInventory:
    """Close the ``mtp.*`` namespace of ``weight_map`` against the official parameters.

    ``weight_map`` is the index's name -> file map (a subset holding every ``mtp.*`` name and
    the shared target tensors suffices). ``headers``, when given, maps names to the
    safetensors header ``(dtype, shape)``; every drafter and shared tensor must match.
    """
    geo = geometry(config)
    specs = tensor_specs(geo)
    shared = shared_specs(geo)
    expected = {t.name for t in specs}
    _require(len(expected) == len(specs), "spec repeats a name")
    present = {name for name in weight_map if name.startswith("mtp.")}
    missing = sorted(expected - present)
    unexpected = sorted(present - expected)
    if missing:
        raise MirageError(f"DeepSeek-V4.1 DSpark tensor is missing: {missing[0]} "
                          f"({len(missing)} missing)")
    if unexpected:
        raise MirageError(f"DeepSeek-V4.1 DSpark unexpected tensor: {unexpected[0]} "
                          f"({len(unexpected)} unexpected)")
    for tensor in shared:
        _require(tensor.name in weight_map, f"shared target tensor is missing: {tensor.name}")
    if headers is not None:
        for tensor in specs + shared:
            _require(tensor.name in headers, f"header is missing: {tensor.name}")
            dtype, shape = headers[tensor.name]
            _require(dtype == tensor.dtype and tuple(shape) == tensor.shape,
                     f"tensor differs: {tensor.name} {dtype} {tuple(shape)}, expected "
                     f"{tensor.dtype} {tensor.shape}")
    return DsparkInventory(geo, specs, shared,
                           {t.name: weight_map[t.name] for t in specs + shared},
                           headers is not None)


def read_headers(checkpoint: Path, files) -> dict[str, tuple[str, list[int]]]:
    """safetensors headers only (8-byte length + JSON); never reads a tensor payload."""
    out: dict[str, tuple[str, list[int]]] = {}
    for file in sorted(set(files)):
        with (Path(checkpoint) / file).open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            _require(0 < length < 1 << 28, f"header length of {file} is implausible")
            header = json.loads(stream.read(length))
        header.pop("__metadata__", None)
        for name, entry in header.items():
            out[name] = (entry["dtype"], list(entry["shape"]))
    return out


def load_inventory(checkpoint: Path, *, with_headers: bool = False) -> DsparkInventory:
    root = Path(checkpoint)
    config = json.loads((root / "config.json").read_bytes())
    weight_map = json.loads((root / "model.safetensors.index.json").read_bytes())["weight_map"]
    headers = None
    if with_headers:
        names = [n for n in weight_map if n.startswith("mtp.")] + list(SHARED_TARGET_TENSORS)
        headers = read_headers(root, (weight_map[n] for n in names))
    return inventory(config, weight_map, headers)


# ---- TP-N layout ---------------------------------------------------------------------------
#
# Placement per role. "rows"/"columns" split dim 0 / dim 1 into N equal ranges (the scale
# tensor of an FP8 weight splits with it in 32-row/column blocks); "tiles" is the colsplit
# W1/W3 row split in whole 128-row tiles; "replicated" is a full copy per rank; "target" is the
# target's own vocab shard (split like "rows"; held by the target package, so rank_bytes leaves
# it out); "excluded" is never read by drafts.
#
# Mirage choices (not the official world-N split; drafts are not bit-gated):
#   main_proj      rows   -- output rows N-way + one BF16 all-gather of [e, 5120] before
#                            main_norm: 19.7 MB instead of 78.6 MB read per rank per step;
#                            every output element keeps its full-K dot product.
#   markov.embed   replicated -- 5 single-row reads per step; a vocab split (official) would
#                            add one collective inside each of the five sequential steps.
#   markov.head    rows   -- vocab N-way (official): each sequential step reads 16.5 MB per
#                            rank instead of 66 MB; the per-step exchange is an
#                            (argmax value, index) all-gather the step needs anyway.
#   confidence     replicated (10.7 KB; inputs are replicated).
#   main_norm, draft_norm, q/kv norms, mHC, router, wq_a, wkv: replicated, as the target.
#   shared expert  rows (W1/W3, 32-row blocks) / rows (W2): four ways, fused into the routed
#                            colsplit gathers like the target's SHARED_SPLIT.
#   lm_head        rows   -- M12: the drafter's own copy of the target's vocab quarter (the
#                            official ParallelHead split), checkpoint BF16 bytes (the target
#                            widens the same rows to FP32): 331 MB instead of 662 MB read per
#                            rank per draft step. The FP32 math over the widened rows is the
#                            official head's, so the reference needs no change.
_PLACEMENT = {
    "attention.sink": "rows",
    "attention.wq_a": "replicated", "attention.q_norm": "replicated",
    "attention.wq_b": "rows", "attention.wkv": "replicated", "attention.kv_norm": "replicated",
    "attention.wo_a": "rows", "attention.wo_b": "columns",
    "attn_norm": "replicated", "ffn_norm": "replicated",
    "hc.attn.fn": "replicated", "hc.attn.base": "replicated", "hc.attn.scale": "replicated",
    "hc.ffn.fn": "replicated", "hc.ffn.base": "replicated", "hc.ffn.scale": "replicated",
    "router.weight": "replicated", "router.bias": "replicated", "router.bias_vl": "excluded",
    "shared.w1": "rows", "shared.w3": "rows", "shared.w2": "rows",
    "expert.w1": "tiles", "expert.w3": "tiles", "expert.w2": "rows",
    "main_proj": "rows", "main_norm": "replicated", "draft_norm": "replicated",
    "markov.embedding": "replicated", "markov.head": "rows", "confidence.weight": "replicated",
    "embedding.weight": "target", "lm_head.weight": "rows",
}


def _base_role(role: str) -> str:
    return role.rsplit(".", 1)[0] if role.endswith((".weight", ".scale")) and \
        role.rsplit(".", 1)[0] in _PLACEMENT else role


def placement(tensor: DsparkTensor) -> str:
    """The TP placement of ``tensor`` (``_PLACEMENT`` by role)."""
    value = _PLACEMENT.get(_base_role(tensor.role))
    _require(value is not None, f"no TP placement for role {tensor.role}")
    return value


def tile_rows(rows: int, world: int, rank: int, tile: int = EXPERT_TILE_ROWS) -> tuple[int, int]:
    """[start, length) of rank's whole-tile row range; the first rows/tile % world ranks get
    one more tile (2,304 rows at world 4: 5/5/4/4 tiles = [0,640) [640,1280) [1280,1792)
    [1792,2304))."""
    _require(rows % tile == 0 and 0 <= rank < world, "tile split differs")
    tiles = rows // tile
    base, extra = divmod(tiles, world)
    start = rank * base + min(rank, extra)
    return start * tile, (base + (rank < extra)) * tile


@dataclass(frozen=True)
class DsparkShard:
    name: str
    placement: str      # replicated | rows | columns | tiles | target | excluded
    axis: int | None
    start: int
    length: int
    shape: tuple[int, ...]
    bytes: int


def _shard(tensor: DsparkTensor, world: int, rank: int) -> DsparkShard:
    placement_ = placement(tensor)
    shape = tensor.shape
    if placement_ in ("replicated", "excluded") or world == 1:
        size = 0 if placement_ == "excluded" else tensor.bytes
        return DsparkShard(tensor.name, placement_, None, 0, shape[0], shape, size)
    axis = 1 if placement_ == "columns" else 0
    is_scale = tensor.dtype == "F8_E8M0" and tensor.component != "routed_expert"
    block = FP8_BLOCK if is_scale else 1  # FP8 scale rows/columns cover 32 weight rows/columns
    logical = shape[axis] * block
    if placement_ == "tiles":
        start, length = tile_rows(logical, world, rank)
    else:
        _require(logical % world == 0, f"{tensor.name} does not split {world} ways")
        length = logical // world
        start = rank * length
    _require(start % block == 0 and length % block == 0,
             f"{tensor.name} split is not whole {block}-blocks")
    start, length = start // block, length // block
    new_shape = tuple(length if a == axis else d for a, d in enumerate(shape))
    return DsparkShard(tensor.name, placement_, axis, start, length, new_shape,
                       math.prod(new_shape) * ELEMENT_BYTES[tensor.dtype])


def rank_layout(inv: DsparkInventory, world: int = 4, rank: int = 0) -> tuple[DsparkShard, ...]:
    """Rank's shard of every drafter tensor and of the shared target tensors."""
    _require(world >= 1 and 0 <= rank < world, "rank differs")
    geo = inv.geometry
    _require(geo.heads % world == 0 and geo.o_groups % world == 0 and geo.vocab % world == 0,
             f"heads, o_groups and vocab must split {world} ways")
    shards = tuple(_shard(t, world, rank) for t in inv.tensors + inv.shared)
    for tensor, shard in zip(inv.tensors + inv.shared, shards):
        if tensor.name.endswith("attn.wq_b.weight"):
            _require(shard.length == geo.heads // world * geo.head_dim, "wq_b split differs")
        if tensor.name.endswith("attn.wo_a.weight"):
            _require(shard.length == geo.o_groups // world * geo.o_rank, "wo_a split differs")
    return shards


def rank_bytes(inv: DsparkInventory, world: int = 4) -> list[dict]:
    """Drafter bytes resident per rank (the ``owned`` tensors: the target-placed shared
    embedding excluded, the drafter's own head quarter included), by component."""
    out = []
    for rank in range(world):
        by: dict[str, int] = {}
        shards = {shard.name: shard for shard in rank_layout(inv, world, rank)}
        for tensor in inv.owned:
            size = shards[tensor.name].bytes
            if tensor.component == "target_head" and inv.head_numerics == "fp8":
                # D4 (H8): the BF16 quarter (the target's shared head reads it) + the drafter's FP8 copy
                size += head_quarter_bytes(inv.geometry, world, "fp8")
            by[tensor.component] = by.get(tensor.component, 0) + size
        out.append({"rank": rank, "bytes": sum(by.values()), "by_component": by})
    return out


def expert_rank_bytes(inv: DsparkInventory, world: int = 4, rank: int = 0) -> int:
    """Bytes of one routed expert held (and read when routed) by rank: W1/W3 tile rows plus
    the W2 row range, weights and scales (source MXFP4 format)."""
    names = {t.name for t in inv.tensors if t.stage == 0 and t.expert_id == 0}
    return sum(s.bytes for s in rank_layout(inv, world, rank) if s.name in names)


@dataclass(frozen=True)
class Collective:
    name: str
    kind: str              # all_gather | r4 | broadcast
    bytes_per_rank: int
    count: int


def draft_step_cost(inv: DsparkInventory, world: int = 4, rank: int = 0, *,
                    union_experts: int | None = None, commit_rows: int = 1,
                    greedy: bool = True) -> dict:
    """Bytes read and collectives of one draft step on ``rank``: the window update for
    ``commit_rows`` committed positions, the [t, noise x4] block through the stages, the
    target head over the block rows, the block_size sequential Markov steps and the
    confidence head. ``union_experts``: distinct routed experts per stage over the block rows
    (default the worst case min(experts, block_size * topk))."""
    geo = inv.geometry
    rows = geo.block_size
    union = min(geo.experts, rows * geo.topk) if union_experts is None else union_experts
    _require(0 <= union <= geo.experts and 1 <= commit_rows, "cost inputs differ")
    shards = {s.name: s for s in rank_layout(inv, world, rank)}
    read: dict[str, int] = {}

    def add(key: str, value: int) -> None:
        read[key] = read.get(key, 0) + value

    for tensor in inv.tensors:
        shard = shards[tensor.name]
        if not tensor.used or tensor.component == "routed_expert":
            continue
        if tensor.role == "markov.embedding":
            add("markov", rows * geo.markov_rank * ELEMENT_BYTES[tensor.dtype])  # 5 row reads
        elif tensor.role == "markov.head":
            add("markov", rows * shard.bytes)  # one pass per sequential step
        else:
            add(tensor.component, shard.bytes)
    add("routed_expert", geo.stages * union * expert_rank_bytes(inv, world, rank))
    add("target_head", head_quarter_bytes(geo, world, inv.head_numerics))
    add("target_embed", geo.hidden * 2)  # the row of t (noise rows are a constant)
    width = geo.hidden
    collectives = [] if world == 1 else [
        Collective("embed row of t (exact: one non-zero)", "r4", width * 2, 1),
        Collective("main_proj rows -> main_norm", "all_gather", commit_rows * width // world * 2, 1),
        Collective("wo_b partials (FP32)", "r4", rows * width * 4, geo.stages),
        Collective("colsplit SwiGLU activations, BF16, padded to the widest tile range "
                   "(+ shared)", "all_gather",
                   rows * (tile_rows(geo.intermediate, world, 0)[1] +
                           geo.intermediate // world) * 2, geo.stages),
        Collective("colsplit output columns (+ shared)", "all_gather",
                   rows * width // world * 4, geo.stages),
        (Collective("Markov step argmax (value, index)", "all_gather", 8, rows) if greedy else
         Collective("Markov step logits (FP32, coupled sampling)", "all_gather",
                    geo.vocab // world * 4, rows)),
    ]
    return {
        "rank": rank, "world": world, "union_experts": union, "commit_rows": commit_rows,
        "bytes_read": read, "total_bytes_read": sum(read.values()),
        "collectives": [c.__dict__ for c in collectives],
        "collective_calls": sum(c.count for c in collectives),
        "sequential_markov_steps": rows,
    }


def main(argv: list[str] | None = None) -> int:
    """``python -m mirage.adapters.deepseek_v41_dspark CHECKPOINT [--headers]``: print the
    inventory, per-rank bytes and the per-step cost model (index/config, optionally
    safetensors headers; never tensor payloads)."""
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--headers", action="store_true")
    parser.add_argument("--world", type=int, default=4)
    args = parser.parse_args(argv)
    inv = load_inventory(args.checkpoint, with_headers=args.headers)
    print(json.dumps({
        "inventory": inv.summary(),
        "rank_bytes": rank_bytes(inv, args.world),
        "draft_step": [draft_step_cost(inv, args.world, r) for r in range(args.world)],
    }, indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
