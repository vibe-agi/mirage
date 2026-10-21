"""DeepSeek-V4.1 Offline Resident transforms shared by bounded and rank Builds."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field

from ..errors import MirageError
from ..model_package import validate_model_plan
from ..resident_build import CompiledResidentView, ResidentBuildRecipe
from .deepseek_v41 import DeepseekV41Contract
from .deepseek_v41_plan import deepseek_v41_rank_graph_variant


_SOURCE_DTYPES = {
    "BF16": "bf16",
    "F32": "fp32",
    "F8_E4M3": "fp8_e4m3",
    "F8_E8M0": "uint8",
}
_LITERALS = frozenset({
    "resident.engram.token_map",
    "resident.engram.primes",
    "resident.engram.offsets",
    "resident.engram.multipliers",
    "resident.rope.compressed",
})
# Rank-local views keep the checkpoint's dtype: a contiguous row or column
# part of the official world-N split (TP2 halves, TP4 quarters).
_RANK_TRANSFORM = re.compile(
    r"tp(?P<world>[24])-rank(?P<rank>[0-3])-(?P<axis>rows|columns)(?P<widen>-bf16-to-fp32)?")


def _require(value: bool, reason: str) -> None:
    if not value:
        raise MirageError(reason)


def widen_bf16_to_fp32(payload: bytes) -> bytes:
    """Exact BF16 -> FP32 widening: each FP32 is the BF16 bit pattern << 16.

    This is bit-for-bit torch's ``bfloat16.float()`` (including NaN payloads
    and signed zeros) without importing torch.
    """
    _require(len(payload) % 2 == 0, "DeepSeek BF16 payload has an odd byte count")
    source = memoryview(payload)
    result = bytearray(2 * len(payload))
    result[2::4] = source[0::2]
    result[3::4] = source[1::2]
    return bytes(result)


def _rank_rows(payload: bytes, rank: int, world: int = 2) -> bytes:
    _require(len(payload) % world == 0,
             "DeepSeek row-sharded Resident bytes differ")
    half = len(payload) // world
    return bytes(memoryview(payload)[rank * half:(rank + 1) * half])


def _rank_columns(payload: bytes, shape: tuple[int, ...], rank: int, world: int = 2) -> bytes:
    _require(len(shape) == 2 and shape[1] % world == 0,
             "DeepSeek column-sharded Resident recipe differs")
    rows, columns = shape
    width, remainder = divmod(len(payload), rows * columns)
    _require(remainder == 0 and width > 0, "DeepSeek column-sharded element width differs")
    stride, half = columns * width, columns * width // world
    source = memoryview(payload)
    return b"".join(source[row * stride + rank * half:row * stride + (rank + 1) * half]
                    for row in range(rows))


def _dequantize_wo_a_bf16(recipe: ResidentBuildRecipe, sources) -> bytes:
    """Official convert.py wo_a: FP8 E4M3 x UE8M0 32x32 blocks -> BF16."""
    import torch
    _require(len(recipe.sources[0].shape) == len(recipe.sources[1].shape) == 2,
             "DeepSeek wo_a source rank differs")
    rows, columns = recipe.sources[0].shape
    scale_rows, scale_columns = recipe.sources[1].shape
    block_rows, row_remainder = divmod(rows, scale_rows)
    block_columns, column_remainder = divmod(columns, scale_columns)
    _require(not row_remainder and not column_remainder and
             block_rows == block_columns == 32,
             "DeepSeek wo_a quantization blocks differ")
    weight = torch.frombuffer(bytearray(sources[0].payload), dtype=torch.uint8)
    weight = weight.view(torch.float8_e4m3fn).reshape(rows, columns)
    scale = torch.frombuffer(bytearray(sources[1].payload), dtype=torch.uint8)
    scale = scale.view(torch.float8_e8m0fnu).reshape(scale_rows, scale_columns)
    payload = ((weight.unflatten(0, (-1, block_rows))
                .unflatten(-1, (-1, block_columns)).float()
                * scale[:, None, :, None].float())
               .flatten(2, 3).flatten(0, 1).bfloat16().contiguous()
               .view(torch.uint8).numpy().tobytes())
    _require(len(payload) == rows * columns * 2, "DeepSeek wo_a final payload differs")
    return payload


def compile_deepseek_v41_rope_literal(
    contract: DeepseekV41Contract,
    max_positions: int,
    *,
    device: str = "cuda",
) -> bytes:
    """Build the official compressed-attention YaRN table byte-for-byte."""
    _require(type(max_positions) is int and
             contract.sliding_window <= max_positions <= contract.max_position_embeddings,
             "DeepSeek compressed RoPE position capacity differs")
    import torch

    dim = contract.rope_head_dim
    base = contract.compress_rope_theta
    freqs = 1.0 / (base ** (
        torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim
    ))

    def corrected_dim(rotations: int) -> float:
        return dim * math.log(
            contract.rope_original_seq_len / (rotations * 2 * math.pi)
        ) / (2 * math.log(base))

    low = max(math.floor(corrected_dim(contract.rope_beta_fast)), 0)
    high = min(math.ceil(corrected_dim(contract.rope_beta_slow)), dim - 1)
    ramp = ((torch.arange(dim // 2, dtype=torch.float32, device=device) - low) /
            max(high - low, 1e-3)).clamp(0, 1)
    smooth = 1 - ramp
    freqs = freqs / contract.rope_factor * (1 - smooth) + freqs * smooth
    phases = torch.outer(torch.arange(max_positions, device=device), freqs)
    payload = (torch.view_as_real(torch.polar(torch.ones_like(phases), phases))
               .contiguous().view(torch.uint8).cpu().numpy().tobytes())
    _require(len(payload) == max_positions * dim * 4,
             "DeepSeek compressed RoPE literal extent differs")
    return payload


def compile_deepseek_v41_rank_resident_recipes(
    contract: DeepseekV41Contract,
    plan: dict[str, object],
    tp_rank: int,
) -> tuple[ResidentBuildRecipe, ...]:
    """Close one rank-local Plan with one source-backed or generated recipe per view."""
    validation = validate_model_plan(plan)
    _require(type(tp_rank) is int and 0 <= tp_rank < 4, "DeepSeek rank Resident Plan identity differs")
    variants = {deepseek_v41_rank_graph_variant(tp_rank, attention_profile="flash_1017_v1",
                                                tp_world=4): 4}
    if tp_rank < 2:
        variants.update({deepseek_v41_rank_graph_variant(tp_rank, tp_world=2): 2,
                         deepseek_v41_rank_graph_variant(
                             tp_rank, attention_profile="flash_1017_v1", tp_world=2): 2})
    world = variants.get(validation.identity.graph_variant)
    _require(validation.identity.source_layout_sha256 == contract.source_layout_sha256 and
             world is not None, "DeepSeek rank Resident Plan identity differs")
    remaining = {
        source.tensor.name: source.tensor for source in contract.source_tensors
        if source.scope == "text" and not source.role.startswith("expert.") and
        source.role not in {"engram.embed.weight", "engram.embed.scale", "router.bias_vl"}
    }
    operands = plan["resident_operands"]
    _require(isinstance(operands, list) and len(operands) == validation.resident_operand_count,
             "DeepSeek Resident Plan operand closure differs")
    suffix = f".rank{tp_rank}"
    other = tuple(f".rank{rank}" for rank in range(world) if rank != tp_rank)

    def pop(name: str) -> object:
        try:
            return remaining.pop(name)
        except KeyError as exc:
            raise MirageError(f"DeepSeek Resident source is missing: {name}") from exc

    recipes: list[ResidentBuildRecipe] = []
    for operand in operands:
        _require(isinstance(operand, dict), "DeepSeek Resident operand differs")
        view_id = operand.get("view_id")
        _require(isinstance(view_id, str) and view_id.startswith("resident.") and
                 not view_id.endswith(other),
                 f"DeepSeek Resident view identity differs: {view_id}")
        destination = tuple(operand.get("shape", ()))
        target_dtype = operand.get("dtype")
        if view_id in _LITERALS:
            recipes.append(ResidentBuildRecipe(view_id, "literal", (view_id,), ()))
            continue
        if view_id.endswith(suffix):
            source_name = view_id.removeprefix("resident.").removesuffix(suffix)
            source = pop(source_name)
            source_dtype = _SOURCE_DTYPES.get(source.dtype)
            _require(len(destination) == len(source.shape),
                     f"DeepSeek TP2 Resident descriptor differs: {source_name}")
            axes = [axis for axis, (before, after) in enumerate(
                    zip(source.shape, destination)) if before != after]
            _require(len(axes) == 1 and axes[0] in (0, 1) and
                     source.shape[axes[0]] == destination[axes[0]] * world,
                     f"DeepSeek TP2 split axis differs: {source_name}")
            axis = "rows" if axes[0] == 0 else "columns"
            # A rank view keeps the checkpoint dtype, except the TP4 LM head
            # quarter: the official ParallelHead's FP32 parameter (BF16 rows
            # widened exactly), which the world-4 head feeds to cuBLAS as is.
            widen = (world == 4 and axis == "rows" and source_name == "head.weight" and
                     (source_dtype, target_dtype) == ("bf16", "fp32"))
            _require(source_dtype == target_dtype or widen,
                     f"DeepSeek rank view must keep the checkpoint dtype: {source_name}")
            recipes.append(ResidentBuildRecipe(
                view_id, f"tp{world}-rank{tp_rank}-{axis}" + ("-bf16-to-fp32" if widen else ""),
                (view_id,), (source,)))
            continue
        source_name = view_id.removeprefix("resident.")
        source = pop(source_name)
        _require(destination == source.shape,
                 f"DeepSeek Resident source shape differs: {source_name}")
        source_dtype = _SOURCE_DTYPES.get(source.dtype)
        if source_dtype == target_dtype:
            transform = "identity"
        else:
            _require((source_dtype, target_dtype) == ("bf16", "fp32"),
                     f"DeepSeek Resident dtype transform differs: {source_name}")
            transform = "bf16-to-fp32"
        recipes.append(ResidentBuildRecipe(view_id, transform, (view_id,), (source,)))
    _require(not remaining,
             "DeepSeek Resident source was not consumed: " + min(remaining, default=""))
    _require(tuple(view_id for recipe in recipes for view_id in recipe.view_ids) ==
             tuple(operand["view_id"] for operand in operands),
             "DeepSeek Resident recipes do not close Plan order")
    return tuple(recipes)


@dataclass(frozen=True)
class DeepseekV41ResidentCompiler:
    recipes: dict[str, ResidentBuildRecipe]
    literals: dict[str, bytes] = field(default_factory=dict)

    def __call__(self, recipe, sources):
        _require(self.recipes.get(recipe.recipe_id) == recipe,
                 "undeclared DeepSeek Resident recipe")
        _require(all(item.identity.sha256 == hashlib.sha256(item.payload).hexdigest()
                     for item in sources), "DeepSeek Resident source digest differs")
        if recipe.transform_id == "literal":
            _require(not sources and len(recipe.view_ids) == 1 and
                     recipe.view_ids[0] in self.literals,
                     "DeepSeek literal Resident recipe differs")
            return (CompiledResidentView(recipe.view_ids[0],
                                         self.literals[recipe.view_ids[0]]),)
        if recipe.transform_id == "bf16-to-fp32":
            _require(len(recipe.view_ids) == len(sources) == 1,
                     "DeepSeek BF16-to-FP32 Resident recipe differs")
            return (CompiledResidentView(recipe.view_ids[0],
                                         widen_bf16_to_fp32(sources[0].payload)),)
        if recipe.transform_id == "identity":
            _require(len(recipe.view_ids) == len(sources) == 1,
                     "DeepSeek identity Resident recipe differs")
            return (CompiledResidentView(recipe.view_ids[0], sources[0].payload),)
        rank_transform = _RANK_TRANSFORM.fullmatch(recipe.transform_id)
        if rank_transform is not None:
            # Rank-local Build: one view, this rank's official TP-N shard only.
            world, rank = int(rank_transform.group("world")), int(rank_transform.group("rank"))
            _require(rank < world and len(recipe.view_ids) == 1 and
                     recipe.view_ids[0].endswith(f".rank{rank}"),
                     "DeepSeek rank-local Resident recipe differs")
            _require(len(sources) == 1, "DeepSeek rank-local source closure differs")
            if rank_transform.group("axis") == "rows":
                _require(recipe.sources[0].shape[0] % world == 0,
                         "DeepSeek row-sharded Resident recipe differs")
                payload = _rank_rows(sources[0].payload, rank, world)
            else:
                payload = _rank_columns(sources[0].payload, recipe.sources[0].shape, rank, world)
            if rank_transform.group("widen"):
                payload = widen_bf16_to_fp32(payload)
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        if recipe.transform_id == "split-axis-0":
            _require(len(recipe.view_ids) == 2 and len(sources) == 1 and
                     recipe.sources[0].shape[0] % 2 == 0,
                     "DeepSeek row-sharded Resident recipe differs")
            return tuple(CompiledResidentView(identifier, _rank_rows(sources[0].payload, rank))
                         for rank, identifier in enumerate(recipe.view_ids))
        if recipe.transform_id == "split-axis-1":
            _require(len(recipe.view_ids) == 2 and len(sources) == 1 and
                     len(recipe.sources[0].shape) == 2 and
                     recipe.sources[0].shape[1] % 2 == 0,
                     "DeepSeek column-sharded Resident recipe differs")
            return tuple(CompiledResidentView(
                identifier, _rank_columns(sources[0].payload, recipe.sources[0].shape, rank))
                for rank, identifier in enumerate(recipe.view_ids))
        _require(recipe.transform_id == "wo-a-dequant-bf16-tp2" and
                 len(recipe.view_ids) == len(sources) == 2,
                 "DeepSeek Resident transform is unsupported")
        payload = _dequantize_wo_a_bf16(recipe, sources)
        return tuple(CompiledResidentView(identifier, _rank_rows(payload, rank))
                     for rank, identifier in enumerate(recipe.view_ids))
