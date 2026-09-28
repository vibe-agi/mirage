"""DeepSeek-V4.1 Offline Resident transforms shared by bounded and full Builds."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

from ..errors import MirageError
from ..model_package import validate_model_plan
from ..resident_build import CompiledResidentView, ResidentBuildRecipe
from .deepseek_v41 import DeepseekV41Contract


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


def _require(value: bool, reason: str) -> None:
    if not value:
        raise MirageError(reason)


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


def compile_deepseek_v41_resident_recipes(
    contract: DeepseekV41Contract,
    plan: dict[str, object],
) -> tuple[ResidentBuildRecipe, ...]:
    """Close a central TP2 Plan with source-backed and generated transforms."""
    validation = validate_model_plan(plan)
    _require(validation.identity.source_layout_sha256 == contract.source_layout_sha256 and
             validation.identity.graph_variant ==
             "deepseek-v41-flash-text-decode-central-tp2",
             "DeepSeek Resident Plan identity differs")
    remaining = {
        source.tensor.name: source.tensor for source in contract.source_tensors
        if source.scope == "text" and not source.role.startswith("expert.") and
        source.role not in {"engram.embed.weight", "engram.embed.scale", "router.bias_vl"}
    }
    operands = plan["resident_operands"]
    _require(isinstance(operands, list) and len(operands) == validation.resident_operand_count,
             "DeepSeek Resident Plan operand closure differs")
    recipes: list[ResidentBuildRecipe] = []
    index = 0
    while index < len(operands):
        operand = operands[index]
        _require(isinstance(operand, dict), "DeepSeek Resident operand differs")
        view_id = operand.get("view_id")
        _require(isinstance(view_id, str) and view_id.startswith("resident."),
                 "DeepSeek Resident view identity differs")
        if view_id in _LITERALS:
            recipes.append(ResidentBuildRecipe(view_id, "literal", (view_id,), ()))
            index += 1
            continue
        if view_id.endswith(".rank0"):
            base = view_id.removesuffix(".rank0")
            _require(index + 1 < len(operands) and
                     operands[index + 1].get("view_id") == base + ".rank1" and
                     operands[index + 1].get("dtype") == operand.get("dtype") and
                     operands[index + 1].get("shape") == operand.get("shape"),
                     "DeepSeek TP2 Resident pair differs")
            source_name = base.removeprefix("resident.")
            try:
                source = remaining.pop(source_name)
            except KeyError as exc:
                raise MirageError(
                    f"DeepSeek TP2 Resident source is missing: {source_name}") from exc
            if source_name.endswith(".attn.wo_a.weight"):
                scale_name = source_name.removesuffix(".weight") + ".scale"
                try:
                    scale = remaining.pop(scale_name)
                except KeyError as exc:
                    raise MirageError(
                        f"DeepSeek wo_a scale source is missing: {scale_name}") from exc
                transform = "wo-a-dequant-bf16-tp2"
                sources = (source, scale)
            else:
                destination = tuple(operand.get("shape", ()))
                _require(_SOURCE_DTYPES.get(source.dtype) == operand.get("dtype") and
                         len(destination) == len(source.shape),
                         f"DeepSeek TP2 Resident descriptor differs: {source_name}")
                axes = [axis for axis, (before, after) in enumerate(
                        zip(source.shape, destination)) if before != after]
                _require(len(axes) == 1 and source.shape[axes[0]] == destination[axes[0]] * 2 and
                         all(before == after for axis, (before, after) in enumerate(
                             zip(source.shape, destination)) if axis != axes[0]) and
                         axes[0] in (0, 1),
                         f"DeepSeek TP2 split axis differs: {source_name}")
                transform = f"split-axis-{axes[0]}"
                sources = (source,)
            recipes.append(ResidentBuildRecipe(base + ".tp2", transform,
                                                (view_id, base + ".rank1"), sources))
            index += 2
            continue
        source_name = view_id.removeprefix("resident.")
        try:
            source = remaining.pop(source_name)
        except KeyError as exc:
            raise MirageError(
                f"DeepSeek Resident source is missing: {source_name}") from exc
        _require(tuple(operand.get("shape", ())) == source.shape,
                 f"DeepSeek Resident source shape differs: {source_name}")
        source_dtype = _SOURCE_DTYPES.get(source.dtype)
        target_dtype = operand.get("dtype")
        if source_dtype == target_dtype:
            transform = "identity"
        else:
            _require((source_dtype, target_dtype) == ("bf16", "fp32"),
                     f"DeepSeek Resident dtype transform differs: {source_name}")
            transform = "bf16-to-fp32"
        recipes.append(ResidentBuildRecipe(view_id, transform, (view_id,), (source,)))
        index += 1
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
            import torch
            value = torch.frombuffer(bytearray(sources[0].payload), dtype=torch.bfloat16)
            payload = value.float().contiguous().view(torch.uint8).numpy().tobytes()
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        if recipe.transform_id == "identity":
            _require(len(recipe.view_ids) == len(sources) == 1,
                     "DeepSeek identity Resident recipe differs")
            return (CompiledResidentView(recipe.view_ids[0], sources[0].payload),)
        if recipe.transform_id == "split-axis-0":
            _require(len(recipe.view_ids) == 2 and len(sources) == 1 and
                     recipe.sources[0].shape[0] % 2 == 0,
                     "DeepSeek row-sharded Resident recipe differs")
            payload = sources[0].payload
            _require(len(payload) % 2 == 0, "DeepSeek row-sharded Resident bytes differ")
            middle = len(payload) // 2
            return tuple(CompiledResidentView(identifier, part)
                         for identifier, part in zip(
                             recipe.view_ids, (payload[:middle], payload[middle:])))
        if recipe.transform_id == "split-axis-1":
            _require(len(recipe.view_ids) == 2 and len(sources) == 1 and
                     len(recipe.sources[0].shape) == 2 and
                     recipe.sources[0].shape[1] % 2 == 0,
                     "DeepSeek column-sharded Resident recipe differs")
            rows, columns = recipe.sources[0].shape
            width, remainder = divmod(len(sources[0].payload), rows * columns)
            _require(remainder == 0 and width > 0,
                     "DeepSeek column-sharded element width differs")
            stride, half = columns * width, columns * width // 2
            payload = sources[0].payload
            parts = tuple(b"".join(payload[row * stride + rank * half:
                                              row * stride + (rank + 1) * half]
                                    for row in range(rows)) for rank in range(2))
            return tuple(CompiledResidentView(identifier, part)
                         for identifier, part in zip(recipe.view_ids, parts))
        _require(recipe.transform_id == "wo-a-dequant-bf16-tp2" and
                 len(recipe.view_ids) == len(sources) == 2,
                 "DeepSeek Resident transform is unsupported")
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
        _require(len(payload) == rows * columns * 2,
                 "DeepSeek wo_a final payload differs")
        middle = len(payload) // 2
        return (CompiledResidentView(recipe.view_ids[0], payload[:middle]),
                CompiledResidentView(recipe.view_ids[1], payload[middle:]))
