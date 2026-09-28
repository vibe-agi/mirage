"""Qwen3 offline Resident Build through the existing Compiler → Package seam."""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from ..errors import MirageError
from ..inspection import ModelInspection
from ..io_reader import BufferedPreadReader
from ..model_package import validate_model_plan
from ..resident_build import (
    CompiledResidentView, ResidentBuildContract, ResidentBuildRecipe, compile_resident_package,
)
from ..source_reader import SourceTensorPayload
from .glm_moe_dsa_fp8 import combine_deepgemm_scales, requantize_fp8_block_weight
from .glm_moe_dsa_resident import _float32_to_bf16_bytes
from .qwen3_moe_fp8_contract import Qwen3MoeFp8Contract

_COPY = "qwen3_moe.resident.bf16_identity.v1"
_CAST = "qwen3_moe.resident.fp32_to_bf16_rne.v1"
_FP8 = "qwen3_moe.resident.fp8_e4m3_ue8m0.v1"
_ROPE = "qwen3_moe.resident.external_cuda_rope.v1"
_ROPE_VIEW = "resident.rope.cos_sin_cache"


def _require(ok: bool, reason: str) -> None:
    if not ok:
        raise MirageError("Qwen3 Resident " + reason)


def _digest(value: object, label: str) -> str:
    _require(type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
             label + " must be lowercase SHA-256")
    return value


def _canonical(value: object) -> bytes:
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    except (TypeError, ValueError) as error:
        raise MirageError("Qwen3 Resident provenance/Plan must be finite JSON") from error


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        _require(key not in result, "Plan repeats a JSON field: " + key)
        result[key] = value
    return result


def _read_regular(path: Path, maximum: int, label: str, exact: bool = False) -> bytes:
    _require(isinstance(path, Path), label + " requires an explicit artifact path")
    reader = BufferedPreadReader(path.expanduser())
    try:
        length = reader.identity.size
        _require(0 < length <= maximum and (not exact or length == maximum), label + " length differs")
        payload = reader.read_exact(0, length, label)
        reader.verify_unchanged()
        return payload
    finally:
        reader.close()


def _strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(math.prod(shape[i + 1:]) for i in range(len(shape)))


def _derive(source_contract: Qwen3MoeFp8Contract, inspection: ModelInspection, plan: dict):
    c = source_contract
    _require(isinstance(c, Qwen3MoeFp8Contract) and isinstance(inspection, ModelInspection),
             "requires its validated source-family contract and inspection")
    for name in ("hidden_size", "head_dim", "num_hidden_layers", "num_experts", "num_experts_per_tok",
                 "num_attention_heads", "num_key_value_heads", "vocab_size", "max_position_embeddings"):
        value = getattr(c, name)
        _require(type(value) is int and value > 0, "source dimension is invalid: " + name)
    h, layers = c.hidden_size, c.num_hidden_layers
    q, kv = c.num_attention_heads * c.head_dim, c.num_key_value_heads * c.head_dim
    _require(not any(value % 128 for value in (h, q, kv)),
             "selected FP8 finalizer requires complete 128x128 source blocks")
    _require(c.qkv_segments == (("q", 0, q), ("k", q, kv), ("v", q + kv, kv)), "QKV source segment order differs")
    _require(c.num_attention_heads % c.num_key_value_heads == 0 and c.head_dim % 2 == 0 and
             c.num_experts_per_tok <= c.num_experts, "source attention/Router geometry differs")
    _digest(c.config_canonical_sha256, "source config hash")
    _digest(c.source_layout_sha256, "source layout hash")
    _require(c.source_layout_sha256 == inspection.layout_sha256 and
             inspection.architectures == ("Qwen3MoeForCausalLM",) and inspection.model_type == "qwen3_moe" and
             inspection.quant_method == "fp8" and inspection.hidden_layers == layers and
             inspection.experts_per_token == c.num_experts_per_tok and
             inspection.routed_experts in (None, c.num_experts), "inspection differs from source contract")
    _require(len(c.source_tensors) == len(inspection.tensor_records) and
             {item.tensor for item in c.source_tensors} == set(inspection.tensor_records),
             "source contract does not close the complete actual inspection")
    identity = plan["identity"]
    expected_identity = {"model_id": inspection.model_id, "revision": inspection.revision,
                         "source_layout_sha256": c.source_layout_sha256, "target_sm": "sm_121",
                         "kernel_plugin_abi": 1, "checkpoint_storage_dtype": "fp8",
                         "compute_dtype": "bf16", "accumulation_dtype": "fp32", "router_scoring_dtype": "fp32"}
    _require(all(_canonical(identity.get(key)) == _canonical(value) for key, value in expected_identity.items()),
             "Plan identity/precision differs from the source contract")
    positions = plan["limits"]["max_positions"]
    _require(positions <= c.max_position_embeddings and plan["limits"]["vocab_size"] == c.vocab_size,
             "Plan vocabulary/position limit exceeds the source contract")
    domains = plan["routed_domains"]
    _require(len(domains) == layers and {domain["layer_id"] for domain in domains} == set(range(layers)) and
             all(domain["expert_id_start"] == 0 and domain["expert_count"] == c.num_experts and
                 domain["top_k"] == c.num_experts_per_tok for domain in domains),
             "Plan must retain every source layer and complete routed domain")
    sources = {}
    for item in c.source_tensors:
        if item.expert_id is not None:
            continue
        _require(item.layer_id is None or (type(item.layer_id) is int and 0 <= item.layer_id < layers),
                 "Resident source layer tag is invalid")
        key = item.layer_id, item.role
        _require(key not in sources and item.tensor.expert is None, "source repeats or mislabels a Resident role")
        sources[key] = item.tensor
    used_sources = set()

    def source(layer, role, shape, dtypes):
        key = layer, role
        _require(key in sources, "source role is missing: " + str(key))
        record = sources[key]
        if layer is None:
            expected_name = {"embedding.weight": "model.embed_tokens.weight",
                             "final_norm.weight": "model.norm.weight", "lm_head.weight": "lm_head.weight"}[role]
        elif role.startswith("attention."):
            _, projection, kind = role.split(".")
            expected_name = f"model.layers.{layer}.self_attn.{projection}_proj." + (
                "weight_scale_inv" if kind == "scale" else "weight")
        else:
            suffix = {"input_norm.weight": "input_layernorm.weight",
                      "post_attention_norm.weight": "post_attention_layernorm.weight",
                      "q_norm.weight": "self_attn.q_norm.weight", "k_norm.weight": "self_attn.k_norm.weight",
                      "router.weight": "mlp.gate.weight"}[role]
            expected_name = f"model.layers.{layer}.{suffix}"
        widths = {"BF16": 2, "F32": 4, "F8_E4M3": 1}
        _require(record.name == expected_name and record.category == ("router" if role == "router.weight" else "other") and
                 record.dtype in dtypes and type(record.shape) is tuple and
                 all(type(axis) is int for axis in record.shape) and record.shape == shape and
                 type(record.storage_bytes) is int and record.storage_bytes == math.prod(shape) * widths[record.dtype] and
                 type(record.offset) is int and record.offset >= 0,
                 "source physical descriptor differs: " + record.name)
        used_sources.add(key)
        return record

    specs = {}
    groups = {}

    def spec(view_id, dtype, element_bytes, shape, strides=None):
        value = {"view_id": view_id, "dtype": dtype, "element_bytes": element_bytes,
                 "shape": list(shape), "element_strides": list(strides or _strides(shape)),
                 "bytes": math.prod(shape) * element_bytes}
        specs[view_id] = value

    def plain(view_id, layer, role, shape):
        record = source(layer, role, shape, ("BF16", "F32"))
        spec(view_id, "bf16", 2, shape)
        groups[view_id] = ResidentBuildRecipe(view_id, _COPY if record.dtype == "BF16" else _CAST,
                                             (view_id,), (record,))

    def fp8(layer, label, projections):
        records = []
        rows = sum(shape[0] for _, shape in projections)
        columns = projections[0][1][1]
        for projection, shape in projections:
            records.extend((source(layer, f"attention.{projection}.weight", shape, ("F8_E4M3",)),
                            source(layer, f"attention.{projection}.scale", tuple(axis // 128 for axis in shape), ("F32",))))
        prefix = f"resident.layer.{layer}.attention.{label}"
        views = prefix + ".weight", prefix + ".inverse_scale"
        spec(views[0], "fp8_e4m3", 1, (rows, columns))
        spec(views[1], "int32", 4, (rows, (columns + 511) // 512), (1, rows))
        groups[views[0]] = ResidentBuildRecipe(prefix, _FP8, views, tuple(records))

    plain("resident.embedding.weight", None, "embedding.weight", (c.vocab_size, h))
    plain("resident.final_norm.weight", None, "final_norm.weight", (h,))
    plain("resident.lm_head.weight", None, "lm_head.weight", (c.vocab_size, h))
    spec(_ROPE_VIEW, "bf16", 2, (positions, c.head_dim))
    groups[_ROPE_VIEW] = ResidentBuildRecipe(_ROPE_VIEW, _ROPE, (_ROPE_VIEW,), ())
    for layer in range(layers):
        for role, shape in (("input_norm.weight", (h,)), ("post_attention_norm.weight", (h,)),
                            ("q_norm.weight", (c.head_dim,)), ("k_norm.weight", (c.head_dim,)),
                            ("router.weight", (c.num_experts, h))):
            plain(f"resident.layer.{layer}.{role}", layer, role, shape)
        fp8(layer, "qkv", (("q", (q, h)), ("k", (kv, h)), ("v", (kv, h))))
        fp8(layer, "o", (("o", (h, q)),))
    _require(used_sources == set(sources), "source contains unused/unknown Resident roles")
    operands = plan["resident_operands"]
    view_ids = [item["view_id"] for item in operands]
    _require(len(view_ids) == len(specs) == 9 * layers + 4 and set(view_ids) == set(specs),
             "Plan must close exactly nine Resident views per layer plus four globals")
    for value in operands:
        _require(_canonical(value) == _canonical(specs[value["view_id"]]),
                 "Plan Resident physical view differs: " + value["view_id"])
    recipes = []
    index = 0
    while index < len(view_ids):
        view_id = view_ids[index]
        _require(view_id in groups, "FP8 weight/inverse_scale views must be adjacent, weight first")
        recipe = groups[view_id]
        _require(tuple(view_ids[index:index + len(recipe.view_ids)]) == recipe.view_ids,
                 "FP8 atomic recipe does not close Plan order")
        recipes.append(recipe)
        index += len(recipe.view_ids)
    return tuple(recipes), specs


class _Qwen3ResidentRecipeCompiler:
    """The existing ResidentRecipeCompiler callable; no reader/resume ownership."""

    def __init__(self, recipes, specs, rope_payload):
        self._recipes = {recipe.recipe_id: recipe for recipe in recipes}
        self._specs = specs
        self._rope_payload = rope_payload

    def __call__(self, recipe: ResidentBuildRecipe,
                 sources: tuple[SourceTensorPayload, ...]) -> tuple[CompiledResidentView, ...]:
        _require(self._recipes.get(recipe.recipe_id) == recipe and len(sources) == len(recipe.sources),
                 "compiler received an undeclared recipe/source set")
        for record, value in zip(recipe.sources, sources):
            identity = value.identity
            _require((identity.name, identity.shard, identity.offset, identity.length) ==
                     (record.name, record.shard, record.offset, record.storage_bytes) and
                     len(value.payload) == record.storage_bytes and
                     identity.sha256 == hashlib.sha256(value.payload).hexdigest(), "loaded source identity differs")
        if recipe.transform_id == _ROPE:
            return (CompiledResidentView(_ROPE_VIEW, self._rope_payload),)
        if recipe.transform_id == _COPY:
            return (CompiledResidentView(recipe.view_ids[0], sources[0].payload),)
        if recipe.transform_id == _CAST:
            try:
                import numpy as np
            except ImportError as error:
                raise MirageError("Qwen3 Resident F32 loader cast requires mirage-runtime[build]") from error
            # Reuse the already-tested finite F32 -> BF16 RNE loader primitive.
            payload = _float32_to_bf16_bytes(np.frombuffer(sources[0].payload, dtype="<f4"))
            return (CompiledResidentView(recipe.view_ids[0], payload),)
        _require(recipe.transform_id == _FP8, "unknown Resident transform")
        finalized = tuple(requantize_fp8_block_weight(sources[i].payload, recipe.sources[i].shape,
                          sources[i + 1].payload, recipe.sources[i + 1].shape)
                          for i in range(0, len(sources), 2))
        weights = b"".join(part.weight for part in finalized)
        scales, shape, strides = combine_deepgemm_scales(finalized)
        expected_weight, expected_scale = (self._specs[view] for view in recipe.view_ids)
        _require(len(weights) == expected_weight["bytes"] and len(scales) == expected_scale["bytes"] and
                 list(shape) == expected_scale["shape"] and list(strides) == expected_scale["element_strides"],
                 "final FP8/E8M0 physical layout differs from Plan")
        return (CompiledResidentView(recipe.view_ids[0], weights), CompiledResidentView(recipe.view_ids[1], scales))


def compile_qwen3_moe_resident_package(
    source_contract: Qwen3MoeFp8Contract,
    inspection: ModelInspection,
    plan_path: Path,
    source_root: Path,
    output_dir: Path,
    *,
    rope_table_path: Path,
    rope_table_sha256: str,
    rope_provenance: dict[str, object],
    alignment: int = 4096,
    checkpoint_recipes: int = 8,
) -> dict[str, object]:
    """Build all Resident operands for a validated Qwen source family and Plan.

    RoPE bytes are supplied by Main's externally admitted CUDA artifact. SHA and
    provenance bind those bytes; a self-reported CUDA device is not a numerical
    qualification. No CPU table generation or alternate-reference fallback is
    provided. Plan/schema validation, durable publication and resume remain in
    the existing generic builder. This does not register a complete Model Adapter.
    rope_provenance must provide producer_device='cuda:N', a producer name and
    a nonempty source_sha256 mapping; additional finite JSON provenance is bound
    verbatim. The table shape follows Plan max_positions and source head_dim
    (8192x128 for the admitted complete native instance).
    """
    raw_plan = _read_regular(plan_path, 64 * 1024 * 1024, "Plan")
    try:
        plan = json.loads(raw_plan, object_pairs_hook=_unique_fields)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise MirageError("Qwen3 Resident Plan is invalid JSON") from error
    _canonical(plan)
    validate_model_plan(plan)
    recipes, specs = _derive(source_contract, inspection, plan)
    _digest(rope_table_sha256, "external RoPE artifact hash")
    _require(type(rope_provenance) is dict, "RoPE requires explicit external CUDA provenance")
    provenance = json.loads(_canonical(rope_provenance))
    _require(type(provenance.get("producer_device")) is str and
             re.fullmatch(r"cuda:[0-9]+", provenance["producer_device"]) is not None and
             type(provenance.get("producer")) is str and bool(provenance["producer"]) and
             type(provenance.get("source_sha256")) is dict and bool(provenance["source_sha256"]),
             "RoPE provenance must identify its external CUDA producer and source pins")
    for name, digest in provenance["source_sha256"].items():
        _require(type(name) is str and bool(name), "RoPE producer source name is empty")
        _digest(digest, "RoPE producer source hash")
    rope = _read_regular(rope_table_path, specs[_ROPE_VIEW]["bytes"], "external CUDA RoPE artifact", exact=True)
    _require(hashlib.sha256(rope).hexdigest() == rope_table_sha256, "external RoPE artifact SHA-256 differs")
    plan_sha = hashlib.sha256(raw_plan).hexdigest()
    build_contract = ResidentBuildContract(
        compiler_id="mirage.qwen3_moe.resident.v1", config_sha256=source_contract.config_canonical_sha256,
        transform_contract={
            "source_layout_sha256": source_contract.source_layout_sha256,
            "plan_sha256": plan_sha, "source_weight_block_size": [128, 128],
            "fp8_finalizer": "deepgemm-e4m3fn-ue8m0-mn-major-packed-v1",
            "qkv_order": ["q", "k", "v"], "loader_cast": "finite-fp32-to-bf16-rne",
            "supported_transforms": [_COPY, _CAST, _FP8, _ROPE],
            "external_rope": {"sha256": rope_table_sha256, "provenance": provenance,
                              "shape": specs[_ROPE_VIEW]["shape"], "rope_theta": source_contract.rope_theta,
                              "layout": "contiguous-bf16-cos-then-sin-neox",
                              "numerical_qualification_established_by_build": False},
        }, alignment=alignment)
    result = compile_resident_package(plan_path, inspection, source_root, output_dir,
        contract=build_contract, recipes=recipes,
        compile_recipe=_Qwen3ResidentRecipeCompiler(recipes, specs, rope), checkpoint_recipes=checkpoint_recipes)
    _require(result["plan_sha256"] == plan_sha, "Plan changed between recipe admission and publication")
    return result
