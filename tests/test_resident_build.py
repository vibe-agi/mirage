from __future__ import annotations

import copy
import hashlib
import json
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_model_package import _plan

from mirage import resident_build
from mirage.adapters.glm_moe_dsa_fp8 import requantize_fp8_block_weight
from mirage.adapters.glm_moe_dsa_resident import (
    _derive_recipes,
    _load_config,
    _read_plan_for_adapter,
    compile_glm_moe_dsa_fp8_resident_package,
)
from mirage.errors import MirageError
from mirage.inspection import ModelInspection, TensorRecord
from mirage.resident_build import (
    CompiledResidentView,
    ResidentBuildContract,
    ResidentBuildRecipe,
    compile_resident_package,
    reseal_resident_package,
)


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def _canonical_bytes(value: object) -> bytes:
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode()


def _canonical_sources(sources: list[dict[str, object]]) -> None:
    sources.sort(
        key=lambda item: (
            str(item["name"]),
            str(item["shard"]),
            int(item["offset"]),
            int(item["length"]),
            str(item["sha256"]),
        )
    )


def _fixture(root: Path):
    plan = copy.deepcopy(_plan())
    plan_path = root / "plan.json"
    _write_json(plan_path, plan)
    source = root / "source"
    source.mkdir()
    payloads = (b"AAAA", b"BBBB", b"CCCC", b"DDDD")
    (source / "weights.bin").write_bytes(b"".join(payloads))
    records = tuple(
        TensorRecord(
            name=f"fixture.{index}",
            shard="weights.bin",
            offset=index * 4,
            storage_bytes=4,
            dtype="U8",
            shape=(4,),
            category="other",
            expert=None,
        )
        for index in range(4)
    )
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("FixtureForCausalLM",),
        model_type="fixture",
        quant_method="none",
        quant_scope="none",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=4,
        indexed_storage_bytes=16,
        observed_storage_bytes=16,
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": 16},
        tensor_records=records,
        warnings=(),
    )
    views = tuple(str(item["view_id"]) for item in plan["resident_operands"])
    recipes = (
        ResidentBuildRecipe(
            "first-pair", "fixture.copy-pair.v1", views[:2], records[:2]
        ),
        ResidentBuildRecipe("third", "fixture.copy.v1", (views[2],), (records[2],)),
        ResidentBuildRecipe("fourth", "fixture.copy.v1", (views[3],), (records[3],)),
    )
    return plan_path, source, inspection, recipes, payloads


def _contract(**updates: object) -> ResidentBuildContract:
    values: dict[str, object] = {
        "compiler_id": "fixture-resident-compiler-v1",
        "config_sha256": "c" * 64,
        "transform_contract": {"layout": "fixture-row-major-v1"},
        "alignment": 8,
    }
    values.update(updates)
    return ResidentBuildContract(**values)


def _glm_fixture(root: Path, *, matrix_rows: int = 128):
    plan = copy.deepcopy(_plan())
    view_ids = (
        "resident.embedding.weight",
        "resident.layer.0.indexer.k_norm.weight",
        "resident.layer.0.q_b.weight",
        "resident.layer.0.q_b.inverse_scale",
    )
    plan_views = (
        {
            "view_id": view_ids[0],
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, 128],
            "element_strides": [128, 1],
            "bytes": 512,
        },
        {
            "view_id": view_ids[1],
            "dtype": "fp32",
            "element_bytes": 4,
            "shape": [2],
            "element_strides": [1],
            "bytes": 8,
        },
        {
            "view_id": view_ids[2],
            "dtype": "fp8_e4m3",
            "element_bytes": 1,
            "shape": [matrix_rows, 128],
            "element_strides": [128, 1],
            "bytes": matrix_rows * 128,
        },
        {
            "view_id": view_ids[3],
            "dtype": "int32",
            "element_bytes": 4,
            "shape": [matrix_rows, 1],
            "element_strides": [1, matrix_rows],
            "bytes": matrix_rows * 4,
        },
    )
    old_ids = [str(item["view_id"]) for item in plan["resident_operands"]]
    replacements = dict(zip(old_ids, view_ids))
    plan["resident_operands"] = list(plan_views)
    for node in plan["nodes"]:
        node["resident_views"] = [replacements[item] for item in node["resident_views"]]
    plan_path = root / "glm-plan.json"
    _write_json(plan_path, plan)

    source = root / "glm-source"
    source.mkdir()
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 1,
        "hidden_size": 128,
        "vocab_size": 2,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "num_attention_heads": 1,
        "q_lora_rank": 128,
        "kv_lora_rank": 128,
        "qk_head_dim": matrix_rows,
        "qk_nope_head_dim": matrix_rows - 1,
        "qk_rope_head_dim": 1,
        "v_head_dim": 128,
        "index_n_heads": 1,
        "index_head_dim": 2,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "n_shared_experts": 1,
        "indexer_types": ["full"],
        "mlp_layer_types": ["dense"],
        "quantization_config": {
            "activation_scheme": "dynamic",
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    source_payloads = (
        b"\x80\x3f" * 256,
        b"\x80\x3f\x00\xc0",
        bytes(matrix_rows * 128),
        struct.pack("<f", 1.0),
    )
    names = (
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.indexer.k_norm.weight",
        "model.layers.0.self_attn.q_b_proj.weight",
        "model.layers.0.self_attn.q_b_proj.weight_scale_inv",
    )
    descriptors = (
        ("BF16", (2, 128)),
        ("BF16", (2,)),
        ("F8_E4M3", (matrix_rows, 128)),
        ("F32", (math.ceil(matrix_rows / 128), 1)),
    )
    payload = bytearray()
    records = []
    for name, (dtype, shape), value in zip(names, descriptors, source_payloads):
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=len(payload),
                storage_bytes=len(value),
                dtype=dtype,
                shape=shape,
                category="other",
                expert=None,
            )
        )
        payload.extend(value)
    (source / "weights.bin").write_bytes(payload)
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("GlmMoeDsaForCausalLM",),
        model_type="glm_moe_dsa",
        quant_method="fp8",
        quant_scope="weights",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=len(records),
        indexed_storage_bytes=len(payload),
        observed_storage_bytes=len(payload),
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": len(payload)},
        tensor_records=tuple(records),
        warnings=(),
    )
    return plan_path, source, inspection, source_payloads


def _partial_qkv_glm_fixture(
    root: Path,
    *,
    q_rows: int = 128,
    kv_rows: int = 192,
):
    hidden = 512
    rope_rows = 64
    if kv_rows <= rope_rows:
        raise ValueError("fixture kv_rows must exceed rope_rows")
    output_rows = q_rows + kv_rows
    plan = copy.deepcopy(_plan())
    view_ids = (
        "resident.embedding.weight",
        "resident.layer.0.qkv_a.weight",
        "resident.layer.0.qkv_a.inverse_scale",
        "resident.final_norm.gamma",
    )
    plan_views = (
        {
            "view_id": view_ids[0],
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, hidden],
            "element_strides": [hidden, 1],
            "bytes": 2 * hidden * 2,
        },
        {
            "view_id": view_ids[1],
            "dtype": "fp8_e4m3",
            "element_bytes": 1,
            "shape": [output_rows, hidden],
            "element_strides": [hidden, 1],
            "bytes": output_rows * hidden,
        },
        {
            "view_id": view_ids[2],
            "dtype": "int32",
            "element_bytes": 4,
            "shape": [output_rows, math.ceil(hidden / 512)],
            "element_strides": [1, output_rows],
            "bytes": output_rows * math.ceil(hidden / 512) * 4,
        },
        {
            "view_id": view_ids[3],
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [hidden],
            "element_strides": [1],
            "bytes": hidden * 2,
        },
    )
    old_ids = [str(item["view_id"]) for item in plan["resident_operands"]]
    replacements = dict(zip(old_ids, view_ids))
    plan["resident_operands"] = list(plan_views)
    for node in plan["nodes"]:
        node["resident_views"] = [replacements[item] for item in node["resident_views"]]
    plan_path = root / "partial-qkv-plan.json"
    _write_json(plan_path, plan)

    source = root / "partial-qkv-source"
    source.mkdir()
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "vocab_size": 2,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "num_attention_heads": 1,
        "q_lora_rank": q_rows,
        "kv_lora_rank": kv_rows - rope_rows,
        "qk_head_dim": 128,
        "qk_nope_head_dim": 64,
        "qk_rope_head_dim": rope_rows,
        "v_head_dim": 128,
        "index_n_heads": 1,
        "index_head_dim": 2,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "n_shared_experts": 1,
        "indexer_types": ["full"],
        "mlp_layer_types": ["dense"],
        "quantization_config": {
            "activation_scheme": "dynamic",
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    q_scale_rows = math.ceil(q_rows / 128)
    kv_scale_rows = math.ceil(kv_rows / 128)
    scale_columns = hidden // 128
    descriptors = (
        ("model.embed_tokens.weight", "BF16", (2, hidden), b"\x80\x3f" * 2 * hidden),
        (
            "model.layers.0.self_attn.q_a_proj.weight",
            "F8_E4M3",
            (q_rows, hidden),
            b"\x38" * q_rows * hidden,
        ),
        (
            "model.layers.0.self_attn.q_a_proj.weight_scale_inv",
            "F32",
            (q_scale_rows, scale_columns),
            struct.pack(
                f"<{q_scale_rows * scale_columns}f",
                *(1.0 for _ in range(q_scale_rows * scale_columns)),
            ),
        ),
        (
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight",
            "F8_E4M3",
            (kv_rows, hidden),
            b"\x38" * kv_rows * hidden,
        ),
        (
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight_scale_inv",
            "F32",
            (kv_scale_rows, scale_columns),
            struct.pack(
                f"<{kv_scale_rows * scale_columns}f",
                *(
                    2.0 ** (row + 1)
                    for row in range(kv_scale_rows)
                    for _ in range(scale_columns)
                ),
            ),
        ),
        ("model.norm.weight", "BF16", (hidden,), b"\x80\x3f" * hidden),
    )
    payload = bytearray()
    records = []
    for name, dtype, shape, value in descriptors:
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=len(payload),
                storage_bytes=len(value),
                dtype=dtype,
                shape=shape,
                category="other",
                expert=None,
            )
        )
        payload.extend(value)
    (source / "weights.bin").write_bytes(payload)
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("GlmMoeDsaForCausalLM",),
        model_type="glm_moe_dsa",
        quant_method="fp8",
        quant_scope="weights",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=len(records),
        indexed_storage_bytes=len(payload),
        observed_storage_bytes=len(payload),
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": len(payload)},
        tensor_records=tuple(records),
        warnings=(),
    )
    return plan_path, source, inspection


def _pending_glm_fixture(root: Path):
    plan_path, source, inspection, _payloads = _glm_fixture(root)
    plan = copy.deepcopy(_plan())
    views = (
        {
            "view_id": "resident.embedding.weight",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, 128],
            "element_strides": [128, 1],
            "bytes": 512,
        },
        {
            "view_id": "resident.layer.0.indexer.wk_weights",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [129, 128],
            "element_strides": [128, 1],
            "bytes": 33024,
        },
        {
            "view_id": "resident.layer.0.w_uk_t",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, 64, 128],
            "element_strides": [8192, 128, 1],
            "bytes": 16384,
        },
        {
            "view_id": "resident.layer.0.w_uv",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [1, 128, 64],
            "element_strides": [8192, 64, 1],
            "bytes": 16384,
        },
    )
    old_ids = [str(item["view_id"]) for item in plan["resident_operands"]]
    replacements = {
        old_id: str(view["view_id"]) for old_id, view in zip(old_ids, views)
    }
    plan["resident_operands"] = list(views)
    for node in plan["nodes"]:
        node["resident_views"] = [replacements[item] for item in node["resident_views"]]
    _write_json(plan_path, plan)
    config = json.loads((source / "config.json").read_text())
    config["index_head_dim"] = 128
    config["qk_head_dim"] = 65
    config["qk_nope_head_dim"] = 64
    config["qk_rope_head_dim"] = 1
    config["v_head_dim"] = 64
    (source / "config.json").write_text(json.dumps(config))

    descriptors = (
        ("model.embed_tokens.weight", "BF16", (2, 128)),
        (
            "model.layers.0.self_attn.indexer.wk.weight",
            "F8_E4M3",
            (128, 128),
        ),
        (
            "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
            "F32",
            (1, 1),
        ),
        (
            "model.layers.0.self_attn.indexer.weights_proj.weight",
            "BF16",
            (1, 128),
        ),
        (
            "model.layers.0.self_attn.kv_b_proj.weight",
            "F8_E4M3",
            (128, 128),
        ),
        (
            "model.layers.0.self_attn.kv_b_proj.weight_scale_inv",
            "F32",
            (1, 1),
        ),
    )
    bytes_per_dtype = {"BF16": 2, "F8_E4M3": 1, "F32": 4}
    records = []
    offset = 0
    for name, dtype, shape in descriptors:
        length = math.prod(shape) * bytes_per_dtype[dtype]
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=offset,
                storage_bytes=length,
                dtype=dtype,
                shape=shape,
                category="other",
                expert=None,
            )
        )
        offset += length
    payload = bytearray(offset)
    wk_scale = next(
        record
        for record in records
        if record.name.endswith("indexer.wk.weight_scale_inv")
    )
    payload[wk_scale.offset : wk_scale.offset + 4] = struct.pack("<f", 1.0)
    kv_scale = next(
        record
        for record in records
        if record.name.endswith("kv_b_proj.weight_scale_inv")
    )
    payload[kv_scale.offset : kv_scale.offset + 4] = struct.pack("<f", 1.0)
    (source / "weights.bin").write_bytes(payload)
    inspection = replace(
        inspection,
        indexed_tensors=len(records),
        indexed_storage_bytes=offset,
        observed_storage_bytes=offset,
        shard_file_bytes={"weights.bin": offset},
        tensor_records=tuple(records),
    )
    return plan_path, source, inspection


def _indexer_glm_fixture(root: Path, *, indexer_head_dim: int = 128):
    hidden = 256
    indexer_heads = 2
    plan = copy.deepcopy(_plan())
    views = (
        {
            "view_id": "resident.embedding.weight",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, hidden],
            "element_strides": [hidden, 1],
            "bytes": 2 * hidden * 2,
        },
        {
            "view_id": "resident.layer.0.indexer.wk_weights",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [indexer_head_dim + indexer_heads, hidden],
            "element_strides": [hidden, 1],
            "bytes": (indexer_head_dim + indexer_heads) * hidden * 2,
        },
        {
            "view_id": "resident.final_norm.gamma",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [hidden],
            "element_strides": [1],
            "bytes": hidden * 2,
        },
        {
            "view_id": "resident.lm_head.weight",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, hidden],
            "element_strides": [hidden, 1],
            "bytes": 2 * hidden * 2,
        },
    )
    old_ids = [str(item["view_id"]) for item in plan["resident_operands"]]
    replacements = {
        old_id: str(view["view_id"]) for old_id, view in zip(old_ids, views)
    }
    plan["resident_operands"] = list(views)
    for node in plan["nodes"]:
        node["resident_views"] = [replacements[item] for item in node["resident_views"]]
    plan_path = root / "indexer-plan.json"
    _write_json(plan_path, plan)

    source = root / "indexer-source"
    source.mkdir()
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "vocab_size": 2,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "num_attention_heads": 1,
        "q_lora_rank": 128,
        "kv_lora_rank": 128,
        "qk_head_dim": 128,
        "qk_nope_head_dim": 127,
        "qk_rope_head_dim": 1,
        "v_head_dim": 128,
        "index_n_heads": indexer_heads,
        "index_head_dim": indexer_head_dim,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "n_shared_experts": 1,
        "indexer_types": ["full"],
        "mlp_layer_types": ["dense"],
        "quantization_config": {
            "activation_scheme": "dynamic",
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    wk = b"\x38\xb8" * (indexer_head_dim * hidden // 2)
    scale_rows = math.ceil(indexer_head_dim / 128)
    scale_columns = hidden // 128
    scales = tuple(
        1.00390625 if column % 2 == 0 else 2.0078125
        for _row in range(scale_rows)
        for column in range(scale_columns)
    )
    projection = b"\x00\x40" * hidden + b"\x00\xbf" * hidden
    descriptors = (
        ("model.embed_tokens.weight", "BF16", (2, hidden), b"\x80\x3f" * 2 * hidden),
        (
            "model.layers.0.self_attn.indexer.wk.weight",
            "F8_E4M3",
            (indexer_head_dim, hidden),
            wk,
        ),
        (
            "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
            "F32",
            (scale_rows, scale_columns),
            struct.pack(f"<{len(scales)}f", *scales),
        ),
        (
            "model.layers.0.self_attn.indexer.weights_proj.weight",
            "BF16",
            (indexer_heads, hidden),
            projection,
        ),
        ("model.norm.weight", "BF16", (hidden,), b"\x80\x3f" * hidden),
        ("lm_head.weight", "BF16", (2, hidden), b"\x00\x40" * 2 * hidden),
    )
    payload = bytearray()
    records = []
    for name, dtype, shape, value in descriptors:
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=len(payload),
                storage_bytes=len(value),
                dtype=dtype,
                shape=shape,
                category="other",
                expert=None,
            )
        )
        payload.extend(value)
    (source / "weights.bin").write_bytes(payload)
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("GlmMoeDsaForCausalLM",),
        model_type="glm_moe_dsa",
        quant_method="fp8",
        quant_scope="weights",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=len(records),
        indexed_storage_bytes=len(payload),
        observed_storage_bytes=len(payload),
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": len(payload)},
        tensor_records=tuple(records),
        warnings=(),
    )
    return plan_path, source, inspection, projection


def _mla_glm_fixture(
    root: Path,
    *,
    attention_heads: int = 2,
    qk_nope_head_dim: int = 64,
    value_head_dim: int = 64,
    kv_lora_rank: int = 128,
):
    hidden = 128
    head_width = qk_nope_head_dim + value_head_dim
    source_rows = attention_heads * head_width
    plan = copy.deepcopy(_plan())
    views = (
        {
            "view_id": "resident.embedding.weight",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, hidden],
            "element_strides": [hidden, 1],
            "bytes": 2 * hidden * 2,
        },
        {
            "view_id": "resident.layer.0.w_uk_t",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [attention_heads, qk_nope_head_dim, kv_lora_rank],
            "element_strides": [
                qk_nope_head_dim * kv_lora_rank,
                kv_lora_rank,
                1,
            ],
            "bytes": attention_heads * qk_nope_head_dim * kv_lora_rank * 2,
        },
        {
            "view_id": "resident.layer.0.w_uv",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [attention_heads, kv_lora_rank, value_head_dim],
            "element_strides": [
                kv_lora_rank * value_head_dim,
                value_head_dim,
                1,
            ],
            "bytes": attention_heads * kv_lora_rank * value_head_dim * 2,
        },
        {
            "view_id": "resident.lm_head.weight",
            "dtype": "bf16",
            "element_bytes": 2,
            "shape": [2, hidden],
            "element_strides": [hidden, 1],
            "bytes": 2 * hidden * 2,
        },
    )
    old_ids = [str(item["view_id"]) for item in plan["resident_operands"]]
    replacements = {
        old_id: str(view["view_id"]) for old_id, view in zip(old_ids, views)
    }
    plan["resident_operands"] = list(views)
    for node in plan["nodes"]:
        node["resident_views"] = [replacements[item] for item in node["resident_views"]]
    plan_path = root / "mla-plan.json"
    _write_json(plan_path, plan)

    source = root / "mla-source"
    source.mkdir()
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 1,
        "hidden_size": hidden,
        "vocab_size": 2,
        "n_routed_experts": 2,
        "num_experts_per_tok": 1,
        "num_attention_heads": attention_heads,
        "q_lora_rank": 128,
        "kv_lora_rank": kv_lora_rank,
        "qk_head_dim": qk_nope_head_dim + 1,
        "qk_nope_head_dim": qk_nope_head_dim,
        "qk_rope_head_dim": 1,
        "v_head_dim": value_head_dim,
        "index_n_heads": 1,
        "index_head_dim": 128,
        "intermediate_size": 128,
        "moe_intermediate_size": 128,
        "n_shared_experts": 1,
        "indexer_types": ["full"],
        "mlp_layer_types": ["dense"],
        "quantization_config": {
            "activation_scheme": "dynamic",
            "quant_method": "fp8",
            "fmt": "e4m3",
            "weight_block_size": [128, 128],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    weight = bytes(
        (
            0x80
            if row == 0 and column == 0
            else (0x38 if (row + column) % 2 == 0 else 0xB8)
        )
        for row in range(source_rows)
        for column in range(kv_lora_rank)
    )
    scale_rows = math.ceil(source_rows / 128)
    scale_columns = math.ceil(kv_lora_rank / 128)
    scales = tuple(
        (1.00390625 if row % 2 == 0 else 2.0078125)
        for row in range(scale_rows)
        for _column in range(scale_columns)
    )
    descriptors = (
        ("model.embed_tokens.weight", "BF16", (2, hidden), b"\x80\x3f" * 2 * hidden),
        (
            "model.layers.0.self_attn.kv_b_proj.weight",
            "F8_E4M3",
            (source_rows, kv_lora_rank),
            weight,
        ),
        (
            "model.layers.0.self_attn.kv_b_proj.weight_scale_inv",
            "F32",
            (scale_rows, scale_columns),
            struct.pack(f"<{len(scales)}f", *scales),
        ),
        ("lm_head.weight", "BF16", (2, hidden), b"\x00\x40" * 2 * hidden),
    )
    payload = bytearray()
    records = []
    for name, dtype, shape, value in descriptors:
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=len(payload),
                storage_bytes=len(value),
                dtype=dtype,
                shape=shape,
                category="other",
                expert=None,
            )
        )
        payload.extend(value)
    (source / "weights.bin").write_bytes(payload)
    inspection = ModelInspection(
        schema_version=1,
        root=str(source),
        model_id=str(plan["identity"]["model_id"]),
        revision=str(plan["identity"]["revision"]),
        architectures=("GlmMoeDsaForCausalLM",),
        model_type="glm_moe_dsa",
        quant_method="fp8",
        quant_scope="weights",
        hidden_layers=1,
        routed_experts=2,
        experts_per_token=1,
        indexed_tensors=len(records),
        indexed_storage_bytes=len(payload),
        observed_storage_bytes=len(payload),
        layout_sha256=str(plan["identity"]["source_layout_sha256"]),
        router_content_sha256="0" * 64,
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"weights.bin": len(payload)},
        tensor_records=tuple(records),
        warnings=(),
    )
    return plan_path, source, inspection


class _FixtureCompiler:
    def __init__(
        self,
        calls: list[str] | None = None,
        *,
        fail_on: str | None = None,
        interrupt: bool = False,
    ) -> None:
        self.calls = calls if calls is not None else []
        self.fail_on = fail_on
        self.interrupt = interrupt

    def __call__(self, recipe, sources):
        self.calls.append(recipe.recipe_id)
        if recipe.recipe_id == self.fail_on:
            if self.interrupt:
                raise KeyboardInterrupt("injected SIGINT-equivalent")
            raise OSError("injected compiler failure")
        return tuple(
            CompiledResidentView(view_id, source.payload)
            for view_id, source in zip(recipe.view_ids, sources)
        )


class ResidentBuildTest(unittest.TestCase):
    def test_resume_with_only_derived_recipes_left_preserves_durable_prefix(
        self,
    ) -> None:
        for derived_prefix in (False, True):
            with (
                self.subTest(derived_prefix=derived_prefix),
                tempfile.TemporaryDirectory() as raw,
            ):
                root = Path(raw)
                plan, source, inspection, recipes, _ = _fixture(root)
                recipes = tuple(
                    replace(recipe, sources=(), transform_id="fixture.derived.v1")
                    if derived_prefix or index > 0
                    else recipe
                    for index, recipe in enumerate(recipes)
                )
                calls = []
                state = {"interrupt": True}

                def compile_recipe(recipe, sources, *, recorded=calls, control=state):
                    recorded.append(recipe.recipe_id)
                    if control["interrupt"] and recipe.recipe_id == "third":
                        raise KeyboardInterrupt("before derived recipe")
                    if sources:
                        return _FixtureCompiler()(recipe, sources)
                    return tuple(
                        CompiledResidentView(view, b"GEN!") for view in recipe.view_ids
                    )

                arguments = (plan, inspection, source, root / "resident")
                with self.assertRaises(KeyboardInterrupt):
                    compile_resident_package(
                        *arguments,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=compile_recipe,
                        checkpoint_recipes=1,
                    )
                self.assertFalse((root / "resident/index.json").exists())
                calls.clear()
                state["interrupt"] = False
                with patch.object(
                    resident_build, "SourceTensorReader", side_effect=AssertionError
                ):
                    result = compile_resident_package(
                        *arguments,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=compile_recipe,
                        checkpoint_recipes=1,
                    )
                self.assertEqual(calls, ["third", "fourth"])
                self.assertEqual(result["data_bytes"], 16)

    def test_derived_only_views_need_no_source_reader_and_remain_contract_bound(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _ = _fixture(root)
            recipes = tuple(
                replace(recipe, sources=(), transform_id="fixture.derived.v1")
                for recipe in recipes
            )

            def generate(recipe, sources):
                self.assertEqual(sources, ())
                return tuple(
                    CompiledResidentView(view, b"GEN!") for view in recipe.view_ids
                )

            with patch.object(
                resident_build, "SourceTensorReader", side_effect=AssertionError
            ):
                result = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "resident",
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=generate,
                )
                repeated = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "resident",
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=lambda *_: self.fail("published recipe recompiled"),
                )
                with self.assertRaisesRegex(MirageError, "different contract"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        root / "resident",
                        contract=_contract(config_sha256="d" * 64),
                        recipes=recipes,
                        compile_recipe=generate,
                    )
            self.assertEqual(result, repeated)
            self.assertEqual(result["data_bytes"], 16)
            for view in result["views"]:
                self.assertEqual(view["sources"], [])
                self.assertEqual(
                    view["source_set_sha256"], hashlib.sha256(b"[]").hexdigest()
                )
                self.assertEqual(view["sha256"], hashlib.sha256(b"GEN!").hexdigest())

    def test_build_is_deterministic_verified_and_idempotent_without_source(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            result = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
                checkpoint_recipes=1,
            )
            index_bytes = (output / "index.json").read_bytes()
            pack_bytes = (output / "resident.pack").read_bytes()
            (source / "weights.bin").unlink()
            calls: list[str] = []
            repeated = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
            repeated_index_bytes = (output / "index.json").read_bytes()
        self.assertEqual(calls, [])
        self.assertEqual(result, repeated)
        self.assertEqual((result["data_bytes"], result["padding_bytes"]), (16, 16))
        self.assertEqual(result["pack_bytes"], 32)
        self.assertEqual([item["offset"] for item in result["views"]], [0, 8, 16, 24])
        self.assertEqual(hashlib.sha256(pack_bytes).hexdigest(), result["pack_sha256"])
        self.assertEqual(index_bytes, repeated_index_bytes)

        self.assertEqual(len(result["build_contract_sha256"]), 64)
        first_sources = result["views"][0]["sources"]
        self.assertEqual(
            first_sources,
            [
                {
                    "name": "fixture.0",
                    "shard": "weights.bin",
                    "offset": 0,
                    "length": 4,
                    "sha256": hashlib.sha256(b"AAAA").hexdigest(),
                },
                {
                    "name": "fixture.1",
                    "shard": "weights.bin",
                    "offset": 4,
                    "length": 4,
                    "sha256": hashlib.sha256(b"BBBB").hexdigest(),
                },
            ],
        )

    def test_published_package_is_bound_to_complete_build_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
            )
            (source / "weights.bin").unlink()
            changed = _contract(
                transform_contract={"layout": "fixture-row-major-corrected-v1"}
            )
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=changed,
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )

    def test_published_package_binds_non_tensor_inspection_evidence(self) -> None:
        for field, value in (
            ("router_content_sha256", "1" * 64),
            ("observed_storage_bytes", 17),
            ("hidden_layers", 2),
        ):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )
                (source / "weights.bin").unlink()
                calls: list[str] = []
                with self.assertRaisesRegex(MirageError, "different contract"):
                    compile_resident_package(
                        plan,
                        replace(inspection, **{field: value}),
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(calls),
                    )
                self.assertEqual(calls, [])

    def test_all_persistent_writes_reject_short_write(self) -> None:
        class ShortWriter:
            def write(self, payload):
                return len(payload) - 1

        with self.assertRaisesRegex(MirageError, "short write"):
            resident_build._write_exact(ShortWriter(), b"resident", "fixture")
        with self.assertRaisesRegex(MirageError, "short write"):
            resident_build._write_zeros(ShortWriter(), hashlib.sha256(), 8)

    def test_short_write_at_each_publication_stage_recovers_safely(self) -> None:
        for target in (
            "initial-receipt",
            "payload",
            "padding",
            "journal",
            "checkpoint-receipt",
            "index",
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                original = resident_build._write_exact
                receipt_writes = 0
                first_calls: list[str] = []

                def inject_short_write(
                    stream,
                    payload,
                    label,
                    *,
                    expected_target=target,
                    write_exact=original,
                ):
                    nonlocal receipt_writes
                    trigger = False
                    if label == "Resident Build receipt.json":
                        receipt_writes += 1
                        trigger = (
                            expected_target == "initial-receipt" and receipt_writes == 1
                        ) or (
                            expected_target == "checkpoint-receipt"
                            and receipt_writes == 2
                        )
                    elif expected_target == "payload":
                        trigger = label == "Resident view payload"
                    elif expected_target == "padding":
                        trigger = label == "Resident alignment padding"
                    elif expected_target == "journal":
                        trigger = label == "Resident journal row"
                    elif expected_target == "index":
                        trigger = label == "Resident Build index.json"
                    if trigger:
                        stream.write(payload[:-1])
                        raise MirageError(
                            f"{label} short write: {len(payload) - 1} != {len(payload)}"
                        )
                    return write_exact(stream, payload, label)

                with (
                    patch.object(
                        resident_build,
                        "_write_exact",
                        side_effect=inject_short_write,
                    ),
                    self.assertRaisesRegex(MirageError, "short write"),
                ):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(first_calls),
                        checkpoint_recipes=1,
                    )
                if target == "index":
                    (source / "weights.bin").unlink()
                resumed_calls: list[str] = []
                result = compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(resumed_calls),
                    checkpoint_recipes=1,
                )
                self.assertEqual(len(result["views"]), 4)
                if target == "index":
                    self.assertEqual(resumed_calls, [])
                else:
                    self.assertEqual(resumed_calls, ["first-pair", "third", "fourth"])

    def test_sigint_resume_never_recompiles_durable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            first_calls: list[str] = []
            with self.assertRaisesRegex(KeyboardInterrupt, "SIGINT"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(
                        first_calls, fail_on="third", interrupt=True
                    ),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 1)
            resumed_calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(resumed_calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(first_calls, ["first-pair", "third"])
        self.assertEqual(resumed_calls, ["third", "fourth"])

    def test_orphan_data_and_journal_tails_are_truncated(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._write_json_atomic
            receipt_writes = 0

            def interrupt_receipt(path, value):
                nonlocal receipt_writes
                if path.name == "receipt.json":
                    receipt_writes += 1
                    if receipt_writes == 3:
                        raise OSError("injected SIGKILL-equivalent")
                return original(path, value)

            with (
                patch.object(
                    resident_build, "_write_json_atomic", side_effect=interrupt_receipt
                ),
                self.assertRaisesRegex(OSError, "SIGKILL"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 1)
            self.assertGreater(
                (output / "resident.pack.partial").stat().st_size,
                receipt["pack_bytes"],
            )
            self.assertGreater(
                (output / "views.jsonl.partial").stat().st_size,
                receipt["journal_bytes"],
            )
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["third", "fourth"])

    def test_crash_during_first_data_padding_restarts_nondurable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"

            def interrupt_padding(stream, digest, length):
                del digest, length
                stream.write(b"\0")
                raise OSError("injected data interruption")

            with (
                patch.object(
                    resident_build, "_write_zeros", side_effect=interrupt_padding
                ),
                self.assertRaisesRegex(OSError, "data interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 0)
            self.assertGreater((output / "resident.pack.partial").stat().st_size, 0)
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["first-pair", "third", "fourth"])

    def test_crash_before_first_journal_row_restarts_nondurable_recipe(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._canonical_bytes

            def interrupt_journal(value):
                if isinstance(value, dict) and "view_id" in value:
                    raise OSError("injected journal interruption")
                return original(value)

            with (
                patch.object(
                    resident_build,
                    "_canonical_bytes",
                    side_effect=interrupt_journal,
                ),
                self.assertRaisesRegex(OSError, "journal interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_recipes"], 0)
            self.assertEqual((output / "views.jsonl.partial").stat().st_size, 0)
            self.assertGreater((output / "resident.pack.partial").stat().st_size, 0)
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
                checkpoint_recipes=1,
            )
        self.assertEqual(calls, ["first-pair", "third", "fourth"])

    def test_recovers_after_data_publish_before_index_without_source(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            original = resident_build._write_json_atomic

            def interrupt_index(path, value):
                if path.name == "index.json":
                    raise OSError("injected index interruption")
                return original(path, value)

            with (
                patch.object(
                    resident_build, "_write_json_atomic", side_effect=interrupt_index
                ),
                self.assertRaisesRegex(OSError, "index interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            self.assertTrue((output / "resident.pack").exists())
            self.assertFalse((output / "index.json").exists())
            (source / "weights.bin").unlink()
            calls: list[str] = []
            result = compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
        self.assertEqual(calls, [])
        self.assertEqual(len(result["views"]), 4)

    def test_recovers_after_index_publish_before_verification(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            with (
                patch.object(
                    resident_build,
                    "verify_resident_package",
                    side_effect=OSError("injected verification interruption"),
                ),
                self.assertRaisesRegex(OSError, "verification interruption"),
            ):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
            self.assertTrue((output / "index.json").exists())
            self.assertTrue((output / "receipt.json").exists())
            (source / "weights.bin").unlink()
            calls: list[str] = []
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(calls),
            )
            self.assertFalse((output / "receipt.json").exists())
            self.assertFalse((output / "views.jsonl.partial").exists())
        self.assertEqual(calls, [])

    def test_stale_contract_is_rejected_during_recovery(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            with self.assertRaisesRegex(OSError, "compiler failure"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(fail_on="third"),
                    checkpoint_recipes=1,
                )
            with self.assertRaisesRegex(MirageError, "stale contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(config_sha256="d" * 64),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                )


class GlmMoeDsaResidentAdapterTest(unittest.TestCase):
    def test_finalized_rope_operand_is_bound_and_copied_without_source_tensor(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw).resolve()
            plan_path, source, inspection, _ = _glm_fixture(root)
            config_path = source / "config.json"
            config = json.loads(config_path.read_text())
            config.update(
                {
                    "dtype": "bfloat16",
                    "rms_norm_eps": 1e-5,
                    "qk_rope_head_dim": 64,
                    "qk_nope_head_dim": 64,
                    "max_position_embeddings": 1048576,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
                    "rope_interleave": True,
                    "indexer_rope_interleave": True,
                }
            )
            _write_json(config_path, config)
            plan = json.loads(plan_path.read_text())
            view = {
                "view_id": "resident.rope.cos_sin_cache",
                "dtype": "bf16",
                "element_bytes": 2,
                "shape": [2, 64],
                "element_strides": [64, 1],
                "bytes": 256,
            }
            plan["resident_operands"].append(view)
            plan["nodes"][0]["resident_views"].append(view["view_id"])
            _write_json(plan_path, plan)
            # A host protocol fixture, deliberately not a native numeric Oracle.
            payload = struct.pack("<64H", *([0x3F80] * 32 + [0] * 32)) * 2
            receipt = {
                "schema_version": 1,
                "kind": "glm-moe-dsa-rope-table",
                "profile": "glm53-sm121-bf16-default-rope-v1",
                "target": {
                    "model_id": inspection.model_id,
                    "revision": inspection.revision,
                    "config_sha256": hashlib.sha256(
                        config_path.read_bytes()
                    ).hexdigest(),
                },
                "generation": {
                    "native_callable": "vllm.model_executor.layers.rotary_embedding.get_rope",
                    "head_size": 64,
                    "rotary_dim": 64,
                    "max_position": 1048576,
                    "rope_parameters": config["rope_parameters"],
                    "main_is_neox_style": False,
                    "indexer_is_neox_style": False,
                    "default_dtype": "bfloat16",
                    "default_device": "cuda:0",
                    "compute_dtype": "float32",
                    "prefix_start": 0,
                    "prefix_positions": 2,
                    "source_table_shape": [1048576, 64],
                    "source_table_element_strides": [64, 1],
                    "source_table_sha256": "a" * 64,
                },
                "reference": {
                    "vllm_revision": "b" * 40,
                    "source_sha256": {"source.py": "c" * 64},
                    "capture_tool_sha256": "d" * 64,
                    "file_io_source_sha256": "e" * 64,
                },
                "environment": {"fixture": "host file contract only"},
                "tensor": {
                    key: value for key, value in view.items() if key != "element_bytes"
                },
            }
            receipt["tensor"].update(
                file="cos_sin_cache.bf16.bin",
                sha256=hashlib.sha256(payload).hexdigest(),
            )
            table = root / "table"
            table.mkdir()
            (table / "cos_sin_cache.bf16.bin").write_bytes(payload)
            _write_json(table / "receipt.json", receipt)
            digest = hashlib.sha256((table / "receipt.json").read_bytes()).hexdigest()
            kwargs = {
                "alignment": 64,
                "rope_table_dir": table,
                "rope_table_sha256": digest,
            }
            output = root / "resident"
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection, plan_path, source, output, **kwargs
            )
            derived = next(
                item for item in result["views"] if item["view_id"] == view["view_id"]
            )
            self.assertEqual(derived["sources"], [])
            self.assertEqual(
                derived["source_set_sha256"], hashlib.sha256(b"[]").hexdigest()
            )
            pack = (output / "resident.pack").read_bytes()
            self.assertEqual(
                pack[derived["offset"] : derived["offset"] + derived["length"]], payload
            )
            # A finalized build must reuse durable data, not revisit checkpoint weights.
            with patch.object(
                resident_build,
                "SourceTensorReader",
                side_effect=AssertionError("unexpected source read"),
            ):
                self.assertEqual(
                    compile_glm_moe_dsa_fp8_resident_package(
                        inspection, plan_path, source, output, **kwargs
                    ),
                    result,
                )
            with self.assertRaisesRegex(MirageError, "RoPE.*hash"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan_path,
                    source,
                    root / "bad-hash",
                    **{**kwargs, "rope_table_sha256": "f" * 64},
                )
            with self.assertRaisesRegex(MirageError, "RoPE"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection, plan_path, source, root / "missing"
                )
            for field, value in (
                ("target", {**receipt["target"], "config_sha256": "f" * 64}),
                ("tensor", {**receipt["tensor"], "element_strides": [1, 2]}),
                ("generation", {**receipt["generation"], "prefix_start": True}),
            ):
                changed = {**receipt, field: value}
                _write_json(table / "receipt.json", changed)
                changed_digest = hashlib.sha256(
                    (table / "receipt.json").read_bytes()
                ).hexdigest()
                with (
                    self.subTest(field=field),
                    self.assertRaisesRegex(MirageError, "RoPE"),
                ):
                    compile_glm_moe_dsa_fp8_resident_package(
                        inspection,
                        plan_path,
                        source,
                        root / "bad-contract",
                        **{**kwargs, "rope_table_sha256": changed_digest},
                    )
            # A newly approved producer identity cannot silently reuse an old package.
            changed = copy.deepcopy(receipt)
            changed["reference"]["capture_tool_sha256"] = "f" * 64
            _write_json(table / "receipt.json", changed)
            changed_digest = hashlib.sha256(
                (table / "receipt.json").read_bytes()
            ).hexdigest()
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan_path,
                    source,
                    output,
                    **{**kwargs, "rope_table_sha256": changed_digest},
                )
            _write_json(table / "receipt.json", receipt)
            linked_table = root / "linked-table"
            linked_table.symlink_to(table, target_is_directory=True)
            with self.assertRaisesRegex(MirageError, "RoPE path"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan_path,
                    source,
                    root / "unsafe",
                    **{**kwargs, "rope_table_dir": linked_table},
                )
            (table / "cos_sin_cache.bf16.bin").write_bytes(payload[:-2])
            with self.assertRaisesRegex(MirageError, "RoPE"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection, plan_path, source, root / "truncated", **kwargs
                )

    def test_supported_recipes_emit_exact_identity_cast_and_deepgemm_views(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, source_payloads = _glm_fixture(root)
            output = root / "resident"
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan,
                source,
                output,
                alignment=64,
                checkpoint_recipes=1,
            )
            pack = (output / "resident.pack").read_bytes()
        views = {str(item["view_id"]): item for item in result["views"]}
        embedding = views["resident.embedding.weight"]
        cast = views["resident.layer.0.indexer.k_norm.weight"]
        weight = views["resident.layer.0.q_b.weight"]
        scale = views["resident.layer.0.q_b.inverse_scale"]
        self.assertEqual(
            pack[embedding["offset"] : embedding["offset"] + embedding["length"]],
            source_payloads[0],
        )
        self.assertEqual(
            pack[cast["offset"] : cast["offset"] + cast["length"]],
            b"\x00\x00\x80\x3f\x00\x00\x00\xc0",
        )
        expected = requantize_fp8_block_weight(
            source_payloads[2],
            (128, 128),
            source_payloads[3],
            (1, 1),
        )
        self.assertEqual(
            pack[weight["offset"] : weight["offset"] + weight["length"]],
            expected.weight,
        )
        self.assertEqual(
            pack[scale["offset"] : scale["offset"] + scale["length"]],
            expected.scale,
        )
        self.assertEqual(weight["source_set_sha256"], scale["source_set_sha256"])
        self.assertEqual(scale["element_strides"], [1, 128])

    def test_complete_inventory_rejects_unmapped_main_tensor(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, _payloads = _glm_fixture(root)
            shard = source / "weights.bin"
            old_bytes = shard.read_bytes()
            shard.write_bytes(old_bytes + b"X")
            extra = TensorRecord(
                name="model.unmapped.weight",
                shard="weights.bin",
                offset=len(old_bytes),
                storage_bytes=1,
                dtype="U8",
                shape=(1,),
                category="other",
                expert=None,
            )
            expanded = replace(
                inspection,
                indexed_tensors=inspection.indexed_tensors + 1,
                indexed_storage_bytes=inspection.indexed_storage_bytes + 1,
                observed_storage_bytes=inspection.observed_storage_bytes + 1,
                shard_file_bytes={"weights.bin": len(old_bytes) + 1},
                tensor_records=(*inspection.tensor_records, extra),
            )
            with self.assertRaisesRegex(MirageError, "inventory closure differs"):
                compile_glm_moe_dsa_fp8_resident_package(
                    expanded,
                    plan,
                    source,
                    root / "resident",
                    alignment=64,
                )

    def test_fused_qkv_partial_final_block_emits_exact_cuda_operands(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection = _partial_qkv_glm_fixture(root)
            output = root / "resident"
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan,
                source,
                output,
                alignment=64,
                checkpoint_recipes=1,
            )
            pack = (output / "resident.pack").read_bytes()
        views = {str(item["view_id"]): item for item in result["views"]}
        weight = views["resident.layer.0.qkv_a.weight"]
        scale = views["resident.layer.0.qkv_a.inverse_scale"]
        self.assertEqual(weight["shape"], [320, 512])
        self.assertEqual(scale["shape"], [320, 1])
        self.assertEqual(scale["element_strides"], [1, 320])
        self.assertEqual(
            pack[weight["offset"] : weight["offset"] + weight["length"]],
            b"\x78" * (320 * 512),
        )
        expected_scale = b"".join(
            struct.pack("<I", packed)
            for packed, rows in (
                (0x77777777, 128),
                (0x78787878, 128),
                (0x79797979, 64),
            )
            for _ in range(rows)
        )
        self.assertEqual(
            pack[scale["offset"] : scale["offset"] + scale["length"]],
            expected_scale,
        )
        self.assertEqual(weight["source_set_sha256"], scale["source_set_sha256"])
        expected_sources = sorted(
            record.name
            for record in inspection.tensor_records
            if record.name.startswith("model.layers.0.self_attn.")
        )
        self.assertEqual([item["name"] for item in weight["sources"]], expected_sources)
        self.assertEqual(scale["sources"], weight["sources"])

    def test_fused_qkv_rejects_unsupported_partition_shape_before_source_read(
        self,
    ) -> None:
        for q_rows, kv_rows in ((64, 192), (128, 193)):
            with (
                self.subTest(q_rows=q_rows, kv_rows=kv_rows),
                tempfile.TemporaryDirectory() as raw,
            ):
                root = Path(raw)
                plan, source, inspection = _partial_qkv_glm_fixture(
                    root,
                    q_rows=q_rows,
                    kv_rows=kv_rows,
                )
                (source / "weights.bin").unlink()
                with self.assertRaisesRegex(MirageError, "partition shape"):
                    compile_glm_moe_dsa_fp8_resident_package(
                        inspection,
                        plan,
                        source,
                        root / "resident",
                        alignment=64,
                        checkpoint_recipes=1,
                    )

    def test_fused_qkv_rejects_scale_metadata_before_source_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection = _partial_qkv_glm_fixture(root)
            records = list(inspection.tensor_records)
            scale_index = next(
                index
                for index, record in enumerate(records)
                if record.name.endswith("kv_a_proj_with_mqa.weight_scale_inv")
            )
            records[scale_index] = replace(records[scale_index], shape=(1, 4))
            malformed = replace(inspection, tensor_records=tuple(records))
            (source / "weights.bin").unlink()
            with self.assertRaisesRegex(MirageError, "FP8 scale differs"):
                compile_glm_moe_dsa_fp8_resident_package(
                    malformed,
                    plan,
                    source,
                    root / "resident",
                    alignment=64,
                    checkpoint_recipes=1,
                )

    def test_fused_qkv_rejects_non_native_plan_scale_layout_before_source_read(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan_path, source, inspection = _partial_qkv_glm_fixture(root)
            plan = json.loads(plan_path.read_text())
            scale = next(
                item
                for item in plan["resident_operands"]
                if item["view_id"] == "resident.layer.0.qkv_a.inverse_scale"
            )
            scale["element_strides"] = [1, 319]
            _write_json(plan_path, plan)
            (source / "weights.bin").unlink()
            with self.assertRaisesRegex(MirageError, "DeepGEMM Plan differs"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan_path,
                    source,
                    root / "resident",
                    alignment=64,
                    checkpoint_recipes=1,
                )

    def test_indexer_wk_dequantizes_to_bf16_and_stacks_projection(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, projection = _indexer_glm_fixture(root)
            output = root / "resident"
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan,
                source,
                output,
                alignment=64,
                checkpoint_recipes=1,
            )
            pack = (output / "resident.pack").read_bytes()
        view = next(
            item
            for item in result["views"]
            if item["view_id"] == "resident.layer.0.indexer.wk_weights"
        )
        self.assertEqual(view["shape"], [130, 256])
        self.assertEqual(view["element_strides"], [256, 1])
        expected_wk_row = b"\x80\x3f\x80\xbf" * 64 + b"\x00\x40\x00\xc0" * 64
        expected_wk = expected_wk_row * 128
        self.assertEqual(
            pack[view["offset"] : view["offset"] + view["length"]],
            expected_wk + projection,
        )
        self.assertEqual(
            [item["name"] for item in view["sources"]],
            [
                "model.layers.0.self_attn.indexer.weights_proj.weight",
                "model.layers.0.self_attn.indexer.wk.weight",
                "model.layers.0.self_attn.indexer.wk.weight_scale_inv",
            ],
        )

    def test_indexer_wk_rejects_partial_block_before_source_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, _projection = _indexer_glm_fixture(
                root, indexer_head_dim=64
            )
            (source / "weights.bin").unlink()
            with self.assertRaisesRegex(MirageError, "indexer wk block shape"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan,
                    source,
                    root / "resident",
                    alignment=64,
                    checkpoint_recipes=1,
                )

    def test_indexer_wk_rejects_invalid_quantized_source_values(self) -> None:
        for target, replacement, pattern in (
            ("weight", b"\x7f", "E4M3FN NaN"),
            ("weight_scale_inv", struct.pack("<f", 0.0), "finite and positive"),
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, _projection = _indexer_glm_fixture(root)
                record = next(
                    item
                    for item in inspection.tensor_records
                    if item.name.endswith(f"indexer.wk.{target}")
                )
                shard = source / record.shard
                payload = bytearray(shard.read_bytes())
                payload[record.offset : record.offset + len(replacement)] = replacement
                shard.write_bytes(payload)
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_glm_moe_dsa_fp8_resident_package(
                        inspection,
                        plan,
                        source,
                        root / "resident",
                        alignment=64,
                        checkpoint_recipes=1,
                    )

    def test_mla_factors_materialize_pinned_head_split_and_transposes(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection = _mla_glm_fixture(root)
            output = root / "resident"
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan,
                source,
                output,
                alignment=64,
                checkpoint_recipes=1,
            )
            pack = (output / "resident.pack").read_bytes()
        views = {str(item["view_id"]): item for item in result["views"]}
        w_uk_t = views["resident.layer.0.w_uk_t"]
        w_uv = views["resident.layer.0.w_uv"]

        def bf16_word(head: int, source_row: int, column: int) -> bytes:
            if source_row == 0 and column == 0:
                return b"\x00\x00"
            positive = (source_row + column) % 2 == 0
            if head == 0:
                return b"\x80\x3f" if positive else b"\x80\xbf"
            return b"\x00\x40" if positive else b"\x00\xc0"

        expected_w_uk_t = b"".join(
            bf16_word(head, head * 128 + nope, latent)
            for head in range(2)
            for nope in range(64)
            for latent in range(128)
        )
        expected_w_uv = b"".join(
            bf16_word(head, head * 128 + 64 + value, latent)
            for head in range(2)
            for latent in range(128)
            for value in range(64)
        )
        self.assertEqual(w_uk_t["shape"], [2, 64, 128])
        self.assertEqual(w_uk_t["element_strides"], [8192, 128, 1])
        self.assertEqual(w_uv["shape"], [2, 128, 64])
        self.assertEqual(w_uv["element_strides"], [8192, 64, 1])
        self.assertEqual(
            pack[w_uk_t["offset"] : w_uk_t["offset"] + w_uk_t["length"]],
            expected_w_uk_t,
        )
        self.assertEqual(
            pack[w_uv["offset"] : w_uv["offset"] + w_uv["length"]],
            expected_w_uv,
        )
        expected_sources = [
            "model.layers.0.self_attn.kv_b_proj.weight",
            "model.layers.0.self_attn.kv_b_proj.weight_scale_inv",
        ]
        self.assertEqual([item["name"] for item in w_uk_t["sources"]], expected_sources)
        self.assertEqual([item["name"] for item in w_uv["sources"]], expected_sources)
        self.assertEqual(w_uk_t["source_set_sha256"], w_uv["source_set_sha256"])

    def test_mla_factor_rejects_noncontiguous_plan_before_source_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan_path, source, inspection = _mla_glm_fixture(root)
            plan = json.loads(plan_path.read_text())
            w_uv = next(
                item
                for item in plan["resident_operands"]
                if item["view_id"] == "resident.layer.0.w_uv"
            )
            w_uv["element_strides"] = [8192, 1, 128]
            _write_json(plan_path, plan)
            (source / "weights.bin").unlink()
            with self.assertRaisesRegex(MirageError, "MLA descriptor differs"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan_path,
                    source,
                    root / "resident",
                    alignment=64,
                    checkpoint_recipes=1,
                )

    def test_mla_factor_rejects_unclosed_block_reshape_before_source_read(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection = _mla_glm_fixture(root, qk_nope_head_dim=63)
            (source / "weights.bin").unlink()
            with self.assertRaisesRegex(MirageError, "MLA block shape differs"):
                compile_glm_moe_dsa_fp8_resident_package(
                    inspection,
                    plan,
                    source,
                    root / "resident",
                    alignment=64,
                    checkpoint_recipes=1,
                )

    def test_mla_factor_rejects_invalid_quantized_source_values(self) -> None:
        for target, replacement, pattern in (
            ("weight", b"\x7f", "E4M3FN NaN"),
            ("weight_scale_inv", struct.pack("<f", 0.0), "finite and positive"),
        ):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection = _mla_glm_fixture(root)
                record = next(
                    item
                    for item in inspection.tensor_records
                    if item.name.endswith(f"kv_b_proj.{target}")
                )
                shard = source / record.shard
                payload = bytearray(shard.read_bytes())
                payload[record.offset : record.offset + len(replacement)] = replacement
                shard.write_bytes(payload)
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_glm_moe_dsa_fp8_resident_package(
                        inspection,
                        plan,
                        source,
                        root / "resident",
                        alignment=64,
                        checkpoint_recipes=1,
                    )

    def test_indexer_and_mla_recipes_are_strictly_detected_and_compiled(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan_path, source, inspection = _pending_glm_fixture(root)
            _payload, plan = _read_plan_for_adapter(plan_path)
            recipes = _derive_recipes(plan, inspection, _load_config(source))
            self.assertEqual(
                [recipe.transform_id for recipe in recipes[1:]],
                [
                    "glm-moe-dsa.indexer-wk-dequantize-bf16-stack.v1",
                    "glm-moe-dsa.mla-kv-b-deepgemm-bf16-factor.v1",
                    "glm-moe-dsa.mla-kv-b-deepgemm-bf16-factor.v1",
                ],
            )
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan_path,
                source,
                root / "resident",
                alignment=64,
                checkpoint_recipes=1,
            )
            self.assertEqual(len(result["views"]), 4)

    def test_pending_transform_source_metadata_must_close_config(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan_path, source, inspection = _pending_glm_fixture(root)
            records = list(inspection.tensor_records)
            scale_index = next(
                index
                for index, record in enumerate(records)
                if record.name.endswith("indexer.wk.weight_scale_inv")
            )
            records[scale_index] = replace(
                records[scale_index], shape=(1, 2), storage_bytes=8
            )
            bad_bytes = sum(record.storage_bytes for record in records)
            malformed = replace(
                inspection,
                indexed_storage_bytes=bad_bytes,
                observed_storage_bytes=bad_bytes,
                shard_file_bytes={"weights.bin": bad_bytes},
                tensor_records=tuple(records),
            )
            _payload, plan = _read_plan_for_adapter(plan_path)
            with self.assertRaisesRegex(
                MirageError, "source descriptor differs.*indexer.wk"
            ):
                _derive_recipes(plan, malformed, _load_config(source))


class ResidentBuildCorruptionTest(unittest.TestCase):
    def test_corrupt_durable_data_journal_and_receipt_fail_closed(self) -> None:
        for target in ("data", "journal", "receipt"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                with self.assertRaisesRegex(OSError, "compiler failure"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(fail_on="third"),
                        checkpoint_recipes=1,
                    )
                if target == "data":
                    path = output / "resident.pack.partial"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "durable prefix digest differs"
                elif target == "journal":
                    path = output / "views.jsonl.partial"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "durable prefix digest differs"
                else:
                    receipt = json.loads((output / "receipt.json").read_text())
                    receipt["unknown"] = True
                    _write_json(output / "receipt.json", receipt)
                    pattern = "receipt fields differ"
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(),
                    )

    def test_plan_order_and_inventory_sources_are_strict(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            with self.assertRaisesRegex(MirageError, "Plan order exactly"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "wrong-order",
                    contract=_contract(),
                    recipes=(recipes[1], recipes[0], recipes[2]),
                    compile_recipe=_FixtureCompiler(),
                )
            unknown = replace(recipes[0].sources[0], name="fixture.not-in-inventory")
            bad_recipe = replace(recipes[0], sources=(unknown, recipes[0].sources[1]))
            with self.assertRaisesRegex(MirageError, "absent from inspection"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    root / "bad-source",
                    contract=_contract(),
                    recipes=(bad_recipe, *recipes[1:]),
                    compile_recipe=_FixtureCompiler(),
                )
            noncanonical = replace(recipes[0].sources[0], shard="./weights.bin")
            records = (noncanonical, *inspection.tensor_records[1:])
            bad_inspection = replace(
                inspection,
                shard_file_bytes={"./weights.bin": 16},
                tensor_records=records,
            )
            bad_recipe = replace(
                recipes[0], sources=(noncanonical, recipes[0].sources[1])
            )
            with self.assertRaisesRegex(MirageError, "source shard is not canonical"):
                compile_resident_package(
                    plan,
                    bad_inspection,
                    source,
                    root / "bad-shard",
                    contract=_contract(),
                    recipes=(bad_recipe, *recipes[1:]),
                    compile_recipe=_FixtureCompiler(),
                )

    def test_durable_source_provenance_is_self_checked_and_contract_bound(
        self,
    ) -> None:
        for target in ("source-set-hash", "descriptor", "recipe-divergence"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                with self.assertRaisesRegex(OSError, "compiler failure"):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(fail_on="third"),
                        checkpoint_recipes=1,
                    )
                journal_path = output / "views.jsonl.partial"
                rows = [
                    json.loads(line) for line in journal_path.read_bytes().splitlines()
                ]
                if target == "source-set-hash":
                    rows[0]["source_set_sha256"] = "0" * 64
                    pattern = "source_set_sha256 differs"
                elif target == "descriptor":
                    rows[0]["sources"][0]["name"] = "fixture.X"
                    _canonical_sources(rows[0]["sources"])
                    rows[0]["source_set_sha256"] = hashlib.sha256(
                        _canonical_bytes(rows[0]["sources"])
                    ).hexdigest()
                    pattern = "source descriptors differ"
                else:
                    rows[1]["sources"][0]["sha256"] = "f" * 64
                    _canonical_sources(rows[1]["sources"])
                    rows[1]["source_set_sha256"] = hashlib.sha256(
                        _canonical_bytes(rows[1]["sources"])
                    ).hexdigest()
                    pattern = "recipe provenance differs"
                journal = b"".join(_canonical_bytes(row) + b"\n" for row in rows)
                journal_path.write_bytes(journal)
                receipt_path = output / "receipt.json"
                receipt = json.loads(receipt_path.read_text())
                receipt["journal_bytes"] = len(journal)
                receipt["journal_sha256"] = hashlib.sha256(journal).hexdigest()
                _write_json(receipt_path, receipt)
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(),
                    )

    def test_published_sources_must_match_build_contract_descriptors(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, source, inspection, recipes, _payloads = _fixture(root)
            output = root / "resident"
            compile_resident_package(
                plan,
                inspection,
                source,
                output,
                contract=_contract(),
                recipes=recipes,
                compile_recipe=_FixtureCompiler(),
                checkpoint_recipes=1,
            )
            index_path = output / "index.json"
            index = json.loads(index_path.read_text())
            index["views"][0]["sources"][0]["name"] = "fixture.X"
            _canonical_sources(index["views"][0]["sources"])
            index["views"][0]["source_set_sha256"] = hashlib.sha256(
                _canonical_bytes(index["views"][0]["sources"])
            ).hexdigest()
            _write_json(index_path, index)
            (source / "weights.bin").unlink()
            calls: list[str] = []
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(calls),
                )
            self.assertEqual(calls, [])

    def test_corrupt_published_data_or_index_is_never_silently_rebuilt(self) -> None:
        for target in ("data", "index"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as raw:
                root = Path(raw)
                plan, source, inspection, recipes, _payloads = _fixture(root)
                output = root / "resident"
                compile_resident_package(
                    plan,
                    inspection,
                    source,
                    output,
                    contract=_contract(),
                    recipes=recipes,
                    compile_recipe=_FixtureCompiler(),
                    checkpoint_recipes=1,
                )
                if target == "data":
                    path = output / "resident.pack"
                    payload = bytearray(path.read_bytes())
                    payload[0] ^= 1
                    path.write_bytes(payload)
                    pattern = "pack SHA-256 differs"
                else:
                    path = output / "index.json"
                    value = json.loads(path.read_text())
                    value["compiler_id"] = "corrupt-compiler"
                    _write_json(path, value)
                    pattern = "different contract"
                calls: list[str] = []
                with self.assertRaisesRegex(MirageError, pattern):
                    compile_resident_package(
                        plan,
                        inspection,
                        source,
                        output,
                        contract=_contract(),
                        recipes=recipes,
                        compile_recipe=_FixtureCompiler(calls),
                    )
                self.assertEqual(calls, [])


class ResidentResealTest(unittest.TestCase):
    """reseal_resident_package: a Plan change without new views re-points the index."""

    def _built(self, root: Path):
        plan, source, inspection, recipes, _payloads = _fixture(root)
        output = root / "resident"
        first = compile_resident_package(
            plan, inspection, source, output, contract=_contract(), recipes=recipes,
            compile_recipe=_FixtureCompiler(),
        )
        (source / "weights.bin").unlink()  # no source reads from here on
        return plan, inspection, recipes, output, first

    @staticmethod
    def _bump_graph(plan_path: Path) -> None:
        plan = json.loads(plan_path.read_bytes())
        plan["identity"]["graph_sha256"] = "f" * 64
        _write_json(plan_path, plan)

    def test_reseal_moves_only_the_plan_pins_and_named_transform_keys(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            pack_before = (output / "resident.pack").read_bytes()
            self._bump_graph(plan)
            new_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            previous = _contract(transform_contract={"layout": "fixture-row-major-v1", "build": "1" * 64})
            current = _contract(transform_contract={"layout": "fixture-row-major-v1", "build": "2" * 64})
            # The recorded index was built by the old contract, not `previous`.
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=current, recipes=recipes,
                                        previous=previous, previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset({"build"}))
            resealed = reseal_resident_package(
                plan, inspection, output, contract=_contract(), recipes=recipes,
                previous=_contract(), previous_plan_sha256=old_plan_sha, transform_keys=frozenset())
            self.assertEqual(resealed["plan_sha256"], new_plan_sha)
            self.assertEqual(resealed["identity"]["graph_sha256"], "f" * 64)
            self.assertNotEqual(resealed["build_contract_sha256"], first["build_contract_sha256"])
            unchanged = {k: v for k, v in resealed.items()
                         if k not in ("plan_sha256", "identity", "build_contract_sha256")}
            self.assertEqual(unchanged, {k: v for k, v in first.items()
                                         if k not in ("plan_sha256", "identity", "build_contract_sha256")})
            self.assertEqual((output / "resident.pack").read_bytes(), pack_before)
            # Idempotent, and compile_resident_package now accepts the package for the new Plan
            # without a source reader.
            again = reseal_resident_package(
                plan, inspection, output, contract=_contract(), recipes=recipes,
                previous=_contract(), previous_plan_sha256=old_plan_sha, transform_keys=frozenset())
            self.assertEqual(again, resealed)
            calls: list[str] = []
            repeated = compile_resident_package(
                plan, inspection, root / "source", output, contract=_contract(), recipes=recipes,
                compile_recipe=_FixtureCompiler(calls))
            self.assertEqual((calls, repeated), ([], resealed))

    def test_reseal_accepts_a_named_transform_key_and_refuses_the_rest(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, _first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            self._bump_graph(plan)
            corrected = _contract(transform_contract={"layout": "fixture-row-major-corrected-v1"})
            # A transform change is not a reseal: the bytes would differ.
            with self.assertRaisesRegex(MirageError, "outside the named transform keys"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())
            with self.assertRaisesRegex(MirageError, "outside the named transform keys"):
                reseal_resident_package(plan, inspection, output, contract=_contract(alignment=16),
                                        recipes=recipes, previous=_contract(),
                                        previous_plan_sha256=old_plan_sha, transform_keys=frozenset({"layout"}))
            # A wrong previous Plan digest fails closed.
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=_contract(), previous_plan_sha256="0" * 64,
                                        transform_keys=frozenset({"layout"}))
            # Naming the key admits it (TP4 names the frozen Build plan digest).
            resealed = reseal_resident_package(
                plan, inspection, output, contract=corrected, recipes=recipes, previous=_contract(),
                previous_plan_sha256=old_plan_sha, transform_keys=frozenset({"layout"}))
            self.assertEqual(resealed["plan_sha256"], hashlib.sha256(plan.read_bytes()).hexdigest())
            # A Plan whose identity moved beyond graph_sha256 fails closed.
            moved = json.loads(plan.read_bytes())
            moved["identity"]["graph_variant"] = "fixture-moe-other"
            _write_json(plan, moved)
            with self.assertRaisesRegex(MirageError, "previous build"):
                reseal_resident_package(plan, inspection, output, contract=corrected, recipes=recipes,
                                        previous=corrected,
                                        previous_plan_sha256=resealed["plan_sha256"],
                                        transform_keys=frozenset())

    def test_reseal_requires_a_complete_package(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            plan, inspection, recipes, output, _first = self._built(root)
            old_plan_sha = hashlib.sha256(plan.read_bytes()).hexdigest()
            self._bump_graph(plan)
            (output / "receipt.json").write_bytes(b"{}")
            with self.assertRaisesRegex(MirageError, "complete build"):
                reseal_resident_package(plan, inspection, output, contract=_contract(), recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())
            (output / "receipt.json").unlink()
            (output / "resident.pack").unlink()
            with self.assertRaisesRegex(MirageError, "existing index and pack"):
                reseal_resident_package(plan, inspection, output, contract=_contract(), recipes=recipes,
                                        previous=_contract(), previous_plan_sha256=old_plan_sha,
                                        transform_keys=frozenset())


if __name__ == "__main__":
    unittest.main()
