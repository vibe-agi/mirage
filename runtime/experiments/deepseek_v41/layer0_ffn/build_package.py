"""Build the bounded official DeepSeek-V4.1 complete layer-0 Model Package."""

from __future__ import annotations

import argparse
from contextlib import closing
import hashlib
import json
import math
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "src"))

from mirage.adapters.deepseek_v41 import DeepseekV41Contract, inspect_deepseek_v41
from mirage.adapters.deepseek_v41_fp4 import DeepseekV41Fp4ExpertBlockCompiler
from mirage.adapters.deepseek_v41_resident import DeepseekV41ResidentCompiler
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import DTypeSummary, ModelInspection, TensorCategorySummary, TensorRecord
from mirage.io_reader import BufferedPreadReader
from mirage.model import ExpertKey
from mirage.model_activation import parse_model_activation_manifest, validate_model_activation
from mirage.model_binding import bind_model_package
from mirage.model_package import (
    MODEL_PLAN_KIND_V1,
    validate_model_plan,
    verify_model_package,
    verify_resident_package,
)
from mirage.ownership import plan_expert_ownership
from mirage.package import load_execution_package_manifest, verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import (ResidentBuildContract, ResidentBuildRecipe,
                                   _write_json_atomic, compile_resident_package)

MODEL = "deepseek-ai/DeepSeek-V4.1-Flash"
REVISION = "dba1be0a40aa45a94ad051997016db3960a90277"
LAYOUT_SHA = "e5ac58cfa405c414404f6109b2cee84fa1ce7a7d65b089d9e450854066128c6b"
TOKENIZER_SHA = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
SHARD = "model-00003-of-00048.safetensors"
SHARD_BYTES = 7_389_759_032
SHARD_SHA = "e1281f85d0ce4a3dfb63d41926fc4a47fa71f36ba20992e3597e702ead49d4c9"
NATIVE_RECEIPT_SHA = "595c13d767ce201d0392739b608f3b824220ddc93e36db52d5e03491cba17ea8"
ORACLE_RECEIPT_SHA = "a5a49b5b29768dac8c2d2755b0e76b707a8f0fde0c16c7a6a234c9ff7cc481fc"
FULL_ORACLE_RECEIPT_SHA = "9aa632db3dc9dde977ba8ddf559f6bdc57161ffa55333f307d95df42e9a50ee1"
CSA2_MHC_RECEIPT_SHA = "d01d36c907833d37de7883550bf0c6926ed0d94132f36298ce7e790aaeef41a2"
OWNER = "head"
BLOCK_BYTES = 18_800_640
EXPERT_BYTES = 384 * BLOCK_BYTES
ROUTER_WORKSPACE = 4_198_912
ROUTED_WORKSPACE = 52_480
SHARED_WORKSPACE = 32_000
ATTENTION_WORKSPACE = 5 * 1024**2
FFN_PREPARE_WORKSPACE = 5 * 1024**2
ENGRAM_WORKSPACE = 128 * 1024
ENGRAM_HASH_WORKSPACE = 1024
ResidentCompiler = DeepseekV41ResidentCompiler


def require(value: bool, reason: str) -> None:
    if not value:
        raise ValueError(reason)


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def read(path: Path, limit: int = 64 * 1024**2) -> bytes:
    with closing(BufferedPreadReader(path)) as reader:
        require(0 < reader.identity.size <= limit, f"metadata extent differs: {path}")
        payload = reader.read_exact(0, reader.identity.size, str(path))
        reader.verify_unchanged()
        return payload


def put(path: Path, value: object) -> None:
    payload = encoded(value)
    if path.exists():
        require(read(path) == payload, f"refusing to replace different metadata: {path}")
    else:
        _write_json_atomic(path, value)


def load_inspection(evidence: Path) -> ModelInspection:
    value = json.loads(read(evidence / "inspection.json"))
    snapshot = json.loads(read(evidence / "snapshot.json"))
    sizes = {item["path"]: item["size"] for item in snapshot["files"]
             if item["path"].endswith(".safetensors")}
    categories = tuple(TensorCategorySummary(
        item["category"], item["tensor_count"], item["storage_bytes"],
        tuple(DTypeSummary(row["dtype"], row["tensor_count"], row["storage_bytes"])
              for row in item["dtypes"]),
    ) for item in value["categories"])
    records = tuple(TensorRecord(
        item["name"], item["shard"], item["offset"], item["storage_bytes"],
        item["dtype"], tuple(item["shape"]), item["category"],
        ExpertKey(item["layer_id"], item["expert_id"])
        if "layer_id" in item else None,
    ) for item in value["tensor_records"])
    expert_bytes = {ExpertKey(item["layer_id"], item["expert_id"]): item["resident_bytes"]
                    for item in value["experts"]}
    inspection = ModelInspection(
        value["schema_version"], value["root"], value["model_id"], value["revision"],
        tuple(value["architectures"]), value["model_type"],
        value["quantization"]["method"], value["quantization"]["scope"],
        value["topology"]["hidden_layers"], value["topology"]["routed_experts"],
        value["topology"]["experts_per_token"], value["indexed_tensors"],
        value["indexed_storage_bytes"], value["observed_storage_bytes"],
        value["layout_sha256"], value["router_content_sha256"], categories,
        expert_bytes, sizes, records, tuple(value["warnings"]),
    )
    require(inspection.model_id == MODEL and inspection.revision == REVISION and
            inspection.layout_sha256 == LAYOUT_SHA and not inspection.warnings and
            sizes.get(SHARD) == SHARD_BYTES, "official inspection/snapshot differs")
    return inspection


def descriptor(identifier: str, dtype: str, shape: tuple[int, ...], *,
               operand: bool = False) -> dict[str, object]:
    width = {"uint8": 1, "fp8_e4m3": 1, "bf16": 2, "fp32": 4,
             "int32": 4, "int64": 8}[dtype]
    return {
        "view_id" if operand else "buffer_id": identifier,
        "dtype": dtype,
        "element_bytes": width,
        "shape": list(shape),
        "element_strides": [math.prod(shape[index + 1:]) for index in range(len(shape))],
        "bytes": math.prod(shape) * width,
    }


def compile_plan(contract: DeepseekV41Contract, inspection: ModelInspection, *,
                 layer_id: int = 0, max_positions: int = 1,
                 full_ratio2: bool = False,
                 reuse_ratio2: bool = False,
                 reindex_ratio1_513: bool = False,
                 bounded_engram24: bool = False,
                 streamed_engram24: bool = False) -> tuple[dict, tuple]:
    require(sum((full_ratio2, reuse_ratio2, reindex_ratio1_513,
                 bounded_engram24, streamed_engram24)) <= 1,
            "attention schedule must be singular")
    require((contract.hidden_size, contract.intermediate_size,
             contract.expert.num_experts, contract.expert.top_k) == (5120, 2304, 384, 6),
            "native layer0 dimensions differ")
    selected = [source for source in contract.source_tensors
                if source.scope == "text" and source.layer_id == layer_id and
                not source.role.startswith("expert.") and source.role != "router.bias_vl" and
                not ((bounded_engram24 or streamed_engram24) and
                     source.role.startswith("engram."))]
    by_role = {source.role: source.tensor for source in selected}
    expected_roles = {
        "attention.sink", "attention.wq_a.weight", "attention.wq_a.scale",
        "attention.q_norm", "attention.wq_b.weight", "attention.wq_b.scale",
        "attention.wkv.weight", "attention.wkv.scale", "attention.kv_norm",
        "attention.wo_a.weight", "attention.wo_a.scale",
        "attention.wo_b.weight", "attention.wo_b.scale", "attn_norm", "ffn_norm",
        "hc.attn.fn", "hc.attn.base", "hc.attn.scale",
        "hc.ffn.fn", "hc.ffn.base", "hc.ffn.scale",
        "router.weight", "router.bias", "shared.w1.weight", "shared.w1.scale",
        "shared.w2.weight", "shared.w2.scale", "shared.w3.weight", "shared.w3.scale",
    }
    if full_ratio2:
        require(layer_id == 2 and max_positions == 2 and
                contract.compress_ratios[layer_id] == 2 and
                layer_id in contract.kv_source_layers and
                layer_id in contract.index_source_layers,
                "bounded full-attention schedule differs")
        expected_roles.update({
            "compressor.norm", "compressor.wkv", "compressor.wgate",
            "indexer.wq_b.weight", "indexer.wq_b.scale",
            "indexer.weights_proj", "indexer.wk", "indexer.k_norm",
        })
    if reuse_ratio2:
        require(layer_id == 3 and max_positions == 2 and
                contract.compress_ratios[layer_id] == 2 and
                layer_id not in contract.kv_source_layers and
                layer_id not in contract.index_source_layers,
                "bounded reuse-attention schedule differs")
    if reindex_ratio1_513:
        require(layer_id == 24 and max_positions == 1 and
                contract.compress_ratios[layer_id] == 1 and
                layer_id not in contract.kv_source_layers and
                layer_id in contract.index_source_layers,
                "bounded Reindex attention schedule differs")
        expected_roles.update({
            "indexer.wq_b.weight", "indexer.wq_b.scale",
            "indexer.weights_proj",
        })
    if bounded_engram24 or streamed_engram24:
        require(layer_id == 1 and max_positions == 1 and
                layer_id in contract.engram_layer_ids and
                contract.engram_head_dim == 256 and contract.engram_n_heads == 8 and
                contract.engram_max_ngram_size == 4,
                "bounded Engram schedule differs")
    require(len(selected) == len(by_role) == len(expected_roles) and
            set(by_role) == expected_roles, "layer0 Resident sources differ")
    dtype = {"BF16": "bf16", "F32": "fp32", "F8_E4M3": "fp8_e4m3", "F8_E8M0": "uint8"}

    views: list[dict[str, object]] = []
    recipes: list[ResidentBuildRecipe] = []

    def add_view(identifier: str, kind: str, shape: tuple[int, ...]) -> str:
        views.append(descriptor(identifier, kind, shape, operand=True))
        return identifier

    def identity(role: str) -> str:
        record = by_role[role]
        identifier = add_view("resident." + record.name, dtype[record.dtype], record.shape)
        recipes.append(ResidentBuildRecipe(identifier, "identity", (identifier,), (record,)))
        return identifier

    def split(role: str, axis: int) -> tuple[str, str]:
        record = by_role[role]
        shape = list(record.shape)
        require(1 <= len(shape) <= 2 and axis < len(shape) and shape[axis] % 2 == 0,
                f"TP2 source shape differs: {record.name}")
        shape[axis] //= 2
        identifiers = tuple(add_view(f"resident.{record.name}.rank{rank}",
                                     dtype[record.dtype], tuple(shape)) for rank in range(2))
        recipes.append(ResidentBuildRecipe(identifiers[0] + ".tp2",
                                            f"split-axis-{axis}", identifiers, (record,)))
        return identifiers

    def wo_a() -> tuple[str, str]:
        weight, scale = by_role["attention.wo_a.weight"], by_role["attention.wo_a.scale"]
        identifiers = tuple(add_view(f"resident.{weight.name}.rank{rank}", "bf16",
                                     (4096, 4096)) for rank in range(2))
        recipes.append(ResidentBuildRecipe(identifiers[0] + ".dequant-tp2",
                                            "wo-a-dequant-bf16-tp2", identifiers,
                                            (weight, scale)))
        return identifiers

    def promote_fp32(role: str) -> str:
        record = by_role[role]
        require(record.dtype == "BF16", f"FP32-promoted source differs: {record.name}")
        identifier = add_view("resident." + record.name, "fp32", record.shape)
        recipes.append(ResidentBuildRecipe(identifier, "bf16-to-fp32",
                                            (identifier,), (record,)))
        return identifier

    attention_views = [
        identity("hc.attn.fn"), identity("hc.attn.scale"), identity("hc.attn.base"),
        identity("attn_norm"), identity("attention.wq_a.weight"),
        identity("attention.wq_a.scale"), identity("attention.q_norm"),
    ]
    wq_b_weight = split("attention.wq_b.weight", 0)
    wq_b_scale = split("attention.wq_b.scale", 0)
    attention_views += [wq_b_weight[0], wq_b_scale[0],
                        wq_b_weight[1], wq_b_scale[1],
                        identity("attention.wkv.weight"), identity("attention.wkv.scale"),
                        identity("attention.kv_norm")]
    sink = split("attention.sink", 0)
    wo_a_views = wo_a()
    wo_b_weight = split("attention.wo_b.weight", 1)
    wo_b_scale = split("attention.wo_b.scale", 1)
    attention_views += [sink[0], sink[1], wo_a_views[0], wo_a_views[1],
                        wo_b_weight[0], wo_b_scale[0],
                        wo_b_weight[1], wo_b_scale[1]]
    if full_ratio2:
        index_wq_b_weight = split("indexer.wq_b.weight", 0)
        index_wq_b_scale = split("indexer.wq_b.scale", 0)
        index_weights = split("indexer.weights_proj", 0)
        attention_views += [
            identity("compressor.norm"), promote_fp32("compressor.wkv"),
            promote_fp32("compressor.wgate"),
            index_wq_b_weight[0], index_wq_b_scale[0],
            index_wq_b_weight[1], index_wq_b_scale[1],
            index_weights[0], index_weights[1], identity("indexer.wk"),
            identity("indexer.k_norm"),
        ]
    if reindex_ratio1_513:
        index_wq_b_weight = split("indexer.wq_b.weight", 0)
        index_wq_b_scale = split("indexer.wq_b.scale", 0)
        index_weights = split("indexer.weights_proj", 0)
        attention_views += [
            index_wq_b_weight[0], index_wq_b_scale[0],
            index_wq_b_weight[1], index_wq_b_scale[1],
            index_weights[0], index_weights[1],
        ]
    if full_ratio2 or reuse_ratio2 or reindex_ratio1_513:
        positions = 513 if reindex_ratio1_513 else 2
        rope = add_view(
            f"resident.layer.{layer_id}.rope.positions0_{positions - 1}",
            "fp32", (positions, 32, 2))
        recipes.append(ResidentBuildRecipe(rope, "literal", (rope,), ()))
        attention_views.append(rope)
    ffn_prepare_views = [identity("hc.ffn.fn"), identity("hc.ffn.scale"),
                         identity("hc.ffn.base"), identity("ffn_norm")]
    router_views = [identity("router.weight"), identity("router.bias")]
    shared_views = [identity(role) for role in
                    ("shared.w1.weight", "shared.w1.scale", "shared.w2.weight",
                     "shared.w2.scale", "shared.w3.weight", "shared.w3.scale")]
    engram_views = []
    engram_hash_views = []
    if bounded_engram24:
        for identifier, kind, shape in (
                ("resident.layer.1.engram.rows.weight", "uint8", (24, 256)),
                ("resident.layer.1.engram.rows.scale", "uint8", (24, 8)),
                ("resident.layer.1.engram.wkv.weight", "fp8_e4m3", (25600, 6144)),
                ("resident.layer.1.engram.wkv.scale", "uint8", (800, 192)),
                ("resident.layer.1.engram.q_weight", "bf16", (4, 5120)),
                ("resident.layer.1.engram.k_weight", "bf16", (4, 5120))):
            engram_views.append(add_view(identifier, kind, shape))
            recipes.append(ResidentBuildRecipe(identifier, "literal", (identifier,), ()))
    elif streamed_engram24:
        for identifier, kind, shape in (
                ("resident.layer.1.engram.wkv.weight", "fp8_e4m3", (25600, 6144)),
                ("resident.layer.1.engram.wkv.scale", "uint8", (800, 192)),
                ("resident.layer.1.engram.q_weight", "bf16", (4, 5120)),
                ("resident.layer.1.engram.k_weight", "bf16", (4, 5120))):
            engram_views.append(add_view(identifier, kind, shape))
            recipes.append(ResidentBuildRecipe(identifier, "literal", (identifier,), ()))
        for identifier, kind, shape in (
                ("resident.engram.token_map", "int32", (129280,)),
                ("resident.engram.primes", "int64", (2, 3, 8)),
                ("resident.engram.offsets", "int64", (2, 24)),
                ("resident.engram.multipliers", "int64", (2, 4))):
            engram_hash_views.append(add_view(identifier, kind, shape))
            recipes.append(ResidentBuildRecipe(identifier, "literal", (identifier,), ()))
    expected_view_count = (46 if full_ratio2 else 35 if reuse_ratio2 else
                           41 if reindex_ratio1_513 else
                           42 if streamed_engram24 else
                           40 if bounded_engram24 else 34)
    expected_attention_views = (34 if full_ratio2 else 23 if reuse_ratio2 else
                                29 if reindex_ratio1_513 else 22)
    require(len(views) == expected_view_count and
            len(attention_views) == expected_attention_views,
            "final Resident view closure differs")

    def buffer(identifier: str, kind: str, shape: tuple[int, ...], storage: str,
               live_from: int, live_through: int) -> dict[str, object]:
        result = descriptor(identifier, kind, shape)
        result.update(storage=storage, alignment=256, live_from=live_from,
                      live_through=live_through,
                      initialization={"input": "caller", "session-state": "zero",
                                      "scratch": "undefined",
                                      "output": "undefined"}[storage])
        return result

    buffers = [
        buffer("input.hidden", "bf16", (1, 4, 5120), "input", 0, 0),
        buffer("input.pre_mix", "fp32", (1, 4), "input", 0, 0),
        buffer("state.window_kv", "bf16", (128, 512), "session-state", 0, 0),
        buffer("activation.attention_hidden", "bf16", (1, 4, 5120), "scratch", 0, 5),
        buffer("activation.attention_pre", "fp32", (1, 4), "scratch", 0, 1),
        buffer("activation.ffn_input", "bf16", (1, 5120), "scratch", 1, 4),
        buffer("output.pre_mix", "fp32", (1, 4), "output", 1, 6),
        buffer("activation.ffn_post", "fp32", (1, 4), "scratch", 1, 5),
        buffer("activation.ffn_comb", "fp32", (1, 4, 4), "scratch", 1, 5),
        buffer("output.route_ids", "int32", (1, 6), "output", 2, 6),
        buffer("activation.route_weights", "fp32", (1, 6), "scratch", 2, 3),
        buffer("activation.routed", "fp32", (1, 5120), "scratch", 3, 5),
        buffer("activation.shared", "bf16", (1, 5120), "scratch", 4, 5),
        buffer("output.hidden", "bf16", (1, 4, 5120), "output", 5, 6),
    ]
    if full_ratio2:
        buffers[3:3] = [
            buffer("state.compressed_kv", "bf16", (64, 512), "session-state", 0, 0),
            buffer("state.index_k", "bf16", (64, 128), "session-state", 0, 0),
            buffer("state.compressor_kv", "fp32", (2, 512), "session-state", 0, 0),
            buffer("state.compressor_score", "fp32", (2, 512), "session-state", 0, 0),
            buffer("state.index_topk", "int32", (1, 1), "session-state", 0, 0),
        ]
    elif reuse_ratio2:
        buffers[3:3] = [
            buffer("state.compressed_kv", "bf16", (64, 512),
                   "session-state", 0, 0),
            buffer("state.index_topk", "int32", (1, 1),
                   "session-state", 0, 0),
        ]
    elif reindex_ratio1_513:
        buffers[3:3] = [
            buffer("state.compressed_kv", "bf16", (513, 512),
                   "session-state", 0, 0),
            buffer("state.index_topk", "int32", (1, 512),
                   "session-state", 0, 0),
            buffer("state.index_k", "bf16", (513, 128),
                   "session-state", 0, 0),
            buffer("state.candidates", "uint8", (1, 513),
                   "session-state", 0, 0),
        ]
    prefix = f"layer.{layer_id}"
    attention_kernel = ("deepseek_v41.attention.full_ratio2.tp2_h16x2.v1"
                        if full_ratio2 else
                        "deepseek_v41.attention.reuse_ratio2.tp2_h16x2.v1"
                        if reuse_ratio2 else
                        "deepseek_v41.attention.reindex_ratio1_513_position512.tp2_h16x2.v1"
                        if reindex_ratio1_513 else
                        "deepseek_v41.attention.window.tp2_h16x2.v1")
    attention_state = (["state.window_kv", "state.compressed_kv", "state.index_k",
                        "state.compressor_kv", "state.compressor_score",
                        "state.index_topk"] if full_ratio2 else
                       ["state.window_kv", "state.compressed_kv",
                        "state.index_topk"] if reuse_ratio2 else
                       ["state.window_kv", "state.compressed_kv",
                        "state.index_topk", "state.index_k",
                        "state.candidates"] if reindex_ratio1_513 else
                       ["state.window_kv"])
    nodes = [
        {"node_id": prefix + ".attention", "node_kind": "resident",
         "operation_id": prefix + ".attention",
         "kernel_id": attention_kernel,
         "kernel_plugin_abi": 1, "dependencies": [],
         "inputs": ["input.hidden", "input.pre_mix"],
         "outputs": ["activation.attention_hidden", "activation.attention_pre"],
         "mutable_state": attention_state, "resident_views": attention_views,
         "workspace_bytes": ATTENTION_WORKSPACE, "workspace_alignment": 256},
        {"node_id": prefix + ".ffn_prepare", "node_kind": "resident",
         "operation_id": prefix + ".ffn_prepare", "kernel_id": "deepseek_v41.ffn_prepare.v1",
         "kernel_plugin_abi": 1, "dependencies": [prefix + ".attention"],
         "inputs": ["activation.attention_hidden", "activation.attention_pre"],
         "outputs": ["activation.ffn_input", "output.pre_mix",
                     "activation.ffn_post", "activation.ffn_comb"],
         "mutable_state": [], "resident_views": ffn_prepare_views,
         "workspace_bytes": FFN_PREPARE_WORKSPACE, "workspace_alignment": 256},
        {"node_id": prefix + ".router", "node_kind": "router",
         "operation_id": prefix + ".router", "kernel_id": "deepseek_v41.router_sqrtsoftplus_top6.v1",
         "kernel_plugin_abi": 1, "dependencies": [prefix + ".ffn_prepare"],
         "inputs": ["activation.ffn_input"],
         "outputs": ["output.route_ids", "activation.route_weights"], "mutable_state": [],
         "resident_views": router_views,
         "workspace_bytes": ROUTER_WORKSPACE, "workspace_alignment": 256},
        {"node_id": prefix + ".experts", "node_kind": "routed-expert",
         "operation_id": prefix + ".experts", "kernel_id": "deepseek_v41.fp4_routed_expert.v1",
         "kernel_plugin_abi": 1, "dependencies": [prefix + ".router"],
         "inputs": ["activation.ffn_input", "output.route_ids", "activation.route_weights"],
         "outputs": ["activation.routed"], "mutable_state": [], "resident_views": [],
         "workspace_bytes": ROUTED_WORKSPACE, "workspace_alignment": 256},
        {"node_id": prefix + ".shared", "node_kind": "resident",
         "operation_id": prefix + ".shared", "kernel_id": "deepseek_v41.fp8_shared_expert.v1",
         "kernel_plugin_abi": 1, "dependencies": [prefix + ".ffn_prepare"],
         "inputs": ["activation.ffn_input"], "outputs": ["activation.shared"],
         "mutable_state": [], "resident_views": shared_views,
         "workspace_bytes": SHARED_WORKSPACE, "workspace_alignment": 256},
        {"node_id": prefix + ".ffn_finish", "node_kind": "resident",
         "operation_id": prefix + ".ffn_finish", "kernel_id": "deepseek_v41.ffn_finish.v1",
         "kernel_plugin_abi": 1, "dependencies": [prefix + ".experts", prefix + ".shared"],
         "inputs": ["activation.attention_hidden", "activation.routed",
                    "activation.shared", "activation.ffn_post", "activation.ffn_comb"],
         "outputs": ["output.hidden"],
         "mutable_state": [], "resident_views": [], "workspace_bytes": 0,
         "workspace_alignment": 256},
    ]
    if bounded_engram24 or streamed_engram24:
        buffers.insert(2, buffer("activation.engram_hidden", "bf16",
                                 (1, 4, 5120), "scratch", 0, 1))
        nodes[0]["dependencies"] = [prefix + ".engram"]
        nodes[0]["inputs"][0] = "activation.engram_hidden"
        engram_node = {
            "node_id": prefix + ".engram", "node_kind": "resident",
            "operation_id": prefix + ".engram",
            "kernel_id": ("deepseek_v41.engram_streamed.v1"
                          if streamed_engram24 else
                          "deepseek_v41.engram_bounded24.v1"),
            "kernel_plugin_abi": 1, "dependencies": [],
            "inputs": (["input.hidden", "activation.engram.hashes.1"]
                       if streamed_engram24 else ["input.hidden"]),
            "outputs": ["activation.engram_hidden"],
            "mutable_state": [], "resident_views": engram_views,
            "workspace_bytes": ENGRAM_WORKSPACE, "workspace_alignment": 256,
        }
        nodes.insert(0, engram_node)
        if streamed_engram24:
            buffers[2:2] = [
                buffer("input.token_id", "int64", (1,), "input", 0, 0),
                buffer("state.engram.token_cache", "int64", (max_positions,),
                       "session-state", 0, 0),
                buffer("activation.engram.hashes.1", "int64", (1, 24),
                       "scratch", 0, 1),
            ]
            engram_node["dependencies"] = ["engram.hash"]
            nodes.insert(0, {
                "node_id": "engram.hash", "node_kind": "resident",
                "operation_id": "engram.hash",
                "kernel_id": "deepseek_v41.ngram_hash.v1",
                "kernel_plugin_abi": 1, "dependencies": [],
                "inputs": ["input.token_id"],
                "outputs": ["activation.engram.hashes.1"],
                "mutable_state": ["state.engram.token_cache"],
                "resident_views": engram_hash_views,
                "workspace_bytes": ENGRAM_HASH_WORKSPACE,
                "workspace_alignment": 256,
            })
        producers = {}
        uses = {item["buffer_id"]: [] for item in buffers}
        for ordinal, item in enumerate(nodes):
            for output in item["outputs"]:
                producers[output] = ordinal
            for value in item["inputs"] + item["mutable_state"]:
                uses[value].append(ordinal)
        for output in ("output.hidden", "output.pre_mix", "output.route_ids"):
            uses[output].append(len(nodes))
        for item in buffers:
            identifier = item["buffer_id"]
            item["live_from"] = (0 if item["storage"] in {"input", "session-state"}
                                 else producers[identifier])
            item["live_through"] = max(uses[identifier] + [item["live_from"]])
    domains = [{"domain_id": prefix + ".routed", "layer_id": layer_id,
                "router_node_id": prefix + ".router", "expert_node_id": prefix + ".experts",
                "route_ids_buffer": "output.route_ids", "route_weights_buffer": "activation.route_weights",
                "expert_id_start": 0, "expert_count": 384, "top_k": 6,
                "expert_kernel_id": "deepseek_v41.fp4_routed_expert.v1",
                "expert_kernel_plugin_abi": 1,
                "quantization_id": "fp4-e2m1-ue8m0-group32-v1"}]
    graph = {"buffers": buffers, "resident_operands": views, "nodes": nodes,
             "routed_domains": domains, "provider_contract": {"tp_world_size": 2}}
    plan = {
        "schema_version": 1, "plan_kind": MODEL_PLAN_KIND_V1,
        "identity": {"model_id": MODEL, "revision": REVISION,
                     "source_layout_sha256": inspection.layout_sha256,
                     "graph_sha256": digest(json.dumps(graph, sort_keys=True,
                                                        separators=(",", ":")).encode()),
                     "graph_variant": ("deepseek-v41-layer2-full-ratio2-exact"
                                       if full_ratio2 else
                                       "deepseek-v41-layer3-reuse-ratio2-exact"
                                       if reuse_ratio2 else
                                       "deepseek-v41-layer24-reindex-ratio1-513-position512-exact"
                                       if reindex_ratio1_513 else
                                       "deepseek-v41-layer1-window-engram-streamed-exact"
                                       if streamed_engram24 else
                                       "deepseek-v41-layer1-window-engram-bounded24-exact"
                                       if bounded_engram24 else
                                       "deepseek-v41-layer0-full-exact"),
                     "target_sm": "sm_121", "kernel_plugin_abi": 1,
                     "checkpoint_storage_dtype": "fp8-fp4-mixed",
                     "compute_dtype": "bf16", "accumulation_dtype": "fp32",
                     "router_scoring_dtype": "fp32", "tokenizer_sha256": TOKENIZER_SHA},
        "limits": {"max_sessions": 1, "max_positions": max_positions,
                   "vocab_size": contract.vocab_size},
        "buffers": buffers, "resident_operands": views, "nodes": nodes,
        "routed_domains": domains,
        "outputs": {"final_hidden_buffer": "output.hidden",
                    "logits_buffer": "output.pre_mix",
                    "greedy_token_buffer": "output.route_ids"},
    }
    validation = validate_model_plan(plan)
    require((validation.node_count, validation.routed_domain_count,
             validation.resident_operand_count) ==
            (8 if streamed_engram24 else 7 if bounded_engram24 else 6,
             1, expected_view_count),
            "bounded Plan closure differs")
    return plan, tuple(recipes)


def hash_shard(path: Path) -> str:
    with closing(BufferedPreadReader(path)) as reader:
        require(reader.identity.size == SHARD_BYTES, "official layer0 shard size differs")
        value = hashlib.sha256()
        for offset in range(0, SHARD_BYTES, 16 * 1024**2):
            length = min(16 * 1024**2, SHARD_BYTES - offset)
            value.update(reader.read_exact(offset, length, SHARD))
        reader.verify_unchanged()
        return value.hexdigest()


def run(args):
    evidence = args.evidence.resolve()
    source = args.source.resolve()
    stage = args.output.resolve()
    require(stage.parent.is_dir() and ".." not in stage.parts and
            all(not item.is_symlink() for item in (stage, *stage.parents)),
            "stage must be an explicit ordinary directory")
    inspection = load_inspection(evidence)
    config = json.loads(read(evidence / "bounded-inputs/reference/config.json"))
    require(digest(read(evidence / "bounded-inputs/reference/tokenizer.json")) == TOKENIZER_SHA,
            "official tokenizer differs")
    require(digest(read(evidence / "native-layer0-ffn/receipt.json")) == NATIVE_RECEIPT_SHA and
            digest(read(evidence / "native-layer0-ffn/oracle/receipt.json")) == ORACLE_RECEIPT_SHA,
            "native/oracle evidence differs")
    require(digest(read(evidence / "native-layer0-full/oracle/receipt.json")) ==
            FULL_ORACLE_RECEIPT_SHA and
            digest(read(evidence / "native-csa2-mhc/receipt.json")) ==
            CSA2_MHC_RECEIPT_SHA,
            "full-layer oracle/kernel evidence differs")
    contract = inspect_deepseek_v41(config, inspection)
    plan, recipes = compile_plan(contract, inspection)
    package = stage / "model"
    package.mkdir(parents=True, exist_ok=True)
    put(package / "plan.json", plan)
    control = {"schema_version": 1, "model_id": MODEL, "revision": REVISION,
               "source_layout_sha256": LAYOUT_SHA, "source_shard": SHARD,
               "source_shard_bytes": SHARD_BYTES, "source_shard_sha256": SHARD_SHA,
               "native_receipt_sha256": NATIVE_RECEIPT_SHA,
               "oracle_receipt_sha256": ORACLE_RECEIPT_SHA,
               "full_oracle_receipt_sha256": FULL_ORACLE_RECEIPT_SHA,
               "csa2_mhc_receipt_sha256": CSA2_MHC_RECEIPT_SHA,
               "plan_sha256": digest(encoded(plan)), "expert_blocks": 384,
               "expert_pack_bytes": EXPERT_BYTES}
    if args.phase == "prepare":
        require(hash_shard(source / SHARD) == SHARD_SHA, "official layer0 shard SHA-256 differs")
        put(stage / "control.json", control)
        return control
    require((stage / "control.json").exists() and
            json.loads(read(stage / "control.json")) == control,
            "prepare admission is missing or differs")
    require((source / SHARD).is_file() and (source / SHARD).stat().st_size == SHARD_BYTES,
            "prepared layer0 source shard is unavailable")
    if args.phase == "resident":
        result = compile_resident_package(
            package / "plan.json", inspection, source, package / "resident",
            contract=ResidentBuildContract(
                compiler_id="mirage.deepseek_v41.layer0_full_resident.v1",
                config_sha256=contract.config_canonical_sha256,
                transform_contract={"source_layout_sha256": LAYOUT_SHA,
                                    "transform": "tp2-and-wo-a-dequant-v1",
                                    "native_receipt_sha256": NATIVE_RECEIPT_SHA,
                                    "full_oracle_receipt_sha256": FULL_ORACLE_RECEIPT_SHA,
                                    "csa2_mhc_receipt_sha256": CSA2_MHC_RECEIPT_SHA}),
            recipes=recipes,
            compile_recipe=ResidentCompiler({item.recipe_id: item for item in recipes}),
            checkpoint_recipes=2,
        )
        require(len(result["views"]) == 34, "Resident view closure differs")
        return {"phase": "resident", "views": 34, "pack_bytes": result["pack_bytes"]}
    if args.phase == "experts":
        physical = build_physical_manifest(
            inspection, plan_expert_ownership(inspection, (OWNER,)))
        build = ExecutionBuildContract(
            compiler_id="mirage.deepseek_v41.fp4_direct.v1",
            package_kind="mirage-expert-execution-package", scope="layer0-routed-experts",
            config_sha256=contract.config_canonical_sha256, target_sm="sm_121",
            kernel_id="deepseek_v41.fp4_routed_expert.v1", kernel_plugin_abi=1,
            quantization_id="fp4-e2m1-ue8m0-group32-v1",
            quantization={"method": "fp4", "weight": "e2m1-packed",
                          "scale": "e8m0", "group_size": 32,
                          "online_repack": False},
            workspace={"bytes_per_token": ROUTED_WORKSPACE, "max_tokens": 1,
                       "layout_id": "deepseek-v41-layer0-tp2-sequential-v1",
                       "native_receipt_sha256": NATIVE_RECEIPT_SHA},
            alignment=4096,
        )
        result = compile_execution_package(
            physical, source, package / "experts", owner=OWNER,
            experts=tuple(ExpertKey(0, expert) for expert in range(384)),
            contract=build, compile_block=DeepseekV41Fp4ExpertBlockCompiler(contract.expert),
            checkpoint_blocks=16,
        )
        require(len(result.blocks) == 384 and result.pack_bytes == EXPERT_BYTES,
                "layer0 Expert Package closure differs")
        return {"phase": "experts", "blocks": 384, "pack_bytes": result.pack_bytes}

    resident = verify_resident_package(package / "resident")
    experts = verify_execution_package(package / "experts")
    expert_manifest = load_execution_package_manifest(package / "experts")
    require(resident.verified_views == 34 and experts.verified_blocks == 384 and
            experts.pack_bytes == EXPERT_BYTES, "bounded child Package differs")
    index = {
        "schema_version": 1, "package_kind": "mirage-model-execution-package",
        "compiler_id": "mirage.deepseek_v41.layer0_full.v1", "identity": plan["identity"],
        "plan": {"relative_path": "plan.json",
                 "index_sha256": digest(read(package / "plan.json"))},
        "resident": {"relative_path": "resident/index.json",
                     "index_sha256": digest(read(package / "resident/index.json"))},
        "experts": [{"owner": OWNER, "relative_path": "experts/index.json",
                     "index_sha256": digest(read(package / "experts/index.json"))}],
        "totals": {"resident_pack_bytes": resident.pack_bytes,
                   "expert_pack_bytes": experts.pack_bytes, "expert_blocks": 384,
                   "expert_packages": 1},
    }
    put(package / "model.index.json", index)
    verified = verify_model_package(package)
    if not (stage / "binding.json").exists():
        bind_model_package(package, stage / "binding.json",
                           expected_model_index_sha256=verified.model_index_sha256)
    activation = {
        "schema_version": 1, "runtime_abi": "mirage-model-runtime-v1",
        "target": plan["identity"], "model_package_dir": "model",
        "binding_receipt": "binding.json",
        "model_index_sha256": verified.model_index_sha256,
        "limits": {"sessions": 1, "positions": 1,
                   "cuda_uma_ceiling_bytes": 96 * 1024**3},
        "expert_pools": [{"pool_id": "layer0", "kernel_id": expert_manifest.kernel_id,
                          "quantization_id": expert_manifest.quantization_id,
                          "slots": 8, "demand_slots": 1, "prewarm_blocks": 0}],
        "io": {"mode": "direct-pread", "queue_depth": 8,
               "register_files": False, "register_buffers": "disabled"},
        "integrity": {"activation": "verified-model-binding", "fault": "retained-fd"},
    }
    admitted = validate_model_activation(
        parse_model_activation_manifest(activation, base=stage.resolve()))
    put(stage / "activation.json", activation)
    result = {"verification": verified.to_dict(), "activation": admitted.to_dict(),
              "model_executed": False, "numeric_comparison_passed": False}
    put(stage / "publication.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "resident", "experts", "publish"),
                        required=True)
    print(json.dumps(run(parser.parse_args()), sort_keys=True))


if __name__ == "__main__":
    main()
