from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import struct
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from frozen_metadata import read_frozen

from mirage.adapters.deepseek_v41 import inspect_deepseek_v41
from mirage.adapters.deepseek_v41_fp4 import (
    DeepseekV41Fp4ExpertBlockCompiler,
    inspect_deepseek_v41_fp4_experts,
)
from mirage.adapters.deepseek_v41_resident import DeepseekV41ResidentCompiler
from mirage.errors import MirageError
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import (
    DTypeSummary,
    ModelInspection,
    TensorCategorySummary,
    TensorRecord,
    inspect_model,
)
from mirage.model import ExpertKey
from mirage.model_package import validate_model_plan
from mirage.ownership import plan_expert_ownership
from mirage.package import SourceTensorIdentity, verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.resident_build import ResidentBuildRecipe
from mirage.source_reader import SourceTensorPayload


def fixture(root: Path):
    root.mkdir()
    config = {
        "architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
        "dtype": "bfloat16",
        "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                "weight_block_size": [32, 32], "scale_fmt": "ue8m0",
                                "expert_dtype": "fp4"},
        "text_config": {"model_type": "deepseek_v41_text", "hidden_size": 64,
                        "moe_intermediate_size": 32, "num_hidden_layers": 1,
                        "n_routed_experts": 2, "n_shared_experts": 1,
                        "num_experts_per_tok": 2, "hidden_act": "silu",
                        "swiglu_limit": 10.0, "scoring_func": "sqrtsoftplus",
                        "topk_method": "noaux_tc", "norm_topk_prob": True},
    }
    tensors = {}
    value = 1
    for expert in range(2):
        prefix = f"layers.0.ffn.experts.{expert}"
        for projection, rows, columns in (("w1", 32, 64), ("w2", 64, 32), ("w3", 32, 64)):
            for kind, dtype, shape in (("weight", "I8", (rows, columns // 2)),
                                       ("scale", "F8_E8M0", (rows, columns // 32))):
                size = math.prod(shape)
                tensors[f"{prefix}.{projection}.{kind}"] = (dtype, shape, bytes([value]) * size)
                value += 1
    header, data = {}, bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(data), len(data) + len(payload)]}
        data.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard = "model.safetensors"
    (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(data)}, "weight_map": {name: shard for name in tensors},
    }))
    inspection = inspect_model(root, hash_router=False)
    contract = inspect_deepseek_v41_fp4_experts(config, inspection)
    manifest = build_physical_manifest(
        inspection, plan_expert_ownership(inspection, ("node0",)))
    return config, inspection, contract, manifest, tensors


class DeepseekV41Fp4Test(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        self.config, self.inspection, self.contract, self.manifest, self.tensors = fixture(self.source)

    def test_wo_a_transform_derives_shape_from_tensor_metadata(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("torch is required for the offline Resident transform")
        weight_payload = bytes(64 * 32)
        scale_payload = bytes([127]) * 2
        weight = TensorRecord("wo_a.weight", "model.safetensors", 0,
                              len(weight_payload), "F8_E4M3", (64, 32),
                              "other", None)
        scale = TensorRecord("wo_a.scale", "model.safetensors", len(weight_payload),
                             len(scale_payload), "F8_E8M0", (2, 1),
                             "other", None)
        recipe = ResidentBuildRecipe(
            "wo_a.tp2", "wo-a-dequant-bf16-tp2",
            ("wo_a.rank0", "wo_a.rank1"), (weight, scale))

        def payload(record, raw):
            return SourceTensorPayload(raw, SourceTensorIdentity(
                record.name, record.shard, record.offset, len(raw),
                hashlib.sha256(raw).hexdigest()))

        result = DeepseekV41ResidentCompiler({recipe.recipe_id: recipe})(
            recipe, (payload(weight, weight_payload), payload(scale, scale_payload)))
        self.assertEqual([len(item.payload) for item in result], [64 * 16 * 2] * 2)

    def test_admits_complete_family_expert_grid_and_rejects_drift(self):
        self.assertEqual((self.contract.hidden_size, self.contract.intermediate_size,
                          self.contract.num_hidden_layers, self.contract.num_experts,
                          self.contract.top_k, len(self.contract.source_tensors)),
                         (64, 32, 1, 2, 2, 12))
        bad = replace(self.inspection, tensor_records=self.inspection.tensor_records[:-1])
        with self.assertRaises(MirageError):
            inspect_deepseek_v41_fp4_experts(self.config, bad)
        changed = json.loads(json.dumps(self.config))
        changed["quantization_config"]["expert_dtype"] = "fp8"
        with self.assertRaises(MirageError):
            inspect_deepseek_v41_fp4_experts(changed, self.inspection)

    def test_generic_build_copies_direct_cuda_operands_without_repack(self):
        build_contract = ExecutionBuildContract(
            compiler_id="deepseek-v41-fp4-direct-v1", package_kind="fixture",
            scope="experts", config_sha256=self.contract.config_canonical_sha256,
            target_sm="sm_121", kernel_id="deepseek_v41.fp4_expert.v1",
            kernel_plugin_abi=1, quantization_id="fp4-e2m1-ue8m0-group32-v1",
            quantization={"weight": "FP4_E2M1", "scale": "F8_E8M0", "group": 32},
            workspace={"bytes_per_token": 0, "max_tokens": 1},
        )
        output = self.root / "package"
        manifest = compile_execution_package(
            self.manifest, self.source, output, owner="node0", experts=(ExpertKey(0, 0),),
            contract=build_contract,
            compile_block=DeepseekV41Fp4ExpertBlockCompiler(self.contract), checkpoint_blocks=1,
        )
        block = manifest.blocks[0]
        expected_names = [f"layers.0.ffn.experts.0.w{p}.{k}"
                          for p in (1, 2, 3) for k in ("weight", "scale")]
        expected = b"".join(self.tensors[name][2] for name in expected_names)
        self.assertEqual((output / "experts.pack").read_bytes()[:len(expected)], expected)
        self.assertEqual(block.useful_bytes, 3264)
        self.assertEqual(
            [(view.role, view.block_offset, view.length, view.dtype, view.shape)
             for view in block.tensors],
            [("w1_weight_fp4", 0, 1024, "NVFP4_PACKED", (32, 64)),
             ("w1_scale_e8m0", 1024, 64, "U8", (32, 2)),
             ("w2_weight_fp4", 1088, 1024, "NVFP4_PACKED", (64, 32)),
             ("w2_scale_e8m0", 2112, 64, "U8", (64, 1)),
             ("w3_weight_fp4", 2176, 1024, "NVFP4_PACKED", (32, 64)),
             ("w3_scale_e8m0", 3200, 64, "U8", (32, 2))],
        )
        self.assertEqual(verify_execution_package(output).verified_tensor_views, 6)
        self.assertEqual(block.sha256, hashlib.sha256(expected + bytes(832)).hexdigest())

    def test_finalizer_rejects_changed_block_descriptor(self):
        compiler = DeepseekV41Fp4ExpertBlockCompiler(self.contract)
        block = self.manifest.experts[0]
        changed = replace(block, tensors=(replace(block.tensors[0], offset=block.tensors[0].offset + 1),)
                          + block.tensors[1:])
        from mirage.source_reader import SourceTensorReader
        with SourceTensorReader.for_expert_blocks(self.source, self.manifest,
                                                  self.manifest.experts) as reader:
            with self.assertRaises(MirageError):
                compiler(changed, reader)


def official_inspection(value: dict) -> ModelInspection:
    categories = tuple(TensorCategorySummary(
        item["category"], item["tensor_count"], item["storage_bytes"],
        tuple(DTypeSummary(dtype["dtype"], dtype["tensor_count"], dtype["storage_bytes"])
              for dtype in item["dtypes"]),
    ) for item in value["categories"])
    tensors = tuple(TensorRecord(
        item["name"], item["shard"], item["offset"], item["storage_bytes"],
        item["dtype"], tuple(item["shape"]), item["category"],
        (ExpertKey(item["layer_id"], item["expert_id"])
         if "layer_id" in item else None),
    ) for item in value["tensor_records"])
    expert_bytes = {
        ExpertKey(item["layer_id"], item["expert_id"]): item["resident_bytes"]
        for item in value["experts"]
    }
    return ModelInspection(
        value["schema_version"], value["root"], value["model_id"], value["revision"],
        tuple(value["architectures"]), value["model_type"], value["quantization"]["method"],
        value["quantization"]["scope"], value["topology"]["hidden_layers"],
        value["topology"]["routed_experts"], value["topology"]["experts_per_token"],
        value["indexed_tensors"], value["indexed_storage_bytes"],
        value["observed_storage_bytes"], value["layout_sha256"],
        value["router_content_sha256"], categories, expert_bytes,
        {"aggregate": value["shards"]["file_bytes"]}, tensors, tuple(value["warnings"]),
    )


class DeepseekV41OfficialContractTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        evidence = "deepseek-v41-flash-admission-20260919"
        cls.config = json.loads(
            read_frozen(f"{evidence}/bounded-inputs/reference/config.json")
        )
        cls.inspection = official_inspection(
            json.loads(read_frozen(f"{evidence}/inspection.json"))
        )

    def test_complete_official_inventory_is_consumed_once(self):
        contract = inspect_deepseek_v41(self.config, self.inspection)
        scopes = {scope: sum(source.scope == scope for source in contract.source_tensors)
                  for scope in ("text", "vision", "dspark")}
        self.assertEqual(len(contract.source_tensors), 96085)
        self.assertEqual(scopes, {"text": 93418, "vision": 266, "dspark": 2401})
        self.assertEqual((contract.num_hidden_layers, contract.expert.num_experts,
                          contract.expert.top_k, contract.engram_layer_ids),
                         (40, 384, 6, (1, 14)))

    def test_bounded_full_layer0_plan_closes_native_contract(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer0_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(contract, self.inspection)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (6, 1, 34, 28))
        self.assertEqual([node["kernel_id"] for node in plan["nodes"]], [
            "deepseek_v41.attention.window.tp2_h16x2.v1",
            "deepseek_v41.ffn_prepare.v1",
            "deepseek_v41.router_sqrtsoftplus_top6.v1",
            "deepseek_v41.fp4_routed_expert.v1",
            "deepseek_v41.fp8_shared_expert.v1",
            "deepseek_v41.ffn_finish.v1",
        ])

    def test_bounded_layer1_plan_places_engram_before_window_attention(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer1_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(
            contract, self.inspection, layer_id=1, max_positions=1,
            bounded_engram24=True)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (7, 1, 40, 34))
        self.assertEqual(plan["nodes"][0]["kernel_id"],
                         "deepseek_v41.engram_bounded24.v1")
        self.assertEqual(plan["nodes"][1]["dependencies"], ["layer.1.engram"])
        self.assertEqual(plan["nodes"][1]["inputs"][0],
                         "activation.engram_hidden")

    def test_streamed_layer1_plan_hashes_token_before_engram_row_demand(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer1_streamed", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(
            contract, self.inspection, layer_id=1, max_positions=1,
            streamed_engram24=True)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (8, 1, 42, 36))
        self.assertEqual([node["kernel_id"] for node in plan["nodes"][:3]], [
            "deepseek_v41.ngram_hash.v1",
            "deepseek_v41.engram_streamed.v1",
            "deepseek_v41.attention.window.tp2_h16x2.v1",
        ])
        self.assertEqual(plan["nodes"][1]["inputs"], [
            "input.hidden", "activation.engram.hashes.1",
        ])
        view_ids = {item["view_id"] for item in plan["resident_operands"]}
        self.assertIn("resident.engram.token_map", view_ids)
        self.assertFalse(any("engram.embed" in item for item in view_ids))

    def test_bounded_layer2_plan_adds_only_full_attention_state(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer2_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(
            contract, self.inspection, layer_id=2, max_positions=2, full_ratio2=True)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (6, 1, 46, 37))
        self.assertEqual(plan["limits"]["max_positions"], 2)
        self.assertEqual(plan["nodes"][0]["kernel_id"],
                         "deepseek_v41.attention.full_ratio2.tp2_h16x2.v1")
        self.assertEqual(plan["nodes"][0]["mutable_state"], [
            "state.window_kv", "state.compressed_kv", "state.index_k",
            "state.compressor_kv", "state.compressor_score", "state.index_topk",
        ])

    def test_bounded_layer3_plan_reuses_only_shared_attention_state(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer3_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(
            contract, self.inspection, layer_id=3, max_positions=2,
            reuse_ratio2=True)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (6, 1, 35, 29))
        self.assertEqual(plan["nodes"][0]["kernel_id"],
                         "deepseek_v41.attention.reuse_ratio2.tp2_h16x2.v1")
        self.assertEqual(plan["nodes"][0]["mutable_state"], [
            "state.window_kv", "state.compressed_kv", "state.index_topk",
        ])

    def test_bounded_layer24_plan_closes_reindex_513_contract(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer0_ffn/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer24_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_plan(
            contract, self.inspection, layer_id=24, max_positions=1,
            reindex_ratio1_513=True)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (6, 1, 41, 32))
        self.assertEqual(plan["nodes"][0]["kernel_id"],
                         "deepseek_v41.attention.reindex_ratio1_513_position512.tp2_h16x2.v1")
        self.assertEqual(plan["nodes"][0]["mutable_state"], [
            "state.window_kv", "state.compressed_kv", "state.index_topk",
            "state.index_k", "state.candidates",
        ])
        buffers = {item["buffer_id"]: item for item in plan["buffers"]}
        self.assertEqual(buffers["state.compressed_kv"]["shape"], [513, 512])
        self.assertEqual(buffers["state.index_k"]["shape"], [513, 128])
        self.assertEqual(buffers["state.candidates"]["shape"], [1, 513])

    def test_bounded_layer23_chain_shares_producer_state_without_injection(self):
        script = (Path(__file__).parents[1] /
                  "runtime/experiments/deepseek_v41/layer23_chain/build_package.py")
        spec = importlib.util.spec_from_file_location("deepseek_v41_layer23_build", script)
        self.assertIsNotNone(spec)
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        contract = inspect_deepseek_v41(self.config, self.inspection)
        plan, recipes = module.compile_chain_plan(contract, self.inspection)
        validation = validate_model_plan(plan)
        self.assertEqual((validation.node_count, validation.routed_domain_count,
                          validation.resident_operand_count, len(recipes)),
                         (12, 2, 81, 66))
        layer2_attention, layer3_attention = plan["nodes"][0], plan["nodes"][6]
        self.assertEqual(layer3_attention["dependencies"], ["layer.2.ffn_finish"])
        self.assertEqual(layer2_attention["mutable_state"][1],
                         "state.layer2.compressed_kv")
        self.assertEqual(layer3_attention["mutable_state"][1:], [
            "state.layer2.compressed_kv", "state.layer2.index_topk",
        ])
        self.assertEqual(layer3_attention["inputs"], [
            "activation.layer2.output_hidden", "activation.layer2.output_pre_mix",
        ])

    def test_complete_contract_rejects_one_shape_drift(self):
        contract = inspect_deepseek_v41(self.config, self.inspection)
        self.assertEqual(
            (contract.compress_rope_theta, contract.rope_factor,
             contract.rope_original_seq_len, contract.rope_beta_fast,
             contract.rope_beta_slow),
            (160000, 16, 65536, 32, 1),
        )
        records = list(self.inspection.tensor_records)
        index = next(i for i, tensor in enumerate(records)
                     if tensor.name == "layers.0.attn.attn_sink")
        records[index] = replace(records[index], shape=(63,), storage_bytes=252)
        changed = replace(self.inspection, tensor_records=tuple(records),
                          observed_storage_bytes=self.inspection.observed_storage_bytes - 4,
                          indexed_storage_bytes=self.inspection.indexed_storage_bytes - 4)
        with self.assertRaises(MirageError):
            inspect_deepseek_v41(self.config, changed)
        changed_config = json.loads(json.dumps(self.config))
        changed_config["text_config"]["compress_rope_theta"] = 160001
        with self.assertRaisesRegex(MirageError, "compress_rope_theta"):
            inspect_deepseek_v41(changed_config, self.inspection)


if __name__ == "__main__":
    unittest.main()
