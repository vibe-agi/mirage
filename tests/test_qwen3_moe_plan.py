"""Compiler-interface checks from the frozen complete control inventory.

These tests never load weights and do not qualify a CUDA kernel. The routed
scratch argument is an explicit test capability, not a measured native budget.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.inspection import ModelInspection, TensorRecord
from mirage.model import ExpertKey
from mirage.model_package import validate_model_plan
from mirage.errors import MirageError


def official_contract():
    root = Path(__file__).resolve().parents[1] / "reports/qwen3-fully-resident-control/metadata"
    raw = (root / "tensor-inventory-full.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != "89b7b8d035998feedee0aa8c4ebeb3c89b0c71402fb548cef5a1fa133bb50391":
        raise AssertionError("frozen complete source inventory changed")
    data = json.loads(raw)
    records = tuple(TensorRecord(
        name=t["name"], shard=t["shard"], offset=t["offset"],
        storage_bytes=t["storage_bytes"], dtype=t["dtype"], shape=tuple(t["shape"]),
        category=t["category"], expert=(ExpertKey(t["layer_id"], t["expert_id"])
            if "expert_id" in t else None),
    ) for t in data["tensor_records"])
    inspection = ModelInspection(
        schema_version=data["schema_version"], root=data["root"],
        model_id=data["model_id"], revision=data["revision"],
        architectures=tuple(data["architectures"]), model_type=data["model_type"],
        quant_method=data["quantization"]["method"], quant_scope=data["quantization"]["scope"],
        hidden_layers=data["topology"]["hidden_layers"],
        routed_experts=data["topology"]["routed_experts"],
        experts_per_token=data["topology"]["experts_per_token"],
        indexed_tensors=data["indexed_tensors"], indexed_storage_bytes=data["indexed_storage_bytes"],
        observed_storage_bytes=data["observed_storage_bytes"], layout_sha256=data["layout_sha256"],
        router_content_sha256=data["router_content_sha256"], categories=(),
        expert_resident_bytes={ExpertKey(e["layer_id"], e["expert_id"]): e["resident_bytes"]
                               for e in data["experts"]},
        shard_file_bytes={}, tensor_records=records, warnings=tuple(data["warnings"]),
    )
    config_raw = (root / "config.json").read_bytes()
    if hashlib.sha256(config_raw).hexdigest() != "d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae":
        raise AssertionError("frozen control config changed")
    return inspect_qwen3_moe_fp8(json.loads(config_raw), inspection)


class Qwen3MoePlanTest(unittest.TestCase):
    def test_batched_plan_changes_token_capacity_not_weights_or_target_extent(self):
        from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan

        c = official_contract()
        common = dict(model_id="fixture/control", revision="fixture", tokenizer_sha256="a" * 64)
        old = compile_qwen3_moe_model_plan(c, **common, routed_workspace_bytes=2475776)
        plan = compile_qwen3_moe_model_plan(c, **common, routed_workspace_bytes=45920256, token_capacity=1024)
        checked = validate_model_plan(plan)
        self.assertEqual(plan["resident_operands"], old["resident_operands"])
        self.assertEqual((checked.node_count, checked.routed_domain_count), (436, 48))
        buffers = {b["buffer_id"]: b for b in plan["buffers"]}
        self.assertEqual(buffers["token_id"]["shape"], [1024])
        self.assertEqual(buffers["layer.0.qkv"]["shape"], [1024, 5120])
        self.assertEqual(buffers["layer.47.route_ids"]["shape"], [1024, 8])
        self.assertEqual(buffers["residual"]["shape"], [1024, 2048])
        self.assertEqual(buffers["final_hidden"]["shape"], [1, 2048])
        self.assertEqual(buffers["logits"]["shape"], [1, 151936])
        nodes = {n["node_id"]: n for n in plan["nodes"]}
        self.assertEqual(nodes["layer.0.attention"]["kernel_id"], "qwen3_moe.gqa_causal.v1")
        self.assertEqual(nodes["layer.0.qkv"]["workspace_bytes"], 2113536)
        self.assertEqual(nodes["layer.0.attention_output"]["workspace_bytes"], 4227072)
        self.assertEqual(nodes["layer.0.qk_rope"]["workspace_bytes"], 8192)
        self.assertEqual(nodes["embedding"]["workspace_bytes"], 256)
        self.assertNotEqual(plan["identity"]["graph_sha256"], old["identity"]["graph_sha256"])

    def test_complete_source_compiles_all_layers_into_the_existing_plan_contract(self):
        from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan

        plan = compile_qwen3_moe_model_plan(
            official_contract(), model_id="Qwen/Qwen3-30B-A3B-FP8",
            revision="d206ba732169f29bb77fbf80fc2c4b81d4d30782",
            tokenizer_sha256="a" * 64, routed_workspace_bytes=1048576,
        )
        checked = validate_model_plan(plan)
        self.assertEqual((checked.node_count, checked.resident_operand_count,
                          checked.routed_domain_count), (436, 436, 48))
        self.assertEqual([d["layer_id"] for d in plan["routed_domains"]], list(range(48)))
        self.assertEqual(sum(d["expert_count"] for d in plan["routed_domains"]), 6144)
        self.assertEqual({d["top_k"] for d in plan["routed_domains"]}, {8})
        self.assertEqual(plan["schema_version"], 1)
        self.assertEqual(checked.session_state_bytes, 805306368 + 4096)
        self.assertEqual(checked.maximum_workspace_bytes, 33554432)
        self.assertEqual([b["buffer_id"] for b in plan["buffers"] if b["storage"] == "input"], ["token_id"])
        self.assertEqual(plan["nodes"][-1]["kernel_id"], "qwen3_moe.greedy_argmax.v1")

    def test_plan_preserves_native_footprints_kv_layout_and_explicit_routed_scratch(self):
        from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan

        plan = compile_qwen3_moe_model_plan(official_contract(), model_id="fixture/control",
            revision="fixture", tokenizer_sha256="a" * 64, routed_workspace_bytes=2475776)
        nodes = {n["node_id"]: n for n in plan["nodes"]}
        self.assertEqual([nodes[f"layer.0.{role}"]["workspace_bytes"] for role in
            ("qkv", "attention_output", "qk_rope", "attention", "experts")],
            [2112, 4224, 256, 374016, 2475776])
        kv = next(b for b in plan["buffers"] if b["buffer_id"] == "layer.0.kv")
        self.assertEqual((kv["shape"], kv["element_strides"], kv["bytes"]),
                         ([512, 4, 16, 256], [16384, 256, 1024, 1], 16777216))
        self.assertEqual(nodes["layer.47.experts"]["dependencies"], ["layer.47.router"])
        # Final norm sees both last routed output and the shared residual,
        # not a fabricated final-hidden input supplied by a reference program.
        self.assertEqual(nodes["final_norm"]["inputs"], ["layer.47.expert_output", "residual"])

    def test_unknown_workspace_or_unimplemented_native_capacity_is_not_published_as_a_plan(self):
        from mirage.adapters.qwen3_moe_plan import compile_qwen3_moe_model_plan

        contract = official_contract()
        base = dict(model_id="fixture/control", revision="fixture", tokenizer_sha256="a" * 64,
                    routed_workspace_bytes=2475776)
        for change in ({"routed_workspace_bytes": 0}, {"routed_workspace_bytes": True},
                       {"max_positions": 1048576}, {"max_sessions": 2}, {"target_sm": "sm_120"}):
            with self.subTest(change=change), self.assertRaises(MirageError):
                compile_qwen3_moe_model_plan(contract, **(base | change))


if __name__ == "__main__":
    unittest.main()
