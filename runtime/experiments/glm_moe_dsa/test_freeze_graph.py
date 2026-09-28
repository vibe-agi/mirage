from __future__ import annotations

import hashlib
import importlib.util
import json
import unittest
from dataclasses import replace
from pathlib import Path

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest

MODULE_PATH = Path(__file__).with_name("freeze_graph.py")
SPEC = importlib.util.spec_from_file_location("freeze_graph", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
freeze_graph = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(freeze_graph)


def _config() -> dict[str, object]:
    return {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "num_hidden_layers": 4,
        "hidden_size": 8,
        "intermediate_size": 16,
        "moe_intermediate_size": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "n_shared_experts": 1,
        "indexer_types": ["full", "shared", "full", "shared"],
        "mlp_layer_types": ["dense", "dense", "sparse", "sparse"],
        "qk_nope_head_dim": 6,
        "qk_rope_head_dim": 2,
        "qk_head_dim": 8,
        "index_head_dim": 4,
        "index_topk": 8,
        "num_attention_heads": 2,
        "index_n_heads": 2,
        "kv_lora_rank": 4,
        "q_lora_rank": 4,
        "max_position_embeddings": 32,
        "vocab_size": 16,
        "hidden_act": "silu",
        "dtype": "bfloat16",
        "rms_norm_eps": 1e-5,
        "rope_parameters": {"rope_type": "default", "rope_theta": 8000000},
        "scoring_func": "sigmoid",
        "topk_method": "noaux_tc",
        "norm_topk_prob": True,
        "rope_interleave": True,
        "indexer_rope_interleave": True,
        "moe_router_dtype": "float32",
        "routed_scaling_factor": 2.5,
        "n_group": 1,
        "topk_group": 1,
        "v_head_dim": 8,
    }


def _inspection() -> dict[str, object]:
    return {
        "model_id": "fixture/model",
        "revision": "revision",
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "layout_sha256": "a" * 64,
        "router_content_sha256": "b" * 64,
        "topology": {
            "hidden_layers": 4,
            "routed_experts": 4,
            "experts_per_token": 2,
        },
        "expert_layout": {"experts": 8, "layers": 2},
        "categories": [
            {"category": "router", "storage_bytes": 10},
            {"category": "routed_expert", "storage_bytes": 80},
            {"category": "shared_expert", "storage_bytes": 20},
            {"category": "other", "storage_bytes": 30},
            {"category": "auxiliary_router", "storage_bytes": 1},
            {"category": "auxiliary_expert", "storage_bytes": 8},
            {"category": "auxiliary", "storage_bytes": 2},
        ],
    }


class FreezeGraphTest(unittest.TestCase):
    def test_prefix_requires_bound_payload_and_strict_shorter_layer_count(self) -> None:
        payload = json.dumps(
            freeze_graph.build_graph_inventory(
                _config(), _inspection(), transformers_source={}, vllm_source={}
            )
        ).encode()
        digest = hashlib.sha256(payload).hexdigest()
        for count in (True, False, 0, -1, 1.0, "1", None, 4, 5):
            with (
                self.subTest(count=count),
                self.assertRaises(freeze_graph.GraphFreezeError),
            ):
                freeze_graph.derive_prefix_graph(payload, digest, layer_count=count)
        for raw, sha in (
            (payload, "0" * 64),
            (payload + b" ", digest),
            (payload, digest.upper()),
            (payload, digest.encode()),
            (payload.decode(), digest),
            (bytearray(payload), digest),
        ):
            with (
                self.subTest(raw_type=type(raw), sha=sha),
                self.assertRaises(freeze_graph.GraphFreezeError),
            ):
                freeze_graph.derive_prefix_graph(raw, sha, layer_count=1)
        for field, value in (
            ("schema_version", True),
            ("schema_version", 1.0),
            ("schema_version", 2),
            ("graph_variant", "base-text-greedy-with-mtp-v1"),
            ("acceptance_authority", "fixture"),
            ("scope", {}),
            ("layers", []),
            ("layers", {}),
            ("topology", []),
        ):
            with self.subTest(field=field, value=value):
                graph = json.loads(payload)
                graph[field] = value
                raw = json.dumps(graph).encode()
                with self.assertRaises(freeze_graph.GraphFreezeError):
                    freeze_graph.derive_prefix_graph(
                        raw, hashlib.sha256(raw).hexdigest(), layer_count=1
                    )
        prefix = freeze_graph.derive_prefix_graph(payload, digest, layer_count=3)
        for relabel_base in (False, True):
            if relabel_base:
                prefix.update(
                    graph_variant="base-text-greedy-no-mtp-v1",
                    acceptance_authority="official-target",
                )
            raw = json.dumps(prefix).encode()
            with (
                self.subTest(relabel_base=relabel_base),
                self.assertRaises(freeze_graph.GraphFreezeError),
            ):
                freeze_graph.derive_prefix_graph(
                    raw, hashlib.sha256(raw).hexdigest(), layer_count=1
                )

    def test_official_prefix_plans_preserve_layer_content_and_recompute_liveness(
        self,
    ) -> None:
        reports = Path(__file__).resolve().parents[3] / "reports"
        payload = (reports / "glm53-753b-fp8-native-graph.json").read_bytes()
        digest = "9e44e039587301fcb4f07961b4eb39e586e09d486be4a066aa5b5c560c1c7404"
        self.assertEqual(hashlib.sha256(payload).hexdigest(), digest)
        identity = json.loads(
            (reports / "glm53-753b-model-plan-contracts.json").read_bytes()
        )["variants"][0]["identity"]
        request = ModelPlanCompileRequest(
            graph=json.loads(payload),
            graph_sha256=digest,
            model_id=identity["model_id"],
            revision=identity["revision"],
            source_layout_sha256=identity["source_layout_sha256"],
            tokenizer_sha256=identity["tokenizer_sha256"],
            checkpoint_storage_dtype="fp8",
            target_sm="sm_121",
            max_sessions=1,
            max_positions=128,
        )
        adapter = GlmMoeDsaCompilerAdapter()
        full_plan = adapter.compile_model_plan(request)
        full_nodes = {node["node_id"]: node for node in full_plan["nodes"]}
        full_views = {view["view_id"]: view for view in full_plan["resident_operands"]}
        full_buffers = {buffer["buffer_id"]: buffer for buffer in full_plan["buffers"]}
        for count, nodes, views, domains, blocks in (
            (1, 18, 25, 0, 0),
            (4, 60, 85, 1, 256),
            (7, 105, 144, 4, 1024),
        ):
            with self.subTest(layer_count=count):
                graph = freeze_graph.derive_prefix_graph(
                    payload, digest, layer_count=count
                )
                raw = json.dumps(graph, sort_keys=True).encode()
                plan = adapter.compile_model_plan(
                    replace(
                        request,
                        graph=graph,
                        graph_sha256=hashlib.sha256(raw).hexdigest(),
                    )
                )
                self.assertEqual(len(plan["nodes"]), nodes)
                self.assertEqual(len(plan["resident_operands"]), views)
                self.assertEqual(len(plan["routed_domains"]), domains)
                self.assertEqual(
                    sum(d["expert_count"] for d in plan["routed_domains"]), blocks
                )
                self.assertEqual(
                    plan["routed_domains"], full_plan["routed_domains"][:domains]
                )
                self.assertEqual(plan["outputs"], full_plan["outputs"])
                self.assertEqual(
                    plan["identity"]["graph_variant"], graph["graph_variant"]
                )
                self.assertEqual(
                    [node["node_id"] for node in plan["nodes"]],
                    [
                        node["node_id"]
                        for node in full_plan["nodes"]
                        if not node["node_id"].startswith("layer.")
                        or int(node["node_id"].split(".")[1]) < count
                    ],
                )
                for node in plan["nodes"]:
                    expected = dict(full_nodes[node["node_id"]])
                    if node["node_id"] == "model.final_rmsnorm":
                        expected["inputs"] = [
                            f"activation.layer.{count - 1}.ffn_output",
                            "state.residual",
                        ]
                        expected["dependencies"] = [plan["nodes"][-4]["node_id"]]
                    self.assertEqual(node, expected)
                for view in plan["resident_operands"]:
                    self.assertEqual(view, full_views[view["view_id"]])
                for buffer in plan["buffers"]:
                    expected = full_buffers[buffer["buffer_id"]]
                    self.assertEqual(
                        {
                            k: v
                            for k, v in buffer.items()
                            if k not in ("live_from", "live_through")
                        },
                        {
                            k: v
                            for k, v in expected.items()
                            if k not in ("live_from", "live_through")
                        },
                    )
                    self.assertLessEqual(buffer["live_through"], nodes)
                for output in plan["outputs"].values():
                    buffer = next(
                        b for b in plan["buffers"] if b["buffer_id"] == output
                    )
                    self.assertEqual(buffer["live_through"], nodes)
                self.assertEqual(json.loads(payload), request.graph)

    def test_prefix_validates_all_source_layers_and_topology_before_slicing(
        self,
    ) -> None:
        full = freeze_graph.build_graph_inventory(
            _config(), _inspection(), transformers_source={}, vllm_source={}
        )
        original = json.dumps(full).encode()
        # Most mutations are outside the requested prefix: excluded source layers
        # cannot hide a broken producer, discontinuity, or Expert domain.
        for path, value in (
            (("layers", 3, "layer_id"), 2),
            (("layers", 3, "layer_id"), 4),
            (("layers", 0, "layer_id"), False),
            (("layers", 3), None),
            (("layers", 3, "attention"), "mla"),
            (("layers", 3, "indexer"), "unsupported"),
            (("layers", 0, "indexer"), "shared"),
            (("layers", 3, "ffn"), "other"),
            (("layers", 3, "router"), False),
            (("layers", 3, "router"), 1),
            (("layers", 1, "expert_domain"), {"first": 0, "last": 3, "top_k": 2}),
            (("layers", 3, "expert_domain"), None),
            (("layers", 3, "expert_domain", "first"), 1),
            (("layers", 3, "expert_domain", "last"), 4),
            (("layers", 3, "expert_domain", "top_k"), 3),
            (("layers", 3, "expert_domain", "first"), False),
            (("layers", 3, "expert_domain", "last"), 3.0),
            (("layers", 3, "expert_domain", "extra"), 1),
            (("topology", "dense_layers"), [0]),
            (("topology", "routed_layers"), [2]),
            (("topology", "main_expert_blocks"), 4),
            (("topology", "full_indexer_layers"), [0]),
            (("topology", "shared_indexer_layers"), [1]),
            (("topology", "dense_layers"), [False, 1]),
            (("topology", "main_expert_blocks"), 8.0),
            (("topology", "unrecomputed_statistic"), 100),
            (("topology", "hidden_layers"), True),
            (("topology", "routed_experts_per_layer"), False),
            (("topology", "selected_experts_per_token"), 5),
            (("topology", "shared_experts_per_routed_layer"), 0),
        ):
            with self.subTest(path=path, value=value):
                graph = json.loads(original)
                target = graph
                for key in path[:-1]:
                    target = target[key]
                target[path[-1]] = value
                payload = json.dumps(graph).encode()
                with self.assertRaises(freeze_graph.GraphFreezeError):
                    freeze_graph.derive_prefix_graph(
                        payload, hashlib.sha256(payload).hexdigest(), layer_count=1
                    )

    def test_prefix_requires_complete_forward_and_semantic_metadata(self) -> None:
        original = json.dumps(
            freeze_graph.build_graph_inventory(
                _config(), _inspection(), transformers_source={}, vllm_source={}
            )
        ).encode()
        for field, value in (
            ("target", {}),
            ("dimensions", {}),
            ("execution_semantics", {}),
            ("router", None),
            ("reference_sources", []),
            ("forward_order", ["token-embedding", "greedy-argmax"]),
            ("decoder_order", []),
        ):
            with self.subTest(field=field, value=value):
                graph = json.loads(original)
                graph[field] = value
                payload = json.dumps(graph).encode()
                with self.assertRaises(freeze_graph.GraphFreezeError):
                    freeze_graph.derive_prefix_graph(
                        payload, hashlib.sha256(payload).hexdigest(), layer_count=1
                    )

    def test_prefix_rejects_duplicate_keys_and_non_json_numbers(self) -> None:
        graph = freeze_graph.build_graph_inventory(
            _config(), _inspection(), transformers_source={}, vllm_source={}
        )
        original = json.dumps(graph, sort_keys=True).encode()
        for payload in (
            b'{"schema_version": 1,' + original[1:],
            original.replace(b'"layer_id": 0', b'"layer_id": 0, "layer_id": 0', 1),
            b'{"untrusted_metadata": NaN,' + original[1:],
            b'{"untrusted_metadata": Infinity,' + original[1:],
            b'{"untrusted_metadata": 1e999,' + original[1:],
            b"[]",
            b"{",
            b"\xff",
        ):
            with (
                self.subTest(payload=payload[:45]),
                self.assertRaises(freeze_graph.GraphFreezeError),
            ):
                freeze_graph.derive_prefix_graph(
                    payload, hashlib.sha256(payload).hexdigest(), layer_count=1
                )

    def test_prefix_preserves_target_math_and_marks_only_a_contiguous_diagnostic(
        self,
    ) -> None:
        full = freeze_graph.build_graph_inventory(
            _config(),
            _inspection(),
            transformers_source={"revision": "t"},
            vllm_source={"revision": "v"},
        )
        full["quantization"] = {"storage": "fp8", "scales": "source-owned"}
        payload = json.dumps(full, sort_keys=True).encode()
        digest = hashlib.sha256(payload).hexdigest()
        prefix = freeze_graph.derive_prefix_graph(payload, digest, layer_count=3)
        self.assertEqual(prefix["schema_version"], 1)
        self.assertEqual(prefix["graph_variant"], "base-text-greedy-no-mtp-prefix-3-v1")
        self.assertEqual(
            prefix["acceptance_authority"], "official-target-prefix-diagnostic"
        )
        self.assertEqual(
            prefix["scope"],
            {
                "kind": "contiguous-prefix-diagnostic",
                "source_graph_sha256": digest,
                "source_graph_variant": "base-text-greedy-no-mtp-v1",
                "source_hidden_layers": 4,
                "executed_layer_count": 3,
                "full_model": False,
                "official_full_model_logits": False,
            },
        )
        self.assertEqual(prefix["layers"], full["layers"][:3])
        self.assertEqual(
            prefix["topology"],
            {
                "hidden_layers": 3,
                "hidden_size": 8,
                "dense_layers": [0, 1],
                "routed_layers": [2],
                "routed_experts_per_layer": 4,
                "selected_experts_per_token": 2,
                "shared_experts_per_routed_layer": 1,
                "main_expert_blocks": 4,
                "full_indexer_layers": [0, 2],
                "shared_indexer_layers": [1],
            },
        )
        self.assertNotIn("checkpoint_bytes", prefix)
        self.assertNotIn("session_state_formula", prefix)
        for field in (
            "target",
            "dimensions",
            "quantization",
            "execution_semantics",
            "router",
            "reference_sources",
            "forward_order",
            "decoder_order",
        ):
            self.assertEqual(prefix[field], full[field])
        prefix["target"]["model_id"] = "mutated-result"
        prefix["layers"][0]["indexer"] = "shared"
        self.assertEqual(json.dumps(full, sort_keys=True).encode(), payload)

    def test_rejects_ambiguous_or_nonfinite_native_math_config(self) -> None:
        for key, value in (
            ("rms_norm_eps", True),
            ("rms_norm_eps", float("nan")),
            ("rms_norm_eps", float("inf")),
            ("rms_norm_eps", 0),
            ("dtype", "float16"),
            ("rope_parameters", {"rope_type": "default", "rope_theta": True}),
            ("rope_parameters", {"rope_type": "default", "rope_theta": float("inf")}),
            (
                "rope_parameters",
                {"rope_type": "default", "rope_theta": 8000000, "rope_dim": 2},
            ),
        ):
            with self.subTest(key=key, value=value):
                config = _config()
                config[key] = value
                with self.assertRaises(freeze_graph.GraphFreezeError):
                    freeze_graph.build_graph_inventory(
                        config, _inspection(), transformers_source={}, vllm_source={}
                    )

    def test_freezes_actual_norm_and_rotary_semantics(self) -> None:
        config = _config()
        config.update(head_dim=192, rms_norm_eps=2e-5)
        config["rope_parameters"] = {"rope_type": "default", "rope_theta": 10000}
        result = freeze_graph.build_graph_inventory(
            config, _inspection(), transformers_source={}, vllm_source={}
        )
        semantics = result["execution_semantics"]
        self.assertEqual(semantics["rms_norm_epsilon"], 2e-5)
        self.assertEqual(semantics["rope_theta"], 10000.0)
        # The architecture uses qk_rope_head_dim, not the raw head_dim field.
        self.assertEqual(semantics["rotary_dim"], 2)
        self.assertEqual(semantics["rope_table_dtype"], "bf16")
        self.assertEqual(semantics["indexer_norm_epsilon"], 1e-6)
        self.assertEqual(semantics["mla_scale_rule"], "fp32-amax-per-128")
        self.assertEqual(semantics["indexer_scale_rule"], "fp32-power-of-two-per-head")

    def test_derives_graph_and_memory_from_config(self) -> None:
        result = freeze_graph.build_graph_inventory(
            _config(),
            _inspection(),
            transformers_source={"revision": "t"},
            vllm_source={"revision": "v"},
        )
        self.assertEqual(result["topology"]["routed_layers"], [2, 3])
        self.assertEqual(result["topology"]["full_indexer_layers"], [0, 2])
        self.assertEqual(result["topology"]["main_expert_blocks"], 8)
        self.assertEqual(result["checkpoint_bytes"]["resident_main"], 60)
        self.assertEqual(result["checkpoint_bytes"]["excluded_auxiliary_mtp"], 11)
        self.assertEqual(
            result["session_state_formula"]["total_bytes_per_position"],
            4 * (4 + 2) * 2 + 2 * 4 * 2,
        )

    def test_rejects_inspection_that_omits_an_expert(self) -> None:
        inspection = _inspection()
        inspection["expert_layout"] = {"experts": 7, "layers": 2}
        with self.assertRaisesRegex(freeze_graph.GraphFreezeError, "Expert count"):
            freeze_graph.build_graph_inventory(
                _config(),
                inspection,
                transformers_source={},
                vllm_source={},
            )

    def test_rejects_shared_first_indexer(self) -> None:
        config = _config()
        config["indexer_types"] = ["shared", "shared", "full", "shared"]
        with self.assertRaisesRegex(freeze_graph.GraphFreezeError, "first layer"):
            freeze_graph.build_graph_inventory(
                config,
                _inspection(),
                transformers_source={},
                vllm_source={},
            )


if __name__ == "__main__":
    unittest.main()
