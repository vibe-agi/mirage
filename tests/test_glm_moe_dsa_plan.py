from __future__ import annotations

import hashlib
import json
import unittest
from dataclasses import replace
from pathlib import Path

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan


def official_request(
    *, max_positions: int = 128, token_capacity: int = 1
) -> ModelPlanCompileRequest:
    reports = Path(__file__).resolve().parents[1] / "reports"
    payload = (reports / "glm53-753b-fp8-native-graph.json").read_bytes()
    identity = json.loads(
        (reports / "glm53-753b-model-plan-contracts.json").read_bytes()
    )["variants"][0]["identity"]
    return ModelPlanCompileRequest(
        graph=json.loads(payload),
        graph_sha256=hashlib.sha256(payload).hexdigest(),
        model_id=identity["model_id"],
        revision=identity["revision"],
        source_layout_sha256=identity["source_layout_sha256"],
        tokenizer_sha256=identity["tokenizer_sha256"],
        checkpoint_storage_dtype="fp8",
        target_sm="sm_121",
        max_sessions=1,
        max_positions=max_positions,
        token_capacity=token_capacity,
    )


def official_plan(
    *, max_positions: int = 128, token_capacity: int = 1
) -> dict[str, object]:
    return GlmMoeDsaCompilerAdapter().compile_model_plan(
        official_request(
            max_positions=max_positions, token_capacity=token_capacity
        )
    )


class GlmMoeDsaPlanTest(unittest.TestCase):
    def test_token_capacity_two_is_explicit_and_default_one_is_stable(self) -> None:
        default = GlmMoeDsaCompilerAdapter().compile_model_plan(
            replace(official_request(), token_capacity=1)
        )
        self.assertEqual(default, official_plan())

        plan = official_plan(token_capacity=2)
        validate_model_plan(plan)
        baseline = official_plan()
        baseline_buffers = {
            row["buffer_id"]: row for row in baseline["buffers"]
        }
        for buffer in plan["buffers"]:
            with self.subTest(buffer=buffer["buffer_id"]):
                before = baseline_buffers[buffer["buffer_id"]]
                if buffer["buffer_id"].endswith((".mla_cache", ".indexer_cache")):
                    self.assertEqual(buffer, before)
                else:
                    self.assertEqual(buffer["shape"][0], 2)
                    self.assertEqual(buffer["bytes"], before["bytes"] * 2)
        self.assertEqual(plan["resident_operands"], baseline["resident_operands"])
        qkv = [
            node for node in plan["nodes"]
            if node["kernel_id"] == "glm_moe_dsa.fp8_qkv_a.v1"
        ]
        self.assertEqual(len(qkv), 78)
        self.assertEqual({node["workspace_bytes"] for node in qkv}, {65024})
        kw = [
            node for node in plan["nodes"]
            if node["kernel_id"] == "glm_moe_dsa.full_indexer_kw.v1"
        ]
        self.assertEqual(len(kw), 21)
        self.assertEqual({node["workspace_bytes"] for node in kw}, {33555200})
        for kernel_id, count in (("glm_moe_dsa.fp8_q_b.v1", 78),
                                 ("glm_moe_dsa.fp8_indexer_q_b.v1", 21)):
            projections = [node for node in plan["nodes"] if node["kernel_id"] == kernel_id]
            self.assertEqual(len(projections), count)
            # Four fresh M2 measurements: F=1, 4096 FP8 bytes + full 64-byte SF.
            self.assertEqual({node["workspace_bytes"] for node in projections}, {4160})

    def test_rejects_unqualified_token_capacity(self) -> None:
        for capacity in (True, 0, -1, 3, "2"):
            with self.subTest(capacity=capacity), self.assertRaisesRegex(
                MirageError, "token capacity"
            ):
                GlmMoeDsaCompilerAdapter().compile_model_plan(
                    replace(official_request(), token_capacity=capacity)
                )

    def test_native_selector_and_head_reserve_their_own_measured_workspaces(self) -> None:
        plan = official_plan()
        selectors = [node for node in plan["nodes"]
                     if node["kernel_id"] == "glm_moe_dsa.sparse_indexer_topk.v1"]
        heads = [node for node in plan["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.lm_head_logits.v1"]
        self.assertEqual(len(selectors), 21)
        self.assertEqual(len(heads), 1)
        self.assertEqual({node["workspace_bytes"] for node in selectors}, {4608})
        self.assertEqual(heads[0]["workspace_bytes"], 33554432)
        self.assertEqual({node["workspace_alignment"] for node in selectors + heads}, {256})

    def test_unmeasured_selector_capacity_is_not_given_a_false_native_budget(self) -> None:
        selectors = [node for node in official_plan(max_positions=1048576)["nodes"]
                     if node["kernel_id"] == "glm_moe_dsa.sparse_indexer_topk.v1"]
        self.assertEqual({node["workspace_bytes"] for node in selectors}, {0})

    def test_selector_c2_reserves_complete_pitched_logits_and_metadata(self) -> None:
        plan = official_plan(max_positions=2112, token_capacity=2)
        selectors = [node for node in plan["nodes"]
                     if node["kernel_id"] == "glm_moe_dsa.sparse_indexer_topk.v1"]
        self.assertEqual(len(selectors), 21)
        # Native C2: 2*2304*4 logits, 2*3088 rowstate, 392 schedule,
        # 2*4 lengths, 33*4 table, rounded to the 256-byte boundary.
        self.assertEqual({node["workspace_bytes"] for node in selectors}, {25344})
        for positions, capacity in ((128, 2), (2112, 1), (1048576, 2)):
            plan = official_plan(max_positions=positions, token_capacity=capacity)
            self.assertEqual({node["workspace_bytes"] for node in plan["nodes"]
                if node["kernel_id"] == "glm_moe_dsa.sparse_indexer_topk.v1"}, {0})

    def test_selector_and_head_reject_unqualified_dimensions(self) -> None:
        for key, value, reason in (
            ("indexer_top_k", 1024, "indexer dimensions"),
            ("vocab_size", 154944, "head dimensions"),
        ):
            with self.subTest(key=key):
                request = official_request()
                request.graph["dimensions"][key] = value
                request = replace(request, graph_sha256=hashlib.sha256(
                    json.dumps(request.graph, sort_keys=True).encode()
                ).hexdigest())
                with self.assertRaisesRegex(MirageError, reason):
                    GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_dense_ffn_reserves_measured_five_launch_workspace(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.fp8_dense_swiglu.v1"]
        self.assertEqual(len(nodes), 3)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {92928})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_attention_output_reserves_measured_full_quant_workspace(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.fp8_attention_output.v1"]
        self.assertEqual(len(nodes), 78)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {16896})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_sparse_mla_reserves_native_scratch_and_gpu_length_metadata(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.sparse_mla_attention.v1"]
        self.assertEqual(len(nodes), 78)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {2105856})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_sparse_mla_c2_reserves_both_rows_and_one_aligned_length_tail(self) -> None:
        plan = official_plan(max_positions=2112, token_capacity=2)
        nodes = [node for node in plan["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.sparse_mla_attention.v1"]
        self.assertEqual(len(nodes), 78)
        # Native C2 gate: two complete mid-output/LSE/output-LSE rows plus
        # one 256B length region, not 2 * the C1 padded workspace.
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {4211456})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_q_b_reserves_quantized_input_and_full_tma_scale_footprint(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.fp8_q_b.v1"]
        self.assertEqual(len(nodes), 78)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {2048 + 64})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_latent_bmms_reserve_the_measured_public_blas_workspace(self) -> None:
        nodes = [node for node in official_plan()["nodes"] if node["kernel_id"] in {
            "glm_moe_dsa.q_latent_bmm.v1", "glm_moe_dsa.value_latent_bmm.v1",
        }]
        self.assertEqual(len(nodes), 156)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {33554432})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_indexer_q_b_reserves_the_same_full_tma_scale_workspace(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.fp8_indexer_q_b.v1"]
        self.assertEqual(len(nodes), 21)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {2048 + 64})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_latent_bmms_reject_unqualified_native_geometries(self) -> None:
        for changes in ({"attention_heads": 32}, {"value_head_dim": 128},
                        {"qk_nope_head_dim": 128, "qk_head_dim": 192}):
            with self.subTest(changes=changes):
                request = official_request()
                request.graph["dimensions"].update(changes)
                request = replace(request, graph_sha256=hashlib.sha256(
                    json.dumps(request.graph, sort_keys=True).encode()
                ).hexdigest())
                with self.assertRaisesRegex(MirageError, "latent BMM dimensions"):
                    GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_kw_reserves_public_blas_workspace_and_combined_output(self) -> None:
        nodes = [node for node in official_plan()["nodes"]
                 if node["kernel_id"] == "glm_moe_dsa.full_indexer_kw.v1"]
        self.assertEqual(len(nodes), 21)
        self.assertEqual({node["workspace_bytes"] for node in nodes}, {33554944})
        self.assertEqual({node["workspace_alignment"] for node in nodes}, {256})

    def test_kw_rejects_shapes_without_the_selected_native_call(self) -> None:
        request = official_request()
        request.graph["dimensions"]["indexer_heads"] = 16
        request = replace(request, graph_sha256=hashlib.sha256(
            json.dumps(request.graph, sort_keys=True).encode()
        ).hexdigest())
        with self.assertRaisesRegex(MirageError, "KW dimensions"):
            GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_qkv_reserves_measured_split_k_and_full_scale_workspace(self) -> None:
        plan = official_plan()
        nodes = [node for node in plan["nodes"] if node["kernel_id"] == "glm_moe_dsa.fp8_qkv_a.v1"]
        self.assertEqual(len(nodes), 78)
        for node in nodes:
            with self.subTest(node=node["node_id"]):
                self.assertEqual(node["workspace_bytes"], 32768)
                self.assertEqual(node["workspace_alignment"], 256)

    def test_qkv_rejects_shapes_without_a_selected_native_abi(self) -> None:
        for section, key, value in (("topology", "hidden_size", 4096),
                                    ("dimensions", "q_lora_rank", 1024)):
            with self.subTest(key=key):
                request = official_request()
                request.graph[section][key] = value
                request = replace(request, graph_sha256=hashlib.sha256(
                    json.dumps(request.graph, sort_keys=True).encode()
                ).hexdigest())
                with self.assertRaisesRegex(MirageError, "QKV dimensions"):
                    GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_all_fused_rope_nodes_bind_one_explicit_bf16_table(self) -> None:
        plan = official_plan(max_positions=65)
        tables = [
            view for view in plan["resident_operands"]
            if view["view_id"] == "resident.rope.cos_sin_cache"
        ]
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0]["dtype"], "bf16")
        self.assertEqual(tables[0]["shape"], [65, 64])
        self.assertEqual(tables[0]["element_strides"], [64, 1])
        self.assertEqual(tables[0]["bytes"], 65 * 64 * 2)
        consumers = [
            node for node in plan["nodes"]
            if "resident.rope.cos_sin_cache" in node["resident_views"]
        ]
        self.assertEqual(len(consumers), 78 * 2)
        self.assertEqual(
            {node["kernel_id"] for node in consumers},
            {"glm_moe_dsa.fused_norm_rope_cache.v1",
             "glm_moe_dsa.fused_query_rope_quant.v1"},
        )

    def test_rejects_unbound_or_unsupported_execution_semantics(self) -> None:
        for field, value in (
            ("rms_norm_epsilon", 1e-6),
            ("rope_theta", 10000.0),
            ("rotary_dim", 32),
            ("partial_rotary_factor", True),
            ("indexer_norm_epsilon", 1e-5),
            ("indexer_norm_intermediate_dtype", "bf16"),
            ("mla_scale_rule", "ue8m0"),
            ("indexer_weight_rule", "bare-q-scale"),
            ("unknown", "ignored"),
            (None, None),
        ):
            with self.subTest(field=field):
                request = official_request()
                if field is None:
                    del request.graph["execution_semantics"]
                else:
                    request.graph["execution_semantics"][field] = value
                request = replace(
                    request,
                    graph_sha256=hashlib.sha256(
                        json.dumps(request.graph, sort_keys=True).encode()
                    ).hexdigest(),
                )
                with self.assertRaisesRegex(MirageError, "execution semantics"):
                    GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_layer_zero_plan_initializes_residual_from_current_embedding(
        self,
    ) -> None:
        plan = official_plan()
        validate_model_plan(plan)
        nodes = {node["node_id"]: node for node in plan["nodes"]}
        first = nodes["layer.0.input_residual_rmsnorm"]
        initialization_kernel = "glm_moe_dsa.initialize_residual_rmsnorm.v1"
        self.assertEqual(first["kernel_id"], initialization_kernel)
        # Select the per-Token initialization contract without a position
        # operand; this is a Plan check, not numerical execution evidence.
        self.assertEqual(first["inputs"], ["activation.embedding"])
        self.assertEqual(first["mutable_state"], ["state.residual"])
        self.assertEqual(first["outputs"], ["activation.layer.0.attention_input"])
        self.assertEqual(
            [
                node["node_id"]
                for node in plan["nodes"]
                if node["kernel_id"] == initialization_kernel
            ],
            ["layer.0.input_residual_rmsnorm"],
        )
        for layer_id in range(1, 78):
            with self.subTest(layer_id=layer_id):
                norm = nodes[f"layer.{layer_id}.input_residual_rmsnorm"]
                self.assertEqual(
                    norm["kernel_id"], "glm_moe_dsa.input_residual_rmsnorm.v1"
                )
                self.assertEqual(
                    norm["inputs"], [f"activation.layer.{layer_id - 1}.ffn_output"]
                )
                self.assertEqual(norm["mutable_state"], ["state.residual"])

    def test_indexer_plan_fuses_k_norm_without_replacing_shared_topk(self) -> None:
        plan = official_plan()
        validate_model_plan(plan)
        nodes = {node["node_id"]: node for node in plan["nodes"]}
        buffers = {buffer["buffer_id"]: buffer for buffer in plan["buffers"]}
        views = {view["view_id"]: view for view in plan["resident_operands"]}
        # Official graph: the first three layers and every fourth layer
        # thereafter own an indexer; intervening layers reuse its selected TopK.
        full_layers = {0, 1, 2, *range(6, 78, 4)}
        for layer_id in range(78):
            with self.subTest(layer_id=layer_id):
                prefix = f"layer.{layer_id}"
                selected_layer = max(
                    layer for layer in full_layers if layer <= layer_id
                )
                selected_positions = (
                    f"activation.layer.{selected_layer}.selected_positions"
                )
                selected_producer = f"layer.{selected_layer}.indexer_topk"
                fused = nodes[f"{prefix}.norm_rope_cache"]
                fused_inputs = [
                    f"activation.{prefix}.q_c",
                    f"activation.{prefix}.kv_c",
                    f"activation.{prefix}.k_pe",
                    "input.positions",
                ]
                fused_views = [
                    "resident.rope.cos_sin_cache",
                    f"resident.{prefix}.q_a_norm.gamma",
                    f"resident.{prefix}.kv_a_norm.gamma",
                ]
                if layer_id in full_layers:
                    raw_index_k = f"activation.{prefix}.index_k"
                    projection = nodes[f"{prefix}.full_indexer_kw"]
                    self.assertEqual(
                        projection["resident_views"],
                        [f"resident.{prefix}.indexer.wk_weights"],
                    )
                    self.assertEqual(
                        projection["outputs"],
                        [raw_index_k, f"activation.{prefix}.index_weights"],
                    )
                    self.assertEqual(buffers[raw_index_k]["dtype"], "bf16")
                    self.assertEqual(buffers[raw_index_k]["shape"], [1, 128])
                    fused_inputs.append(raw_index_k)
                    for name in ("weight", "bias"):
                        view_id = f"resident.{prefix}.indexer.k_norm.{name}"
                        self.assertEqual(views[view_id]["dtype"], "fp32")
                        self.assertEqual(views[view_id]["shape"], [128])
                        fused_views.append(view_id)
                else:
                    self.assertNotIn(f"{prefix}.full_indexer_kw", nodes)
                    self.assertNotIn(f"{prefix}.indexer_topk", nodes)
                    for name in ("weight", "bias"):
                        self.assertNotIn(
                            f"resident.{prefix}.indexer.k_norm.{name}", views
                        )
                self.assertEqual(fused["inputs"], fused_inputs)
                self.assertEqual(fused["resident_views"], fused_views)
                self.assertEqual(
                    fused["outputs"], [f"activation.{prefix}.normalized_q_c"]
                )
                self.assertEqual(
                    nodes[f"{prefix}.sparse_attention"]["inputs"][2],
                    selected_positions,
                )
                self.assertEqual(
                    [
                        node["node_id"]
                        for node in plan["nodes"]
                        if selected_positions in node["outputs"]
                        or selected_positions in node["mutable_state"]
                    ],
                    [selected_producer],
                )
        self.assertEqual(
            {buffer_id for buffer_id in buffers if "index_k" in buffer_id},
            {f"activation.layer.{layer_id}.index_k" for layer_id in full_layers},
        )

    def test_rejects_router_semantics_unsupported_by_selected_kernels(self) -> None:
        for field, value in (
            ("routed_scaling_factor", 1.0),
            ("normalize_selected_weights", False),
            ("groups", 8),
            ("scoring_function", "softmax"),
        ):
            with self.subTest(field=field):
                request = official_request()
                request.graph["router"][field] = value
                # Rebind identity, so rejection must be semantic, not a stale hash.
                payload = json.dumps(request.graph, sort_keys=True).encode()
                request = replace(
                    request, graph_sha256=hashlib.sha256(payload).hexdigest()
                )
                with self.assertRaisesRegex(MirageError, "router"):
                    GlmMoeDsaCompilerAdapter().compile_model_plan(request)

    def test_native_cache_keeps_complete_storage_tiles_at_partial_capacity(
        self,
    ) -> None:
        plan = official_plan(max_positions=65)
        validate_model_plan(plan)
        buffers = {buffer["buffer_id"]: buffer for buffer in plan["buffers"]}
        # Independently observed in glm53-753b-layer0-forward.json: 64-position
        # tiles, 41,984 MLA bytes/tile and 8,448 indexer bytes/tile. Indexer
        # tiles contain a key plane followed by a scale plane, not 64 AoS rows.
        mla = buffers["state.layer.0.mla_cache"]
        indexer = buffers["state.layer.0.indexer_cache"]
        self.assertEqual(mla["shape"], [2, 64, 656])
        self.assertEqual(mla["element_strides"], [41984, 656, 1])
        self.assertEqual(mla["bytes"], 83968)
        self.assertEqual(indexer["shape"], [2, 64, 132])
        self.assertEqual(indexer["element_strides"], [8448, 132, 1])
        self.assertEqual(indexer["bytes"], 16896)
        self.assertEqual(plan["limits"]["max_positions"], 65)

    def test_shared_expert_reserves_native_projection_scratch(self) -> None:
        plan = official_plan()
        validate_model_plan(plan)
        shared = [
            node
            for node in plan["nodes"]
            if node["kernel_id"] == "glm_moe_dsa.fp8_shared_expert.v1"
        ]
        self.assertEqual(len(shared), 75)
        # Accepted SharedExpertWorkspaceLayout: includes full 192/64-byte
        # TMA scale backing, all activation stages, and its reserved tail.
        self.assertEqual({node["workspace_bytes"] for node in shared}, {16896})
        self.assertEqual({node["workspace_alignment"] for node in shared}, {256})


if __name__ == "__main__":
    unittest.main()
