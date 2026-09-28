from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from test_execution_package import _fixture, _router_inspection
from test_glm_moe_dsa_compiler import _glm_moe_dsa_fixture
from test_model_package import _plan

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import (
    CompilerRegistry,
    ExpertCompileRequest,
    ModelPlanCompileRequest,
    RouterCompileRequest,
    default_compiler_registry,
)
from mirage.errors import MirageError
from mirage.model_package import validate_model_plan


class _FakeAdapter:
    def __init__(self, adapter_id: str, marker: str) -> None:
        self.adapter_id = adapter_id
        self.marker = marker

    def matches(self, config: dict[str, object]) -> bool:
        return config.get("adapter") == self.marker

    def compile_experts(self, request):
        raise AssertionError("not used")

    def compile_router(self, request):
        raise AssertionError("not used")

    def compile_model_plan(self, request):
        raise AssertionError("not used")


class _SyntheticPlanAdapter(_FakeAdapter):
    """Unrelated test architecture exercising the public Adapter seam."""

    def __init__(self) -> None:
        super().__init__("synthetic-lattice", "synthetic_lattice")

    def compile_model_plan(self, request: ModelPlanCompileRequest) -> dict[str, object]:
        plan = _plan(storage_dtype=request.checkpoint_storage_dtype)
        plan["identity"] = {
            **plan["identity"],
            "model_id": request.model_id,
            "revision": request.revision,
            "source_layout_sha256": request.source_layout_sha256,
            "graph_sha256": request.graph_sha256,
            "target_sm": request.target_sm,
            "tokenizer_sha256": request.tokenizer_sha256,
        }
        plan["limits"] = {
            **plan["limits"],
            "max_sessions": request.max_sessions,
            "max_positions": request.max_positions,
        }
        validate_model_plan(plan)
        return plan


class CompilerRegistryTest(unittest.TestCase):
    def test_auto_detection_selects_exactly_one_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "config.json").write_text(json.dumps({"adapter": "b"}))
            first = _FakeAdapter("first", "a")
            second = _FakeAdapter("second", "b")
            registry = CompilerRegistry((first, second))
            selected = registry.resolve(root)
        self.assertIs(selected, second)

    def test_unknown_and_mismatched_explicit_adapter_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "config.json").write_text(json.dumps({"adapter": "b"}))
            registry = CompilerRegistry((_FakeAdapter("first", "a"),))
            with self.assertRaisesRegex(MirageError, "detected none"):
                registry.resolve(root)
            with self.assertRaisesRegex(MirageError, "does not match"):
                registry.resolve(root, requested="first")
            with self.assertRaisesRegex(MirageError, "unknown"):
                registry.resolve(root, requested="missing")

    def test_auto_detection_rejects_duplicate_config_fields(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "config.json").write_text('{"adapter":"a","adapter":"b"}')
            registry = CompilerRegistry((_FakeAdapter("first", "a"),))
            with self.assertRaisesRegex(MirageError, "duplicate field: adapter"):
                registry.resolve(root)

    def test_default_registry_detects_glm5_next_fixture(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _, source, _ = _fixture(root)
            adapter = default_compiler_registry().resolve(source)
        self.assertEqual(adapter.adapter_id, "glm5-next")

    def test_default_registry_detects_official_glm_moe_dsa(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "config.json").write_text(
                json.dumps(
                    {
                        "architectures": ["GlmMoeDsaForCausalLM"],
                        "model_type": "glm_moe_dsa",
                    }
                )
            )
            adapter = default_compiler_registry().resolve(root)
        self.assertEqual(adapter.adapter_id, "glm-moe-dsa")

    def test_unrelated_synthetic_adapter_uses_the_same_plan_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "config.json").write_text(
                json.dumps({"adapter": "synthetic_lattice"})
            )
            adapter = CompilerRegistry((_SyntheticPlanAdapter(),)).resolve(root)
            plan = adapter.compile_model_plan(
                ModelPlanCompileRequest(
                    graph={"kind": "unrelated-test-graph"},
                    graph_sha256="1" * 64,
                    model_id="fixture/independent-lattice",
                    revision="fixed-fixture-revision",
                    source_layout_sha256="2" * 64,
                    tokenizer_sha256="3" * 64,
                    checkpoint_storage_dtype="bf16",
                    target_sm="sm_121",
                    max_sessions=1,
                    max_positions=64,
                )
            )
        validation = validate_model_plan(plan)
        self.assertEqual(adapter.adapter_id, "synthetic-lattice")
        self.assertEqual(validation.identity.model_id, "fixture/independent-lattice")
        self.assertEqual(validation.max_positions, 64)
        self.assertEqual(
            {domain["expert_kernel_id"] for domain in plan["routed_domains"]},
            {"fixture.expert.bf16"},
        )

    def test_glm_moe_dsa_adapter_uses_its_own_expert_kernel(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, experts = _glm_moe_dsa_fixture(root)
            adapter = default_compiler_registry().resolve(source)
            package = adapter.compile_experts(
                ExpertCompileRequest(
                    manifest=manifest,
                    source_root=source,
                    output_dir=root / "experts",
                    owner="local",
                    experts=experts,
                    target_sm="sm_121",
                    alignment=64,
                )
            )
        self.assertEqual(
            package.kernel_id,
            "glm_moe_dsa.fp8_routed_expert.v1",
        )

    def test_official_glm_moe_dsa_graph_compiles_complete_model_plan(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        graph_path = repository / "reports" / "glm53-753b-fp8-native-graph.json"
        graph_payload = graph_path.read_bytes()
        graph = json.loads(graph_payload)
        adapter = GlmMoeDsaCompilerAdapter()
        plan = adapter.compile_model_plan(
            ModelPlanCompileRequest(
                graph=graph,
                graph_sha256=hashlib.sha256(graph_payload).hexdigest(),
                model_id="zai-org/GLM-5.3",
                revision="187fb9fff6319062325ff825627ef6db084d9bc6",
                source_layout_sha256=(
                    "395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb"
                ),
                tokenizer_sha256=(
                    "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
                ),
                checkpoint_storage_dtype="fp8",
                target_sm="sm_121",
                max_sessions=1,
                max_positions=128,
            )
        )
        self.assertEqual(len(plan["routed_domains"]), 75)
        self.assertEqual(
            sum(item["expert_count"] for item in plan["routed_domains"]),
            19_200,
        )
        validation = validate_model_plan(plan)
        self.assertEqual(validation.max_positions, 128)
        # Physical native 64-position tiles: 78 MLA caches, 21 full indexer
        # caches, plus one BF16 residual. Not the old graph's BF16 estimate.
        self.assertEqual(
            validation.session_state_bytes,
            78 * 2 * 41_984 + 21 * 2 * 8_448 + 6_144 * 2,
        )
        k_norm_views = [
            view
            for view in plan["resident_operands"]
            if ".indexer.k_norm." in view["view_id"]
        ]
        self.assertEqual(len(k_norm_views), 42)
        self.assertTrue(all(view["dtype"] == "fp32" for view in k_norm_views))
        self.assertEqual(sum(view["bytes"] for view in k_norm_views), 21_504)

    def test_official_bf16_plan_accounts_for_resident_load_time_casts(self) -> None:
        repository = Path(__file__).resolve().parents[1]
        graph_path = repository / "reports" / "glm53-753b-fp8-native-graph.json"
        graph_payload = graph_path.read_bytes()
        graph = json.loads(graph_payload)
        plan = GlmMoeDsaCompilerAdapter().compile_model_plan(
            ModelPlanCompileRequest(
                graph=graph,
                graph_sha256=hashlib.sha256(graph_payload).hexdigest(),
                model_id="zai-org/GLM-5.3-BF16",
                revision="304b8051cfb2b260b61ce0cbe330e02a98e73639",
                source_layout_sha256="a" * 64,
                tokenizer_sha256=(
                    "19e773648cb4e65de8660ea6365e10acca112d42a854923df93db4a6f333a82d"
                ),
                checkpoint_storage_dtype="bf16",
                target_sm="sm_121",
                max_sessions=1,
                max_positions=128,
            )
        )
        validation = validate_model_plan(plan)
        source_checkpoint_resident_bytes = 37_202_615_808
        self.assertEqual(validation.resident_operand_bytes, 37_202_642_944)
        self.assertEqual(
            validation.resident_operand_bytes - source_checkpoint_resident_bytes,
            10_752 + 128 * 64 * 2,  # FP32 norm cast + derived BF16 RoPE table
        )
        self.assertEqual(len(plan["routed_domains"]), 75)
        self.assertEqual(
            {domain["expert_kernel_id"] for domain in plan["routed_domains"]},
            {"glm_moe_dsa.bf16_routed_expert.v1"},
        )

    def test_glm_adapter_emits_versioned_kernel_contracts(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            adapter = default_compiler_registry().resolve(source)
            expert_package = adapter.compile_experts(
                ExpertCompileRequest(
                    manifest=manifest,
                    source_root=source,
                    output_dir=root / "experts",
                    owner="a",
                    experts=(expert,),
                    target_sm="sm_121",
                    alignment=64,
                )
            )
            router = adapter.compile_router(
                RouterCompileRequest(
                    inspection=_router_inspection(source),
                    source_root=source,
                    output_dir=root / "router",
                    layer_id=3,
                    target_sm="sm_121",
                    alignment=64,
                )
            )
        self.assertEqual(
            expert_package.kernel_id,
            "glm5-next-fp8-block128-swiglu-w8a8-pilot-v1",
        )
        self.assertEqual(
            router.kernel_abi,
            "glm-sigmoid-topk-router-bf16-fp32acc-v1",
        )


if __name__ == "__main__":
    unittest.main()
