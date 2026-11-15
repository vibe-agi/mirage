from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from test_model_package import _plan

from mirage.compiler import (
    CompilerRegistry,
    ModelPlanCompileRequest,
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

    def test_default_registry_has_no_adapter(self) -> None:
        with self.assertRaisesRegex(MirageError, "no Offline Compiler Adapter is registered"):
            default_compiler_registry()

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


if __name__ == "__main__":
    unittest.main()
