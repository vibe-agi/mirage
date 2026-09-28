from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BRIDGE = Path(__file__).resolve().parents[1]
REPOSITORY = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(BRIDGE))

import extract_bridge_plan as extraction

from mirage.adapters.glm_moe_dsa import GlmMoeDsaCompilerAdapter
from mirage.compiler import ModelPlanCompileRequest
from mirage.errors import MirageError


def encoded(value: object) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":")) + "\n").encode()


def sha(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


class ExtractBridgePlanTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Exercise the real Adapter, not a second handwritten four-node Plan.
        graph_payload = (
            REPOSITORY / "reports/glm53-753b-fp8-native-graph.json"
        ).read_bytes()
        cls.plan = GlmMoeDsaCompilerAdapter().compile_model_plan(
            ModelPlanCompileRequest(
                graph=json.loads(graph_payload),
                graph_sha256=sha(graph_payload),
                model_id="zai-org/GLM-5.3",
                revision="187fb9fff6319062325ff825627ef6db084d9bc6",
                source_layout_sha256="395d1b9e5efbd01780a774f9461668ee70cc61a611d0479a05ada9b44bcfcbbb",
                tokenizer_sha256="c" * 64,
                checkpoint_storage_dtype="fp8",
                target_sm="sm_121",
                max_sessions=1,
                max_positions=128,
            )
        )
        cls.payload = encoded(cls.plan)

    def extract(self, plan=None):
        payload = self.payload if plan is None else encoded(plan)
        return extraction.extract(payload, sha(payload))

    def test_source_order_and_every_executable_descriptor_are_preserved(self) -> None:
        artifact = self.extract()
        self.assertEqual(artifact["status"], "extracted-not-executed")
        self.assertEqual(artifact["source_plan_sha256"], sha(self.payload))
        projection = artifact["projection"]
        for collection in ("nodes", "buffers", "resident_operands"):
            source = [
                self.plan[collection][index]
                for index in artifact["source_ordinals"][collection]
            ]
            self.assertEqual(source, artifact["source_rows"][collection])
            ignored = (
                {"dependencies"}
                if collection == "nodes"
                else {"storage", "initialization", "live_from", "live_through"}
                if collection == "buffers"
                else set()
            )
            self.assertEqual(
                [
                    {key: value for key, value in row.items() if key not in ignored}
                    for row in source
                ],
                [
                    {key: value for key, value in row.items() if key not in ignored}
                    for row in projection[collection]
                ],
            )
        self.assertEqual(
            projection["buffers"][1]["buffer_id"], "activation.layer.3.ffn_output"
        )
        self.assertEqual(projection["resident_operands"][1]["shape"], [256])
        self.assertEqual(
            projection["resident_operands"][3]["element_strides"], [1, 4096]
        )
        self.assertLess(len(encoded(artifact)), extraction.MAX_ARTIFACT_BYTES)
        self.assertNotIn("expected_routes", artifact)

    def test_only_seam_roles_liveness_and_crossing_dependencies_change(self) -> None:
        artifact = self.extract()
        projection = artifact["projection"]
        self.assertEqual(
            artifact["boundary"]["cut_dependencies"],
            [
                {
                    "node_id": "layer.3.router_gate",
                    "dependency": "layer.3.post_attention_residual_rmsnorm",
                }
            ],
        )
        self.assertEqual(projection["nodes"][0]["dependencies"], [])
        self.assertEqual(projection["buffers"][0]["storage"], "input")
        self.assertEqual(projection["buffers"][0]["initialization"], "caller")
        self.assertEqual(projection["buffers"][0]["live_from"], 0)
        self.assertEqual(projection["buffers"][0]["live_through"], 3)
        self.assertEqual(projection["buffers"][1]["storage"], "output")
        self.assertEqual(projection["buffers"][1]["live_from"], 3)
        self.assertEqual(projection["buffers"][1]["live_through"], 4)

    def test_workspace_and_rank_changes_are_preserved_not_silently_repaired(
        self,
    ) -> None:
        plan = copy.deepcopy(self.plan)
        shared = next(
            row for row in plan["nodes"] if row["node_id"] == "layer.3.shared_expert"
        )
        shared["workspace_bytes"] = 17_152
        bias = next(
            row
            for row in plan["resident_operands"]
            if row["view_id"] == "resident.layer.3.router.correction_bias"
        )
        bias["shape"], bias["element_strides"] = [1, 256], [256, 1]
        artifact = self.extract(plan)
        self.assertEqual(artifact["projection"]["nodes"][3]["workspace_bytes"], 17_152)
        self.assertEqual(
            artifact["projection"]["resident_operands"][1]["shape"], [1, 256]
        )

    def test_entire_plan_is_validated_even_outside_selected_nodes(self) -> None:
        plan = copy.deepcopy(self.plan)
        plan["buffers"][0]["live_through"] += 1
        with self.assertRaises(MirageError):
            self.extract(plan)
        plan = copy.deepcopy(self.plan)
        plan["nodes"][-1]["unknown_field"] = "not selected but still invalid"
        with self.assertRaises(MirageError):
            self.extract(plan)

    def test_content_identity_and_target_fail_closed(self) -> None:
        with self.assertRaisesRegex(MirageError, "SHA-256 differs"):
            extraction.extract(self.payload, "0" * 64)
        with self.assertRaisesRegex(MirageError, "lowercase"):
            extraction.extract(self.payload, "A" * 64)
        plan = copy.deepcopy(self.plan)
        plan["identity"]["revision"] = "unreviewed"
        with self.assertRaisesRegex(MirageError, "pinned official"):
            self.extract(plan)

    def test_duplicate_json_fields_nonfinite_and_oversize_are_rejected(self) -> None:
        for payload in (
            b'{"schema_version":1,"schema_version":1}',
            b'{"value":NaN}',
            b'{"value":Infinity}',
        ):
            with self.subTest(payload=payload), self.assertRaises(MirageError):
                extraction.extract(payload, sha(payload))
        with self.assertRaisesRegex(MirageError, "bounded reader"):
            extraction.extract(bytes(extraction.MAX_SOURCE_BYTES + 1), "0" * 64)

    def test_missing_node_and_six_view_closure_fail_closed(self) -> None:
        plan = copy.deepcopy(self.plan)
        row = next(
            row for row in plan["nodes"] if row["node_id"] == "layer.3.shared_expert"
        )
        row["resident_views"].pop()
        with self.assertRaises(MirageError):
            self.extract(plan)
        plan = copy.deepcopy(self.plan)
        row = next(
            row for row in plan["nodes"] if row["node_id"] == "layer.3.shared_expert"
        )
        row["node_id"] = "renamed.shared_expert"
        with self.assertRaises(MirageError):
            self.extract(plan)

    def test_external_state_is_retained_and_requires_fixture(self) -> None:
        plan = copy.deepcopy(self.plan)
        row = next(
            row for row in plan["nodes"] if row["node_id"] == "layer.3.shared_expert"
        )
        row["mutable_state"].append("state.residual")
        artifact = self.extract(plan)
        self.assertEqual(
            artifact["boundary"]["state_fixture_buffers"], ["state.residual"]
        )
        self.assertEqual(
            artifact["projection"]["buffers"][0]["buffer_id"], "state.residual"
        )
        self.assertEqual(
            artifact["projection"]["nodes"][3]["mutable_state"], ["state.residual"]
        )

    def test_cli_requires_trusted_hash_and_never_replaces_existing_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "plan.json", root / "bridge.json"
            source.write_bytes(self.payload)
            command = [
                sys.executable,
                str(BRIDGE / "extract_bridge_plan.py"),
                "--plan",
                str(source),
                "--expected-plan-sha256",
                sha(self.payload),
                "--output",
                str(output),
            ]
            result = subprocess.run(command, capture_output=True, text=True, check=True)
            receipt = json.loads(result.stdout)
            self.assertEqual(receipt["artifact_sha256"], sha(output.read_bytes()))
            self.assertEqual(json.loads(output.read_bytes()), self.extract())
            original = output.read_bytes()
            again = subprocess.run(command, capture_output=True, text=True, check=False)
            self.assertNotEqual(again.returncode, 0)
            self.assertEqual(output.read_bytes(), original)

    def run_loader(
        self,
        artifact,
        *,
        artifact_digest=None,
        plan_digest=None,
        duplicate_binding=False,
    ):
        binary = os.environ.get("BRIDGE_LOADER_TEST_BINARY")
        if not binary:
            self.skipTest(
                "C++ loader binary is supplied by the standalone CTest target"
            )
        payload = encoded(artifact) if not isinstance(artifact, bytes) else artifact
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bridge.json"
            path.write_bytes(payload)
            command = [
                binary,
                "--load-extracted",
                str(path),
                artifact_digest or sha(payload),
                plan_digest or sha(self.payload),
            ]
            if duplicate_binding:
                command.append("duplicate-binding")
            return subprocess.run(command, capture_output=True, text=True, check=False)

    def test_cpp_loader_consumes_adapter_extraction_without_reordering(self) -> None:
        artifact = self.extract()
        result = self.run_loader(artifact)
        self.assertEqual(result.returncode, 0, result.stderr)
        fields = dict(line.split("=", 1) for line in result.stdout.splitlines())
        self.assertEqual(fields["loaded_only"], "1")
        self.assertEqual(
            fields["workspace"],
            str(artifact["projection"]["nodes"][3]["workspace_bytes"]),
        )
        self.assertEqual(fields["correction_rank"], "1")
        self.assertEqual(fields["correction_shape0"], "256")
        self.assertEqual(fields["second_buffer"], "activation.layer.3.ffn_output")

    def test_cpp_loader_rejects_stale_hashes_bad_bindings_and_tensor_drift(
        self,
    ) -> None:
        artifact = self.extract()
        for kwargs in (
            {"artifact_digest": "0" * 64},
            {"plan_digest": "0" * 64},
            {"duplicate_binding": True},
        ):
            with self.subTest(kwargs=kwargs):
                self.assertNotEqual(self.run_loader(artifact, **kwargs).returncode, 0)
        changed = copy.deepcopy(artifact)
        changed["projection"]["nodes"][3]["workspace_bytes"] += 256
        self.assertNotEqual(self.run_loader(changed).returncode, 0)
        changed = copy.deepcopy(artifact)
        changed["projection"]["resident_operands"][1]["shape"] = [1, 256]
        self.assertNotEqual(self.run_loader(changed).returncode, 0)
        changed = encoded(artifact).replace(
            b'"schema_version":1', b'"schema_version":1,"schema_version":1', 1
        )
        self.assertNotEqual(self.run_loader(changed).returncode, 0)

    def test_cpp_loader_never_zeroes_unprovided_external_state(self) -> None:
        plan = copy.deepcopy(self.plan)
        row = next(
            row for row in plan["nodes"] if row["node_id"] == "layer.3.shared_expert"
        )
        row["mutable_state"].append("state.residual")
        result = self.run_loader(self.extract(plan), plan_digest=sha(encoded(plan)))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("explicit fixture-transfer", result.stderr)


if __name__ == "__main__":
    unittest.main()
