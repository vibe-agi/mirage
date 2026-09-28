"""Bounded source closure with the original full checkpoint inventory intact."""

import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from test_resident_build import _glm_fixture

from mirage.adapters.glm_moe_dsa_resident import (
    _derive_recipes,
    _load_config,
    compile_glm_moe_dsa_fp8_resident_package,
)
from mirage.errors import MirageError
from mirage.inspection import TensorRecord


def fixture(root):
    plan_path, source, inspection, _ = _glm_fixture(root)
    plan = json.loads(plan_path.read_bytes())
    plan["identity"]["graph_variant"] = "base-text-greedy-no-mtp-prefix-1-v1"
    config_path = source / "config.json"
    config = json.loads(config_path.read_bytes())
    config.update(
        num_hidden_layers=2,
        indexer_types=["full", "shared"],
        mlp_layer_types=["dense", "sparse"],
    )
    config_path.write_text(json.dumps(config))
    data = bytearray((source / "weights.bin").read_bytes())
    records = list(inspection.tensor_records)
    for name, view, shape in (
        ("model.norm.weight", "resident.final_norm.gamma", [128]),
        ("lm_head.weight", "resident.lm_head.weight", [2, 128]),
        ("model.layers.1.input_layernorm.weight", None, [128]),
    ):
        payload = b"\x80\x3f" * (128 if len(shape) == 1 else 256)
        records.append(
            TensorRecord(
                name=name,
                shard="weights.bin",
                offset=len(data),
                storage_bytes=len(payload),
                dtype="BF16",
                shape=tuple(shape),
                category="other",
                expert=None,
            )
        )
        data.extend(payload)
        if view is not None:
            plan["resident_operands"].append(
                {
                    "view_id": view,
                    "dtype": "bf16",
                    "element_bytes": 2,
                    "shape": shape,
                    "element_strides": [1] if len(shape) == 1 else [128, 1],
                    "bytes": len(payload),
                }
            )
            plan["nodes"][-1]["resident_views"].append(view)
    (source / "weights.bin").write_bytes(data)
    plan_path.write_text(json.dumps(plan))
    inspection = replace(
        inspection,
        hidden_layers=2,
        tensor_records=tuple(records),
        indexed_tensors=len(records),
        indexed_storage_bytes=len(data),
        observed_storage_bytes=len(data),
        shard_file_bytes={"weights.bin": len(data)},
    )
    return plan_path, plan, source, inspection


class PrefixResidentTest(unittest.TestCase):
    def test_prefix_build_preserves_full_source_identity_and_is_resumable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plan_path, plan, source, inspection = fixture(root)
            before = copy.deepcopy(inspection)
            recipes = _derive_recipes(plan, inspection, _load_config(source))
            used = {record.name for recipe in recipes for record in recipe.sources}
            self.assertEqual(
                used, {record.name for record in inspection.tensor_records[:-1]}
            )
            result = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan_path,
                source,
                root / "built",
                checkpoint_recipes=1,
            )
            replay = compile_glm_moe_dsa_fp8_resident_package(
                inspection,
                plan_path,
                source,
                root / "built",
                checkpoint_recipes=1,
            )
            self.assertEqual(result, replay)
            self.assertEqual(inspection, before)
            self.assertEqual(inspection.hidden_layers, 2)
            self.assertEqual(
                plan["identity"]["source_layout_sha256"], inspection.layout_sha256
            )

    def test_prefix_scope_rejects_bad_counts_missing_globals_and_layer_holes(self):
        with tempfile.TemporaryDirectory() as directory:
            _, plan, source, inspection = fixture(Path(directory))
            variants = [
                "base-text-greedy-no-mtp-prefix-0-v1",
                "base-text-greedy-no-mtp-prefix-01-v1",
                "base-text-greedy-no-mtp-prefix-2-v1",
                "base-text-greedy-no-mtp-prefix-999-v1",
                "base-text-greedy-no-mtp-prefix-true-v1",
                "base-text-greedy-no-mtp-prefix-1-v2",
            ]
            for variant in variants:
                changed = copy.deepcopy(plan)
                changed["identity"]["graph_variant"] = variant
                with self.subTest(variant=variant), self.assertRaises(MirageError):
                    _derive_recipes(changed, inspection, _load_config(source))
            for view_id in (
                "resident.embedding.weight",
                "resident.final_norm.gamma",
                "resident.lm_head.weight",
                "resident.layer.0",
            ):
                changed = copy.deepcopy(plan)
                changed["resident_operands"] = [
                    row
                    for row in changed["resident_operands"]
                    if not row["view_id"].startswith(view_id)
                ]
                with self.subTest(view=view_id), self.assertRaises(MirageError):
                    _derive_recipes(changed, inspection, _load_config(source))

    def test_full_closure_and_unknown_source_rejection_are_not_weakened(self):
        with tempfile.TemporaryDirectory() as directory:
            _, plan, source, inspection = fixture(Path(directory))
            changed = copy.deepcopy(plan)
            changed["identity"]["graph_variant"] = "base-text-greedy-no-mtp-v1"
            with self.assertRaisesRegex(MirageError, "inventory closure"):
                _derive_recipes(changed, inspection, _load_config(source))
            for name in (
                "model.unknown.weight",
                "model.layers.0.unknown.weight",
                "model.layers.2.input_layernorm.weight",
                "model.layers.01.input_layernorm.weight",
                "model.layers.-1.input_layernorm.weight",
            ):
                changed_inventory = replace(
                    inspection,
                    tensor_records=(
                        *inspection.tensor_records[:-1],
                        replace(inspection.tensor_records[-1], name=name),
                    ),
                )
                with (
                    self.subTest(source=name),
                    self.assertRaisesRegex(MirageError, "inventory closure"),
                ):
                    _derive_recipes(plan, changed_inventory, _load_config(source))


if __name__ == "__main__":
    unittest.main()
