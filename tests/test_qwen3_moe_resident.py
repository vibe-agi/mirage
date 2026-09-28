from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import struct
import tempfile
import time
import unittest
from dataclasses import replace
from pathlib import Path

from test_model_package import _plan
from test_qwen3_moe_compiler import _fixture as expert_fixture

from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.adapters.qwen3_moe_resident import compile_qwen3_moe_resident_package
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model_package import validate_model_plan, verify_resident_package


def fixture(root: Path):
    """Real tiny safetensors/family, not a fake reader or a native model Oracle."""
    source = root / "source"
    original, _, payloads = expert_fixture(source)
    values = {}
    pattern = struct.pack("<4f", 1.00390625, 1.01171875, -0.0, 0.5)
    fp8 = {"q": ("7e38b800", 1.0), "k": ("7e40c080", 2.0),
           "v": ("7e48c800", 4.0), "o": ("7e50d080", 0.5)}
    for item in original.source_tensors:
        record = item.tensor
        dtype, payload = record.dtype, payloads[record.name]
        if item.expert_id is None:
            if item.role.startswith("attention."):
                projection = item.role.split(".")[1]
                codes, scale = fp8[projection]
                payload = (bytes.fromhex(codes) * (math.prod(record.shape) // 4)
                           if item.role.endswith("weight") else
                           struct.pack("<f", scale) * math.prod(record.shape))
            elif item.role == "q_norm.weight":
                dtype = "BF16"
                payload = bytes.fromhex("803f00bf00800000") * (math.prod(record.shape) // 4)
            else:
                payload = pattern * (math.prod(record.shape) // 4)
        values[record.name] = dtype, record.shape, payload
    header, data = {}, bytearray()
    for name, (dtype, shape, payload) in values.items():
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(data), len(data) + len(payload)]}
        data.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(data)}, "weight_map": {name: "model.safetensors" for name in values}}))
    inspection = replace(inspect_model(source, hash_router=False),
                         model_id="fixture/Qwen3-MoE", revision="fixture-resident-revision")
    contract = inspect_qwen3_moe_fp8(json.loads((source / "config.json").read_bytes()), inspection)
    plan = copy.deepcopy(_plan())
    plan["identity"].update(model_id=inspection.model_id, revision=inspection.revision,
                            source_layout_sha256=inspection.layout_sha256,
                            graph_variant="fixture-qwen3-resident-build")
    plan["limits"].update(max_positions=64, vocab_size=8)
    plan["routed_domains"][0].update(layer_id=0, top_k=2)
    for buffer in plan["buffers"]:
        if buffer["buffer_id"] in {"route_ids", "route_weights"}:
            buffer.update(shape=[1, 2], element_strides=[2, 1], bytes=8)
    operands = []

    def view(name, shape, dtype="bf16", strides=None):
        width = 1 if dtype == "fp8_e4m3" else 4 if dtype == "int32" else 2
        strides = strides or [math.prod(shape[i + 1:]) for i in range(len(shape))]
        operands.append({"view_id": "resident." + name, "dtype": dtype, "element_bytes": width,
                         "shape": shape, "element_strides": strides, "bytes": math.prod(shape) * width})

    view("embedding.weight", [8, 256])
    for role, shape in (("input_norm.weight", [256]), ("post_attention_norm.weight", [256]),
                        ("q_norm.weight", [128]), ("k_norm.weight", [128]), ("router.weight", [2, 256])):
        view("layer.0." + role, shape)
    view("layer.0.attention.qkv.weight", [768, 256], "fp8_e4m3")
    view("layer.0.attention.qkv.inverse_scale", [768, 1], "int32", [1, 768])
    view("layer.0.attention.o.weight", [256, 512], "fp8_e4m3")
    view("layer.0.attention.o.inverse_scale", [256, 1], "int32", [1, 256])
    view("final_norm.weight", [256])
    view("lm_head.weight", [8, 256])
    view("rope.cos_sin_cache", [64, 128])
    plan["resident_operands"] = operands
    for node in plan["nodes"]:
        node["resident_views"] = []
    plan["nodes"][0]["resident_views"] = [view["view_id"] for view in operands]
    validate_model_plan(plan)  # A legal generic Plan, not a registered Qwen engine.
    plan_path = root / "plan.json"
    plan_path.write_text(json.dumps(plan))
    rope = root / "external-cuda-table.bin"
    # Opaque external-artifact stand-in; no CPU sin/cos and no GPU numeric claim.
    rope.write_bytes(bytes.fromhex("11335577") * (64 * 128 // 2))
    provenance = {"producer_device": "cuda:0", "producer": "external-artifact-fixture",
                  "source_sha256": {"fixture-producer": "d" * 64}, "fixture_only": True}
    return source, inspection, contract, plan_path, plan, values, rope, provenance


class Qwen3ResidentBuildTest(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        (self.source, self.inspection, self.contract, self.plan_path, self.plan,
         self.values, self.rope, self.provenance) = fixture(self.root)

    def build(self, **changes):
        arguments = {"rope_table_path": self.rope,
                     "rope_table_sha256": hashlib.sha256(self.rope.read_bytes()).hexdigest(),
                     "rope_provenance": self.provenance, "checkpoint_recipes": 1}
        arguments.update(changes)
        return compile_qwen3_moe_resident_package(self.contract, self.inspection, self.plan_path,
            self.source, self.root / "package", **arguments)

    def test_real_reader_generic_build_preserves_exact_bytes_layout_sources_and_plan(self):
        package = self.build()
        verified = verify_resident_package(self.root / "package")
        self.assertEqual(verified.verified_views, 13)
        views = {view["view_id"]: view for view in package["views"]}
        pack = (self.root / "package/resident.pack").read_bytes()

        def body(name):
            view = views["resident." + name]
            return pack[view["offset"]:view["offset"] + view["length"]]

        self.assertEqual(body("embedding.weight"), bytes.fromhex("803f823f0080003f") * (8 * 256 // 4))
        self.assertEqual(body("layer.0.q_norm.weight"), self.values["model.layers.0.self_attn.q_norm.weight"][2])
        expected_qkv = b"".join(self.values[f"model.layers.0.self_attn.{name}_proj.weight"][2] for name in ("q", "k", "v"))
        self.assertEqual(body("layer.0.attention.qkv.weight"), expected_qkv)
        self.assertEqual(body("layer.0.attention.qkv.inverse_scale"),
                         bytes.fromhex("7f7f0000") * 512 + bytes.fromhex("80800000") * 128 + bytes.fromhex("81810000") * 128)
        self.assertEqual(body("layer.0.attention.o.inverse_scale"), bytes.fromhex("7e7e7e7e") * 256)
        self.assertEqual(body("rope.cos_sin_cache"), self.rope.read_bytes())
        self.assertEqual(views["resident.layer.0.attention.qkv.inverse_scale"]["element_strides"], [1, 768])
        self.assertEqual(len(views["resident.layer.0.attention.qkv.weight"]["sources"]), 6)
        self.assertEqual(len(views["resident.layer.0.attention.o.weight"]["sources"]), 2)
        self.assertEqual(views["resident.rope.cos_sin_cache"]["sources"], [])
        self.assertEqual(package["plan_sha256"], hashlib.sha256(self.plan_path.read_bytes()).hexdigest())
        records = {record.name: record for record in self.inspection.tensor_records}
        for view in package["views"]:
            for identity in view["sources"]:
                record = records[identity["name"]]
                self.assertEqual((identity["shard"], identity["offset"], identity["length"], identity["sha256"]),
                                 (record.shard, record.offset, record.storage_bytes,
                                  hashlib.sha256(self.values[record.name][2]).hexdigest()))

    def test_plan_full_closure_precision_topology_and_pair_order_fail_before_publication(self):
        def missing(plan):
            plan["resident_operands"].pop()
            plan["nodes"][0]["resident_views"].pop()

        def altered_scale(plan):
            value = next(v for v in plan["resident_operands"] if v["view_id"].endswith("qkv.inverse_scale"))
            value.update(shape=[384, 2], element_strides=[1, 384])  # Same byte length, wrong final layout.

        def separate_pair(plan):
            values = plan["resident_operands"]
            index = next(i for i, v in enumerate(values) if v["view_id"].endswith("qkv.weight"))
            values[index + 1], values[index + 2] = values[index + 2], values[index + 1]

        for label, change in (
            ("missing global", missing),
            ("scale layout", altered_scale),
            ("split atomic pair", separate_pair),
            ("foreign source layout", lambda p: p["identity"].update(source_layout_sha256="e" * 64)),
            ("wrong source revision", lambda p: p["identity"].update(revision="other")),
            ("wrong precision", lambda p: p["identity"].update(compute_dtype="fp32")),
            ("wrong layer", lambda p: p["routed_domains"][0].update(layer_id=1)),
            ("wrong vocabulary", lambda p: p["limits"].update(vocab_size=9)),
        ):
            with self.subTest(label=label):
                value = copy.deepcopy(self.plan)
                change(value)
                self.plan_path.write_text(json.dumps(value))
                with self.assertRaises(MirageError):
                    self.build()
                self.assertFalse((self.root / "package").exists())

    def test_adapter_follows_generic_plan_order_including_early_rope(self):
        order = ["resident.embedding.weight", "resident.rope.cos_sin_cache",
                 "resident.layer.0.input_norm.weight", "resident.layer.0.attention.qkv.weight",
                 "resident.layer.0.attention.qkv.inverse_scale", "resident.layer.0.q_norm.weight",
                 "resident.layer.0.k_norm.weight", "resident.layer.0.attention.o.weight",
                 "resident.layer.0.attention.o.inverse_scale", "resident.layer.0.post_attention_norm.weight",
                 "resident.layer.0.router.weight", "resident.final_norm.weight", "resident.lm_head.weight"]
        views = {view["view_id"]: view for view in self.plan["resident_operands"]}
        self.plan["resident_operands"] = [views[name] for name in order]
        self.plan_path.write_text(json.dumps(self.plan))
        self.assertEqual([view["view_id"] for view in self.build()["views"]], order)

    def test_rope_requires_exact_external_bytes_cuda_provenance_and_regular_fd(self):
        fifo = self.root / "table.fifo"
        os.mkfifo(fifo)
        for changes in (
            {"rope_table_sha256": "0" * 64},
            {"rope_table_sha256": "bad"},
            {"rope_table_path": fifo},
            {"rope_table_path": self.root},
            {"rope_table_path": None},
            {"rope_provenance": {}},
            {"rope_provenance": {**self.provenance, "producer_device": "cpu"}},
            {"rope_provenance": {**self.provenance, "source_sha256": {"tool": "bad"}}},
            {"rope_provenance": {**self.provenance, "extra": float("nan")}},
        ):
            start = time.monotonic()
            with self.subTest(changes=changes), self.assertRaises(MirageError):
                self.build(**changes)
            self.assertLess(time.monotonic() - start, 1.0, "artifact FD admission must not wait for a FIFO writer")
            self.assertFalse((self.root / "package").exists())
        self.rope.write_bytes(b"short")
        with self.assertRaises(MirageError):
            self.build()

    def test_generic_idempotence_and_external_rope_identity_are_preserved(self):
        first = self.build()
        pack = (self.root / "package/resident.pack").read_bytes()
        (self.source / "model.safetensors").unlink()
        self.assertEqual(self.build(), first)  # Shared builder verifies final data without reopening sources.
        with self.assertRaises(MirageError):
            self.build(rope_provenance={**self.provenance, "producer": "another-admitted-producer"})
        changed = bytearray(self.rope.read_bytes())
        changed[0] ^= 1
        self.rope.write_bytes(changed)
        with self.assertRaises(MirageError):
            self.build()
        self.assertEqual((self.root / "package/resident.pack").read_bytes(), pack)

    def test_source_contract_and_reader_shape_or_payload_fail_closed(self):
        self.contract = replace(self.contract, qkv_segments=tuple(reversed(self.contract.qkv_segments)))
        with self.assertRaises(MirageError):
            self.build()
        self.contract = replace(self.contract, qkv_segments=tuple(reversed(self.contract.qkv_segments)))
        original = self.contract
        swapped = []
        for item in original.source_tensors:
            role = item.role
            if item.expert_id is None and role.startswith("attention.k."):
                role = role.replace("attention.k.", "attention.v.")
            elif item.expert_id is None and role.startswith("attention.v."):
                role = role.replace("attention.v.", "attention.k.")
            swapped.append(replace(item, role=role))
        self.contract = replace(original, source_tensors=tuple(swapped))
        with self.assertRaises(MirageError):
            self.build()
        self.contract = original
        record = next(item.tensor for item in self.contract.source_tensors
                      if item.layer_id == 0 and item.expert_id is None and item.role == "attention.q.scale")
        with (self.source / record.shard).open("r+b") as stream:
            stream.seek(record.offset)
            stream.write(struct.pack("<f", 0.0))
        with self.assertRaises(MirageError):
            self.build()
        self.assertFalse((self.root / "package/index.json").exists())


if __name__ == "__main__":
    unittest.main()
