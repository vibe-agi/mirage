from __future__ import annotations

import json
import hashlib
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from mirage.adapters.deepseek_fp4 import DeepseekFp4ExpertSource
from mirage.adapters.deepseek_v41_nvfp4 import DeepseekV41Nvfp4ExpertContract
from mirage.adapters.deepseek_v41_nvfp4_pack import (
    HARDWARE_SM, KERNEL_ID, MIN_PROJECTION_WORKSPACE_BYTES,
    MIN_SLOT_BYTES, QUANTIZATION_ID, DeepseekV41Nvfp4ExpertBlockCompiler,
    load_nvfp4_kernel_layout,
)
from mirage.errors import MirageError
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import TensorRecord
from mirage.model import ExpertKey
from mirage.package import verify_execution_package
from mirage.physical import ExpertBlock, PhysicalManifest, ShardSummary
from mirage.source_reader import SourceTensorReader


# Synthetic CPU fixture for normalized layout admission and packing; no GPU attestation.
LAYOUT = Path(__file__).resolve().parent / 'fixtures/model_metadata/deepseek-v41-nvfp4-source/kernel-layout.synthetic.json'

def _layout_file(directory: str) -> Path:
    value = json.loads(LAYOUT.read_bytes())
    aligned_slot = (MIN_SLOT_BYTES + 4095) // 4096 * 4096
    def projection(rows, columns):
        packed_columns = columns // 2 if rows == 5120 else columns
        return {"weight": {"offset": 0, "shape": [rows, packed_columns], "strides": [packed_columns, 1], "dtype": "NVFP4_PACKED", "bytes": rows * columns // 2},
                "block_scale": {"offset": rows * columns // 2, "shape": [rows, columns // 16], "strides": [columns // 16, 1], "dtype": "U8", "bytes": rows * columns // 16},
                "weight_scale_2": {"offset": 6635520, "shape": [1], "strides": [1], "dtype": "F32", "bytes": 4},
                "input_scale": {"offset": 6635524, "shape": [1], "strides": [1], "dtype": "F32", "bytes": 4}}
    value.update(alignment=4096, slot_bytes=aligned_slot,
                 scratch_bytes=MIN_PROJECTION_WORKSPACE_BYTES,
                 layout_hash_version=2,
                 views={"w1": projection(2304, 5120),
                        "w2": projection(5120, 2304),
                        "w3": projection(2304, 5120)})
    unsigned = dict(value); unsigned.pop('layout_sha256', None)
    value['layout_sha256'] = hashlib.sha256(json.dumps(unsigned, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    path = Path(directory) / 'kernel-layout.json'; path.write_text(json.dumps(value)); return path


def _native_block_fixture(root: Path):
    """One production-sized block with distinct bytes for every source role."""
    key = ExpertKey(0, 0)
    hidden, intermediate = 5120, 2304
    source_tensors = []
    records = []
    raw_file = bytearray()
    pattern = bytes(range(256))
    for projection, rows, columns, seed in (
        ("w1", intermediate, hidden, 11),
        ("w2", hidden, intermediate, 37),
        ("w3", intermediate, hidden, 73),
    ):
        for kind, dtype, shape, payload in (
            ("weight", "U8", (rows, columns // 2),
             (pattern * ((rows * columns // 2 + 255) // 256))[:rows * columns // 2]),
            ("weight_scale", "F8_E4M3", (rows, columns // 16),
             bytes(((index + seed) % 251) + 1 for index in range(rows * columns // 16))),
            ("weight_scale_2", "F32", (), struct.pack("<f", 1.0 + seed / 100.0)),
            ("input_scale", "F32", (), struct.pack("<f", 0.5 + seed / 100.0)),
        ):
            name = f"layers.0.ffn.experts.0.{projection}.{kind}"
            offset = len(raw_file)
            raw_file.extend(payload)
            record = TensorRecord(name, "model-00001-of-00048.safetensors", offset,
                                  len(payload), dtype, shape, "routed_expert", key)
            records.append(record)
            source_tensors.append(DeepseekFp4ExpertSource(f"{projection}.{kind}", key, record))
    shard = "model-00001-of-00048.safetensors"
    (root / shard).write_bytes(raw_file)
    block = ExpertBlock(key, "rank0", len(raw_file), tuple(records))
    source_layout = "a" * 64
    manifest = PhysicalManifest(
        1, str(root), "nvidia/DeepSeek-V4.1-Flash-NVFP4", "3431dde3247c13b5957f682b1e3c6fcae2566079",
        source_layout, "task3-test-owner", len(raw_file), 0,
        ({"owner": "rank0", "experts": 1},),
        (ShardSummary(shard, len(raw_file), len(raw_file), ("rank0",), 1),), (), (block,),
    )
    contract = DeepseekV41Nvfp4ExpertContract(
        hidden, intermediate, 40, 384, 6, 10.0, tuple(source_tensors),
        "b" * 64, source_layout, "c" * 64,
    )
    return manifest, contract, block


class Nvfp4PackageContractTest(unittest.TestCase):
    def test_layout_is_pinned_and_validated(self):
        with tempfile.TemporaryDirectory() as d: layout = load_nvfp4_kernel_layout(_layout_file(d))
        self.assertEqual(layout.code_arch, 'sm_121a')
        self.assertGreaterEqual(MIN_SLOT_BYTES, 19_906_584)
        self.assertEqual(KERNEL_ID, 'deepseek_v41.nvfp4_routed_expert.v1')
        self.assertEqual(QUANTIZATION_ID, 'nvfp4-e2m1-e4m3-group16-w4a4-v1')

    def test_layout_uses_native_w2_orientation(self):
        with tempfile.TemporaryDirectory() as d:
            layout = load_nvfp4_kernel_layout(_layout_file(d))
            self.assertEqual(layout.views["w1"]["weight"]["shape"], [2304, 5120])
            self.assertEqual(layout.views["w1"]["block_scale"]["shape"], [2304, 320])
            self.assertEqual(layout.views["w2"]["weight"]["shape"], [5120, 1152])
            self.assertEqual(layout.views["w2"]["weight"]["strides"], [1152, 1])
            self.assertEqual(layout.views["w2"]["block_scale"]["shape"], [5120, 144])
            self.assertEqual(layout.views["w2"]["block_scale"]["strides"], [144, 1])
            self.assertEqual(layout.views["w1"]["weight"]["bytes"],
                             layout.views["w2"]["weight"]["bytes"])
            self.assertEqual(layout.views["w1"]["block_scale"]["bytes"],
                             layout.views["w2"]["block_scale"]["bytes"])

    def test_legacy_or_canonical_w2_layout_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            path = _layout_file(d)
            value = json.loads(path.read_bytes())
            value["views"]["w2"]["weight"]["shape"] = [2304, 5120]
            value["views"]["w2"]["weight"]["strides"] = [5120, 1]
            unsigned = dict(value); unsigned.pop('layout_sha256', None)
            value['layout_sha256'] = hashlib.sha256(json.dumps(
                unsigned, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            path.write_text(json.dumps(value))
            with self.assertRaises(MirageError): load_nvfp4_kernel_layout(path)

    def test_corrupt_layout_hash_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'kernel-layout.json'
            value = json.loads(_layout_file(directory).read_bytes()); value['layout_sha256'] = '0' * 64
            path.write_text(json.dumps(value))
            with self.assertRaises(MirageError): load_nvfp4_kernel_layout(path)

    def test_layout_above_measured_scratch_is_rejected(self):
        # The measured workspace is part of the rank-plan identity.  A larger
        # producer value must not be accepted by the loader while the planner
        # still accounts the smaller native contract.
        with tempfile.TemporaryDirectory() as directory:
            value = json.loads(_layout_file(directory).read_bytes())
            value['scratch_bytes'] = MIN_PROJECTION_WORKSPACE_BYTES + 256
            unsigned = dict(value); unsigned.pop('layout_sha256', None)
            value['layout_sha256'] = hashlib.sha256(
                json.dumps(unsigned, sort_keys=True, separators=(',', ':')).encode()
            ).hexdigest()
            path = Path(directory) / 'kernel-layout.json'; path.write_text(json.dumps(value))
            with self.assertRaises(MirageError): load_nvfp4_kernel_layout(path)

    def test_nvfp4_block_roundtrip_preserves_all_projection_scales(self):
        """Compile one real-sized block and compare every packed source operand."""
        import importlib.util
        if importlib.util.find_spec("numpy") is None:
            self.skipTest("numpy is not installed")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, contract, block = _native_block_fixture(root)
            layout = load_nvfp4_kernel_layout(_layout_file(directory))
            compiler = DeepseekV41Nvfp4ExpertBlockCompiler(contract, layout)
            with SourceTensorReader.for_expert_blocks(root, manifest, (block,)) as source:
                compiled = compiler(block, source)
            self.assertEqual(len(compiled.payload), 3 * 6_635_528)
            by_name = {tensor.name: tensor for tensor in block.tensors}
            by_role = {item.role: item for item in contract.source_tensors}
            for view in compiled.tensors:
                projection = view.role.split("_", 1)[0]
                if view.role.endswith("weight_fp4"):
                    role = f"{projection}.weight"
                    expected = by_name[by_role[role].tensor.name]
                    self.assertEqual(compiled.payload[view.block_offset:view.block_offset + view.length],
                                     (root / expected.shard).read_bytes()[expected.offset:expected.offset + expected.storage_bytes])
                elif view.role.endswith("scale_e4m3"):
                    role = f"{projection}.weight_scale"
                    expected = by_name[by_role[role].tensor.name]
                    logical = (root / expected.shard).read_bytes()[expected.offset:expected.offset + expected.storage_bytes]
                    rows, columns = ((contract.hidden_size, contract.intermediate_size)
                                     if projection == "w2" else
                                     (contract.intermediate_size, contract.hidden_size))
                    packed = compiled.payload[view.block_offset:view.block_offset + view.length]
                    groups = columns // 16
                    for row in range(rows):
                        for group in range(groups):
                            physical = ((row // 128) * ((columns + 63) // 64) * 512 +
                                        (group // 4) * 512 + (row % 32) * 16 +
                                        ((row % 128) // 32) * 4 + group % 4)
                            self.assertEqual(packed[physical], logical[row * groups + group])
                elif view.role.endswith(("weight_scale_2", "input_scale")):
                    role = f"{projection}.{'weight_scale_2' if view.role.endswith('weight_scale_2') else 'input_scale'}"
                    expected = by_name[by_role[role].tensor.name]
                    self.assertEqual(compiled.payload[view.block_offset:view.block_offset + view.length],
                                     (root / expected.shard).read_bytes()[expected.offset:expected.offset + expected.storage_bytes])
            w2 = {view.role: view for view in compiled.tensors if view.role.startswith("w2_")}
            self.assertEqual(w2["w2_weight_fp4"].shape, (5120, 1152))
            self.assertEqual(w2["w2_weight_fp4"].element_strides, (1152, 1))
            self.assertEqual(w2["w2_scale_e4m3"].shape, (5120, 144))
            self.assertEqual(w2["w2_scale_e4m3"].element_strides, (144, 1))
            self.assertEqual(w2["w2_weight_fp4"].block_offset, 6_635_528)
            output = root / "published"
            build = ExecutionBuildContract(
                "mirage.deepseek_v41.nvfp4.v1", "mirage-expert-execution-package",
                "routed-experts", "b" * 64, HARDWARE_SM, KERNEL_ID, 1,
                QUANTIZATION_ID, {"group_size": 16},
                {"bytes_per_token": layout.scratch_bytes, "max_tokens": 1},
                alignment=layout.alignment,
            )
            result = compile_execution_package(
                manifest, root, output, owner="rank0", experts=(block.expert,),
                contract=build, compile_block=compiler,
            )
            self.assertEqual(result.arena_slot_bytes, layout.slot_bytes)
            self.assertEqual(verify_execution_package(output).verified_blocks, 1)

    def test_nvfp4_rank_plan_selects_distinct_kernel(self):
        """The native expert union changes only routed expert kernel/quantization."""
        from tests.test_deepseek_v41_rank_package import DeepseekV41RankPackageTest
        DeepseekV41RankPackageTest.setUpClass()
        self.addCleanup(DeepseekV41RankPackageTest.tearDownClass)
        legacy = DeepseekV41RankPackageTest.contract
        baseline = DeepseekV41RankPackageTest.plans[0]
        native_expert = DeepseekV41Nvfp4ExpertContract(
            5120, 2304, 40, 384, 6, 10.0, (), legacy.config_canonical_sha256,
            legacy.source_layout_sha256, "c" * 64,
        )
        native = replace(legacy, expert=native_expert)
        from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
        plan = compile_deepseek_v41_rank_plan(
            native, tp_rank=0, model_id=baseline["identity"]["model_id"],
            revision=baseline["identity"]["revision"],
            tokenizer_sha256=baseline["identity"]["tokenizer_sha256"], max_positions=131_072,
        )
        self.assertNotEqual(
            {node["kernel_id"] for node in baseline["nodes"] if node["node_kind"] == "routed-expert"},
            {node["kernel_id"] for node in plan["nodes"] if node["node_kind"] == "routed-expert"},
        )
        self.assertEqual(
            {node["kernel_id"] for node in plan["nodes"] if node["node_kind"] == "routed-expert"},
            {KERNEL_ID},
        )
        self.assertEqual({domain["quantization_id"] for domain in plan["routed_domains"]}, {QUANTIZATION_ID})
        self.assertEqual(
            {(domain["expert_id_start"], domain["expert_count"],
              domain["owned_expert_start"], domain["owned_expert_count"])
             for domain in plan["routed_domains"]},
            {(0, 384, 0, 192)},
        )
        # The native routed node publishes an FP32 owner partial.  ffn_finish
        # consumes that same buffer after TP2 FP32 all-reduce and only then
        # casts the routed-plus-shared branch to BF16.
        buffers = {item["buffer_id"]: item for item in plan["buffers"]}
        routed_nodes = [node for node in plan["nodes"] if node["node_kind"] == "routed-expert"]
        self.assertEqual(len(routed_nodes), 40)
        for expert in routed_nodes:
            routed_id = expert["outputs"][0]
            routed = buffers[routed_id]
            self.assertEqual(
                (routed["dtype"], routed["shape"], routed["element_strides"], routed["bytes"]),
                ("fp32", [1, 5120], [5120, 1], 5120 * 4),
            )
            layer = expert["node_id"].split(".")[1]
            finish = next(node for node in plan["nodes"]
                          if node["node_id"] == f"layer.{layer}.ffn_finish")
            self.assertEqual(finish["inputs"][1], routed_id)
        self.assertEqual(plan["identity"]["accumulation_dtype"], "fp32")

    def test_corrupt_or_partial_source_never_publishes(self):
        """A missing acquisition receipt or a changed pinned file leaves no stage."""
        from runtime.experiments.deepseek_v41.nvfp4.build_package import build_package
        with tempfile.TemporaryDirectory() as directory:
            root, output = Path(directory) / "source", Path(directory) / "package"
            root.mkdir()
            with self.assertRaises(MirageError):
                build_package(root, _layout_file(directory), 0, output)
            self.assertFalse(output.exists())
            from runtime.experiments.deepseek_v41.nvfp4.acquire import _authoritative_files, _verify_pinned_file
            expected = _authoritative_files()["config.json"]
            config = root / "config.json"
            config.write_bytes(b"partial")
            with self.assertRaises(MirageError):
                _verify_pinned_file(config, "config.json", expected)
            self.assertFalse(output.exists())

    def test_old_rank_plan_is_unchanged(self):
        """The native branch must preserve byte-for-byte legacy rank plans."""
        from tests.test_deepseek_v41_rank_package import DeepseekV41RankPackageTest
        DeepseekV41RankPackageTest.setUpClass()
        self.addCleanup(DeepseekV41RankPackageTest.tearDownClass)
        from mirage.adapters.deepseek_v41_plan import compile_deepseek_v41_rank_plan
        expected = DeepseekV41RankPackageTest.plans[1]
        actual = compile_deepseek_v41_rank_plan(
            DeepseekV41RankPackageTest.contract, tp_rank=1,
            model_id=expected["identity"]["model_id"], revision=expected["identity"]["revision"],
            tokenizer_sha256=expected["identity"]["tokenizer_sha256"], max_positions=131_072,
        )
        self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
