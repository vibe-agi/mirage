from __future__ import annotations

import json
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mirage.adapters import glm5_next_compiler
from mirage.adapters.glm5_next_compiler import (
    compile_glm_fp8_expert_package,
    compile_glm_router_image,
    compile_glm_shared_expert_package,
)
from mirage.block_store import PackedBlockStore
from mirage.errors import MirageError
from mirage.inspection import ModelInspection, TensorRecord
from mirage.model import ExpertKey
from mirage.package import verify_execution_package
from mirage.physical import (
    ExpertBlock,
    MaterializationRange,
    PhysicalManifest,
    ShardSummary,
)


def _fixture(root: Path) -> tuple[PhysicalManifest, Path, ExpertKey]:
    source = root / "source"
    source.mkdir()
    config = {
        "architectures": ["Glm5NextForConditionalGeneration"],
        "text_config": {
            "model_type": "glm5_next_text",
            "hidden_size": 4,
            "moe_intermediate_size": 2,
            "n_routed_experts": 8,
            "num_experts_per_tok": 2,
            "routed_scaling_factor": 2.5,
            "norm_topk_prob": True,
            "n_group": 1,
            "topk_group": 1,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [2, 2],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    expert = ExpertKey(3, 7)
    values = (
        ("down_proj.weight_scale_inv", "F32", (2, 1), b"d" * 8),
        ("gate_proj.weight", "F8_E4M3", (2, 4), b"G" * 8),
        ("up_proj.weight_scale_inv", "F32", (1, 2), b"u" * 8),
        ("down_proj.weight", "F8_E4M3", (4, 2), b"D" * 8),
        ("gate_proj.weight_scale_inv", "F32", (1, 2), b"g" * 8),
        ("up_proj.weight", "F8_E4M3", (2, 4), b"U" * 8),
    )
    offset = 0
    payload = bytearray()
    records: list[TensorRecord] = []
    for suffix, dtype, shape, data in values:
        records.append(
            TensorRecord(
                name=f"model.layers.3.mlp.experts.7.{suffix}",
                shard="weights.bin",
                offset=offset,
                storage_bytes=len(data),
                dtype=dtype,
                shape=shape,
                category="routed_expert",
                expert=expert,
            )
        )
        payload.extend(data)
        offset += len(data)
    (source / "weights.bin").write_bytes(payload)
    block = ExpertBlock(expert, "a", len(payload), tuple(records))
    manifest = PhysicalManifest(
        schema_version=1,
        source="fixture",
        model_id="fixture/glm",
        revision="revision",
        layout_sha256="a" * 64,
        ownership_policy="fixture",
        resident_bytes=0,
        auxiliary_bytes=0,
        owners=({"owner": "a", "experts": 1, "resident_bytes": len(payload)},),
        shards=(
            ShardSummary(
                shard="weights.bin",
                file_bytes=len(payload),
                main_expert_bytes=len(payload),
                owners=("a",),
                ranges=1,
            ),
        ),
        ranges=(
            MaterializationRange(
                owner="a",
                shard="weights.bin",
                offset=0,
                length=len(payload),
                tensor_count=len(records),
            ),
        ),
        experts=(block,),
    )
    return manifest, source, expert


def _router_inspection(source: Path, *, weight_dtype: str = "BF16") -> ModelInspection:
    if weight_dtype == "BF16":
        weight = bytes(range(64))
    elif weight_dtype == "F32":
        weight = struct.pack("<32f", *(index / 32 for index in range(32)))
    else:
        raise AssertionError(f"unsupported fixture dtype: {weight_dtype}")
    bias = struct.pack("<8f", *(index / 8 for index in range(8)))
    (source / "router-source.bin").write_bytes(weight + bias)
    records = (
        TensorRecord(
            name="model.layers.3.mlp.gate.weight",
            shard="router-source.bin",
            offset=0,
            storage_bytes=len(weight),
            dtype=weight_dtype,
            shape=(8, 4),
            category="router",
            expert=None,
        ),
        TensorRecord(
            name="model.layers.3.mlp.gate.e_score_correction_bias",
            shard="router-source.bin",
            offset=len(weight),
            storage_bytes=len(bias),
            dtype="F32",
            shape=(8,),
            category="router",
            expert=None,
        ),
    )
    return ModelInspection(
        schema_version=1,
        root=str(source),
        model_id="fixture/glm",
        revision="revision",
        architectures=("Fixture",),
        model_type="fixture_glm",
        quant_method="fp8",
        quant_scope="all",
        hidden_layers=4,
        routed_experts=8,
        experts_per_token=2,
        indexed_tensors=2,
        indexed_storage_bytes=len(weight) + len(bias),
        observed_storage_bytes=len(weight) + len(bias),
        layout_sha256="b" * 64,
        router_content_sha256="",
        categories=(),
        expert_resident_bytes={},
        shard_file_bytes={"router-source.bin": len(weight) + len(bias)},
        tensor_records=records,
        warnings=(),
    )


class ExecutionPackageTest(unittest.TestCase):
    def test_pack_gap_changes_only_physical_block_offsets(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first_key = _fixture(root)
            second_key = ExpertKey(first_key.layer_id, first_key.expert_id + 1)
            first_block = manifest.experts[0]
            second_records = tuple(
                replace(
                    record,
                    name=record.name.replace(
                        f".experts.{first_key.expert_id}.",
                        f".experts.{second_key.expert_id}.",
                    ),
                    expert=second_key,
                )
                for record in first_block.tensors
            )
            second_block = replace(
                first_block, expert=second_key, tensors=second_records
            )
            manifest = replace(manifest, experts=(first_block, second_block))
            output = root / "package"
            result = compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first_key, second_key),
                target_sm="sm_121",
                alignment=64,
                pack_gap_bytes=4096,
            )
            payload = (output / "experts.pack").read_bytes()
            verification = verify_execution_package(output)
        self.assertEqual(result.pack_gap_bytes, 4096)
        self.assertEqual(result.arena_slot_bytes, 64)
        self.assertEqual([item.pack_offset for item in result.blocks], [0, 4160])
        self.assertEqual(payload[64:4160], bytes(4096))
        self.assertEqual(verification.verified_blocks, 2)

    def test_compiler_rejects_wrong_owner_and_target_sm(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            with self.assertRaisesRegex(MirageError, "unavailable for owner"):
                compile_glm_fp8_expert_package(
                    manifest,
                    source,
                    root / "wrong-owner",
                    owner="b",
                    experts=(expert,),
                    target_sm="sm_121",
                    alignment=64,
                )
            with self.assertRaisesRegex(MirageError, "target architecture"):
                compile_glm_fp8_expert_package(
                    manifest,
                    source,
                    root / "wrong-sm",
                    owner="a",
                    experts=(expert,),
                    target_sm="blackwell-ish",
                    alignment=64,
                )

    def test_execution_build_resumes_from_durable_block_and_truncates_tail(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            first = manifest.experts[0]
            second_key = ExpertKey(expert.layer_id, expert.expert_id + 1)
            two_blocks = replace(
                manifest,
                experts=(first, replace(first, expert=second_key)),
            )
            output = root / "package"
            original_write = glm5_next_compiler._write_json_atomic
            writes = 0

            def fail_after_second_block(path, value):
                nonlocal writes
                writes += 1
                if writes == 3:
                    raise OSError("injected receipt interruption")
                return original_write(path, value)

            with (
                patch.object(
                    glm5_next_compiler,
                    "_write_json_atomic",
                    side_effect=fail_after_second_block,
                ),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                compile_glm_fp8_expert_package(
                    two_blocks,
                    source,
                    output,
                    owner="a",
                    experts=(expert, second_key),
                    target_sm="sm_121",
                    alignment=64,
                    checkpoint_blocks=1,
                )
            self.assertEqual((output / "experts.pack.partial").stat().st_size, 128)
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_blocks"], 1)

            result = compile_glm_fp8_expert_package(
                two_blocks,
                source,
                output,
                owner="a",
                experts=(expert, second_key),
                target_sm="sm_121",
                alignment=64,
                checkpoint_blocks=1,
            )
            verification = verify_execution_package(output)
            receipt_exists = (output / "receipt.json").exists()
        self.assertEqual(result.pack_bytes, 128)
        self.assertEqual(verification.verified_blocks, 2)
        self.assertFalse(receipt_exists)

    def test_execution_build_recovers_after_data_publish_before_index(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            original_write = glm5_next_compiler._write_json_atomic

            def fail_index(path, value):
                if path.name == "index.json":
                    raise OSError("injected index publication interruption")
                return original_write(path, value)

            with (
                patch.object(
                    glm5_next_compiler,
                    "_write_json_atomic",
                    side_effect=fail_index,
                ),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                compile_glm_fp8_expert_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(expert,),
                    target_sm="sm_121",
                    alignment=64,
                    checkpoint_blocks=1,
                )
            self.assertTrue((output / "experts.pack").is_file())
            self.assertTrue((output / "receipt.json").is_file())
            self.assertFalse((output / "index.json").exists())
            compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
                checkpoint_blocks=1,
            )
            verification = verify_execution_package(output)
        self.assertEqual(verification.verified_blocks, 1)

    def test_execution_build_cleans_receipt_after_index_publish_crash(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            original_unlink = Path.unlink

            def fail_receipt_unlink(path, *args, **kwargs):
                if path.name == "receipt.json":
                    raise OSError("injected post-index interruption")
                return original_unlink(path, *args, **kwargs)

            with (
                patch.object(
                    Path,
                    "unlink",
                    autospec=True,
                    side_effect=fail_receipt_unlink,
                ),
                self.assertRaisesRegex(OSError, "post-index"),
            ):
                compile_glm_fp8_expert_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(expert,),
                    target_sm="sm_121",
                    alignment=64,
                    checkpoint_blocks=1,
                )
            self.assertTrue((output / "experts.pack").is_file())
            self.assertTrue((output / "index.json").is_file())
            self.assertTrue((output / "receipt.json").is_file())
            result = compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
                checkpoint_blocks=1,
            )
            verification = verify_execution_package(output)
            receipt_exists = (output / "receipt.json").exists()
        self.assertEqual(result.pack_bytes, 64)
        self.assertEqual(verification.verified_blocks, 1)
        self.assertFalse(receipt_exists)

    def test_compiles_shared_expert_as_resident_kernel_block(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, _ = _fixture(root)
            block = manifest.experts[0]
            records = tuple(
                replace(
                    record,
                    name=record.name.replace("experts.7", "shared_experts"),
                    category="shared_expert",
                    expert=None,
                )
                for record in block.tensors
            )
            base = _router_inspection(source)
            inspection = replace(
                base,
                tensor_records=records,
                shard_file_bytes={"weights.bin": 48},
            )
            result = compile_glm_shared_expert_package(
                inspection,
                source,
                root / "shared",
                layer_id=3,
                target_sm="sm_121",
                alignment=64,
            )
            payload = (root / "shared" / "experts.pack").read_bytes()
        self.assertEqual(result.scope, "resident-shared-expert-pilot")
        self.assertEqual(result.owner, "resident")
        self.assertEqual(len(result.blocks), 1)
        self.assertEqual(len(payload), 64)

    def test_generic_verifier_does_not_require_model_specific_view_names(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
            )
            index_path = output / "index.json"
            index = json.loads(index_path.read_text())
            for view_index, view in enumerate(index["blocks"][0]["tensors"]):
                view["role"] = f"adapter_defined_operand_{view_index}"
            index_path.write_text(json.dumps(index))
            result = verify_execution_package(output)
        self.assertEqual(result.verified_tensor_views, 4)

    def test_verifier_requires_explicit_element_strides(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
            )
            index_path = output / "index.json"
            index = json.loads(index_path.read_text())
            index["blocks"][0]["tensors"][0]["element_strides"] = []
            index_path.write_text(json.dumps(index))
            with self.assertRaisesRegex(MirageError, "invalid"):
                verify_execution_package(output)

    def test_router_abi_is_selected_from_detected_storage_dtype(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _, source, _ = _fixture(root)
            inspection = _router_inspection(source, weight_dtype="F32")
            result = compile_glm_router_image(
                inspection,
                source,
                root / "router",
                layer_id=3,
                target_sm="sm_121",
                alignment=64,
            )
        self.assertEqual(result.storage_dtype, "F32")
        self.assertEqual(result.compute_dtype, "F32")
        self.assertEqual(
            result.kernel_abi,
            "glm-sigmoid-topk-router-fp32-fp32acc-v1",
        )

    def test_compiles_resident_router_weight_and_bias_image(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            _, source, _ = _fixture(root)
            inspection = _router_inspection(source)
            output = root / "router"
            result = compile_glm_router_image(
                inspection,
                source,
                output,
                layer_id=3,
                target_sm="sm_121",
                alignment=64,
            )
            payload = (output / "router.bin").read_bytes()
            index = json.loads((output / "router.json").read_text())
        self.assertEqual(len(payload), 128)
        self.assertEqual(result.weight_bytes, 64)
        self.assertEqual(result.bias_offset, 64)
        self.assertEqual(result.bias_bytes, 32)
        self.assertEqual(result.top_k, 2)
        self.assertEqual(result.routed_scaling_factor, 2.5)
        self.assertEqual(index["target_sm"], "sm_121")
        self.assertEqual(index["storage_dtype"], "BF16")
        self.assertEqual(index["compute_dtype"], "F32")
        self.assertEqual(index["accumulation_dtype"], "F32")
        self.assertEqual(
            index["kernel_abi"],
            "glm-sigmoid-topk-router-bf16-fp32acc-v1",
        )

    def test_compiles_checkpoint_tensors_into_fixed_kernel_operand_order(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            result = compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
            )
            payload = (output / "experts.pack").read_bytes()
            encoded = json.loads((output / "index.json").read_text())
            verification = verify_execution_package(output)
            with PackedBlockStore(output, verify_pack=True) as store:
                loaded = store.load(expert)
                store_stats = store.io_snapshot()
        expected = b"G" * 8 + b"U" * 8 + b"D" * 8
        expected += b"g" * 8 + b"u" * 8 + b"d" * 8 + bytes(16)
        self.assertEqual(payload, expected)
        self.assertEqual(result.data_bytes, 48)
        self.assertEqual(result.pack_bytes, 64)
        self.assertEqual(result.arena_slot_bytes, 64)
        self.assertEqual(
            [item.role for item in result.blocks[0].tensors],
            [
                "w13_weight",
                "w2_weight",
                "w13_weight_scale_inv",
                "w2_weight_scale_inv",
            ],
        )
        self.assertEqual(
            [item.block_offset for item in result.blocks[0].tensors],
            [0, 16, 24, 40],
        )
        self.assertEqual(encoded["target_sm"], "sm_121")
        self.assertEqual(encoded["workspace"]["expert_activation_bytes"], 8)
        self.assertEqual(encoded["workspace"]["bytes_per_token"], 64)
        self.assertEqual(verification.blocks, 1)
        self.assertEqual(verification.verified_blocks, 1)
        self.assertEqual(loaded.tensors[0].data, expected)
        self.assertEqual(loaded.tensors[0].dtype, "MIRAGE_EXECUTION_BLOCK_V1")
        self.assertEqual(store_stats.read_calls, 1)

    def test_verifier_rejects_data_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            output = root / "package"
            compile_glm_fp8_expert_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(expert,),
                target_sm="sm_121",
                alignment=64,
            )
            with (output / "experts.pack").open("r+b") as stream:
                stream.seek(0)
                stream.write(b"X")
            with self.assertRaisesRegex(MirageError, "pack sha256"):
                verify_execution_package(output)

    def test_compiler_rejects_tensor_shape_outside_kernel_abi(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, expert = _fixture(root)
            block = manifest.experts[0]
            records = list(block.tensors)
            records[1] = replace(records[1], shape=(8, 1))
            invalid = replace(
                manifest,
                experts=(replace(block, tensors=tuple(records)),),
            )
            with self.assertRaisesRegex(MirageError, "does not match kernel ABI"):
                compile_glm_fp8_expert_package(
                    invalid,
                    source,
                    root / "package",
                    owner="a",
                    experts=(expert,),
                    target_sm="sm_121",
                    alignment=64,
                )


if __name__ == "__main__":
    unittest.main()
