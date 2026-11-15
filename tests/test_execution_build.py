from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from mirage import execution_build
from mirage.errors import MirageError
from mirage.execution_build import (
    CompiledExpertPayload,
    ExecutionBuildContract,
    SourceTensorReader,
    compile_execution_package,
)
from mirage.model import ExpertKey
from mirage.inspection import TensorRecord
from mirage.physical import (
    ExpertBlock,
    MaterializationRange,
    PhysicalManifest,
    ShardSummary,
)
from mirage.package import ExecutionTensorView, verify_execution_package


def _fixture(root: Path) -> tuple[PhysicalManifest, Path, ExpertKey]:
    source = root / "source"
    source.mkdir()
    config = {
        "architectures": ["FixtureMoeForCausalLM"],
        "text_config": {
            "model_type": "fixture_moe_text",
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
        model_id="fixture/moe",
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


def _two_expert_fixture(root: Path):
    manifest, source, first_key = _fixture(root)
    first = manifest.experts[0]
    second_key = ExpertKey(first_key.layer_id, first_key.expert_id + 1)
    second = replace(
        first,
        expert=second_key,
        tensors=tuple(
            replace(
                record,
                name=record.name.replace(
                    f".experts.{first_key.expert_id}.",
                    f".experts.{second_key.expert_id}.",
                ),
                expert=second_key,
            )
            for record in first.tensors
        ),
    )
    return replace(manifest, experts=(first, second)), source, first_key, second_key


def _contract(**updates: object) -> ExecutionBuildContract:
    values: dict[str, object] = {
        "compiler_id": "fixture-compiler-v1",
        "package_kind": "fixture-execution-package",
        "scope": "fixture-experts",
        "config_sha256": "c" * 64,
        "target_sm": "sm_121",
        "kernel_id": "fixture.kernel.v1",
        "kernel_plugin_abi": 1,
        "quantization_id": "fixture.quantization.v1",
        "quantization": {"method": "fixture"},
        "workspace": {"bytes_per_token": 0, "max_tokens": 1},
        "alignment": 64,
        "pack_gap_bytes": 64,
    }
    values.update(updates)
    return ExecutionBuildContract(**values)


class _FixtureCompiler:
    def __init__(self, calls: list[ExpertKey] | None = None) -> None:
        self.calls = calls if calls is not None else []

    def __call__(self, block, source: SourceTensorReader):
        self.calls.append(block.expert)
        loaded = source.read(block.tensors[0])
        payload = loaded.payload[:7]
        return CompiledExpertPayload(
            payload=payload,
            tensors=(
                ExecutionTensorView(
                    role="fixture_weight",
                    block_offset=0,
                    length=len(payload),
                    dtype="U8",
                    shape=(len(payload),),
                    element_strides=(1,),
                    sha256=hashlib.sha256(payload).hexdigest(),
                    sources=(loaded.identity,),
                ),
            ),
        )


class ExecutionBuildTest(unittest.TestCase):
    def test_source_reader_rejects_an_undeclared_tensor_descriptor(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, _ = _two_expert_fixture(root)
            block = next(item for item in manifest.experts if item.expert == first)
            with SourceTensorReader.for_expert_blocks(
                source, manifest, (block,)
            ) as reader:
                undeclared = replace(
                    block.tensors[0],
                    name="undeclared.tensor",
                )
                with self.assertRaisesRegex(MirageError, "was not declared"):
                    reader.read(undeclared)

    def test_build_is_deterministic_verified_and_idempotent(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, second = _two_expert_fixture(root)
            output = root / "package"
            result = compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(second, first),
                contract=_contract(),
                compile_block=_FixtureCompiler(),
                checkpoint_blocks=1,
            )
            verification = verify_execution_package(output)
            no_calls: list[ExpertKey] = []
            repeated = compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first, second),
                contract=_contract(),
                compile_block=_FixtureCompiler(no_calls),
            )
        self.assertEqual(
            tuple(block.expert for block in result.blocks), (first, second)
        )
        self.assertEqual([block.pack_offset for block in result.blocks], [0, 128])
        self.assertEqual(result.pack_bytes, 192)
        self.assertEqual(result.data_bytes, 14)
        self.assertEqual(result.padding_bytes, 178)
        self.assertEqual(verification.verified_blocks, 2)
        self.assertEqual(result.to_dict(), repeated.to_dict())
        self.assertEqual(no_calls, [])

    def test_resume_uses_journal_without_recompiling_durable_blocks(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, second = _two_expert_fixture(root)
            output = root / "package"
            original = execution_build._write_json_atomic
            writes = 0

            def interrupt_receipt(path, value):
                nonlocal writes
                writes += 1
                if path.name == "receipt.json" and writes == 3:
                    raise OSError("injected receipt interruption")
                return original(path, value)

            with (
                patch.object(
                    execution_build,
                    "_write_json_atomic",
                    side_effect=interrupt_receipt,
                ),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                compile_execution_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(first, second),
                    contract=_contract(),
                    compile_block=_FixtureCompiler(),
                    checkpoint_blocks=1,
                )
            receipt = json.loads((output / "receipt.json").read_text())
            self.assertEqual(receipt["completed_blocks"], 1)
            self.assertGreater((output / "experts.pack.partial").stat().st_size, 64)
            resumed_calls: list[ExpertKey] = []
            result = compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first, second),
                contract=_contract(),
                compile_block=_FixtureCompiler(resumed_calls),
                checkpoint_blocks=1,
            )
        self.assertEqual(resumed_calls, [second])
        self.assertEqual(len(result.blocks), 2)

    def test_recovers_after_data_publish_before_index_without_recompile(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, second = _two_expert_fixture(root)
            output = root / "package"
            original = execution_build._write_json_atomic

            def interrupt_index(path, value):
                if path.name == "index.json":
                    raise OSError("injected index interruption")
                return original(path, value)

            with (
                patch.object(
                    execution_build,
                    "_write_json_atomic",
                    side_effect=interrupt_index,
                ),
                self.assertRaisesRegex(OSError, "injected"),
            ):
                compile_execution_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(first, second),
                    contract=_contract(),
                    compile_block=_FixtureCompiler(),
                    checkpoint_blocks=1,
                )
            self.assertTrue((output / "experts.pack").exists())
            self.assertFalse((output / "index.json").exists())
            (source / "weights.bin").unlink()
            resumed_calls: list[ExpertKey] = []
            result = compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first, second),
                contract=_contract(),
                compile_block=_FixtureCompiler(resumed_calls),
            )
        self.assertEqual(resumed_calls, [])
        self.assertEqual(len(result.blocks), 2)

    def test_recovers_after_index_publish_before_cleanup_and_reverifies(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, second = _two_expert_fixture(root)
            output = root / "package"
            with (
                patch.object(
                    execution_build,
                    "verify_execution_package",
                    side_effect=OSError("injected post-index interruption"),
                ),
                self.assertRaisesRegex(OSError, "post-index"),
            ):
                compile_execution_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(first, second),
                    contract=_contract(),
                    compile_block=_FixtureCompiler(),
                    checkpoint_blocks=1,
                )
            self.assertTrue((output / "experts.pack").exists())
            self.assertTrue((output / "index.json").exists())
            self.assertTrue((output / "receipt.json").exists())
            (source / "weights.bin").unlink()
            resumed_calls: list[ExpertKey] = []
            result = compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first, second),
                contract=_contract(),
                compile_block=_FixtureCompiler(resumed_calls),
            )
            self.assertFalse((output / "receipt.json").exists())
            self.assertFalse((output / "blocks.jsonl.partial").exists())
        self.assertEqual(resumed_calls, [])
        self.assertEqual(len(result.blocks), 2)

    def test_existing_package_rejects_changed_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, first, _ = _two_expert_fixture(root)
            output = root / "package"
            compile_execution_package(
                manifest,
                source,
                output,
                owner="a",
                experts=(first,),
                contract=_contract(pack_gap_bytes=0),
                compile_block=_FixtureCompiler(),
            )
            with self.assertRaisesRegex(MirageError, "different contract"):
                compile_execution_package(
                    manifest,
                    source,
                    output,
                    owner="a",
                    experts=(first,),
                    contract=_contract(kernel_id="fixture.other.v1", pack_gap_bytes=0),
                    compile_block=_FixtureCompiler(),
                )


if __name__ == "__main__":
    unittest.main()
