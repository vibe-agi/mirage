from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

from mirage.adapters.glm_moe_dsa_compiler import (
    compile_glm_moe_dsa_fp8_expert_package,
)
from mirage.adapters.glm_moe_dsa_fp8 import (
    combine_deepgemm_scales,
    requantize_fp8_block_weight,
)
from mirage.errors import MirageError
from mirage.inspection import TensorRecord
from mirage.model import ExpertKey
from mirage.package import verify_execution_package
from mirage.physical import (
    ExpertBlock,
    MaterializationRange,
    PhysicalManifest,
    ShardSummary,
)

_HIDDEN = 512
_INTERMEDIATE = 128


def _fp8_values(length: int, seed: int) -> bytes:
    result = bytearray(length)
    for index in range(length):
        value = (index * 73 + seed) % 254
        result[index] = 126 if value == 127 else value
    return bytes(result)


def _scales(rows: int, columns: int, seed: int) -> bytes:
    values = (1.0e-5, 3.0e-5, 1.0e-4, 3.0e-4)
    return struct.pack(
        f"<{rows * columns}f",
        *(values[(index + seed) % len(values)] for index in range(rows * columns)),
    )


def _glm_moe_dsa_fixture(
    root: Path, *, expert_count: int = 1
) -> tuple[PhysicalManifest, Path, tuple[ExpertKey, ...]]:
    source = root / "source"
    source.mkdir()
    config = {
        "architectures": ["GlmMoeDsaForCausalLM"],
        "model_type": "glm_moe_dsa",
        "text_config": {
            "hidden_size": _HIDDEN,
            "moe_intermediate_size": _INTERMEDIATE,
            "n_routed_experts": expert_count,
        },
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
        },
    }
    (source / "config.json").write_text(json.dumps(config))
    entries = (
        (
            "down_proj.weight_scale_inv",
            "F32",
            (_HIDDEN // 128, _INTERMEDIATE // 128),
            lambda seed: _scales(_HIDDEN // 128, _INTERMEDIATE // 128, seed),
        ),
        (
            "gate_proj.weight",
            "F8_E4M3",
            (_INTERMEDIATE, _HIDDEN),
            lambda seed: _fp8_values(_INTERMEDIATE * _HIDDEN, seed),
        ),
        (
            "up_proj.weight_scale_inv",
            "F32",
            (_INTERMEDIATE // 128, _HIDDEN // 128),
            lambda seed: _scales(_INTERMEDIATE // 128, _HIDDEN // 128, seed),
        ),
        (
            "down_proj.weight",
            "F8_E4M3",
            (_HIDDEN, _INTERMEDIATE),
            lambda seed: _fp8_values(_HIDDEN * _INTERMEDIATE, seed),
        ),
        (
            "gate_proj.weight_scale_inv",
            "F32",
            (_INTERMEDIATE // 128, _HIDDEN // 128),
            lambda seed: _scales(_INTERMEDIATE // 128, _HIDDEN // 128, seed),
        ),
        (
            "up_proj.weight",
            "F8_E4M3",
            (_INTERMEDIATE, _HIDDEN),
            lambda seed: _fp8_values(_INTERMEDIATE * _HIDDEN, seed),
        ),
    )
    payload = bytearray()
    blocks: list[ExpertBlock] = []
    keys: list[ExpertKey] = []
    for expert_id in range(expert_count):
        key = ExpertKey(3, expert_id)
        keys.append(key)
        records: list[TensorRecord] = []
        start = len(payload)
        for entry_index, (suffix, dtype, shape, factory) in enumerate(entries):
            value = factory(expert_id * 17 + entry_index + 1)
            records.append(
                TensorRecord(
                    name=f"model.layers.3.mlp.experts.{expert_id}.{suffix}",
                    shard="weights.bin",
                    offset=len(payload),
                    storage_bytes=len(value),
                    dtype=dtype,
                    shape=shape,
                    category="routed_expert",
                    expert=key,
                )
            )
            payload.extend(value)
        blocks.append(
            ExpertBlock(
                expert=key,
                owner="local",
                resident_bytes=len(payload) - start,
                tensors=tuple(records),
            )
        )
    (source / "weights.bin").write_bytes(payload)
    manifest = PhysicalManifest(
        schema_version=1,
        source="fixture",
        model_id="fixture/glm-moe-dsa",
        revision="immutable-fixture",
        layout_sha256="a" * 64,
        ownership_policy="single-owner-fixture",
        resident_bytes=0,
        auxiliary_bytes=0,
        owners=(
            {
                "owner": "local",
                "experts": expert_count,
                "resident_bytes": len(payload),
            },
        ),
        shards=(
            ShardSummary(
                shard="weights.bin",
                file_bytes=len(payload),
                main_expert_bytes=len(payload),
                owners=("local",),
                ranges=1,
            ),
        ),
        ranges=(
            MaterializationRange(
                owner="local",
                shard="weights.bin",
                offset=0,
                length=len(payload),
                tensor_count=expert_count * len(entries),
            ),
        ),
        experts=tuple(blocks),
    )
    return manifest, source, tuple(keys)


class GlmMoeDsaCompilerTest(unittest.TestCase):
    def test_compiles_final_deepgemm_operand_order_layout_and_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, keys = _glm_moe_dsa_fixture(root)
            output = root / "package"
            result = compile_glm_moe_dsa_fp8_expert_package(
                manifest,
                source,
                output,
                owner="local",
                experts=keys,
                target_sm="sm_121",
                alignment=64,
                checkpoint_blocks=1,
            )
            verification = verify_execution_package(output)
            block = result.blocks[0]
            pack = (output / "experts.pack").read_bytes()
            roles = {
                record.name.rsplit(".", 2)[-2]
                + "_"
                + record.name.rsplit(".", 1)[-1]: record
                for record in manifest.experts[0].tensors
            }
            source_bytes = (source / "weights.bin").read_bytes()
            gate = requantize_fp8_block_weight(
                source_bytes[
                    roles["gate_proj_weight"].offset : roles["gate_proj_weight"].offset
                    + roles["gate_proj_weight"].storage_bytes
                ],
                (_INTERMEDIATE, _HIDDEN),
                source_bytes[
                    roles["gate_proj_weight_scale_inv"].offset : roles[
                        "gate_proj_weight_scale_inv"
                    ].offset
                    + roles["gate_proj_weight_scale_inv"].storage_bytes
                ],
                (_INTERMEDIATE // 128, _HIDDEN // 128),
            )
            up = requantize_fp8_block_weight(
                source_bytes[
                    roles["up_proj_weight"].offset : roles["up_proj_weight"].offset
                    + roles["up_proj_weight"].storage_bytes
                ],
                (_INTERMEDIATE, _HIDDEN),
                source_bytes[
                    roles["up_proj_weight_scale_inv"].offset : roles[
                        "up_proj_weight_scale_inv"
                    ].offset
                    + roles["up_proj_weight_scale_inv"].storage_bytes
                ],
                (_INTERMEDIATE // 128, _HIDDEN // 128),
            )
            down = requantize_fp8_block_weight(
                source_bytes[
                    roles["down_proj_weight"].offset : roles["down_proj_weight"].offset
                    + roles["down_proj_weight"].storage_bytes
                ],
                (_HIDDEN, _INTERMEDIATE),
                source_bytes[
                    roles["down_proj_weight_scale_inv"].offset : roles[
                        "down_proj_weight_scale_inv"
                    ].offset
                    + roles["down_proj_weight_scale_inv"].storage_bytes
                ],
                (_HIDDEN // 128, _INTERMEDIATE // 128),
            )
            w13_scale = combine_deepgemm_scales((gate, up))[0]
            expected = gate.weight + up.weight + w13_scale + down.weight + down.scale
        self.assertEqual(
            [view.role for view in block.tensors],
            [
                "w13_weight",
                "w13_weight_scale_inv",
                "w2_weight",
                "w2_weight_scale_inv",
            ],
        )
        self.assertEqual(
            [view.element_strides for view in block.tensors],
            [(_HIDDEN, 1), (1, 2 * _INTERMEDIATE), (_INTERMEDIATE, 1), (1, _HIDDEN)],
        )
        self.assertEqual([len(view.sources) for view in block.tensors], [4, 4, 2, 2])
        self.assertEqual(block.useful_bytes, 199_680)
        self.assertEqual(pack[: block.useful_bytes], expected)
        self.assertEqual(result.arena_slot_bytes, 199_680)
        self.assertEqual(result.kernel_id, "glm_moe_dsa.fp8_routed_expert.v1")
        self.assertEqual(result.quantization_id, "glm-moe-dsa-fp8-block128-e8m0-v1")
        self.assertEqual(verification.verified_tensor_views, 4)

    def test_rejects_wrong_source_block_contract(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, keys = _glm_moe_dsa_fixture(root)
            config = json.loads((source / "config.json").read_text())
            config["quantization_config"]["weight_block_size"] = [64, 128]
            (source / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(MirageError, "requires 128x128"):
                compile_glm_moe_dsa_fp8_expert_package(
                    manifest,
                    source,
                    root / "package",
                    owner="local",
                    experts=keys,
                    target_sm="sm_121",
                )

    def test_rejects_quantization_lookalike_from_another_family(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            manifest, source, keys = _glm_moe_dsa_fixture(root)
            config = json.loads((source / "config.json").read_text())
            config["architectures"] = ["UnrelatedForCausalLM"]
            config["model_type"] = "unrelated"
            (source / "config.json").write_text(json.dumps(config))
            with self.assertRaisesRegex(MirageError, "does not match"):
                compile_glm_moe_dsa_fp8_expert_package(
                    manifest,
                    source,
                    root / "package",
                    owner="local",
                    experts=keys,
                    target_sm="sm_121",
                )


if __name__ == "__main__":
    unittest.main()
