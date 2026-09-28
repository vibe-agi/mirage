from __future__ import annotations

import hashlib
import json
import math
import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.package import verify_execution_package
from mirage.physical import build_physical_manifest
from mirage.source_reader import SourceTensorReader


def _fixture(root: Path, *, hidden: int = 256, intermediate: int = 128):
    """Complete tiny source family with hand-checkable nonzero Expert bytes."""
    root.mkdir()
    config = {
        "architectures": ["Qwen3MoeForCausalLM"], "model_type": "qwen3_moe",
        "hidden_size": hidden, "moe_intermediate_size": intermediate,
        "num_hidden_layers": 1, "num_experts": 2, "num_experts_per_tok": 2,
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 128,
        "vocab_size": 8, "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0, "rope_scaling": None,
        "hidden_act": "silu", "attention_bias": False, "use_sliding_window": False,
        "sliding_window": None, "decoder_sparse_step": 1, "mlp_only_layers": [],
        "norm_topk_prob": True, "tie_word_embeddings": False, "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8", "fmt": "e4m3", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head", "model.layers.0.input_layernorm",
                                       "model.layers.0.mlp.gate", "model.layers.0.post_attention_layernorm"],
        },
    }
    tensors = {}

    def add(name, dtype, shape, payload=None):
        size = math.prod(shape) * (1 if dtype == "F8_E4M3" else 4)
        tensors[name] = (dtype, shape, bytes(size) if payload is None else payload)

    for name, shape in (
        ("model.embed_tokens.weight", (8, hidden)), ("lm_head.weight", (8, hidden)),
        ("model.norm.weight", (hidden,)), ("model.layers.0.input_layernorm.weight", (hidden,)),
        ("model.layers.0.post_attention_layernorm.weight", (hidden,)),
        ("model.layers.0.self_attn.q_norm.weight", (128,)),
        ("model.layers.0.self_attn.k_norm.weight", (128,)),
        ("model.layers.0.mlp.gate.weight", (2, hidden)),
    ):
        add(name, "F32", shape)
    for projection, shape in (("q", (512, hidden)), ("k", (128, hidden)),
                              ("v", (128, hidden)), ("o", (hidden, 512))):
        base = f"model.layers.0.self_attn.{projection}_proj"
        add(base + ".weight", "F8_E4M3", shape)
        add(base + ".weight_scale_inv", "F32", tuple(math.ceil(v / 128) for v in shape))

    patterns = {"gate": ("7e38b800", "7e50d000"),
                "up": ("7e40c080", "7e58d880"), "down": ("7e48c800", "7e60e000")}
    scales = {"gate": (1.0, 2.0), "up": (4.0, 8.0), "down": (0.5, 16.0)}
    for expert in range(2):
        for projection, shape in (("gate", (intermediate, hidden)), ("up", (intermediate, hidden)),
                                  ("down", (hidden, intermediate))):
            base = f"model.layers.0.mlp.experts.{expert}.{projection}_proj"
            pattern = bytes.fromhex(patterns[projection][expert])
            add(base + ".weight", "F8_E4M3", shape, pattern * (math.prod(shape) // 4))
            scale_shape = tuple(math.ceil(v / 128) for v in shape)
            values = scales[projection][::1 if expert == 0 else -1]
            payload = b"".join(struct.pack("<f", values[i % 2]) for i in range(math.prod(scale_shape)))
            add(base + ".weight_scale_inv", "F32", scale_shape, payload)

    header, data = {}, bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(data), len(data) + len(payload)]}
        data.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard = "model.safetensors"
    (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(data)}, "weight_map": {name: shard for name in tensors},
    }))
    inspection = inspect_model(root, hash_router=False)
    contract = inspect_qwen3_moe_fp8(config, inspection)
    manifest = build_physical_manifest(inspection, plan_expert_ownership(inspection, ("fixture-owner",)))
    return contract, manifest, {name: value[2] for name, value in tensors.items()}


def _fixture_build_contract(source: Path) -> ExecutionBuildContract:
    # Test-only metadata. No production Qwen kernel or workspace is qualified.
    return ExecutionBuildContract(
        compiler_id="qwen3-fixture-block-compiler-v1", package_kind="fixture-execution-package",
        scope="fixture-experts", config_sha256=hashlib.sha256((source / "config.json").read_bytes()).hexdigest(),
        target_sm="sm_121", kernel_id="qwen3_moe.fixture_block_layout.v1", kernel_plugin_abi=1,
        quantization_id="qwen3-fixture-block128-ue8m0-v1",
        quantization={"method": "fixture-fp8-finalization", "fixture_only": True},
        workspace={"bytes_per_token": 0, "max_tokens": 1, "fixture_only": True},
        alignment=4096, pack_gap_bytes=4096,
    )


class Qwen3MoeCompilerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.source = self.root / "source"
        self.contract, self.manifest, self.payloads = _fixture(self.source)

    def test_generic_build_publishes_exact_final_operands_and_source_identities(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        output = self.root / "package"
        result = compile_execution_package(
            self.manifest, self.source, output, owner="fixture-owner", experts=(ExpertKey(0, 0),),
            contract=_fixture_build_contract(self.source),
            compile_block=Qwen3MoeFp8BlockCompiler(self.contract), checkpoint_blocks=1,
        )
        verification = verify_execution_package(output)
        block = result.blocks[0]
        # Each source block contains +/-448 and exact power-of-two scales, so
        # finalization preserves weight codes. Expected scale bytes are literal
        # little-endian exponent packs, not calls to the finalizer under test.
        expected = (
            bytes.fromhex("7e38b800") * 8192 + bytes.fromhex("7e40c080") * 8192
            + bytes.fromhex("7f800000") * 128 + bytes.fromhex("81820000") * 128
            + bytes.fromhex("7e48c800") * 8192
            + bytes.fromhex("7e000000") * 128 + bytes.fromhex("83000000") * 128
        )
        self.assertEqual((output / "experts.pack").read_bytes(), expected + bytes(2048))
        self.assertEqual((block.useful_bytes, block.stored_bytes, block.padding_bytes), (100352, 102400, 2048))
        self.assertEqual(
            [(v.role, v.block_offset, v.length, v.dtype, v.shape, v.element_strides) for v in block.tensors],
            [("w13_weight", 0, 65536, "F8_E4M3", (256, 256), (256, 1)),
             ("w13_weight_scale_inv", 65536, 1024, "I32", (256, 1), (1, 256)),
             ("w2_weight", 66560, 32768, "F8_E4M3", (256, 128), (128, 1)),
             ("w2_weight_scale_inv", 99328, 1024, "I32", (256, 1), (1, 256))],
        )
        self.assertEqual([len(v.sources) for v in block.tensors], [4, 4, 2, 2])
        actual_sources = {identity.name: identity for view in block.tensors for identity in view.sources}
        for record in self.manifest.experts[0].tensors:
            identity = actual_sources.pop(record.name)
            self.assertEqual((identity.shard, identity.offset, identity.length, identity.sha256),
                             (record.shard, record.offset, record.storage_bytes,
                              hashlib.sha256(self.payloads[record.name]).hexdigest()))
        self.assertEqual(actual_sources, {})
        self.assertEqual(verification.verified_tensor_views, 4)
        self.assertEqual(result.kernel_id, "qwen3_moe.fixture_block_layout.v1")

    def test_compilation_rejects_blocks_not_identical_to_detected_source_descriptors(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        first, second = self.manifest.experts
        changed = replace(first.tensors[0], offset=first.tensors[0].offset + 4)
        bool_shape = (first.tensors[0], replace(first.tensors[1], shape=(True, 2))) + first.tensors[2:]
        variants = {
            "missing source": replace(first, tensors=first.tensors[:-1]),
            "extra source": replace(first, tensors=first.tensors + (first.tensors[0],)),
            "duplicate source": replace(first, tensors=first.tensors[:-1] + (first.tensors[0],)),
            "different Expert": replace(first, tensors=second.tensors),
            "changed physical identity": replace(first, tensors=(changed,) + first.tensors[1:]),
            "bool shape": replace(first, tensors=bool_shape),
            "wrong source byte total": replace(first, resident_bytes=first.resident_bytes + 1),
            "unknown Expert": replace(first, expert=ExpertKey(0, 8)),
            "bool Expert ID": replace(second, expert=ExpertKey(0, True)),
        }
        compiler = Qwen3MoeFp8BlockCompiler(self.contract)
        with SourceTensorReader.for_expert_blocks(self.source, self.manifest, self.manifest.experts) as reader:
            for label, block in variants.items():
                with self.subTest(label=label):
                    with self.assertRaises(MirageError):
                        compiler(block, reader)

    def test_selected_finalizer_explicitly_rejects_partial_source_blocks(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        contract, _, _ = _fixture(self.root / "partial-source", hidden=192)
        self.assertEqual(contract.hidden_size, 192)  # Source-family inspection is valid.
        with self.assertRaisesRegex(MirageError, "partial.*128|128.*partial"):
            Qwen3MoeFp8BlockCompiler(contract)

    def test_declared_finalizer_dimensions_must_match_detected_source_shapes(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        compiler = Qwen3MoeFp8BlockCompiler(replace(self.contract, hidden_size=512))
        with SourceTensorReader.for_expert_blocks(self.source, self.manifest, self.manifest.experts) as reader:
            with self.assertRaisesRegex(MirageError, "shape|contract"):
                compiler(self.manifest.experts[0], reader)

    def test_existing_build_resumes_real_blocks_without_recompiling_the_durable_prefix(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        first, second = (block.expert for block in self.manifest.experts)
        compiler = Qwen3MoeFp8BlockCompiler(self.contract)

        def build(path, compile_block):
            return compile_execution_package(
                self.manifest, self.source, path, owner="fixture-owner", experts=(second, first),
                contract=_fixture_build_contract(self.source), compile_block=compile_block, checkpoint_blocks=1,
            )

        def interrupt(block, reader):
            # Failure injection at the agreed public compiler seam, not a mock
            # of a generic Build helper. The first durable block is real output.
            if block.expert == second:
                raise OSError("fixture interruption before second Expert")
            return compiler(block, reader)

        output = self.root / "resumed"
        with self.assertRaisesRegex(OSError, "fixture interruption"):
            build(output, interrupt)

        def remaining_only(block, reader):
            if block.expert == first:
                raise RuntimeError("a durable Expert must not require recompilation")
            return compiler(block, reader)

        resumed = build(output, remaining_only)
        clean = build(self.root / "clean", compiler)
        self.assertEqual(resumed.to_dict(), clean.to_dict())
        self.assertEqual((output / "experts.pack").read_bytes(), (self.root / "clean/experts.pack").read_bytes())
        self.assertEqual([block.pack_offset for block in resumed.blocks], [0, 106496])
        self.assertEqual(verify_execution_package(output).verified_blocks, 2)

        def no_recompile(block, reader):
            raise RuntimeError("published Package must not require recompilation")

        self.assertEqual(build(output, no_recompile).to_dict(), resumed.to_dict())

    def test_official_expert_dimensions_have_the_frozen_physical_scale_footprint(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        # Generated one-layer/two-Expert fixture: not official weight data and
        # not a full model Build or a production kernel/workspace qualification.
        source = self.root / "official-expert-shape-fixture"
        contract, manifest, _ = _fixture(source, hidden=2048, intermediate=768)
        with SourceTensorReader.for_expert_blocks(source, manifest, manifest.experts) as reader:
            compiled = Qwen3MoeFp8BlockCompiler(contract)(manifest.experts[0], reader)
        self.assertEqual(len(compiled.payload), 4759552)
        self.assertEqual([(v.length, v.shape, v.element_strides) for v in compiled.tensors],
                         [(3145728, (1536, 2048), (2048, 1)),
                          (24576, (1536, 4), (1, 1536)),
                          (1572864, (2048, 768), (768, 1)),
                          (16384, (2048, 2), (1, 2048))])
        w13_scale, w2_scale = compiled.tensors[1], compiled.tensors[3]
        expected_w13_scale = (bytes.fromhex("7f807f80") * 768 + bytes.fromhex("81828182") * 768) * 4
        expected_w2_scale = bytes.fromhex("7e837e83") * 2048 + bytes.fromhex("7e830000") * 2048
        self.assertEqual(compiled.payload[w13_scale.block_offset:w13_scale.block_offset + w13_scale.length], expected_w13_scale)
        self.assertEqual(compiled.payload[w2_scale.block_offset:w2_scale.block_offset + w2_scale.length], expected_w2_scale)

    def test_constructor_rejects_duplicate_roles_and_relabelled_expert_sources(self) -> None:
        from mirage.adapters.qwen3_moe_compiler import Qwen3MoeFp8BlockCompiler

        sources = self.contract.source_tensors
        first = next(source for source in sources if source.expert_id == 0)
        other = {source.role: source.tensor for source in sources if source.expert_id == 1}
        relabelled = tuple(replace(source, tensor=other[source.role]) if source.expert_id == 0 else source
                           for source in sources)
        variants = {
            "duplicate role": sources + (first,),
            "another Expert's bytes under the current Key": relabelled,
        }
        for label, tensors in variants.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(MirageError, "role|Expert"):
                    Qwen3MoeFp8BlockCompiler(replace(self.contract, source_tensors=tensors))


if __name__ == "__main__":
    unittest.main()
