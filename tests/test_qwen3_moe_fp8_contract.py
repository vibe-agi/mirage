from __future__ import annotations

import copy
import json
import math
import struct
import tempfile
import unittest
from dataclasses import FrozenInstanceError, replace
from pathlib import Path

from mirage.errors import MirageError
from mirage.inspection import inspect_model
from mirage.model import ExpertKey


def _checkpoint(root: Path, *, hidden: int = 256) -> dict[str, object]:
    """A complete two-layer family fixture, not native execution evidence."""
    root.mkdir()
    config = {
        "architectures": ["Qwen3MoeForCausalLM"],
        "model_type": "qwen3_moe",
        "hidden_size": hidden,
        "moe_intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_experts": 3,
        "num_experts_per_tok": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 1,
        "head_dim": 128,
        "vocab_size": 11,
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "rope_scaling": None,
        "hidden_act": "silu",
        "attention_bias": False,
        "use_sliding_window": False,
        "sliding_window": None,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "norm_topk_prob": True,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "activation_scheme": "dynamic",
            "weight_block_size": [128, 128],
            "modules_to_not_convert": ["lm_head"] + [
                f"model.layers.{layer}.{name}"
                for layer in range(2)
                for name in ("input_layernorm", "mlp.gate", "post_attention_layernorm")
            ],
        },
    }
    tensors: dict[str, tuple[str, tuple[int, ...]]] = {
        "model.embed_tokens.weight": ("F32", (11, hidden)),
        "model.norm.weight": ("F32", (hidden,)),
        "lm_head.weight": ("F32", (11, hidden)),
    }
    for layer in range(2):
        prefix = f"model.layers.{layer}"
        for name, shape in (
            ("input_layernorm", (hidden,)),
            ("post_attention_layernorm", (hidden,)),
            ("self_attn.q_norm", (128,)),
            ("self_attn.k_norm", (128,)),
            ("mlp.gate", (3, hidden)),
        ):
            tensors[f"{prefix}.{name}.weight"] = ("F32", shape)
        projections = [
            (f"{prefix}.self_attn.q_proj", (512, hidden)),
            (f"{prefix}.self_attn.k_proj", (128, hidden)),
            (f"{prefix}.self_attn.v_proj", (128, hidden)),
            (f"{prefix}.self_attn.o_proj", (hidden, 512)),
        ]
        for expert in range(3):
            expert_prefix = f"{prefix}.mlp.experts.{expert}"
            projections.extend([
                (f"{expert_prefix}.gate_proj", (128, hidden)),
                (f"{expert_prefix}.up_proj", (128, hidden)),
                (f"{expert_prefix}.down_proj", (hidden, 128)),
            ])
        for name, shape in projections:
            tensors[name + ".weight"] = ("F8_E4M3", shape)
            tensors[name + ".weight_scale_inv"] = ("F32", tuple(math.ceil(v / 128) for v in shape))
    header = {}
    payload = bytearray()
    for name, (dtype, shape) in tensors.items():
        size = math.prod(shape) * (1 if dtype == "F8_E4M3" else 4)
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(payload), len(payload) + size]}
        payload.extend(bytes(size))
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    shard = "model.safetensors"
    (root / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(payload)},
        "weight_map": {name: shard for name in tensors},
    }))
    return config


class Qwen3MoeFp8ContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name) / "qwen"
        self.config = _checkpoint(self.root)
        self.inspection = inspect_model(self.root, hash_router=False)

    def test_complete_checkpoint_exposes_source_roles_and_explicit_qkv_segments(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        contract = inspect_qwen3_moe_fp8(self.config, self.inspection)
        self.assertEqual(
            (contract.hidden_size, contract.moe_intermediate_size,
             contract.num_hidden_layers, contract.num_experts, contract.num_experts_per_tok,
             contract.num_attention_heads, contract.num_key_value_heads, contract.head_dim,
             contract.vocab_size, contract.rms_norm_eps, contract.rope_theta),
            (256, 128, 2, 3, 2, 4, 1, 128, 11, 1e-6, 1_000_000.0),
        )
        self.assertEqual(contract.qkv_segments, (("q", 0, 512), ("k", 512, 128), ("v", 640, 128)))
        sources = {source.tensor.name: source for source in contract.source_tensors}
        self.assertEqual(len(sources), 65)
        query = sources["model.layers.1.self_attn.q_proj.weight"]
        self.assertEqual((query.role, query.layer_id, query.expert_id,
                          query.tensor.shape, query.tensor.dtype),
                         ("attention.q.weight", 1, None, (512, 256), "F8_E4M3"))
        scale = sources["model.layers.0.mlp.experts.2.down_proj.weight_scale_inv"]
        self.assertEqual((scale.role, scale.layer_id, scale.expert_id,
                          scale.tensor.shape, scale.tensor.dtype),
                         ("expert.down.scale", 0, 2, (2, 1), "F32"))
        self.assertEqual(sources["model.embed_tokens.weight"].tensor.dtype, "F32")

    def test_requires_the_complete_source_inventory(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        records = self.inspection.tensor_records
        cases = {
            "missing scale": tuple(r for r in records if r.name != "model.layers.0.self_attn.q_proj.weight_scale_inv"),
            "missing Expert": tuple(r for r in records if ".experts.1." not in r.name),
            "duplicate name": records + (records[0],),
            "unexpected tensor": (replace(records[0], name="model.extra.weight"),) + records[1:],
        }
        for label, tensors in cases.items():
            with self.subTest(label=label):
                with self.assertRaisesRegex(MirageError, "inventory|tensor"):
                    inspect_qwen3_moe_fp8(self.config, replace(self.inspection, tensor_records=tensors))

    def test_rejects_unsupported_model_and_serialization_variants(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        variants = (
            ("architectures", ["GlmMoeDsaForCausalLM"]),
            ("model_type", "qwen3"),
            ("attention_bias", True),
            ("use_sliding_window", True),
            ("sliding_window", 32),
            ("rope_scaling", {"rope_type": "linear", "factor": 2.0}),
            ("decoder_sparse_step", 2),
            ("mlp_only_layers", [0]),
            ("tie_word_embeddings", True),
            ("hidden_act", "gelu"),
            ("norm_topk_prob", False),
            ("torch_dtype", "float16"),
        )
        for key, value in variants:
            with self.subTest(key=key):
                config = copy.deepcopy(self.config)
                config[key] = value
                with self.assertRaises(MirageError):
                    inspect_qwen3_moe_fp8(config, self.inspection)
        quantization_variants = (
            ("activation_scheme", "static"),
            ("fmt", "e5m2"),
            ("quant_method", "compressed-tensors"),
            ("weight_block_size", [64, 128]),
            ("modules_to_not_convert", ["lm_head"]),
            ("weight_scale_dtype", "fp8_e8m0"),
        )
        for key, value in quantization_variants:
            with self.subTest(quantization=key):
                config = copy.deepcopy(self.config)
                config["quantization_config"][key] = value
                with self.assertRaises(MirageError):
                    inspect_qwen3_moe_fp8(config, self.inspection)

    def test_source_shapes_dtypes_and_roles_must_match_the_declared_model(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        cases = (
            ("model.layers.0.self_attn.q_proj.weight", {"shape": (256, 512)}),
            ("model.layers.1.self_attn.q_norm.weight", {"shape": (256,)}),
            ("model.layers.0.mlp.gate.weight", {"dtype": "F16"}),
            ("model.layers.0.mlp.experts.0.up_proj.weight_scale_inv", {"dtype": "BF16"}),
            ("model.layers.0.self_attn.k_proj.weight_scale_inv", {"storage_bytes": 9}),
            ("model.layers.0.mlp.experts.1.down_proj.weight", {"expert": ExpertKey(0, 0)}),
            ("model.layers.0.mlp.experts.1.down_proj.weight", {"expert": ExpertKey(0, True)}),
            ("model.layers.0.mlp.experts.1.down_proj.weight", {"category": "other"}),
        )
        for name, changes in cases:
            with self.subTest(name=name, changes=changes):
                tensors = tuple(replace(r, **changes) if r.name == name else r
                                for r in self.inspection.tensor_records)
                with self.assertRaisesRegex(MirageError, "tensor"):
                    inspect_qwen3_moe_fp8(self.config, replace(self.inspection, tensor_records=tensors))

    def test_rejects_malformed_dimensions_and_conflicting_rope_semantics(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        for key, value in (
            ("num_experts_per_tok", True), ("num_experts_per_tok", 0),
            ("num_experts_per_tok", 4), ("num_experts_per_tok", 1.5),
            ("num_hidden_layers", "2"), ("max_position_embeddings", -1),
            ("rms_norm_eps", True), ("rms_norm_eps", 0.0),
            ("rms_norm_eps", float("nan")), ("rope_theta", float("inf")),
            ("rope_theta", -1), ("attention_bias", 0),
            ("rope_parameters", {"rope_type": "linear", "factor": 2.0}),
        ):
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.config)
                config[key] = value
                with self.assertRaises(MirageError):
                    inspect_qwen3_moe_fp8(config, self.inspection)

    def test_inspection_topology_and_inventory_totals_must_agree_with_source_records(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        for changes in (
            {"model_type": "glm_moe_dsa"},
            {"architectures": ("OtherForCausalLM",)},
            {"quant_method": "other"},
            {"hidden_layers": 1},
            {"routed_experts": 4},
            {"experts_per_token": 1},
            {"indexed_storage_bytes": self.inspection.indexed_storage_bytes + 1},
            {"observed_storage_bytes": self.inspection.observed_storage_bytes - 1},
            {"expert_resident_bytes": {}},
        ):
            with self.subTest(changes=changes):
                with self.assertRaisesRegex(MirageError, "inspection"):
                    inspect_qwen3_moe_fp8(self.config, replace(self.inspection, **changes))

    def test_partial_source_blocks_preserve_the_complete_scale_grid(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        root = Path(self.directory.name) / "partial-blocks"
        config = _checkpoint(root, hidden=192)
        contract = inspect_qwen3_moe_fp8(config, inspect_model(root, hash_router=False))
        self.assertEqual(contract.hidden_size, 192)
        sources = {source.tensor.name: source.tensor for source in contract.source_tensors}
        self.assertEqual(sources["model.layers.0.self_attn.q_proj.weight_scale_inv"].shape, (4, 2))
        self.assertEqual(sources["model.layers.1.mlp.experts.2.down_proj.weight_scale_inv"].shape, (2, 1))

    def test_frozen_contract_records_config_identity_without_implicit_source_io(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        original = copy.deepcopy(self.config)
        inspection = replace(self.inspection, root=str(self.root / "does-not-exist"))
        contract = inspect_qwen3_moe_fp8(self.config, inspection)
        reordered = inspect_qwen3_moe_fp8(dict(reversed(list(self.config.items()))), inspection)
        self.assertEqual(contract.config_canonical_sha256, reordered.config_canonical_sha256)
        self.assertEqual(self.config, original)
        self.assertEqual(contract.source_layout_sha256, inspection.layout_sha256)
        changed = inspect_qwen3_moe_fp8(dict(self.config, rms_norm_eps=2e-6), inspection)
        self.assertNotEqual(contract.config_canonical_sha256, changed.config_canonical_sha256)
        self.assertEqual(changed.rms_norm_eps, 2e-6)
        with self.assertRaises(FrozenInstanceError):
            setattr(contract, "hidden_size", 0)
        with self.assertRaises(FrozenInstanceError):
            setattr(contract.source_tensors[0], "role", "changed")

    def test_optional_dtype_alias_must_agree_with_required_bfloat16(self) -> None:
        from mirage.adapters.qwen3_moe_fp8_contract import inspect_qwen3_moe_fp8

        with self.assertRaisesRegex(MirageError, "dtype"):
            inspect_qwen3_moe_fp8(dict(self.config, dtype="float16"), self.inspection)
        original = inspect_qwen3_moe_fp8(self.config, self.inspection)
        consistent = inspect_qwen3_moe_fp8(dict(self.config, dtype="bfloat16"), self.inspection)
        self.assertEqual(consistent.source_tensors, original.source_tensors)
        self.assertNotEqual(consistent.config_canonical_sha256, original.config_canonical_sha256)


if __name__ == "__main__":
    unittest.main()
