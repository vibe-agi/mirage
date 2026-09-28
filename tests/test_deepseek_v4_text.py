from __future__ import annotations

import json
import struct
from dataclasses import replace

import pytest

from mirage.adapters.deepseek_v4 import inspect_deepseek_v4_text
from mirage.errors import MirageError
from mirage.inspection import inspect_model


def test_v4_text_admission_closes_main_graph_and_excludes_draft(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    config = {
        "architectures": ["DeepseekV4ForCausalLM"], "model_type": "deepseek_v4",
        "torch_dtype": "bfloat16", "expert_dtype": "fp4",
        "hidden_size": 64, "moe_intermediate_size": 32,
        "num_hidden_layers": 1, "n_routed_experts": 2,
        "num_experts_per_tok": 2, "num_attention_heads": 2,
        "head_dim": 32, "qk_rope_head_dim": 8, "q_lora_rank": 32,
        "o_lora_rank": 32, "o_groups": 1, "vocab_size": 64,
        "max_position_embeddings": 128, "sliding_window": 128,
        "index_n_heads": 2, "index_head_dim": 32, "index_topk": 2,
        "hc_mult": 4, "hc_sinkhorn_iters": 20, "num_hash_layers": 1,
        "num_nextn_predict_layers": 1, "compress_ratios": [0, 0],
        "n_shared_experts": 1, "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc", "norm_topk_prob": True,
        "hidden_act": "silu", "tie_word_embeddings": False,
        "compress_rope_theta": 160000, "hc_eps": 1e-6,
        "rms_norm_eps": 1e-6, "swiglu_limit": 10.0,
        "quantization_config": {"quant_method": "fp8", "activation_scheme": "dynamic",
                                "weight_block_size": [128, 128],
                                "scale_fmt": "ue8m0", "fmt": "e4m3"},
    }
    tensors = {}

    def add(name, dtype, shape):
        width = {"BF16": 2, "F32": 4, "I64": 8,
                 "F8_E4M3": 1, "F8_E8M0": 1, "I8": 1}[dtype]
        size = width
        for dimension in shape:
            size *= dimension
        tensors[name] = (dtype, shape, bytes(size))

    def fp8(base, rows, columns):
        add(base + ".weight", "F8_E4M3", (rows, columns))
        add(base + ".scale", "F8_E8M0",
            ((rows + 127) // 128, (columns + 127) // 128))

    for name, shape in (("embed.weight", (64, 64)),
                        ("head.weight", (64, 64)), ("norm.weight", (64,))):
        add(name, "BF16", shape)
    for name, shape in (("hc_head_fn", (4, 256)),
                        ("hc_head_base", (4,)), ("hc_head_scale", (1,))):
        add(name, "F32", shape)
    prefix = "layers.0"
    add(prefix + ".attn.attn_sink", "F32", (2,))
    fp8(prefix + ".attn.wq_a", 32, 64)
    fp8(prefix + ".attn.wq_b", 64, 32)
    fp8(prefix + ".attn.wkv", 32, 64)
    fp8(prefix + ".attn.wo_a", 32, 64)
    fp8(prefix + ".attn.wo_b", 64, 32)
    for name, width in (("q_norm", 32), ("kv_norm", 32)):
        add(f"{prefix}.attn.{name}.weight", "BF16", (width,))
    for name in ("attn_norm", "ffn_norm"):
        add(f"{prefix}.{name}.weight", "BF16", (64,))
    for side in ("attn", "ffn"):
        add(f"{prefix}.hc_{side}_fn", "F32", (24, 256))
        add(f"{prefix}.hc_{side}_base", "F32", (24,))
        add(f"{prefix}.hc_{side}_scale", "F32", (3,))
    add(prefix + ".ffn.gate.weight", "BF16", (2, 64))
    add(prefix + ".ffn.gate.tid2eid", "I64", (64, 2))
    for projection, rows, columns in (("w1", 32, 64),
                                      ("w2", 64, 32), ("w3", 32, 64)):
        fp8(f"{prefix}.ffn.shared_experts.{projection}", rows, columns)
    for expert in range(2):
        for projection, rows, columns in (("w1", 32, 64),
                                          ("w2", 64, 32), ("w3", 32, 64)):
            base = f"{prefix}.ffn.experts.{expert}.{projection}"
            add(base + ".weight", "I8", (rows, columns // 2))
            add(base + ".scale", "F8_E8M0", (rows, columns // 32))
    add("mtp.0.placeholder", "I8", (1,))

    header, data = {}, bytearray()
    for name, (dtype, shape, payload) in tensors.items():
        header[name] = {"dtype": dtype, "shape": shape,
                        "data_offsets": [len(data), len(data) + len(payload)]}
        data.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    (root / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (root / "config.json").write_text(json.dumps(config))
    (root / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(data)},
        "weight_map": {name: "model.safetensors" for name in tensors},
    }))
    inspection = inspect_model(root, hash_router=False)
    contract = inspect_deepseek_v4_text(config, inspection)
    assert (len(contract.source_tensors), len(contract.excluded_draft_tensors),
            contract.hash_layers, contract.compress_ratios) == (47, 1, 1, (0,))
    changed = replace(inspection, tensor_records=tuple(
        replace(tensor, shape=(64, 3)) if tensor.name.endswith("tid2eid") else tensor
        for tensor in inspection.tensor_records))
    with pytest.raises(MirageError):
        inspect_deepseek_v4_text(config, changed)
