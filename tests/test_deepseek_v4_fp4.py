from __future__ import annotations

import json
import struct
from dataclasses import replace

import pytest

from mirage.adapters.deepseek_v4_fp4 import (
    DeepseekV4Fp4ExpertBlockCompiler,
    inspect_deepseek_v4_fp4_experts,
)
from mirage.adapters.deepseek_v41_fp4 import inspect_deepseek_v41_fp4_experts
from mirage.errors import MirageError
from mirage.execution_build import ExecutionBuildContract, compile_execution_package
from mirage.inspection import inspect_model
from mirage.model import ExpertKey
from mirage.ownership import plan_expert_ownership
from mirage.physical import build_physical_manifest


def test_v4_offline_expert_grid_reuses_physical_fp4_layout(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4", "torch_dtype": "bfloat16",
        "expert_dtype": "fp4", "hidden_size": 64,
        "moe_intermediate_size": 32, "num_hidden_layers": 1,
        "n_routed_experts": 2, "num_experts_per_tok": 2,
        "swiglu_limit": 10.0,
        "quantization_config": {
            "quant_method": "fp8", "activation_scheme": "dynamic",
            "weight_block_size": [128, 128], "scale_fmt": "ue8m0", "fmt": "e4m3",
        },
    }
    header, data, expected = {}, bytearray(), bytearray()
    for expert in range(2):
        for projection, rows, columns in (
            ("w1", 32, 64), ("w2", 64, 32), ("w3", 32, 64)
        ):
            for kind, dtype, shape in (
                ("weight", "I8", (rows, columns // 2)),
                ("scale", "F8_E8M0", (rows, columns // 32)),
            ):
                name = f"layers.0.ffn.experts.{expert}.{projection}.{kind}"
                payload = bytes([1 + len(header)]) * (shape[0] * shape[1])
                header[name] = {"dtype": dtype, "shape": shape,
                                "data_offsets": [len(data), len(data) + len(payload)]}
                data.extend(payload)
                if expert == 0:
                    expected.extend(payload)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    (source / "model.safetensors").write_bytes(struct.pack("<Q", len(encoded)) + encoded + data)
    (source / "config.json").write_text(json.dumps(config))
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"total_size": len(data)},
        "weight_map": {name: "model.safetensors" for name in header},
    }))

    inspection = inspect_model(source, hash_router=False)
    contract = inspect_deepseek_v4_fp4_experts(config, inspection)
    assert (contract.hidden_size, contract.intermediate_size,
            contract.num_hidden_layers, contract.num_experts, contract.top_k,
            len(contract.source_tensors)) == (64, 32, 1, 2, 2, 12)
    with pytest.raises(MirageError):
        inspect_deepseek_v41_fp4_experts(config, inspection)
    with pytest.raises(MirageError):
        inspect_deepseek_v4_fp4_experts({**config, "expert_dtype": "fp8"}, inspection)
    with pytest.raises(MirageError):
        inspect_deepseek_v4_fp4_experts(
            config, replace(inspection, tensor_records=inspection.tensor_records[:-1]))

    manifest = build_physical_manifest(
        inspection, plan_expert_ownership(inspection, ("node0",)))
    build = ExecutionBuildContract(
        compiler_id="deepseek-v4-fp4-direct-v1", package_kind="fixture",
        scope="experts", config_sha256=contract.config_canonical_sha256,
        target_sm="sm_121", kernel_id="deepseek_v4.fp4_routed_expert.v1",
        kernel_plugin_abi=1, quantization_id="fp4-e2m1-ue8m0-a128-w32-v1",
        quantization={"weight": "FP4_E2M1", "scale": "F8_E8M0",
                      "activation_group": 128, "weight_group": 32},
        workspace={"bytes_per_token": 65_536, "max_tokens": 1},
    )
    output = tmp_path / "package"
    compiled = compile_execution_package(
        manifest, source, output, owner="node0", experts=(ExpertKey(0, 0),),
        contract=build,
        compile_block=DeepseekV4Fp4ExpertBlockCompiler(contract), checkpoint_blocks=1,
    )
    assert compiled.blocks[0].useful_bytes == len(expected) == 3264
    assert (output / "experts.pack").read_bytes()[:len(expected)] == expected
