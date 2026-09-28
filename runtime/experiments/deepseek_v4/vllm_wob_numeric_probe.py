"""Offline WO-B row-parallel boundary on the frozen serving WO-A output.

Measures the installed provider, including its actual scale storage; no online
Mirage code is selected or changed by this experiment.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

from freeze_woa import aot, regular, validate_reference, REFERENCE_SHA


def run(model: Path, layer_reference: Path, woa: Path, output: Path) -> None:
    import torch
    from safetensors import safe_open
    import vllm.envs as envs
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.quantization import input_quant_fp8
    from vllm.model_executor.layers.quantization.utils import fp8_utils
    from vllm.model_executor.layers.quantization.utils.quant_utils import GroupShape
    from vllm.model_executor.kernels.linear.scaled_mm import deep_gemm as mm
    from vllm.utils import deep_gemm
    from vllm.third_party.deep_gemm import _C as native
    from vllm_hc_numeric_probe import raw

    ref = validate_reference(woa)
    layer_raw = regular(layer_reference / "receipt.json", 1024 * 1024)
    if aot.sha256(layer_raw) != ref["reference_receipt_sha256"]:
        raise ValueError("original layer identity differs")
    layer = json.loads(layer_raw)
    for name, key in (("config.json", "config_sha256"),
                      ("model.safetensors.index.json", "index_sha256")):
        if aot.file_sha256(model / name) != layer[key]:
            raise ValueError("checkpoint identity differs")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("output must be new under an existing directory")
    if any(p.is_symlink() for p in (output.parent, *output.parent.parents)):
        raise ValueError("output parent contains a symlink")
    providers = {}
    for module, expected in (
        (input_quant_fp8, "e740e11908d6c4a6f76ee99e1777122e6c6461b2ded605f0a021b04a7b0726fc"),
        (fp8_utils, "de4ea2610dcecc07c697bf71c68e9ca414df74942bbf3f2f07aa20ca2b701689"),
        (mm, "26268c14b1597a0f733a0cc408cfc39b3f0b3454fa50e30098e15e86f47955b8"),
        (deep_gemm, "c7adac1775842e9b0d5a1be9a323abb2840b5a93cc2a02d4f232cc3cfb0685a4"),
        (native, "e812de3bb5cb8bc8797e2c68d99c9fc51ef96dd052268b6b17d554c19bd4f3cd"),
    ):
        digest = aot.file_sha256(Path(module.__file__))
        if digest != expected:
            raise ValueError("installed provider differs: " + module.__name__)
        providers[module.__name__] = digest
    if (not deep_gemm.is_deep_gemm_e8m0_used() or
            deep_gemm.DeepGemmQuantScaleFMT.from_oracle() != deep_gemm.DeepGemmQuantScaleFMT.UE8M0):
        raise ValueError("serving packed UE8M0 policy differs")
    with set_current_vllm_config(VllmConfig()):
        quant = input_quant_fp8.QuantFP8(static=False, group_shape=GroupShape(1, 128),
            use_ue8m0=True, tma_aligned_scales=envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES,
            column_major_scales=True, compile_native=False)
    index = json.loads(regular(model / "model.safetensors.index.json", 16 * 1024 * 1024))["weight_map"]
    source = {}
    for suffix in ("weight", "scale"):
        name = "layers.0.attn.wo_b." + suffix
        with safe_open(model / index[name], framework="pt", device="cpu") as shard:
            source[suffix] = shard.get_tensor(name)
    weight, scale = source["weight"], source["scale"]
    if (weight.shape != (4096, 8192) or weight.dtype != torch.float8_e4m3fn or
            scale.shape != (32, 64) or scale.dtype != torch.float8_e8m0fnu):
        raise ValueError("WO-B checkpoint tensor family differs")
    stage = Path(tempfile.mkdtemp(prefix=".v4-wob-probe-", dir=output.parent))
    artifacts, observations, partials = {}, {}, []

    def save(name, value):
        size = value.untyped_storage().nbytes()
        backing = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
            value.untyped_storage(), 0, (size,), (1,))
        data = raw(backing)
        (stage / (name + ".bin")).write_bytes(data)
        artifacts[name] = {"dtype": str(value.dtype), "shape": list(value.shape),
            "element_strides": list(value.stride()), "storage_bytes": size,
            "storage_offset_bytes": value.storage_offset() * value.element_size(),
            "sha256": aot.sha256(data)}

    with torch.inference_mode():
        for rank in (0, 1):
            x = torch.frombuffer(bytearray(regular(woa / f"rank{rank}_serving_output.bin", 8192)),
                dtype=torch.bfloat16).reshape(1, 4096).cuda()
            w = weight[:, rank * 4096:(rank + 1) * 4096].contiguous().cuda()
            s = scale[:, rank * 32:(rank + 1) * 32].contiguous().cuda()
            w, s = fp8_utils.deepgemm_post_process_fp8_weight_block(
                w, s, (128, 128), use_e8m0=True)
            serving_q, serving_s = quant.forward_cuda(x)
            if serving_s.shape != (1, 8) or serving_s.stride() != (1, 4):
                raise ValueError("serving WO-B scale shape/stride differs")
            # torch.empty_strided may reserve just the logical span. Mirage's
            # physical operand must include every padded row fetched by TMA.
            full_scale = torch.zeros(32, dtype=torch.int32, device="cuda")
            admitted_s = full_scale.as_strided((1, 8), (1, 4))
            admitted_q = torch.empty_like(serving_q)
            torch.ops._C.per_token_group_fp8_quant_packed(
                x, admitted_q, admitted_s, 128, 1e-10, -448.0, 448.0)
            if raw(admitted_q) != raw(serving_q) or raw(admitted_s) != raw(serving_s):
                raise ValueError("bounded native quantization differs from serving")
            serving_out = torch.empty((1, 4096), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(serving_out)
            snapshots = []
            for _ in range(3):
                mm._fp8_gemm_nt_op(serving_q, serving_s, w, s, serving_out, True)
                mm._fp8_gemm_nt_op(admitted_q, admitted_s, w, s, out, True)
                if raw(out) != raw(serving_out):
                    raise ValueError("padded physical input changed WO-B output")
                snapshots.append(raw(out))
            if snapshots[1] != snapshots[2]:
                raise ValueError("WO-B output is not repeatable")
            observations[str(rank)] = {
                "serving_scale_storage_bytes": serving_s.untyped_storage().nbytes(),
                "required_scale_footprint_bytes": full_scale.untyped_storage().nbytes(),
                "quant_byte_exact": True, "gemm_byte_exact": True}
            for name, value in (("input_bf16", x), ("input", admitted_q),
                ("input_scale", admitted_s), ("weight", w), ("weight_scale", s), ("output", out)):
                save(f"rank{rank}_{name}", value)
            partials.append(out.clone())
        save("reduced_output", (partials[0].float() + partials[1].float()).bfloat16())
    from vllm import _C_stable_libtorch as ops
    result = {"schema_version": 1, "kind": "v4-serving-wob-tp2-boundary",
        "scope": "row-parallel WO-B on fixed serving WO-A output; not full-layer or performance acceptance",
        "woa_reference_sha256": REFERENCE_SHA, "layer_reference_sha256": aot.sha256(layer_raw),
        "upstream": providers, "native_quant_library_sha256": aot.file_sha256(Path(ops.__file__)),
        "source_sha256": {k: aot.sha256(raw(v)) for k, v in source.items()},
        "script_sha256": aot.file_sha256(Path(__file__)),
        "tma_aligned_scales": envs.VLLM_USE_DEEP_GEMM_TMA_ALIGNED_SCALES,
        "observations": observations, "artifacts": artifacts}
    (stage / "receipt.json").write_bytes(aot.canonical_json(result) + b"\n")
    aot.publish_staging_directory(stage, output)
    print(json.dumps({"receipt_sha256": aot.file_sha256(output / "receipt.json"),
                      "observations": observations}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "layer_reference", "woa", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    run(args.model, args.layer_reference, args.woa, args.output)
