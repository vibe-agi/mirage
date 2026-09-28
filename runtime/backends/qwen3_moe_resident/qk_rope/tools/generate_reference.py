#!/usr/bin/env python3
"""Offline CUDA RoPE-table export; Main runs it, never Mirage Runtime.

The admitted CLI path is --table-only: the normal vLLM constructor runs inside
its real current-config context, with the observed Inductor/custom-op settings.
It emits Resident operands, not expected Q/K outputs or numerical qualification.
The earlier source-call/compiled diagnostic below is retained but not run by the
CLI. Full numerical comparison must use the already captured normal graph.

Reproduction: the old qk-reference-command.sh invocation without --table-only
exited 1 in qk-reference-1/reference.log before producing a table. CustomOp's
constructor called get_cached_compilation_config outside set_current_vllm_config.
That failed directory is preserved; every retry must use a new --output path.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import re
import stat
import sys

MODEL_REVISION = "d206ba732169f29bb77fbf80fc2c4b81d4d30782"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
TORCH_VERSION = "2.13.0+cu130"
INPUT_PINS = {
    "config": "d33c579e6a0f520344712e22dfb9d6fa49ed23e43ce3f32f12daea43597eddae",
    "qkv": "d2e1552b73c1d309fb3d096081e8423dc1acc5d2e1c692e695b86d53092ee233",
    "witness": "e76fe2b74ca1cceec1a2c495ef2f059ff2aa05268737677c225726a7de75dac2",
}
SOURCE_PINS = {
    "config/__init__.py": "4c0e7e301e4c2c1f659915d755d2827b163c17b2973f4ee65a2b602e77b1594c",
    "config/compilation.py": "897510f38563db5392480ce2832858a9802ef200ab51f1c099462f20e1a6e6b6",
    "config/vllm.py": "e535d12d22ee5c0ba06b255fcda4332a88bd74786f296921efcffb4a131b5adb",
    "config/kernel.py": "469b72759d4ada114ca01c4f2e80d2ce7d3d5c6a57d78b71209cc7bec1a2994e",
    "ir/ops/layernorm.py": "65d33dcb96404ddde273acf84ef901151a8155a2cffc144bdd0c49fe1d576a22",
    "ir/op.py": "fd0355b398c0d96235bb6aba0c9c08f73c199429bd8ec2aed227178c297c1eb2",
    "model_executor/custom_op.py": "967b74c14b8a8e69af8828300414fbd3a6954ec573a253ca0f67aa02b0ed473f",
    "model_executor/layers/rotary_embedding/base.py": "c81804498f08f072356a26b41967f211475df2694dabf5da9f488c074d1fdef5",
    "model_executor/layers/rotary_embedding/common.py": "39bf5bb498ae45ca7a38269e85aa8b9b257a00c919e2d4d14a7ceb44ac7e9c98",
    "model_executor/layers/rotary_embedding/__init__.py": "f703d3f7ca6be6b41837d4a07a27b94d1442149554bb4f4837cd3722671a5bbd",
}
DEFAULT_POSITIONS = (0, 1, 63, 64, 127, 1023, 4095, 8191)
# These are observations from the unchanged normal reference, not new defaults.
# The offline context has no ModelConfig and cannot load an engine or weights.
NORMAL_REFERENCE_EVIDENCE = {
    "reference-admission-2/result.json": "f3c0c1b77f5061735d28ddec03d0a00b36808872d51dc5d1504c87f93c9f4767",
    "native-reference-1/stdout.log": "a159fb54e32dbdd7baa2828e2b1cbfab3b7c2e85407b06b59fd50e23264efb96",
}
NORMAL_COMPILATION = {
    "mode": 3, "backend": "inductor", "custom_ops": ["+quant_fp8", "none", "+quant_fp8"],
    "ir_enable_torch_wrap": True,
    "inductor_compile_config": {"enable_auto_functionalized_v2": False, "combo_kernels": True,
                                "benchmark_combo_kernel": True},
    "pass_config": {"fuse_norm_quant": True, "fuse_act_quant": True, "fuse_attn_quant": False,
                    "enable_sp": False, "fuse_gemm_comms": False, "fuse_allreduce_rms": False,
                    "enable_qk_norm_rope_fusion": False, "fuse_rope_kvcache_cat_mla": False,
                    "fuse_act_padding": False, "fuse_qk_norm_rope_kvcache": False},
}
PREVIOUS_FAILURE = {
    "attempt": "qk-reference-1", "exit_code": 1, "table_generation_complete": False,
    "generator_sha256": "3733ac8c27cc89c4fa6e4ad8055f9670f6d5eb4c0b8b3f999739a5d03b251402",
    "log_sha256": "c259fae18675549263fb5460fcd2e11685209488e3828cd83f3e9e3cc75a6525",
    "reason": "RotaryEmbedding -> CustomOp -> get_cached_compilation_config: current vLLM config was not set",
}


def require(value: bool, message: str) -> None:
    if not value:
        raise ValueError(message)


def read_file(path: Path, expected: str | None = None, *, maximum: int = 32 << 20):
    """Read/hash one stable regular file, without following a symlink."""
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        before = os.fstat(fd)
        require(stat.S_ISREG(before.st_mode) and 0 <= before.st_size <= maximum,
                f"not a bounded regular file: {path}")
        chunks, count = [], 0
        while block := os.read(fd, 1 << 20):
            count += len(block)
            require(count <= before.st_size, f"input grew: {path}")
            chunks.append(block)
        after = os.fstat(fd)
        identity = lambda value: (value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns, value.st_ctime_ns)
        require(count == before.st_size and identity(before) == identity(after), f"input changed: {path}")
        raw = b"".join(chunks)
        digest = hashlib.sha256(raw).hexdigest()
        require(expected is None or digest == expected, f"input SHA-256 differs: {path}")
        return raw, {"path": str(path), "bytes": count, "sha256": digest}
    finally:
        os.close(fd)


def admit_inputs(config_path: Path, qkv_path: Path, witness_dir: Path, pins: dict = INPUT_PINS) -> dict:
    """Public host-only file-admission seam; no Torch import or tensor math."""
    config_raw, config_identity = read_file(config_path, pins["config"])
    qkv_raw, qkv_identity = read_file(qkv_path, pins["qkv"], maximum=10240)
    require(len(qkv_raw) == 10240, "QKV must be exactly BF16[1,5120]")
    config = json.loads(config_raw)
    for name, expected in {"model_type": "qwen3_moe", "hidden_size": 2048, "num_attention_heads": 32,
                           "num_key_value_heads": 4, "head_dim": 128, "rms_norm_eps": 1e-6,
                           "rope_theta": 1000000.0, "rope_scaling": None,
                           "max_position_embeddings": 40960}.items():
        require(name in config and type(config[name]) is type(expected) and config[name] == expected,
                "frozen QK/RoPE config differs: " + name)
    witness_raw, witness_identity = read_file(witness_dir / "witness.json", pins["witness"])
    witness = json.loads(witness_raw)
    require(witness.get("model_revision") == MODEL_REVISION, "witness model revision differs")
    raw, identities = {"qkv": qkv_raw}, {"config": config_identity, "qkv": qkv_identity, "witness": witness_identity}
    for side in ("q", "k"):
        parameter = f"model.layers.0.self_attn.{side}_norm.weight"
        rows = [row for row in witness.get("view_witnesses", []) if row.get("parameter") == parameter]
        require(len(rows) == 1, "Q/K gamma is missing or duplicated")
        row = rows[0]
        for key, expected in {"dtype": "torch.bfloat16", "shape": [128], "element_strides": [1],
                              "element_bytes": 2, "bytes": 256, "logical_bytes": 256,
                              "storage_bytes": 256, "storage_offset_elements": 0, "expert": None}.items():
            require(key in row and type(row[key]) is type(expected) and row[key] == expected,
                    "Q/K gamma physical layout differs: " + key)
        require(isinstance(row.get("file"), str) and re.fullmatch(r"[A-Za-z0-9_-]+\.bin", row["file"]),
                "gamma file must be a local basename")
        require(isinstance(row.get("sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", row["sha256"]),
                "gamma SHA-256 is malformed")
        raw[side + "_gamma"], identities[side + "_gamma"] = read_file(witness_dir / row["file"], row["sha256"], maximum=256)
        require(len(raw[side + "_gamma"]) == 256, "Q/K gamma byte count differs")
    return {"raw": raw, "identities": identities}


def write_file(path: Path, raw: bytes) -> dict:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o600)
    try:
        view, written = memoryview(raw), 0
        while written < len(raw):
            count = os.write(fd, view[written:])
            require(count > 0, "short reference write")
            written += count
        os.fsync(fd)
    finally:
        os.close(fd)
    return {"file": path.name, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def write_json(path: Path, value: dict) -> dict:
    return write_file(path, (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())


def tensor_bytes(torch, tensor) -> bytes:
    require(tensor.device.type == "cuda" and tensor.is_contiguous(), "expected tensor must be contiguous CUDA storage")
    require(bool(torch.isfinite(tensor).all().item()), "nonfinite real-token reference tensor")
    return tensor.detach().view(torch.uint8).cpu().numpy().tobytes()


def reference_environment():
    require(sys.byteorder == "little", "reference byte format requires little endian")
    spec = importlib.util.find_spec("vllm")
    require(spec is not None and spec.origin is not None, "pinned vLLM installation is required")
    root = Path(spec.origin).resolve().parent
    sources = {name: read_file(root / name, digest)[1] for name, digest in SOURCE_PINS.items()}
    import torch
    import vllm

    require(str(torch.__version__) == TORCH_VERSION and VLLM_REVISION[:9] in str(vllm.__version__),
            "reference image Torch/vLLM version differs")
    require(torch.cuda.is_available(), "reference generation requires CUDA; Main owns device scheduling")
    torch.cuda.set_device(0)
    props = torch.cuda.get_device_properties(0)
    require(torch.cuda.get_device_capability(0) == (12, 1) and props.multi_processor_count == 48,
            "reference requires admitted SM121/48-SM device")
    layernorm = importlib.import_module("vllm.ir.ops.layernorm")
    native = layernorm.rms_norm.impls["native"]
    rms_norm = native.impl_fn
    require(native.provider == "native" and not native.inplace and rms_norm.__name__ == "rms_norm" and
            Path(inspect.getsourcefile(rms_norm)).resolve() == (root / "ir/ops/layernorm.py").resolve(),
            "IR/native RMSNorm registration differs")
    base = importlib.import_module("vllm.model_executor.layers.rotary_embedding.base")
    common = importlib.import_module("vllm.model_executor.layers.rotary_embedding.common")
    for function, path in ((base.RotaryEmbedding.forward_native, "base.py"),
                           (base.RotaryEmbedding.forward_static, "base.py"),
                           (common.ApplyRotaryEmb.forward_static, "common.py")):
        require(Path(inspect.getsourcefile(function)).resolve() ==
                (root / "model_executor/layers/rotary_embedding" / path).resolve(), "rotary callable source differs")
    for name, digest in SOURCE_PINS.items():
        read_file(root / name, digest)
    from vllm.config import CompilationConfig, CompilationMode, PassConfig, VllmConfig, set_current_vllm_config

    requested = deepcopy(NORMAL_COMPILATION)
    requested["mode"] = CompilationMode(requested["mode"])
    requested["pass_config"] = PassConfig(**requested["pass_config"])
    # Omit ModelConfig: this pinned dataclass deliberately defaults it to None
    # so offline custom-op construction does not resolve/download a model.
    current_config = VllmConfig(compilation_config=CompilationConfig(**requested))
    require(current_config.model_config is None, "offline context unexpectedly selected a model")
    compilation = current_config.compilation_config
    effective = {name: getattr(compilation, name) for name in NORMAL_COMPILATION if name != "pass_config"}
    effective["mode"] = int(compilation.mode)
    effective["pass_config"] = {name: getattr(compilation.pass_config, name)
                                for name in NORMAL_COMPILATION["pass_config"]}
    require(effective == NORMAL_COMPILATION, "effective offline compilation/custom-op settings differ from normal reference")
    priority = current_config.kernel_config.ir_op_priority
    require(priority.rms_norm == ["native"] and priority.fused_add_rms_norm == ["native"],
            "effective IR op priorities differ from normal reference")
    environment = {
        "vllm_version": str(vllm.__version__), "vllm_revision": VLLM_REVISION,
        "torch_version": str(torch.__version__), "torch_git_version": torch.version.git_version,
        "torch_cuda": torch.version.cuda, "device": props.name, "capability": [12, 1],
        "multiprocessors": 48, "source_inputs": sources,
        "offline_vllm_context": {"normal_reference_evidence": NORMAL_REFERENCE_EVIDENCE,
            "normal_engine_dtype": "bfloat16", "normal_engine_enforce_eager": False,
            "effective_compilation": effective,
            "ir_op_priority": {"rms_norm": priority.rms_norm, "fused_add_rms_norm": priority.fused_add_rms_norm},
            "model_config": None, "full_engine_recreated": False, "check_compile": False},
    }
    return torch, rms_norm, base.RotaryEmbedding, environment, set_current_vllm_config(current_config, check_compile=False)


def generate(output: Path, inputs: dict, max_positions: int, positions: tuple[int, ...], *, table_only: bool = False) -> dict:
    require(type(max_positions) is int and 1 <= max_positions <= 8192, "table capacity must be in [1,8192]")
    if not table_only:
        require(positions and len(set(positions)) == len(positions) and
                all(type(p) is int and 0 <= p < max_positions for p in positions), "reference positions are invalid")
    require(not output.exists(), "reference output must be new")
    torch, rms_norm, rotary_class, environment, current_context = reference_environment()
    generator_identity = read_file(Path(__file__).resolve())[1]
    output.mkdir()
    write_json(output / "started.json", {"reference_generation_complete": False,
        "table_generation_complete": False, "table_only": table_only, "previous_failure": PREVIOUS_FAILURE,
        "inputs": inputs["identities"], "environment": environment, "positions": positions,
        "generator": generator_identity})
    with current_context, torch.inference_mode(), torch.device("cuda"):
        def upload(raw, shape):
            # Explicit CPU buffer import; trig/cache computation below is CUDA.
            with torch.device("cpu"):
                cpu = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).clone().reshape(shape)
            return cpu.cuda()

        qkv = upload(inputs["raw"]["qkv"], (1, 5120))
        q_gamma = upload(inputs["raw"]["q_gamma"], (128,))
        k_gamma = upload(inputs["raw"]["k_gamma"], (128,))
        # The pinned vLLM constructor computes FP32 inv_freq/outer/cos/sin under
        # the CUDA default-device context, then narrows the actual cache to BF16.
        rotary = rotary_class(128, 128, 40960, 1000000.0, True, torch.bfloat16)
        require(not rotary.enabled() and rotary._forward_method.__func__ is rotary_class.forward_native,
                "RotaryEmbedding dispatch differs from the normal native path")
        require(rotary.cos_sin_cache.device.type == "cuda" and rotary.cos_sin_cache.dtype == torch.bfloat16,
                "RoPE table was not generated as CUDA BF16 by the pinned constructor")
        require(rotary.cos_sin_cache.shape == (40960, 128) and not rotary.use_flashinfer and
                not rotary.use_aiter and not rotary.apply_rotary_emb.enable_fp32_compute,
                "rotary native configuration differs")
        full_cache_sha = hashlib.sha256(tensor_bytes(torch, rotary.cos_sin_cache)).hexdigest()
        rotary.cos_sin_cache = rotary.cos_sin_cache[:max_positions].contiguous()
        table_raw = tensor_bytes(torch, rotary.cos_sin_cache)
        operand_rows = {
            "input0.bin": write_file(output / "input0.bin", tensor_bytes(torch, qkv)),
            "weight0.bin": write_file(output / "weight0.bin", tensor_bytes(torch, q_gamma)),
            "weight1.bin": write_file(output / "weight1.bin", tensor_bytes(torch, k_gamma)),
            "weight2.bin": write_file(output / "weight2.bin", table_raw),
        }
        table = {"source": "pinned RotaryEmbedding constructor on CUDA", "generated_positions": 40960,
                 "full_cache_sha256": full_cache_sha, "emitted_prefix_positions": max_positions,
                 "dtype": "torch.bfloat16", "shape": [max_positions, 128], "element_strides": [128, 1]}
        if table_only:
            for name, filename in (("qkv", "input0.bin"), ("q_gamma", "weight0.bin"), ("k_gamma", "weight1.bin")):
                require(operand_rows[filename]["sha256"] == inputs["identities"][name]["sha256"],
                        "table export changed admitted QKV/gamma bytes")
            read_file(Path(__file__).resolve(), generator_identity["sha256"])
            report = {"schema_version": 1, "kind": "qwen3-qk-rope-constructor-table", "model_revision": MODEL_REVISION,
                "generator": generator_identity, "previous_failure": PREVIOUS_FAILURE,
                "table_generation_complete": True, "reference_generation_complete": False,
                "inputs": inputs["identities"], "environment": environment,
                "kernel_id": "qwen3_moe.qk_norm_rope.v1", "max_positions": max_positions,
                "table": table, "operands": operand_rows, "cases": [], "numeric_reference_executed": False,
                "torch_compile_invoked": False, "normal_full_model_composition_proven": False,
                "native_plugin_qualified": False,
                "reference_note": "Resident table export only. No expected Q/K outputs, eager/compiled matrix, or numerical qualification."}
            write_json(output / "reference.json", report)
            return report

        # Historical source/compiled diagnostic retained below; the admitted
        # CLI only calls table_only=True and returns before reaching this code.
        def operation(qkv_input, q_weight, k_weight, position):
            q, k, v = qkv_input.split((4096, 512, 512), dim=-1)
            q = rms_norm(q.view(1, 32, 128), q_weight, 1e-6).view(1, 4096)
            k = rms_norm(k.view(1, 4, 128), k_weight, 1e-6).view(1, 512)
            q, k = rotary.forward_native(position, q, k)
            return q.view(1, 32, 128).contiguous(), k.view(1, 4, 128).contiguous(), v.view(1, 4, 128).contiguous()

        # These observed normal-reference Inductor options are not applied to
        # vLLM's old model run. This new bounded subgraph reference is separate.
        compile_options = {"enable_auto_functionalized_v2": False, "combo_kernels": True,
                           "benchmark_combo_kernel": True}
        compiled = torch.compile(operation, backend="inductor", fullgraph=True, dynamic=False, options=compile_options)
        completed = []
        for position in positions:
            position_tensor = torch.tensor([position], dtype=torch.int64, device="cuda")
            eager = operation(qkv, q_gamma, k_gamma, position_tensor)
            generated = compiled(qkv, q_gamma, k_gamma, position_tensor)
            repeated = compiled(qkv, q_gamma, k_gamma, position_tensor)
            torch.cuda.synchronize()
            rows, equal = {}, True
            for index, (plain, fused, replay) in enumerate(zip(eager, generated, repeated)):
                plain_raw, fused_raw, replay_raw = (tensor_bytes(torch, t) for t in (plain, fused, replay))
                require(fused_raw == replay_raw, "same-input compiled reference replay differs")
                equal = equal and plain_raw == fused_raw
                for path_kind, raw in (("eager", plain_raw), ("compiled", fused_raw)):
                    name = f"position-{position:06d}-{path_kind}-output{index}.bin"
                    rows[name] = write_file(output / name, raw)
            completed.append({"position": position, "eager_equals_compiled": equal, "artifacts": rows})
        require(tensor_bytes(torch, qkv) == inputs["raw"]["qkv"] and
                tensor_bytes(torch, q_gamma) == inputs["raw"]["q_gamma"] and
                tensor_bytes(torch, k_gamma) == inputs["raw"]["k_gamma"] and
                tensor_bytes(torch, rotary.cos_sin_cache) == table_raw, "reference mutated read-only input operands")
    read_file(Path(__file__).resolve(), generator_identity["sha256"])
    report = {"schema_version": 1, "kind": "qwen3-qk-norm-rope-source-reference", "model_revision": MODEL_REVISION,
        "generator": generator_identity,
        "reference_generation_complete": True, "inputs": inputs["identities"], "environment": environment,
        "kernel_id": "qwen3_moe.qk_norm_rope.v1", "max_positions": max_positions,
        "table": table,
        "operands": operand_rows, "cases": completed, "compile_options": compile_options,
        "eager_equals_compiled_all_cases": all(row["eager_equals_compiled"] for row in completed),
        "normal_full_model_composition_proven": False, "native_plugin_qualified": False,
        "reference_note": "Both pinned-source eager and compiled-subgraph outputs are retained. No reference selection is hidden."}
    write_json(output / "reference.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--qkv", type=Path, required=True)
    parser.add_argument("--witness-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-positions", type=int, default=8192)
    parser.add_argument("--positions", help="Historical numeric diagnostic; unavailable in table-only mode")
    parser.add_argument("--table-only", action="store_true", help="Export only the normal constructor's CUDA BF16 table and Resident operands")
    parser.add_argument("--check-inputs-only", action="store_true")
    args = parser.parse_args()
    inputs = admit_inputs(args.config, args.qkv, args.witness_dir)
    if args.check_inputs_only:
        print(json.dumps({"inputs_admitted": True, "identities": inputs["identities"], "gpu_executed": False}, sort_keys=True, indent=2))
        return
    require(args.output is not None, "--output is required for GPU reference generation")
    require(args.table_only and args.positions is None,
            "this repair admits only --table-only without --positions; the historical numeric matrix is not run")
    result = generate(args.output, inputs, args.max_positions, (), table_only=True)
    print(json.dumps({"table_generation_complete": result["table_generation_complete"],
                      "reference_generation_complete": False, "output": str(args.output),
                      "numeric_reference_executed": False, "native_plugin_qualified": False,
                      "normal_full_model_composition_proven": False}, sort_keys=True))


if __name__ == "__main__":
    main()
