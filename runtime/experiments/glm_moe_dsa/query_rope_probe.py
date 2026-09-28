"""Offline real-layer0 query/RoPE capture; never native or numerical acceptance.

Observe the original Triton call and the SM120 backend's original torch.cat.
No input, output, layout or arithmetic is redirected. Immediate synchronized
raw copies are diagnostic perturbations, not an unhooked/performance result.
"""

from __future__ import annotations

import argparse
import difflib
import inspect
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import latent_bmm_probe as layer_probe
import norm_rope_probe as rope_probe

common, aot = layer_probe.common, layer_probe.aot
_PATH_ARGS = layer_probe._PATH_ARGS
HELPERS = {
    **layer_probe._HELPERS,
    "latent_bmm_probe.py": "9b505134a9196b57eab57b03708a6e60e23b3abb2a547577c69ffbae245c44c9",
    "norm_rope_probe.py": "e089fa48cd3a50b0b3cb583fa7fac15e9613a5792fc3cb05c5c79752170d4891",
}
ARTIFACT_FILES = {
    "cubin": "kernel.cubin",
    "ptx_diagnostic": "kernel.ptx",
    "upstream_kernel_source": "upstream-kernels.py",
    "vllm_license": "vllm.LICENSE",
    "triton_license": "triton.LICENSE",
    "backend_source_diff": "sm120-backend-source.diff",
}
_SOURCES = {
    **layer_probe._UPSTREAM,
    **rope_probe._VLLM_SOURCES,
    "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py": "dad776336da92d0a7f65cf1b6f1f53221a35e2c1236045057a8e963a36614808",
    "vllm/models/deepseek_v32/nvidia/ops/fused_q_cutedsl.py": "548992905e056e4021e052609664f422c753f24a3eaaac46963957442c2ba808",
}
_BACKEND_SOURCE = "vllm/v1/attention/backends/mla/flashinfer_mla_sparse_sm120.py"
# This is immutable image provenance, not approval of the attention patch.
_INSTALLED_SOURCES = {
    **_SOURCES,
    _BACKEND_SOURCE: "d665ef2109b0183d48e3541ecd24e9fa8e1dc3e410983bc29b8d997af9d7cd01",
}
_BACKEND_BINDING_ROW = {
    "path": _BACKEND_SOURCE,
    "expected_bytes": 5660,
    "expected_sha256": _SOURCES[_BACKEND_SOURCE],
    "observed_bytes": 7159,
    "observed_sha256": _INSTALLED_SOURCES[_BACKEND_SOURCE],
    "reason": "adds-valid-topk-length-empty-row-and-no-dense-prefill-handling",
    "status": "allowed-mismatch",
}
ARGUMENT_NAMES = """pos_ptr q_pe_ptr q_pe_stride0 q_pe_stride1 NUM_Q_HEADS
q_pe_cos_sin_ptr q_pe_cos_sin_stride Q_PE_HALF_ROT_DIM index_q_ptr index_q_stride0
index_q_stride1 NUM_INDEX_Q_HEADS index_q_cos_sin_ptr index_q_cos_sin_stride
INDEX_Q_HALF_ROT_DIM index_q_fp8_ptr index_q_fp8_stride0 index_q_fp8_stride1
INDEX_Q_HEAD_DIM ql_nope_ptr ql_nope_stride0 ql_nope_stride1 mqa_q_fp8_ptr
mqa_q_fp8_stride0 mqa_q_fp8_stride1 q_scale_ptr QL_NOPE_DIM QL_NOPE_BLOCK
q_pe_out_ptr q_pe_out_stride0 q_pe_out_stride1 index_weights_ptr index_weights_stride
index_weights_softmax_scale index_weights_head_scale index_weights_out_ptr
index_weights_out_stride HAS_INDEXER INDEX_ROPE_INTERLEAVE QUANTIZE_MQA USE_PDL""".split()  # noqa: SIM905 -- verbatim upstream parameter order
_BACKEND_MODULE = "vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120"
_BACKEND_GEOMETRY = {
    "num_heads": 64,
    "kv_lora_rank": 512,
    "qk_nope_head_dim": 192,
    "qk_rope_head_dim": 64,
    "kernel_qk_rope_head_dim": 64,
    "rope_pad": 0,
    "kv_cache_dtype": "fp8_ds_mla",
    "supports_dense_mha_prefill": False,
    "supports_quant_query_input": False,
}
_CONSTANTS = {
    "NUM_Q_HEADS": 64,
    "Q_PE_HALF_ROT_DIM": 32,
    "NUM_INDEX_Q_HEADS": 32,
    "INDEX_Q_HALF_ROT_DIM": 32,
    "INDEX_Q_HEAD_DIM": 128,
    "QL_NOPE_DIM": 512,
    "QL_NOPE_BLOCK": 512,
    "HAS_INDEXER": True,
    "INDEX_ROPE_INTERLEAVE": True,
    "QUANTIZE_MQA": False,
    "USE_PDL": False,
}
_INPUTS = {
    "positions": ("pos_ptr", "torch.int64", [1]),
    "q_pe": ("q_pe_ptr", "torch.bfloat16", [1, 64, 64]),
    "q_rope_table": ("q_pe_cos_sin_ptr", "torch.bfloat16", None),
    "index_q": ("index_q_ptr", "torch.bfloat16", [1, 32, 128]),
    "index_rope_table": ("index_q_cos_sin_ptr", "torch.bfloat16", None),
    "ql_nope": ("ql_nope_ptr", "torch.bfloat16", [1, 64, 512]),
    "q_scale": ("q_scale_ptr", "torch.float32", None),
    "index_weights": ("index_weights_ptr", "torch.bfloat16", [1, 32]),
}
_OUTPUTS = {
    "q_pe_out": ("q_pe_out_ptr", "torch.bfloat16", [1, 64, 64]),
    "index_q_fp8": ("index_q_fp8_ptr", "torch.float8_e4m3fn", [1, 32, 128]),
    "adjusted_weights": ("index_weights_out_ptr", "torch.float32", [1, 32]),
}


def backend_source_evidence(binding, upstream, installed):
    """Close fresh file facts against a previously verified immutable binding."""
    rows = [
        row
        for row in binding["python_source"]["files"]
        if row.get("path") == _BACKEND_SOURCE
    ]
    common._same(rows, [_BACKEND_BINDING_ROW], "complete SM120 backend binding row")
    for actual, prefix in ((upstream, "expected"), (installed, "observed")):
        common._same(
            actual,
            {
                "bytes": _BACKEND_BINDING_ROW[prefix + "_bytes"],
                "sha256": _BACKEND_BINDING_ROW[prefix + "_sha256"],
            },
            "SM120 backend " + prefix + " source",
        )
    return {
        "image_binding_sha256": layer_probe.freezer.REFERENCE_BINDING_SHA256,
        "binding_row": dict(rows[0]),
        "upstream": dict(upstream),
        "installed": dict(installed),
        "attention_patch_qualification": "pending",
        "numerical_approval": False,
        "scope": "fused_q plus unchanged torch.cat only; rope_pad=0; not the patched attention chain",
        "diff_artifact": "backend_source_diff",
    }


def _checked(value, dtype, shape, label):
    metadata = layer_probe._tensor(value)
    common._same([metadata["dtype"], metadata["device"]], [dtype, "cuda:0"], label)
    if shape is not None:
        common._same(metadata["shape"], shape, label + " shape")
    elif label == "q_scale":
        if metadata["shape"] not in ([], [1]):
            raise common.QkvProbeError("q_scale must contain one FP32 value")
    elif len(metadata["shape"]) != 2 or metadata["shape"][1] != 64:
        raise common.QkvProbeError("RoPE table must contain complete 64-element rows")
    return metadata


def compiled_kernel_evidence(kernel, arguments, launch):
    """Freeze the returned external compiler ABI, not Norm/RoPE's other kernel."""
    common._same(
        list(kernel.src.fn.arg_names), ARGUMENT_NAMES, "compiled source argument order"
    )
    common._same(list(kernel.src.signature), ARGUMENT_NAMES, "compiled signature order")
    common._same(list(arguments), ARGUMENT_NAMES, "compiled actual argument closure")
    for name, expected in _CONSTANTS.items():
        common._same(arguments[name], expected, "compiled branch " + name)
        common._same(
            kernel.src.signature[name], "constexpr", "compiled constexpr " + name
        )
    grid = [
        3,
        arguments["pos_ptr"].shape[0],
        max((arguments["NUM_Q_HEADS"] + 1) // 2, arguments["NUM_INDEX_Q_HEADS"]),
    ]
    common._same(list(launch["grid"]), grid, "compiled query grid")
    common._same(launch["launch_pdl"], False, "compiled launch PDL")
    metadata = dict(kernel.metadata._asdict())
    target = metadata["target"]
    metadata["target"] = {
        name: getattr(target, name) for name in ("backend", "arch", "warp_size")
    }
    common._same(
        metadata["target"],
        {"backend": "cuda", "arch": 121, "warp_size": 32},
        "compiled target",
    )
    common._same(
        [metadata["num_warps"], metadata["num_ctas"], metadata["launch_pdl"]],
        [launch["num_warps"], 1, False],
        "compiled launch metadata",
    )
    common._same(metadata["name"], kernel.name, "compiled entry")
    for key in ("shared", "global_scratch_size", "profile_scratch_size"):
        if type(metadata[key]) is not int or metadata[key] < 0:
            raise common.QkvProbeError("invalid measured compiler resource " + key)
    scratch = {name: metadata[name + "_scratch_size"] for name in ("global", "profile")}
    if any(scratch.values()):
        raise common.QkvProbeError(
            "nonzero measured implicit scratch needs a native allocation contract"
        )
    common._same(
        list(kernel.packed_metadata),
        [metadata["num_warps"], 1, metadata["shared"]],
        "packed compiler launch metadata",
    )
    block = [metadata["num_warps"] * target.warp_size, 1, 1]
    constants, signature, parameters = {}, [], []
    dtype_names = {
        "torch.int64": "i64",
        "torch.bfloat16": "bf16",
        "torch.float32": "fp32",
        "torch.float8_e4m3fn": "fp8e4nv",
    }
    for index, name in enumerate(ARGUMENT_NAMES):
        value, kind = arguments[name], kernel.src.signature[name]
        row = {"source_index": index, "name": name, "type": kind}
        if kind == "constexpr":
            constants[(index,)] = value
            row["value"] = value
        elif kind.startswith("*"):
            row["tensor"] = layer_probe._tensor(value)
            common._same(
                kind,
                "*" + dtype_names[row["tensor"]["dtype"]],
                "compiled pointer dtype",
            )
            parameters.append(dict(row, bytes=8))
        else:
            if kind not in ("i32", "i64", "fp32") or type(value) not in (int, float):
                raise common.QkvProbeError("unsupported actual scalar ABI " + name)
            if type(value) is float and not math.isfinite(value):
                raise common.QkvProbeError("nonfinite actual scalar " + name)
            packed = struct.pack({"i32": "<i", "i64": "<q", "fp32": "<f"}[kind], value)
            row.update(value=value, packed_little_endian_hex=packed.hex())
            parameters.append(dict(row, bytes=len(packed)))
        signature.append(row)

    def indexed(mapping):
        return [
            {"index": list(key), "value": value}
            for key, value in sorted(mapping.items())
        ]

    common._same(
        indexed(kernel.src.constants),
        indexed(constants),
        "actual compiler specialization",
    )
    for name, size in scratch.items():
        parameters.append(
            {
                "name": name + "_scratch",
                "type": "*i8",
                "bytes": 8,
                "implicit": True,
                "required_bytes": size,
                "value": None,
            }
        )
    ptx = kernel.asm["ptx"]
    entries = re.findall(
        r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z_0-9]*)\s*\((.*?)\)", ptx, re.DOTALL
    )
    if len(entries) != 1 or entries[0][0] != kernel.name:
        raise common.QkvProbeError("PTX must contain exactly the actual query entry")
    declarations = entries[0][1].split(",")
    if len(declarations) != len(parameters):
        raise common.QkvProbeError(
            "PTX parameters do not close the measured Driver ABI"
        )
    for index, (row, declaration) in enumerate(zip(parameters, declarations)):
        tokens = (
            [".param", ".u64", ".ptr", ".global", ".align", "1"]
            if row["type"].startswith("*")
            else [".param", {"fp32": ".f32", "i32": ".u32", "i64": ".u64"}[row["type"]]]
        )
        common._same(
            declaration.split(),
            [*tokens, f"{kernel.name}_param_{index}"],
            "PTX parameter declaration",
        )
        row["ptx_declaration"] = declaration.strip()
    for directive, expected in (("target", "sm_121a"), ("address_size", "64")):
        common._same(
            re.findall(rf"(?m)^\s*\.{directive}\s+([^\r\n]+)", ptx),
            [expected],
            "PTX " + directive,
        )
    dimensions = re.findall(r"(?m)^\s*\.reqntid\s+([^\r\n]+)", ptx)
    if len(dimensions) != 1:
        raise common.QkvProbeError("PTX launch block is missing or ambiguous")
    actual_block = [int(value.strip()) for value in dimensions[0].split(",")]
    common._same(
        actual_block + [1] * (3 - len(actual_block)), block, "PTX launch block"
    )
    if not isinstance(kernel.asm["cubin"], bytes) or not kernel.asm["cubin"].startswith(
        b"\x7fELF"
    ):
        raise common.QkvProbeError("actual query cubin is not ELF")
    return {
        "entry": kernel.name,
        "compiled_kernel_hash": kernel.hash,
        "ordered_signature": signature,
        "constants": indexed(kernel.src.constants),
        "attrs": indexed(kernel.src.attrs),
        "metadata": metadata,
        "packed_metadata": list(kernel.packed_metadata),
        "driver_parameters": parameters,
        "grid": grid,
        "block": block,
        "shared_memory_bytes": metadata["shared"],
        "pdl": False,
        "implicit_scratch_bytes": scratch,
    }


@contextmanager
def observe_query_rope(torch, kernels, attention, capture):
    """Observe two external calls in one forward and restore both hooks on error."""
    provider = type(attention.impl)
    if (
        provider.__module__ != _BACKEND_MODULE
        or provider.__name__ != "FlashInferMLASparseSM120Impl"
        or attention._fp8_query is not False
        or attention.impl.supports_quant_query_input is not False
    ):
        raise common.QkvProbeError("query provider or quantized branch differs")

    def check_geometry():
        actual = {
            name: getattr(attention.impl, name, None) for name in _BACKEND_GEOMETRY
        }
        common._same(actual, _BACKEND_GEOMETRY, "query backend geometry")
        return actual

    geometry = check_geometry()
    native = kernels._fused_q_kernel
    original_run, original_cat = native.run, torch.cat
    forward = inspect.unwrap(type(attention.impl).forward_mqa)
    observed = {
        "kernel_calls": 0,
        "concat_calls": 0,
        "inputs": {},
        "outputs": {},
        "backend_geometry": geometry,
    }

    def run(*args, **kwargs):
        if observed["kernel_calls"]:
            raise common.QkvProbeError("duplicate query kernel call")
        observed["kernel_calls"] += 1
        arguments = dict(
            inspect.signature(native.fn)
            .bind(
                *args,
                **{
                    key: value for key, value in kwargs.items() if key in ARGUMENT_NAMES
                },
            )
            .arguments
        )
        common._same(list(arguments), ARGUMENT_NAMES, "query source argument order")
        for name, expected in _CONSTANTS.items():
            common._same(arguments[name], expected, "query branch " + name)
        grid = [
            3,
            arguments["pos_ptr"].shape[0],
            max((arguments["NUM_Q_HEADS"] + 1) // 2, arguments["NUM_INDEX_Q_HEADS"]),
        ]
        common._same(
            list(kwargs.get("grid", ())), grid, "query grid from actual arguments"
        )
        common._same(kwargs.get("launch_pdl"), False, "query launch PDL")
        common._same(kwargs.get("num_warps"), 1, "query wrapper warps")
        for role, (name, dtype, shape) in {**_INPUTS, **_OUTPUTS}.items():
            _checked(arguments[name], dtype, shape, role)
        torch.cuda.synchronize()
        for role, (name, _, _) in _INPUTS.items():
            observed["inputs"][role] = capture(role, arguments[name])
        compiled = original_run(*args, **kwargs)
        torch.cuda.synchronize()
        for role, (name, _, _) in _OUTPUTS.items():
            observed["outputs"][role] = capture(role, arguments[name])
        observed.update(
            compiled=compiled,
            arguments=arguments,
            launch={name: kwargs[name] for name in ("grid", "launch_pdl", "num_warps")},
        )
        return compiled

    def cat(*args, **kwargs):
        caller = sys._getframe(1)
        matched = (
            caller.f_code is forward.__code__
            and caller.f_locals.get("self") is attention.impl
        )
        call_site = {
            "file": caller.f_code.co_filename,
            "function": caller.f_code.co_name,
            "line": caller.f_lineno,
        }
        del caller
        if not matched:
            return original_cat(*args, **kwargs)
        check_geometry()
        if observed["concat_calls"] or "arguments" not in observed:
            raise common.QkvProbeError("duplicate or out-of-order backend concat")
        observed["concat_calls"] += 1
        observed["concat_call_site"] = call_site
        actual = observed["arguments"]
        if (
            len(args) != 1
            or type(args[0]) is not tuple
            or len(args[0]) != 2
            or args[0][0].data_ptr() != actual["ql_nope_ptr"].data_ptr()
            or args[0][1].data_ptr() != actual["q_pe_out_ptr"].data_ptr()
            or kwargs != {"dim": -1}
        ):
            raise common.QkvProbeError(
                "backend concat did not consume the actual query components"
            )
        for value, pointer_name in zip(args[0], ("ql_nope_ptr", "q_pe_out_ptr")):
            left, right = (
                layer_probe._tensor(value),
                layer_probe._tensor(actual[pointer_name]),
            )
            left.pop("object_id")
            right.pop("object_id")
            common._same(left, right, "actual concat input view")
        torch.cuda.synchronize()
        for role, value in zip(("concat_ql_nope", "concat_q_pe"), args[0]):
            observed["inputs"][role] = capture(role, value)
        result = original_cat(*args, **kwargs)
        check_geometry()
        torch.cuda.synchronize()
        observed["concat_result"] = _checked(
            result, "torch.bfloat16", [1, 64, 576], "query"
        )
        observed["outputs"]["query"] = capture("query", result)
        return result

    with patch.object(native, "run", run), patch.object(torch, "cat", cat):
        yield observed
        check_geometry()
        if observed["kernel_calls"] != 1 or observed["concat_calls"] != 1:
            raise common.QkvProbeError(
                "expected one query kernel and one backend concat"
            )


def _logical_bytes(logical, torch):
    # Changing the element width of a 0D q_scale requires a flat CPU view first.
    return logical.reshape(-1).view(torch.uint8).numpy().tobytes()


def _worker(args):
    # Admit offline Target/config/source identity before importing Torch/CUDA.
    text = layer_probe._validated_metadata(args)
    here = Path(__file__).resolve().parent
    for name, digest in HELPERS.items():
        common._same(aot.file_sha256(here / name), digest, "query helper " + name)
    cache = args.output / "triton-cache"
    common._same(
        os.environ.get("TRITON_CACHE_DIR"), str(cache), "fresh query Triton cache"
    )
    if not cache.is_dir() or cache.is_symlink() or any(cache.iterdir()):
        raise common.QkvProbeError("query capture requires an empty fresh Triton cache")
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        if name in os.environ:
            raise common.QkvProbeError(
                "detailed Lt logger is forbidden in this diagnostic"
            )
    sys.path.insert(0, str(here.parents[2] / "src"))
    import full_model_reference as full
    import layer_forward_probe as forward
    import layer_load_probe as load
    import reference_profile
    import torch
    import triton
    import verify_resident_operand_oracle as operands
    import vllm
    from bridge_fixture import capture_official as official
    from torch.utils.cpp_extension import CUDA_HOME
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version
    from vllm.model_executor.model_loader.utils import process_weights_after_loading
    from vllm.models.deepseek_v32.attention import DeepseekV32Attention
    from vllm.models.deepseek_v32.common import kernels
    from vllm.models.deepseek_v32.nvidia.model import DeepseekV32DecoderLayer
    from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
        FlashInferMLASparseSM120Impl,
    )

    common._same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "query Torch git revision",
    )
    common._same(triton.__version__, "3.7.1", "query Triton version")
    if torch.cat is not torch._C._VariableFunctions.cat:
        raise common.QkvProbeError("torch.cat is not the actual ATen builtin")
    native = kernels._fused_q_kernel
    if (
        type(native) is not triton.runtime.jit.JITFunction
        or getattr(native.run, "__func__", None) is not type(native).run
    ):
        raise common.QkvProbeError(
            "query kernel run is not the original Triton provider"
        )
    site = Path(vllm.__file__).resolve(strict=True).parent.parent
    common._same(
        str(Path(triton.__file__).resolve(strict=True).parent.parent),
        str(site),
        "query installation root",
    )
    for root, expected in ((args.vllm_source, _SOURCES), (site, _INSTALLED_SOURCES)):
        for relative, digest in expected.items():
            common._same(
                aot.file_sha256(root / relative),
                digest,
                "query pinned source " + relative,
            )
    binding = official.verify_reference_installation(args.image_binding, site_root=site)
    upstream_backend = (args.vllm_source / _BACKEND_SOURCE).read_bytes()
    installed_backend = (site / _BACKEND_SOURCE).read_bytes()
    backend_source = backend_source_evidence(
        binding,
        {"bytes": len(upstream_backend), "sha256": aot.sha256(upstream_backend)},
        {"bytes": len(installed_backend), "sha256": aot.sha256(installed_backend)},
    )
    backend_diff = "".join(
        difflib.unified_diff(
            upstream_backend.decode().splitlines(keepends=True),
            installed_backend.decode().splitlines(keepends=True),
            fromfile="upstream/" + _BACKEND_SOURCE,
            tofile="installed/" + _BACKEND_SOURCE,
        )
    ).encode()
    for relative, digest in rope_probe._TRITON_FILES.items():
        common._same(
            aot.file_sha256(site / relative),
            digest,
            "query compiler source " + relative,
        )
    finalizer = operands._finalizer_source(
        args.vllm_source, site, process_weights_after_loading
    )
    assembler = rope_probe.assembler_evidence(
        path=get_ptxas(121).path,
        resolved_path=str(Path(get_ptxas(121).path).resolve(strict=True)),
        sha256=aot.file_sha256(Path(get_ptxas(121).path)),
        version_output=get_ptxas_version(121),
    )
    artifacts, captures, callables = {}, {}, {}

    def callable_evidence(role, function):
        function = inspect.unwrap(function)
        path = Path(inspect.getsourcefile(function)).resolve(strict=True)
        relative = str(path.relative_to(site))
        digest = {**_INSTALLED_SOURCES, **rope_probe._TRITON_FILES}.get(relative)
        if digest is None or aot.file_sha256(path) != digest:
            raise common.QkvProbeError("actual query callable source differs: " + role)
        callables[role] = {
            "module": function.__module__,
            "qualname": function.__qualname__,
            "file": relative,
            "file_sha256": digest,
            "function_sha256": aot.sha256(inspect.getsource(function).encode()),
        }

    def capture(role, value):
        if role in captures:
            raise common.QkvProbeError("duplicate raw query capture " + role)
        metadata = layer_probe._tensor(value)
        storage = value.untyped_storage()
        raw_view = torch.empty(0, dtype=torch.uint8, device=value.device).set_(
            storage, 0, (storage.nbytes(),), (1,)
        )
        logical = value.detach().contiguous().cpu()
        if not bool(torch.isfinite(logical.float()).all().item()):
            raise common.QkvProbeError("nonfinite actual query tensor " + role)
        raw = _logical_bytes(logical, torch)
        if role == "positions":
            common._same(
                raw.hex(), struct.pack("<q", 0).hex(), "actual query position0"
            )
        for form, payload in (
            ("logical", raw),
            ("storage", raw_view.cpu().numpy().tobytes()),
        ):
            name = role + "." + form
            with (args.output / (name + ".bin")).open("xb") as stream:
                stream.write(payload)
            artifacts[name] = aot.artifact_receipt(name, name + ".bin", args.output)
        captures[role] = {
            "tensor": metadata,
            "logical": role + ".logical",
            "storage": role + ".storage",
            "finite": True,
        }
        return captures[role]

    for role, function in (
        ("fused_q", kernels.fused_q),
        ("fused_q_kernel", native.fn),
        ("triton_run", native.run.__func__),
        ("backend_forward_mqa", FlashInferMLASparseSM120Impl.forward_mqa),
    ):
        callable_evidence(role, function)
    torch.cuda.set_device(0)
    config = forward._make_vllm_config(args.model_root, 128, 64)
    with (
        load._single_rank(config),
        reference_profile.worker_reference_profile(
            config,
            image_binding=args.image_binding,
            vllm_source=args.vllm_source,
            pdl_enabled=False,
        ) as profile,
        torch.inference_mode(),
    ):
        torch.cuda.reset_peak_memory_stats()
        topk = torch.empty((128, 2048), dtype=torch.int32, device="cuda")
        embedding = forward._read_tensor_row(
            args.model_root, "model.embed_tokens.weight", 42
        ).to(device="cuda", dtype=config.model_config.dtype)
        embedding_receipt = forward._tensor_receipt(embedding)
        with forward._loaded_layer(args.model_root, 0, config, topk) as loaded:
            layer = loaded.module
            if (
                type(layer) is not DeepseekV32DecoderLayer
                or type(layer.self_attn) is not DeepseekV32Attention
                or type(layer.self_attn.impl) is not FlashInferMLASparseSM120Impl
            ):
                raise common.QkvProbeError(
                    "actual query layer/attention/SM120 provider differs"
                )
            for role, function in (
                ("layer_forward", layer.forward.__func__),
                ("attention_forward", layer.self_attn.forward.__func__),
                ("attention_decode", layer.self_attn._sparse_indexer_and_attn.__func__),
            ):
                callable_evidence(role, function)
            if (
                inspect.unwrap(layer.self_attn.forward.__func__).__globals__.get(
                    "fused_q"
                )
                is not kernels.fused_q
            ):
                raise common.QkvProbeError(
                    "attention does not call the original fused_q wrapper"
                )
            with (
                profile.observe_norms() as norm_dispatch,
                observe_query_rope(
                    torch, kernels, layer.self_attn, capture
                ) as observed,
            ):
                carry, execution = full._execute_layer(
                    layer, full.Carry(embedding, None), topk, config, text, 0
                )
            compiler = compiled_kernel_evidence(
                observed["compiled"], observed["arguments"], observed["launch"]
            )
            common._same(
                dict(compiler["metadata"]["extern_libs"]),
                {"libdevice": str(site / "triton/backends/nvidia/lib/libdevice.10.bc")},
                "query actual libdevice",
            )
            for left, right in (
                ("concat_ql_nope", "ql_nope"),
                ("concat_q_pe", "q_pe_out"),
            ):
                common._same(
                    artifacts[left + ".logical"]["sha256"],
                    artifacts[right + ".logical"]["sha256"],
                    "query component remained unchanged before concat",
                )
            payloads = {
                "backend_source_diff": backend_diff,
                "cubin": observed["compiled"].asm["cubin"],
                "ptx_diagnostic": observed["compiled"].asm["ptx"].encode(),
                "upstream_kernel_source": (
                    site / "vllm/models/deepseek_v32/common/kernels.py"
                ).read_bytes(),
                "vllm_license": (args.vllm_source / "LICENSE").read_bytes(),
                "triton_license": (
                    site / "triton-3.7.1.dist-info/licenses/LICENSE"
                ).read_bytes(),
            }
            common._same(
                aot.sha256(payloads["vllm_license"]),
                "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
                "vLLM license",
            )
            for role, payload in payloads.items():
                with (args.output / ARTIFACT_FILES[role]).open("xb") as stream:
                    stream.write(payload)
                artifacts[role] = aot.artifact_receipt(
                    role, ARTIFACT_FILES[role], args.output
                )
            calls = {
                "kernel_calls": observed["kernel_calls"],
                "concat_calls": observed["concat_calls"],
                "concat_call_site": observed["concat_call_site"],
                "concat_result": observed["concat_result"],
                "backend_geometry": observed["backend_geometry"],
            }
            load_receipt = loaded.load_receipt
            observed_memory = max(
                torch.cuda.max_memory_allocated(),
                torch.cuda.max_memory_reserved(),
                load._rss_bytes(),
            )
            if observed_memory > 96 * 1024**3:
                raise common.QkvProbeError(
                    "query diagnostic exceeded allocator/RSS ceiling"
                )
            del observed, carry, payloads
        del loaded, layer, embedding, topk
        libraries = {}
        for name, raw_path in layer_probe.kw.mapped_library_paths(
            Path("/proc/self/maps").read_text()
        ).items():
            path = Path(raw_path).resolve(strict=True)
            directory = "torch/lib" if name == "libtorch_cuda.so" else "nvidia/cu13/lib"
            common._same(
                str(path),
                str((site / directory / name).resolve(strict=True)),
                "query loaded library path",
            )
            common._same(
                aot.file_sha256(path),
                layer_probe.kw._LIBRARIES[name],
                "query loaded library hash",
            )
            libraries[name] = {
                "mapped_path": raw_path,
                "path": str(path),
                "sha256": layer_probe.kw._LIBRARIES[name],
                "bytes": path.stat().st_size,
            }
        identity = profile.identity
    # Neither a completed forward nor a compiler artifact promotes qualification.
    binary = aot.inspect_single_elf_no_ptx(
        Path(CUDA_HOME), args.output / "kernel.cubin", expected_elf_arch="sm_121a"
    )
    common._same(
        list(aot.kernel_entry_symbols(Path(CUDA_HOME), args.output / "kernel.cubin")),
        [compiler["entry"]],
        "query ELF entry closure",
    )
    layer_probe._validated_metadata(args)
    for name, digest in HELPERS.items():
        common._same(
            aot.file_sha256(here / name), digest, "unchanged query helper " + name
        )
    for root, expected in ((args.vllm_source, _SOURCES), (site, _INSTALLED_SOURCES)):
        for relative, digest in expected.items():
            common._same(
                aot.file_sha256(root / relative),
                digest,
                "unchanged query source " + relative,
            )
    common._json(
        args.output / "worker.json",
        {
            "worker_execution_completed": True,
            "measurement_completed": False,
            "parity_verified": False,
            "full_layer_qualified": False,
            "full_model": False,
            "unhooked_chain": False,
            "aot_bundle": False,
            "layer_id": 0,
            "token_id": 42,
            "position": 0,
            "max_positions": 128,
            "block_size": 64,
            "scope": "official layer0 token42 position0; actual full-indexer BF16-query Triton call plus actual SM120 backend concat only",
            "diagnostic_perturbation": "immediate synchronized logical/full-storage copies; original calls/operands/layout/math unchanged",
            "shared_indexer_qualified": False,
            "nonzero_positions_qualified": False,
            "target": {
                "model_id": layer_probe.freezer.MODEL_ID,
                "revision": layer_probe.freezer.MODEL_REVISION,
                "config_sha256": layer_probe.freezer.CONFIG_SHA256,
                "index_sha256": layer_probe.freezer.INDEX_SHA256,
            },
            "embedding": embedding_receipt,
            "load": load_receipt,
            "execution": execution,
            "norm_dispatch": norm_dispatch,
            "worker_reference_profile": identity,
            "finalizer": finalizer,
            "actual_callables": callables,
            "torch_cat_provider": "torch._C._VariableFunctions.cat",
            "loaded_libraries": libraries,
            "compiler": compiler,
            "binary": binary,
            "assembler": assembler,
            "artifacts": artifacts,
            "captures": captures,
            **calls,
            "source_extension": _SOURCES,
            "installed_source_extension": _INSTALLED_SOURCES,
            "backend_source_reconciliation": backend_source,
            "attention_patch_qualification": "pending",
            "compiler_source_sha256": rope_probe._TRITON_FILES,
            "helper_source_sha256": HELPERS,
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
            "observed_allocator_rss_max_bytes": observed_memory,
            "complete_uma_budget_proven": False,
        },
    )


def _publish(args, staging):
    aot.artifact_receipt("worker", "worker.json", staging)
    receipt = json.loads((staging / "worker.json").read_bytes())
    for key, expected in {
        "worker_execution_completed": True,
        "measurement_completed": False,
        "parity_verified": False,
        "full_layer_qualified": False,
        "full_model": False,
        "unhooked_chain": False,
        "aot_bundle": False,
        "attention_patch_qualification": "pending",
        "backend_geometry": _BACKEND_GEOMETRY,
        "kernel_calls": 1,
        "concat_calls": 1,
        "layer_id": 0,
        "token_id": 42,
        "position": 0,
        "max_positions": 128,
        "block_size": 64,
        "helper_source_sha256": HELPERS,
        "probe_source_sha256": aot.file_sha256(Path(__file__)),
    }.items():
        common._same(receipt.get(key), expected, "query worker " + key)
    roles = {
        **_INPUTS,
        **_OUTPUTS,
        "concat_ql_nope": _INPUTS["ql_nope"],
        "concat_q_pe": _OUTPUTS["q_pe_out"],
        "query": (None, "torch.bfloat16", [1, 64, 576]),
    }
    common._same(sorted(receipt["captures"]), sorted(roles), "query capture closure")
    expected_files = {
        **ARTIFACT_FILES,
        **{
            role + "." + form: role + "." + form + ".bin"
            for role in roles
            for form in ("logical", "storage")
        },
    }
    common._same(
        sorted(receipt["artifacts"]), sorted(expected_files), "query artifact closure"
    )
    for role, filename in expected_files.items():
        row = receipt["artifacts"][role]
        common._same(
            [row["role"], row["file"]], [role, filename], "query artifact filename"
        )
        actual = aot.artifact_receipt(role, filename, staging)
        common._same(
            [actual["bytes"], actual["sha256"]],
            [row["bytes"], row["sha256"]],
            "query artifact bytes/hash",
        )
    for role, (_, dtype, shape) in roles.items():
        row = receipt["captures"][role]
        metadata = row["tensor"]
        common._same(
            [metadata["dtype"], metadata["device"]],
            [dtype, "cuda:0"],
            "retained query tensor",
        )
        if shape is not None:
            common._same(metadata["shape"], shape, "retained query shape")
        else:
            valid = (
                metadata["shape"] in ([], [1])
                if role == "q_scale"
                else len(metadata["shape"]) == 2
                and type(metadata["shape"][0]) is int
                and metadata["shape"][0] > 0
                and metadata["shape"][1] == 64
            )
            if not valid:
                raise common.QkvProbeError("retained RoPE/scale extent differs")
        width = {
            "torch.bfloat16": 2,
            "torch.float32": 4,
            "torch.int64": 8,
            "torch.float8_e4m3fn": 1,
        }[dtype]
        for form, size in (
            ("logical", math.prod(metadata["shape"]) * width),
            ("storage", metadata["storage_bytes"]),
        ):
            common._same(row[form], role + "." + form, "retained query role")
            common._same(
                receipt["artifacts"][row[form]]["bytes"], size, "retained query extent"
            )
    receipt["log_artifacts"] = [
        aot.artifact_receipt("worker_log", name, staging)
        for name in ("worker.stdout.log", "worker.stderr.log")
    ]
    receipt["measurement_completed"] = True
    common._json(staging / "measurement.json", receipt)
    aot.publish_staging_directory(staging, args.output)


def _parent(args):
    if args.output.exists() or args.output.is_symlink():
        raise common.QkvProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(prefix="." + args.output.name + "-", dir=args.output.parent)
    )
    (staging / "triton-cache").mkdir()
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("TRITON_")
    }
    for name in ("CUBLASLT_LOG_LEVEL", "CUBLASLT_LOG_MASK", "CUBLASLT_LOG_FILE"):
        environment.pop(name, None)
    environment.update(
        TRITON_CACHE_DIR=str(staging / "triton-cache"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    for name in _PATH_ARGS:
        command.extend(
            [
                "--" + name.replace("_", "-"),
                str(staging if name == "output" else getattr(args, name)),
            ]
        )
    try:
        with (
            (staging / "worker.stdout.log").open("wb") as stdout,
            (staging / "worker.stderr.log").open("wb") as stderr,
        ):
            worker = subprocess.run(
                command,
                env=environment,
                stdout=stdout,
                stderr=stderr,
                timeout=900,
                check=False,
            )
        if worker.returncode:
            raise common.QkvProbeError(
                f"query worker failed: exit {worker.returncode}; retained {staging}"
            )
        _publish(args, staging)
    except Exception as error:
        if staging.is_dir():
            common._json(
                staging / "failure.json",
                {
                    "measurement_completed": False,
                    "parity_verified": False,
                    "error": str(error),
                    "retained_directory": str(staging),
                },
            )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        for name in _PATH_ARGS:
            value = getattr(args, name)
            if value.is_symlink():
                raise common.QkvProbeError("symlink argument is forbidden: " + name)
            setattr(args, name, value.absolute())
        if not args.worker and args.output.exists():
            raise common.QkvProbeError("output must be a fresh nonexistent directory")
        layer_probe._validated_metadata(args)
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- a failed diagnostic is never acceptance
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
