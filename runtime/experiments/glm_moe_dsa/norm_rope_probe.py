"""Offline position-0/full-indexer Triton capture, not native/parity acceptance.

Calls pinned vLLM's real four-CTA fused_norm_rope wrapper. Python, Triton
compilation and diagnostic PTX belong only to this measurement tool, never to
online Runtime. Source: vLLM 487ecf187d3dfe74d2cf6119a92881dba403c219,
models/deepseek_v32/common/kernels.py (Apache-2.0); no kernel math is rewritten.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import kw_probe
import qkv_a_probe as common

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE.parents[1] / "backends/deepgemm_aot/tools"))
import aot_freeze_support as aot

# Pinned kernel's source order, including the constexpr arguments. Do not use
# CudaLauncher's filtered signature as though it were the original Python ABI.
_ARG_NAMES = """pos_ptr q_c_ptr q_c_stride q_rms_norm_w_ptr q_rms_eps
q_c_out_ptr q_c_out_stride Q_DIM Q_BLOCK_SIZE kv_ptr kv_stride
kv_rms_norm_w_ptr kv_rms_eps KV_DIM kpe_ptr kpe_stride
kpe_rope_cos_sin_cache_ptr kpe_rope_cos_sin_cache_stride KPE_HALF_ROT_DIM
index_k_ptr index_k_stride index_k_layer_norm_w_ptr index_k_layer_norm_bias_ptr
index_k_layer_norm_eps INDEX_K_DIM INDEX_K_BLOCK_SIZE
index_k_rope_cos_sin_cache_ptr index_k_rope_cos_sin_cache_stride INDEX_K_HALF_ROT_DIM
slot_mapping_ptr indexer_cache_ptr indexer_cache_scale_ptr indexer_cache_block_size
indexer_cache_stride mla_cache_ptr mla_cache_block_stride mla_cache_entry_stride
MLA_CACHE_FP8 mla_cache_scale_ptr mla_cache_ds_scale_ptr mla_cache_ds_rope_ptr
MLA_CACHE_DS_MLA MLA_NUM_TILES MLA_TILE_DIM topk_indices_ptr topk_indices_stride
TOPK TOPK_BLOCK_SIZE HAS_INDEXER INDEX_ROPE_INTERLEAVE USE_PDL""".split()  # noqa: SIM905 -- compact transcription of the external 51-argument ABI
_CONSTANTS = {
    "Q_DIM": 2048,
    "Q_BLOCK_SIZE": 2048,
    "KV_DIM": 512,
    "KPE_HALF_ROT_DIM": 32,
    "INDEX_K_DIM": 128,
    "INDEX_K_BLOCK_SIZE": 128,
    "INDEX_K_HALF_ROT_DIM": 32,
    "MLA_CACHE_FP8": False,
    "MLA_CACHE_DS_MLA": True,
    "MLA_NUM_TILES": 4,
    "MLA_TILE_DIM": 128,
    "TOPK": 2048,
    "TOPK_BLOCK_SIZE": 1024,
    "HAS_INDEXER": True,
    "INDEX_ROPE_INTERLEAVE": True,
    "USE_PDL": False,
}
_SCALARS = {
    "q_c_stride": 2624,
    "q_rms_eps": 1e-5,
    "q_c_out_stride": 2048,
    "kv_stride": 2624,
    "kv_rms_eps": 1e-5,
    "kpe_stride": 2624,
    "kpe_rope_cos_sin_cache_stride": 64,
    "index_k_stride": 160,
    "index_k_layer_norm_eps": 1e-6,
    "index_k_rope_cos_sin_cache_stride": 64,
    "indexer_cache_block_size": 64,
    "indexer_cache_stride": 132,
    "mla_cache_block_stride": 41984,
    "mla_cache_entry_stride": 656,
    "topk_indices_stride": 2048,
}
_POINTER_TYPES = {
    "pos_ptr": "i64",
    "q_c_ptr": "bf16",
    "q_rms_norm_w_ptr": "bf16",
    "q_c_out_ptr": "bf16",
    "kv_ptr": "bf16",
    "kv_rms_norm_w_ptr": "bf16",
    "kpe_ptr": "bf16",
    "kpe_rope_cos_sin_cache_ptr": "bf16",
    "index_k_ptr": "bf16",
    "index_k_layer_norm_w_ptr": "fp32",
    "index_k_layer_norm_bias_ptr": "fp32",
    "index_k_rope_cos_sin_cache_ptr": "bf16",
    "slot_mapping_ptr": "i64",
    "indexer_cache_ptr": "fp8e4nv",
    "indexer_cache_scale_ptr": "fp32",
    "mla_cache_ptr": "fp8e4nv",
    "mla_cache_scale_ptr": "fp32",
    "mla_cache_ds_scale_ptr": "fp32",
    "mla_cache_ds_rope_ptr": "bf16",
    "topk_indices_ptr": "i32",
}
_TORCH_DTYPES = {
    "i64": "torch.int64",
    "i32": "torch.int32",
    "bf16": "torch.bfloat16",
    "fp32": "torch.float32",
    "fp8e4nv": "torch.float8_e4m3fn",
}
_PATH_ARGS = (
    "package",
    "model_root",
    "vllm_source",
    "image_binding",
    "qkv_receipt",
    "kw_receipt",
    "output",
)
_SHA_ARGS = (
    "expected_model_root_sha256",
    "expected_qkv_receipt_sha256",
    "expected_kw_receipt_sha256",
)
_VLLM_SOURCES = {
    "vllm/models/deepseek_v32/common/kernels.py": "9f600541c0895436526f02c0369dca6fc06b629cba75dfeb8e717760a11be7f0",
    "vllm/models/deepseek_v32/attention.py": "1f79c44a58e60bc15e00ba57790e1e4a1853df3cf03b39067e8b51e004bf9e52",
}
# Independently read from the fixed reference image, without a GPU/compilation.
_TRITON_FILES = {
    "triton/compiler/compiler.py": "021a45ca590052ab6ca6d850eb0a102abf542165836ad92bfb3bb573218fc5d3",
    "triton/runtime/jit.py": "5fe46fbfac257a2b8645b7a2cc709232273d42dd5e1d55de9770b412a9476d77",
    "triton/backends/compiler.py": "c5d3403b88b5bb728f8ac78c55163198e418430f126c842892c68cb4b6baaa78",
    "triton/backends/nvidia/compiler.py": "d012f2a7e705592e590630a0df58099ceeb9ef71517c561fc81644c0c9399658",
    "triton/backends/nvidia/driver.py": "992ba21e12ee170a904f3a1caca24a78ce3dd66b661087faea5973b995480f63",
    "triton/backends/nvidia/driver.c": "835f068cf517d237dc62be91275261e260c2bae985a9242fd28866303c1e5a60",
    "triton/_C/libtriton.so": "cb4a967264210c849e7f9225c880ad11cb2005450dd2651bdf9b55c757d11220",
    "triton/backends/nvidia/bin/ptxas-blackwell": "39c5a1275fd0809d5f1f009497f3f78fd5e7c7450361e6902ecfdb8b42780b07",
    "triton/backends/nvidia/lib/libdevice.10.bc": "5c2fae37c86e68c3a38605a95f512d7d12d5f3db986310be47f57304aa72a5ee",
    "triton-3.7.1.dist-info/licenses/LICENSE": "92640fb97222fd0a698ff28ce0c3782c172623f8d6c609b557636a80f28fb946",
}


class NormRopeProbeError(RuntimeError):
    """The bounded measurement's inputs or actual compiler contract differ."""


def _same(actual, expected, label):
    if aot.canonical_json(actual) != aot.canonical_json(expected):
        raise NormRopeProbeError(f"norm/RoPE {label} differs")


def assembler_evidence(*, path, resolved_path, sha256, version_output):
    """Admit the observed GPU-worker assembler, without changing its selector.

    CPU-only imports selected Triton's bundled tool; the GPU worker selected
    this CUDA toolkit binary. This records that distinction, not its cause.
    """
    identity = {"path": path, "resolved_path": resolved_path, "sha256": sha256}
    _same(
        identity,
        {
            "path": "/usr/local/cuda/bin/ptxas",
            "resolved_path": "/usr/local/cuda-13.0/bin/ptxas",
            "sha256": "a1941a04ca4fd233b2fbe50c625b1e72b3d5f79ebe80209a272c85482dfbb487",
        },
        "actual assembler identity",
    )
    if type(version_output) is not str:
        raise NormRopeProbeError("actual assembler version output must be text")
    _same(
        re.findall(r"\bV(\d+\.\d+\.\d+)\b", version_output),
        ["13.0.88"],
        "actual assembler version",
    )
    return {**identity, "version": "13.0.88", "version_output": version_output}


def _regular(path):
    # Static path admission, not a claim of protection against concurrent
    # hostile replacement. In particular, never begin a blocking FIFO read.
    path = Path(path).absolute()
    if any(part.is_symlink() for part in (path, *path.parents)) or not path.is_file():
        raise NormRopeProbeError(f"regular non-symlink input required: {path}")
    return path.read_bytes()


def _receipt(path, expected_sha):
    if (
        type(expected_sha) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_sha) is None
    ):
        raise NormRopeProbeError("invalid external receipt SHA-256")
    payload = _regular(path)
    _same(aot.sha256(payload), expected_sha, "external receipt SHA-256")
    return json.loads(payload)


def _raw(root, document, role, width):
    row = document["raw_artifacts"][role]
    for key, expected in {
        "role": role,
        "file": role + ".bin",
        "bytes": width * 2,
        "dtype": "torch.bfloat16",
        "shape": [1, width],
        "element_strides": [width, 1],
        "finite": True,
    }.items():
        _same(row.get(key), expected, f"{role} {key}")
    raw = _regular(root / row["file"])
    _same(len(raw), width * 2, f"{role} raw bytes")
    _same(aot.sha256(raw), row["sha256"], f"{role} raw SHA-256")
    # BF16 little-endian exponent; no Torch import or device-pointer access.
    if any(
        (raw[i] | raw[i + 1] << 8) & 0x7F80 == 0x7F80 for i in range(0, len(raw), 2)
    ):
        raise NormRopeProbeError(f"nonfinite {role} raw value")
    return raw


def measurement_inputs(package, expected_root, qkv_path, qkv_sha, kw_path, kw_sha):
    """Admit external receipts against an already retained-FD-verified Package.

    Return only the five Resident descriptors, two merged raw projections and
    detached provenance. This does not turn measurement into parity evidence.
    """
    if (
        type(expected_root) is not str
        or re.fullmatch(r"[0-9a-f]{64}", expected_root) is None
    ):
        raise NormRopeProbeError("invalid external Model root SHA-256")
    _same(package["verification"]["model_index_sha256"], expected_root, "Package root")
    prefix = kw_probe.kw_package_inputs(package)
    selected = {}
    for role, name, dtype, size, shape, strides in (
        ("rope", "rope.cos_sin_cache", "bf16", 2, [128, 64], [64, 1]),
        ("q_gamma", "layer.0.q_a_norm.gamma", "bf16", 2, [2048], [1]),
        ("kv_gamma", "layer.0.kv_a_norm.gamma", "bf16", 2, [512], [1]),
        ("k_weight", "layer.0.indexer.k_norm.weight", "fp32", 4, [128], [1]),
        ("k_bias", "layer.0.indexer.k_norm.bias", "fp32", 4, [128], [1]),
    ):
        rows = [row for row in package["views"] if row["view_id"] == "resident." + name]
        if len(rows) != 1:
            raise NormRopeProbeError(f"missing/duplicate Resident operand: {name}")
        length = size
        for dimension in shape:
            length *= dimension
        for key, expected in {
            "dtype": dtype,
            "element_bytes": size,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
            "length": length,
        }.items():
            _same(rows[0].get(key), expected, f"{name} {key}")
        selected[role] = dict(rows[0])
    nodes = package["plan"]["nodes"]
    if len(nodes) < 5:
        raise NormRopeProbeError("Package lacks the fused norm/RoPE node")
    for key, expected in {
        "node_id": "layer.0.norm_rope_cache",
        "kernel_id": "glm_moe_dsa.fused_norm_rope_cache.v1",
        "dependencies": ["layer.0.full_indexer_kw"],
        "inputs": [
            "activation.layer.0.q_c",
            "activation.layer.0.kv_c",
            "activation.layer.0.k_pe",
            "input.positions",
            "activation.layer.0.index_k",
        ],
        "outputs": ["activation.layer.0.normalized_q_c"],
        "resident_views": [row["view_id"] for row in selected.values()],
        "mutable_state": ["state.layer.0.mla_cache", "state.layer.0.indexer_cache"],
        "workspace_bytes": 0,
        "workspace_alignment": 256,
    }.items():
        _same(nodes[4].get(key), expected, f"Plan norm/RoPE {key}")
    for name, dtype, size, shape, strides in (
        ("input.positions", "int64", 8, [1], [1]),
        ("activation.layer.0.normalized_q_c", "bf16", 2, [1, 2048], [2048, 1]),
        ("state.layer.0.mla_cache", "uint8", 1, [2, 64, 656], [41984, 656, 1]),
        ("state.layer.0.indexer_cache", "uint8", 1, [2, 64, 132], [8448, 132, 1]),
    ):
        rows = [row for row in package["plan"]["buffers"] if row["buffer_id"] == name]
        if len(rows) != 1:
            raise NormRopeProbeError(f"missing/duplicate Plan buffer: {name}")
        length = size
        for dimension in shape:
            length *= dimension
        for key, expected in {
            "dtype": dtype,
            "element_bytes": size,
            "shape": shape,
            "element_strides": strides,
            "bytes": length,
        }.items():
            _same(rows[0].get(key), expected, f"Plan {name} {key}")
    documents = {"qkv": _receipt(qkv_path, qkv_sha), "kw": _receipt(kw_path, kw_sha)}
    for document in documents.values():
        for key, expected in {
            "measurement_completed": True,
            "worker_execution_completed": True,
            "expected_model_root_sha256": expected_root,
            "package_verification": package["verification"],
        }.items():
            _same(document.get(key), expected, f"input receipt {key}")
        for role in ("embedding", "gamma"):
            row = document["package_reads"][role]
            for key, expected in {
                "view": prefix[role],
                "view_relative_offset": 42 * 12288 if role == "embedding" else 0,
                "read_bytes": 12288,
            }.items():
                _same(row.get(key), expected, f"input Norm {role} {key}")
    qkv, kw = documents["qkv"], documents["kw"]
    _same(
        qkv["worker_reference_profile"],
        kw["worker_reference_profile"],
        "input Worker profiles",
    )
    for role in ("embedding", "gamma"):
        _same(
            qkv["package_reads"][role], kw["package_reads"][role], f"same Norm {role}"
        )
    q_norm = _raw(qkv_path.parent, qkv, "norm_output", 6144)
    _same(
        aot.sha256(q_norm),
        aot.sha256(_raw(kw_path.parent, kw, "norm_output", 6144)),
        "same Norm output",
    )
    payloads = {
        "qkv_output": _raw(qkv_path.parent, qkv, "qkv_output", 2624),
        "kw_output": _raw(kw_path.parent, kw, "kw_output", 160),
    }
    return (
        selected,
        payloads,
        {
            "qkv_receipt_sha256": qkv_sha,
            "kw_receipt_sha256": kw_sha,
            "norm_output_sha256": aot.sha256(q_norm),
            "worker_reference_profile": qkv["worker_reference_profile"],
            "package_verification": package["verification"],
            "projection_artifacts": {
                kind: document["raw_artifacts"][kind + "_output"]
                for kind, document in documents.items()
            },
        },
    )


def _tensor(value):
    return {
        "dtype": str(value.dtype),
        "shape": list(value.shape),
        "element_strides": list(value.stride()),
        "storage_offset": value.storage_offset(),
        "storage_bytes": value.untyped_storage().nbytes(),
        "device_pointer": value.data_ptr(),
        "device": str(value.device),
    }


def compiled_kernel_evidence(kernel, arguments, bindings, grid, launch_pdl):
    """Close the returned CompiledKernel ABI against the actual wrapper call.

    The two implicit scratch pointers exist even when their required bytes are
    zero. Their nonzero forms need an explicit future native allocation contract
    and are rejected, not silently omitted from Driver argument packing.
    """
    _same(list(kernel.src.fn.arg_names), _ARG_NAMES, "source argument order")
    _same(list(kernel.src.signature), _ARG_NAMES, "actual signature order")
    _same(sorted(arguments), sorted(_ARG_NAMES), "actual argument closure")
    _same(sorted(bindings), sorted(_POINTER_TYPES), "owned tensor binding closure")
    _same(list(grid), [4, 1], "actual four-CTA grid")
    _same(launch_pdl, False, "actual launch PDL")
    metadata = {
        name: getattr(kernel.metadata, name) for name in kernel.metadata._asdict()
    }
    for key, expected in {
        "num_warps": 4,
        "num_ctas": 1,
        "shared": 16,
        "launch_pdl": False,
        "launch_cooperative_grid": False,
        "global_scratch_size": 0,
        "profile_scratch_size": 0,
    }.items():
        _same(metadata.get(key), expected, f"compiler {key}")
    target = metadata["target"]
    metadata["target"] = {
        name: getattr(target, name) for name in ("backend", "arch", "warp_size")
    }
    _same(
        metadata["target"],
        {"backend": "cuda", "arch": 121, "warp_size": 32},
        "compiler target",
    )
    _same(metadata.get("tmem_size", 0), 0, "compiler tensor-memory requirement")
    _same(
        list(kernel.packed_metadata),
        [4, 1, metadata["shared"]],
        "packed launch metadata",
    )
    _same(kernel.name, metadata["name"], "actual entry name")
    expected_constants, expected_attrs, signature, parameters = {}, {}, [], []
    for index, name in enumerate(_ARG_NAMES):
        value, kind = arguments[name], kernel.src.signature[name]
        row = {"source_index": index, "name": name, "type": kind}
        if name in _CONSTANTS:
            _same(value, _CONSTANTS[name], f"actual constexpr {name}")
            _same(kind, "constexpr", f"constexpr signature {name}")
            expected_constants[(index,)] = value
            # Triton 3.7.1 _pack_args retains parse_attr("") for constexprs.
            expected_attrs[(index,)] = []
            row["value"] = value
        else:
            if name in _SCALARS:
                _same(value, _SCALARS[name], f"actual scalar {name}")
                expected_kind = "fp32" if type(value) is float else "i32"
                row["value"] = value
                divisible = type(value) is int and value % 16 == 0
            else:
                _same(
                    _tensor(value),
                    _tensor(bindings[name]),
                    f"actual tensor binding {name}",
                )
                row["tensor"] = _tensor(value)
                _same(
                    row["tensor"]["dtype"],
                    _TORCH_DTYPES[_POINTER_TYPES[name]],
                    f"tensor dtype {name}",
                )
                _same(row["tensor"]["device"], "cuda:0", f"tensor device {name}")
                pointer = row["tensor"]["device_pointer"]
                if type(pointer) is not int or pointer <= 0 or pointer >= 2**64:
                    raise NormRopeProbeError(f"invalid tensor pointer: {name}")
                # Freeze the observed aligned instance; do not silently admit
                # another specialization by deleting a pointer's attrs key.
                _same(pointer % 16, 0, f"captured tensor alignment {name}")
                divisible = True
                expected_kind = "*" + _POINTER_TYPES[name]
            _same(kind, expected_kind, f"actual ABI type {name}")
            if divisible:
                expected_attrs[(index,)] = [("tt.divisibility", 16)]
            elif type(value) is int:
                # The observed stride132 also has an explicit empty attr row;
                # FP32 epsilons alone have no attrs keys in this specialization.
                expected_attrs[(index,)] = []
            parameters.append(dict(row, bytes=8 if kind.startswith("*") else 4))
        signature.append(row)

    # Index-keyed compiler dictionaries are represented losslessly as ordered
    # rows in JSON, rather than stringifying tuple keys into a new ABI format.
    def indexed(mapping):
        return [
            {"index": list(key), "value": value}
            for key, value in sorted(mapping.items())
        ]

    _same(
        indexed(kernel.src.constants), indexed(expected_constants), "compiler constants"
    )
    actual_attrs, wanted_attrs = indexed(kernel.src.attrs), indexed(expected_attrs)
    if aot.canonical_json(actual_attrs) != aot.canonical_json(wanted_attrs):
        # Compiler indices/attributes only: no arguments, pointers or payloads.
        raise NormRopeProbeError(
            "norm/RoPE compiler alignment attrs differs: "
            + json.dumps(
                {"actual": actual_attrs, "expected": wanted_attrs},
                sort_keys=True,
                allow_nan=False,
            )
        )
    for name in ("global_scratch", "profile_scratch"):
        parameters.append(
            {"name": name, "type": "*i8", "bytes": 8, "value": None, "implicit": True}
        )
    ptx = kernel.asm["ptx"]
    entries = re.findall(
        r"\.visible\s+\.entry\s+([A-Za-z_][A-Za-z_0-9]*)\s*\((.*?)\)", ptx, re.DOTALL
    )
    if len(entries) != 1 or entries[0][0] != kernel.name:
        raise NormRopeProbeError("PTX diagnostic must have exactly the actual entry")
    for directive, expected in (
        ("version", "9.0"),
        ("target", "sm_121a"),
        ("address_size", "64"),
        ("reqntid", "128"),
    ):
        values = re.findall(rf"(?m)^[ \t]*\.{directive}[ \t]+([^\r\n]+)", ptx)
        _same([value.strip() for value in values], [expected], f"PTX {directive}")
    declarations = entries[0][1].split(",")
    if len(declarations) != len(parameters):
        raise NormRopeProbeError("PTX parameter count does not close Driver ABI")
    for ordinal, (row, declaration) in enumerate(zip(parameters, declarations)):
        # Match the observed PTX ABI tokens, not just equal-width storage.
        # In particular, fp32 is not u32 and all 22 pointers include qualifiers.
        tokens = (
            [".param", ".u64", ".ptr", ".global", ".align", "1"]
            if row["type"].startswith("*")
            else [".param", ".f32" if row["type"] == "fp32" else ".u32"]
        )
        _same(
            declaration.split(),
            [*tokens, f"{kernel.name}_param_{ordinal}"],
            f"PTX parameter {ordinal} declaration",
        )
        row["ptx_declaration"] = declaration.strip()
    if not isinstance(kernel.asm["cubin"], bytes) or not kernel.asm["cubin"].startswith(
        b"\x7fELF"
    ):
        raise NormRopeProbeError("actual cubin is not an ELF binary")
    return {
        "entry": kernel.name,
        "compiled_kernel_hash": kernel.hash,
        "ordered_signature": signature,
        "constants": indexed(kernel.src.constants),
        "attrs": indexed(kernel.src.attrs),
        "metadata": metadata,
        "packed_metadata": list(kernel.packed_metadata),
        "driver_parameters": parameters,
        "grid": [4, 1, 1],
        "block": [128, 1, 1],
        "shared_memory_bytes": metadata["shared"],
        "pdl": False,
        "implicit_scratch_bytes": {"global": 0, "profile": 0},
    }


def _worker(args):
    sys.path.insert(0, str(_HERE.parents[2] / "src"))
    import reference_profile
    import verify_resident_operand_oracle as operands

    for module, digest in (
        (reference_profile, common._PROFILE_SHA256),
        (operands, common._PACKAGE_READER_SHA256),
        (common, kw_probe._COMMON_SHA256),
    ):
        _same(aot.file_sha256(Path(module.__file__)), digest, "bound helper SHA-256")
    _same(
        aot.file_sha256(args.model_root / "config.json"),
        operands._CONFIG_SHA256,
        "official raw config SHA-256",
    )
    _same(
        aot.file_sha256(args.model_root / "model.safetensors.index.json"),
        operands._INDEX_SHA256,
        "official index SHA-256",
    )
    resident_payloads, package_reads = {}, {}
    with operands._verified_package(args.package, args.expected_model_root_sha256) as (
        package,
        read,
    ):
        _same(
            package["plan"]["identity"]["source_layout_sha256"],
            operands._LAYOUT_SHA256,
            "official source layout",
        )
        selected, projection_payloads, binding = measurement_inputs(
            package,
            args.expected_model_root_sha256,
            args.qkv_receipt,
            args.expected_qkv_receipt_sha256,
            args.kw_receipt,
            args.expected_kw_receipt_sha256,
        )
        for role, view in selected.items():
            resident_payloads[role] = read(view["view_id"])
            package_reads[role] = {
                "view": view,
                "raw_sha256": aot.sha256(resident_payloads[role]),
            }
    # Retained-FD verification has exited successfully before importing CUDA.
    import layer_forward_probe as forward
    import layer_load_probe as load
    import torch
    import triton
    import vllm
    from torch.utils.cpp_extension import CUDA_HOME
    from triton.backends.nvidia.compiler import get_ptxas, get_ptxas_version
    from vllm.models.deepseek_v32.common import kernels

    _same(triton.__version__, "3.7.1", "Triton version")
    _same(
        torch.version.git_version,
        "cf30153c4c131c8164ee7798e5022d810682e2cb",
        "Torch git revision",
    )
    site = Path(triton.__file__).resolve(strict=True).parent.parent
    _same(
        Path(vllm.__file__).resolve(strict=True).parent.parent.as_posix(),
        site.as_posix(),
        "vLLM/Triton installation root",
    )
    for relative, digest in _VLLM_SOURCES.items():
        for root in (args.vllm_source, site):
            _same(aot.file_sha256(root / relative), digest, f"pinned source {relative}")
    for relative, digest in _TRITON_FILES.items():
        _same(
            aot.file_sha256(site / relative), digest, f"pinned Triton file {relative}"
        )
    _same(
        aot.file_sha256(args.vllm_source / "LICENSE"),
        "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
        "vLLM license",
    )
    ptxas_path = get_ptxas(121).path
    ptxas_version = get_ptxas_version(121)
    assembler = assembler_evidence(
        path=ptxas_path,
        resolved_path=Path(ptxas_path).resolve(strict=True).as_posix(),
        sha256=aot.file_sha256(Path(ptxas_path)),
        version_output=ptxas_version,
    )
    if not torch.cuda.is_available():
        raise NormRopeProbeError("capture requires the pinned CUDA image")
    torch.cuda.set_device(0)
    cache = args.output / "triton-cache"
    _same(os.environ.get("TRITON_CACHE_DIR"), str(cache), "fresh Triton cache")
    if not cache.is_dir() or any(cache.iterdir()):
        raise NormRopeProbeError("capture requires an empty fresh Triton cache")
    config = forward._make_vllm_config(args.model_root, 128, 64)
    artifacts = {}

    def remember(role, value, finite=False):
        if finite and not bool(torch.isfinite(value.float()).all().item()):
            raise NormRopeProbeError(f"nonfinite captured tensor: {role}")
        raw = value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
        filename = role + ".bin"
        (args.output / filename).write_bytes(raw)
        artifacts[role] = {
            **aot.artifact_receipt(role, filename, args.output),
            **_tensor(value),
            "finite": True if finite else None,
        }
        return raw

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
        _same(
            profile.identity,
            binding["worker_reference_profile"],
            "current/input Worker profile",
        )
        resident = {}
        for role, raw in resident_payloads.items():
            dtype = (
                torch.bfloat16 if selected[role]["dtype"] == "bf16" else torch.float32
            )
            resident[role] = (
                torch.frombuffer(bytearray(raw), dtype=dtype)
                .to("cuda:0")
                .reshape(selected[role]["shape"])
            )
            _same(
                aot.sha256(remember(role, resident[role], True)),
                aot.sha256(raw),
                f"uploaded Resident {role}",
            )
        projections = {}
        for role, raw in projection_payloads.items():
            projections[role] = (
                torch.frombuffer(bytearray(raw), dtype=torch.bfloat16)
                .to("cuda:0")
                .reshape(1, -1)
            )
            _same(
                aot.sha256(remember(role, projections[role], True)),
                aot.sha256(raw),
                f"uploaded projection {role}",
            )
        # Preserve actual upstream M1 slices, not the Plan's separate buffers.
        q_c, kv_c, k_pe = projections["qkv_output"].split([2048, 512, 64], dim=-1)
        index_k = projections["kw_output"][:, :128]
        positions = torch.zeros(1, dtype=torch.int64, device="cuda:0")
        slots = torch.zeros_like(positions)
        mla = torch.full((2, 64, 656), 0xA5, dtype=torch.uint8, device="cuda:0")
        indexer = torch.full((2, 64, 132), 0xA5, dtype=torch.uint8, device="cuda:0")
        topk = torch.full((1, 2048), 7, dtype=torch.int32, device="cuda:0")
        q_out = torch.empty((1, 2048), dtype=torch.bfloat16, device="cuda:0")
        unused_mla_scale = torch.ones(1, dtype=torch.float32, device="cuda:0")
        bindings = {
            "pos_ptr": positions,
            "q_c_ptr": q_c,
            "q_rms_norm_w_ptr": resident["q_gamma"],
            "q_c_out_ptr": q_out,
            "kv_ptr": kv_c,
            "kv_rms_norm_w_ptr": resident["kv_gamma"],
            "kpe_ptr": k_pe,
            "kpe_rope_cos_sin_cache_ptr": resident["rope"],
            "index_k_ptr": index_k,
            "index_k_layer_norm_w_ptr": resident["k_weight"],
            "index_k_layer_norm_bias_ptr": resident["k_bias"],
            "index_k_rope_cos_sin_cache_ptr": resident["rope"],
            "slot_mapping_ptr": slots,
            "indexer_cache_ptr": indexer.view(torch.float8_e4m3fn),
            "indexer_cache_scale_ptr": indexer.view(torch.float32),
            "mla_cache_ptr": mla.view(torch.float8_e4m3fn),
            "mla_cache_scale_ptr": unused_mla_scale,
            "mla_cache_ds_scale_ptr": mla.view(torch.float32),
            "mla_cache_ds_rope_ptr": mla.view(torch.bfloat16),
            "topk_indices_ptr": topk,
        }
        for role, value in (
            ("positions", positions),
            ("slot_mapping", slots),
            ("mla_cache_before", mla),
            ("indexer_cache_before", indexer),
            ("topk_before", topk),
        ):
            remember(role, value)
        observed = []
        native = kernels._fused_norm_rope_kernel
        original_run = native.run

        def run(*call_args, **call_kwargs):
            if observed:
                raise NormRopeProbeError("more than one fused kernel call")
            actual = (
                inspect.signature(native.fn)
                .bind(
                    *call_args,
                    **{
                        key: value
                        for key, value in call_kwargs.items()
                        if key in _ARG_NAMES
                    },
                )
                .arguments
            )
            compiled = original_run(*call_args, **call_kwargs)
            observed.append(
                (compiled, dict(actual), call_kwargs["grid"], call_kwargs["launch_pdl"])
            )
            return compiled

        with patch.object(native, "run", run):
            returned = kernels.fused_norm_rope(
                positions,
                q_c,
                resident["q_gamma"],
                1e-5,
                kv_c,
                resident["kv_gamma"],
                1e-5,
                k_pe,
                resident["rope"],
                index_k,
                resident["k_weight"],
                resident["k_bias"],
                1e-6,
                resident["rope"],
                topk,
                slot_mapping=slots,
                indexer_k_cache=indexer,
                mla_kv_cache=mla,
                mla_kv_cache_dtype="fp8_ds_mla",
                mla_k_scale=unused_mla_scale,
                has_indexer=True,
                index_rope_interleave=True,
                q_c_out=q_out,
            )
        torch.cuda.synchronize(0)
        if returned is not q_out or len(observed) != 1:
            raise NormRopeProbeError("actual wrapper output/call count differs")
        compiled, actual, grid, pdl = observed[0]
        compiler = compiled_kernel_evidence(compiled, actual, bindings, grid, pdl)
        _same(
            dict(compiler["metadata"]["extern_libs"]),
            {"libdevice": str(site / "triton/backends/nvidia/lib/libdevice.10.bc")},
            "actual compiler libdevice",
        )
        remember("normalized_q_c", q_out, True)
        mla_raw = remember("mla_cache_after", mla)
        indexer_raw = remember("indexer_cache_after", indexer)
        topk_raw = remember("topk_after", topk)
        if mla_raw[656:] != bytes([0xA5]) * (len(mla_raw) - 656):
            raise NormRopeProbeError("MLA wrote outside physical position 0")
        untouched = indexer_raw[128:8192] + indexer_raw[8196:]
        if untouched != bytes([0xA5]) * len(untouched):
            raise NormRopeProbeError(
                "indexer wrote outside position-0 key/scale planes"
            )
        if topk_raw != bytes([0xFF]) * 8192:
            raise NormRopeProbeError(
                "upstream fourth CTA did not clear every TopK entry"
            )
        for role, value in {**resident, **projections}.items():
            _same(
                aot.sha256(remember(role + "_after", value, True)),
                artifacts[role]["sha256"],
                f"unchanged input {role}",
            )
        for role, extension, payload in (
            ("cubin", "cubin", compiled.asm["cubin"]),
            ("ptx_diagnostic", "ptx", compiled.asm["ptx"].encode()),
        ):
            filename = "kernel." + extension
            (args.output / filename).write_bytes(payload)
            artifacts[role] = aot.artifact_receipt(role, filename, args.output)
        profile_identity = profile.identity
    # No observe_norms(): this fused Triton kernel does not call the vllm_c Norm
    # dispatch seam. Successful profile exit is still mandatory for publication.
    for role, source in (
        ("vllm_license", args.vllm_source / "LICENSE"),
        ("triton_license", site / "triton-3.7.1.dist-info/licenses/LICENSE"),
        ("upstream_kernel_source", site / "vllm/models/deepseek_v32/common/kernels.py"),
    ):
        filename = role + ".txt"
        aot.copy_regular_file(source, args.output / filename)
        artifacts[role] = aot.artifact_receipt(role, filename, args.output)
    cubin = args.output / "kernel.cubin"
    binary = aot.inspect_single_elf_no_ptx(
        Path(CUDA_HOME), cubin, expected_elf_arch="sm_121a"
    )
    _same(
        list(aot.kernel_entry_symbols(Path(CUDA_HOME), cubin)),
        [compiler["entry"]],
        "cubin entry closure",
    )
    common._json(
        args.output / "worker.json",
        {
            "measurement_completed": False,
            "worker_execution_completed": True,
            "parity_verified": False,
            "aot_bundle": False,
            "full_layer_execution": False,
            "native_plan_layout_verified": False,
            "scope": "position0 M1 full-indexer, upstream fused_norm_rope four-CTA capture only; not Norm dispatch, native runtime, attention or full-layer acceptance",
            "expected_model_root_sha256": args.expected_model_root_sha256,
            "input_binding": binding,
            "package_reads": package_reads,
            "worker_reference_profile": profile_identity,
            "raw_config_sha256": operands._CONFIG_SHA256,
            "positions": [0],
            "physical_slots": [0],
            "slot_mapping_scope": "bounded linear physical slot equals position; no paged KV admission",
            "upstream_slice_strides": {
                "q_c": [2624, 1],
                "kv_c": [2624, 1],
                "k_pe": [2624, 1],
                "index_k": [160, 1],
            },
            "plan_separate_strides": {
                "q_c": [2048, 1],
                "kv_c": [512, 1],
                "k_pe": [64, 1],
                "index_k": [128, 1],
            },
            "topk_clear_scope": "upstream pid=3 clears all2048; private preallocated measurement buffer is not a Plan binding",
            "compiler": compiler,
            "binary": binary,
            "artifacts": artifacts,
            "toolchain": {
                "triton_version": triton.__version__,
                "torch_git_version": torch.version.git_version,
                "ptxas_version": ptxas_version,
                "selected_ptxas": assembler,
                "unselected_bundled_ptxas": {
                    "path": str(site / "triton/backends/nvidia/bin/ptxas-blackwell"),
                    "sha256": _TRITON_FILES[
                        "triton/backends/nvidia/bin/ptxas-blackwell"
                    ],
                    "version": "13.1.80",
                    "selected": False,
                },
                "files": _TRITON_FILES,
            },
            "vllm_source_extension": _VLLM_SOURCES,
            "helper_source_sha256": {
                Path(module.__file__).name: aot.file_sha256(Path(module.__file__))
                for module in (
                    common,
                    kw_probe,
                    operands,
                    reference_profile,
                    forward,
                    load,
                    aot,
                )
            },
            "probe_source_sha256": aot.file_sha256(Path(__file__)),
        },
    )


def _parent(args):
    if args.output.exists() or args.output.is_symlink():
        raise NormRopeProbeError("output must be a fresh nonexistent directory")
    staging = Path(
        tempfile.mkdtemp(prefix="." + args.output.name + "-", dir=args.output.parent)
    )
    (staging / "triton-cache").mkdir()
    environment = {
        key: value for key, value in os.environ.items() if not key.startswith("TRITON_")
    }
    environment.update(
        {
            "TRITON_CACHE_DIR": str(staging / "triton-cache"),
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
        }
    )
    command = [sys.executable, str(Path(__file__).resolve()), "--worker"]
    for name in (*_PATH_ARGS, *_SHA_ARGS):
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
                timeout=300,
                check=False,
            )
        if worker.returncode != 0:
            raise NormRopeProbeError(
                f"capture worker failed: exit {worker.returncode}; retained {staging}"
            )
        result = json.loads(_regular(staging / "worker.json"))
        _same(result.get("worker_execution_completed"), True, "worker completion")
        _same(result.get("measurement_completed"), False, "unpublished worker state")
        for artifact in result["artifacts"].values():
            name = artifact["file"]
            if type(name) is not str or Path(name).name != name:
                raise NormRopeProbeError("artifact must be a single relative filename")
            raw = _regular(staging / name)
            _same(len(raw), artifact["bytes"], f"retained artifact {name} bytes")
            _same(
                aot.sha256(raw), artifact["sha256"], f"retained artifact {name} SHA-256"
            )
        result["log_artifacts"] = [
            aot.artifact_receipt("worker_log", name, staging)
            for name in ("worker.stdout.log", "worker.stderr.log")
        ]
        result["measurement_completed"] = True
        common._json(staging / "measurement.json", result)
        aot.publish_staging_directory(staging, args.output)
    except Exception as error:
        common._json(
            staging / "failure.json",
            {
                "measurement_completed": False,
                "parity_verified": False,
                "aot_bundle": False,
                "error": str(error),
            },
        )
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in _PATH_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), type=Path, required=True)
    for name in _SHA_ARGS:
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        for name in _SHA_ARGS:
            if re.fullmatch(r"[0-9a-f]{64}", getattr(args, name)) is None:
                raise NormRopeProbeError(f"invalid external SHA-256: {name}")
        for name in _PATH_ARGS:
            value = getattr(args, name)
            if value.is_symlink():
                raise NormRopeProbeError(f"symlink argument is forbidden: {name}")
            setattr(args, name, value.absolute())
        _worker(args) if args.worker else _parent(args)
        return 0
    except Exception as error:  # noqa: BLE001 -- external CUDA/import failures are never success
        print(json.dumps({"measurement_completed": False, "error": str(error)}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
