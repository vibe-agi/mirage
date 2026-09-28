# pyright: reportMissingImports=false
"""Freeze one pinned DeepGEMM M=1 projection for a GB10/sm_121 device.

This is an offline-only build tool.  Its worker imports PyTorch, vLLM and
DeepGEMM solely to quantize a deterministic M=1 input, execute the pinned
reference, and make DeepGEMM emit its generated source and cubin into a fresh
cache.  The published bundle's online path needs only the CUDA Driver API.

The gate is intentionally narrow: official GLM-5.3 layer 3 / expert 0 and one
of the fixed ``w13`` or ``w2`` projections.  The historical filename remains
the stable entry point for the already-frozen w2 evidence; ``--projection``
selects the shape explicitly.  This is not a routed-MLP implementation.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, NamedTuple, NoReturn

_TOOLS_ROOT = str(Path(__file__).resolve().parent)
if _TOOLS_ROOT not in sys.path:
    sys.path.insert(0, _TOOLS_ROOT)
import aot_freeze_support as _support

SCHEMA_KIND = "mirage-deepgemm-aot-launch-receipt"
OPERATION_ID = "deepgemm.fp8_e4m3.ue8m0.normal_nt.w2.m1.v1"
MODEL_ID = "zai-org/GLM-5.3"
MODEL_REVISION = "187fb9fff6319062325ff825627ef6db084d9bc6"
VLLM_REVISION = "487ecf187d3dfe74d2cf6119a92881dba403c219"
DEEPGEMM_REVISION = "8b1392b978f5a03c828dd1711090d7fb50958b8a"
CUTLASS_REVISION = "f3fde58372d33e9a5650ba7b80fc48b3b49d40c8"
REFERENCE_IMAGE_ID = (
    "sha256:6d19a1f1449fbd5a7a4fa525136311b9b3f5ce4c1e4e717d6823e625e1dcbdfa"
)
BLOCK_BYTES = 38_043_648
W13_OFFSET = 0
W13_BYTES = 25_165_824
W13_SCALE_OFFSET = 25_165_824
W13_SCALE_BYTES = 196_608
W2_OFFSET = 25_362_432
W2_BYTES = 12_582_912
W2_SCALE_OFFSET = 37_945_344
W2_SCALE_BYTES = 98_304
_DIGEST = re.compile(r"[0-9a-f]{64}")
_LAUNCH = re.compile(
    r"Launch kernel with \{(\d+), (\d+)\} x (\d+), shared memory: "
    r"(\d+) bytes, cluster: (\d+), pdl: (\d+)"
)
_NVCC_COMMAND = re.compile(r"Running NVCC command: (.+)")
_GEMM_DESC = re.compile(
    r"GemmDesc\([^\n]*m=(\d+), n=(\d+), k=(\d+)[^\n]*"
    r"num_sms=(\d+), tc_util=(\d+)"
)
_KERNEL_INSTANTIATION = re.compile(
    r"sm120_fp8_fp4_gemm_1d1d_impl\s*<(?P<body>.*?)>", re.DOTALL
)
_NVCC_OPTIONS = (
    "-std=c++20",
    "--diag-suppress=39,161,174,177,186,940",
    "--ptxas-options=--register-usage-level=10",
    "--ptxas-options=--verbose,--warn-on-local-memory-usage",
    "-I$DEEPGEMM_INCLUDE",
    "-gencode=arch=compute_120f,code=sm_120f",
    "--compiler-options=-fPIC,-O3,-fconcepts,-Wno-deprecated-declarations,-Wno-abi",
    "-O3",
    "--expt-relaxed-constexpr",
    "--expt-extended-lambda",
)


class ProjectionSpec(NamedTuple):
    name: str
    operation_id: str
    logical_n: int
    logical_k: int
    weight_role: str
    weight_offset: int
    weight_bytes: int
    weight_shape: tuple[int, int]
    scale_role: str
    scale_offset: int
    scale_bytes: int
    scale_shape: tuple[int, int]


PROJECTIONS = {
    "w13": ProjectionSpec(
        "w13",
        "deepgemm.fp8_e4m3.ue8m0.normal_nt.w13.m1.v1",
        4_096,
        6_144,
        "w13_weight",
        W13_OFFSET,
        W13_BYTES,
        (4_096, 6_144),
        "w13_weight_scale_inv",
        W13_SCALE_OFFSET,
        W13_SCALE_BYTES,
        (4_096, 12),
    ),
    "w2": ProjectionSpec(
        "w2",
        OPERATION_ID,
        6_144,
        2_048,
        "w2_weight",
        W2_OFFSET,
        W2_BYTES,
        (6_144, 2_048),
        "w2_weight_scale_inv",
        W2_SCALE_OFFSET,
        W2_SCALE_BYTES,
        (6_144, 4),
    ),
}


FreezeError = _support.AotFreezeError


def _fail(message: str) -> NoReturn:
    _support.fail(message)


def _sha256(payload: bytes) -> str:
    return _support.sha256(payload)


def _file_sha256(path: Path) -> str:
    return _support.file_sha256(path)


def _canonical(value: object) -> bytes:
    return _support.canonical_json(value)


def _launch_recipe_sha256(receipt: dict[str, object]) -> str:
    kernel = _object(receipt["kernel"], "kernel")
    recipe = {
        "operation": receipt["operation"],
        "target": receipt["target"],
        "kernel_config": kernel["config"],
        "launch": kernel["launch"],
        "arguments": kernel["arguments"],
        "tma_descriptors": receipt["tma_descriptors"],
        "expert_block": receipt["expert_block"],
        "workspace": receipt["workspace"],
    }
    return _sha256(_canonical(recipe))


def _object(value: object, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        _fail(f"{label} must be an object")
    return value


def _integer(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        _fail(f"{label} must be a non-negative integer")
    return value


def _string(value: object, label: str) -> str:
    if not isinstance(value, str) or not value:
        _fail(f"{label} must be a non-empty string")
    return value


def _git_revision(root: Path, expected: str, label: str) -> None:
    _support.require_git_revision(root, expected, label)


def _bf16_bits(value: float) -> int:
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits += 0x7FFF + ((bits >> 16) & 1)
    return bits >> 16


def _fixed_input_bytes(elements: int = 2_048) -> bytes:
    payload = bytearray()
    for index in range(elements):
        mixed = (index * 73 + 19) % 257
        value = struct.unpack("<f", struct.pack("<f", (mixed - 128) / 64.0))[0]
        payload.extend(struct.pack("<H", _bf16_bits(value)))
    return bytes(payload)


def _physical_bytes(tensor: Any) -> bytes:
    import torch

    value = tensor.detach()
    shape = tuple(int(item) for item in value.shape)
    strides = tuple(int(item) for item in value.stride())
    span = 1 + sum((extent - 1) * stride for extent, stride in zip(shape, strides))
    physical = torch.as_strided(
        value, (span,), (1,), storage_offset=value.storage_offset()
    )
    return physical.view(torch.uint8).cpu().numpy().tobytes()


def _read_package_block(package_root: Path) -> tuple[bytes, str]:
    index_path = package_root / "index.json"
    pack_path = package_root / "experts.pack"
    index = _object(json.loads(index_path.read_bytes()), "package index")
    if (
        index.get("model_id") != MODEL_ID
        or index.get("revision") != MODEL_REVISION
        or index.get("kernel_id") != "glm_moe_dsa.fp8_routed_expert.v1"
        or index.get("target_sm") != "sm_121"
    ):
        _fail("Expert Package identity differs from the official GLM-5.3 target")
    declared_pack_bytes = _integer(index.get("pack_bytes"), "package.pack_bytes")
    declared_pack_sha = _string(index.get("pack_sha256"), "package.pack_sha256")
    if _DIGEST.fullmatch(declared_pack_sha) is None:
        _fail("package.pack_sha256 must be a lowercase SHA-256")
    if (
        pack_path.stat().st_size != declared_pack_bytes
        or _file_sha256(pack_path) != declared_pack_sha
    ):
        _fail("Expert Package data identity differs")
    blocks = index.get("blocks")
    if not isinstance(blocks, list):
        _fail("package.blocks must be an array")
    selected: dict[str, Any] | None = None
    for raw in blocks:
        block = _object(raw, "package block")
        if block.get("layer_id") == 3 and block.get("expert_id") == 0:
            selected = block
            break
    if selected is None:
        _fail("official layer=3, expert=0 is absent from Expert Package")
    offset = _integer(selected.get("pack_offset"), "block.pack_offset")
    stored = _integer(selected.get("stored_bytes"), "block.stored_bytes")
    if stored != BLOCK_BYTES or offset + stored > declared_pack_bytes:
        _fail("selected Expert Block range differs")
    with pack_path.open("rb") as stream:
        stream.seek(offset)
        payload = stream.read(stored)
    observed = _sha256(payload)
    if observed != selected.get("sha256"):
        _fail("selected Expert Block SHA-256 differs")
    return payload, observed


def _tensor_from_block(
    block: bytes, projection: ProjectionSpec = PROJECTIONS["w2"]
) -> tuple[object, object]:
    import torch

    weight_raw = bytearray(
        block[
            projection.weight_offset : projection.weight_offset
            + projection.weight_bytes
        ]
    )
    scale_raw = bytearray(
        block[
            projection.scale_offset : projection.scale_offset + projection.scale_bytes
        ]
    )
    weight_cpu = (
        torch.frombuffer(weight_raw, dtype=torch.uint8)
        .view(torch.float8_e4m3fn)
        .reshape(*projection.weight_shape)
    )
    scale_storage = torch.frombuffer(scale_raw, dtype=torch.int32)
    scale_cpu = torch.as_strided(
        scale_storage,
        projection.scale_shape,
        (1, projection.scale_shape[0]),
    )
    weight = weight_cpu.to(device="cuda")
    scale = torch.empty_strided(
        projection.scale_shape,
        (1, projection.scale_shape[0]),
        dtype=torch.int32,
        device="cuda",
    )
    scale.copy_(scale_cpu)
    return weight, scale


def _driver_version() -> int:
    library = ctypes.CDLL("libcuda.so.1")
    value = ctypes.c_int()
    result = library.cuDriverGetVersion(ctypes.byref(value))
    if result != 0:
        _fail(f"cuDriverGetVersion failed with {result}")
    return int(value.value)


def _worker(args: argparse.Namespace) -> int:
    # Heavy dependencies remain confined to this offline subprocess.
    import torch
    import vllm
    import vllm.utils.deep_gemm as vllm_deep_gemm
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        per_token_group_quant_fp8_packed_for_deepgemm,
    )
    from vllm.utils.deep_gemm import fp8_gemm_nt

    output = Path(_string(args.worker_output, "worker output"))
    output.mkdir(parents=True, exist_ok=False)
    projection = PROJECTIONS.get(args.projection)
    if projection is None:
        _fail("unknown M=1 projection")
    block, block_sha = _read_package_block(Path(args.package_root))
    weight, weight_scale = _tensor_from_block(block, projection)
    input_raw = _fixed_input_bytes(projection.logical_k)
    input_cpu = torch.frombuffer(bytearray(input_raw), dtype=torch.bfloat16).reshape(
        1, projection.logical_k
    )
    input_bf16 = input_cpu.to(device="cuda")
    input_fp8, input_scale = per_token_group_quant_fp8_packed_for_deepgemm(
        input_bf16, 128, use_ue8m0=True
    )
    # The logical [1,N] scale view has strides [1,4].  DeepGEMM's TMA recipe
    # nevertheless describes four aligned rows, so the backing allocation must
    # contain 4*N words (not merely the final logical element's byte span).
    # Normalize all padding words to zero offline so the artifact is both safe
    # for the frozen TMA footprint and reproducible.
    scale_columns = projection.logical_k // (128 * 4)
    physical_scale_words = scale_columns * 4
    normalized_scale_storage = torch.zeros(
        physical_scale_words, dtype=torch.int32, device="cuda"
    )
    normalized_input_scale = torch.as_strided(
        normalized_scale_storage, (1, scale_columns), (1, 4)
    )
    normalized_input_scale.copy_(input_scale)
    input_scale = normalized_input_scale
    result = torch.empty((1, projection.logical_n), dtype=torch.bfloat16, device="cuda")
    fp8_gemm_nt(
        (input_fp8, input_scale),
        (weight, weight_scale),
        result,
        is_deep_gemm_e8m0_used=True,
    )
    torch.cuda.synchronize()

    artifacts = {
        "input.bf16.raw": input_raw,
        "input.fp8.raw": _physical_bytes(input_fp8),
        "input-scale.i32.raw": _physical_bytes(normalized_scale_storage),
        "expected.bf16.raw": _physical_bytes(result),
    }
    for name, payload in artifacts.items():
        (output / name).write_bytes(payload)

    deep_gemm = vllm_deep_gemm._import_deep_gemm()
    if deep_gemm is None:
        _fail("pinned vLLM did not resolve external or vendored DeepGEMM")
    deepgemm_file = Path(
        _string(deep_gemm._C.__file__, "DeepGEMM extension path")
    ).resolve()
    vllm_root = Path(_string(vllm.__file__, "vLLM package path")).resolve().parent
    wrapper = vllm_root / "utils" / "deep_gemm.py"
    quantizer = (
        vllm_root
        / "model_executor"
        / "layers"
        / "quantization"
        / "utils"
        / "fp8_utils.py"
    )
    properties = torch.cuda.get_device_properties(0)
    report = {
        "projection": projection.name,
        "block_sha256": block_sha,
        "deepgemm_extension_sha256": _file_sha256(deepgemm_file),
        "vllm_wrapper_sha256": _file_sha256(wrapper),
        "vllm_quantizer_sha256": _file_sha256(quantizer),
        "device_name": properties.name,
        "compute_capability": list(torch.cuda.get_device_capability(0)),
        "num_sms": properties.multi_processor_count,
        "driver_version": _driver_version(),
        "cuda_version": torch.version.cuda,
        "artifact_sha256": {
            name: _sha256(payload) for name, payload in artifacts.items()
        },
    }
    (output / "worker.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return 0


def _parse_template(source: str) -> dict[str, int]:
    matches = list(_KERNEL_INSTANTIATION.finditer(source))
    if len(matches) != 1:
        _fail("generated source must contain exactly one DeepGEMM instantiation")
    values = [item.strip() for item in matches[0].group("body").split(",")]
    if len(values) != 27:
        _fail(f"DeepGEMM template ABI changed: expected 27 fields, got {len(values)}")

    def integer(index: int, label: str) -> int:
        if re.fullmatch(r"\d+", values[index]) is None:
            _fail(f"generated {label} is not an integer")
        return int(values[index])

    if values[16] != "GemmType::Normal" or values[17] != "false":
        _fail("generated kernel is not a non-accumulating normal GEMM")
    if values[18] != "cutlass::bfloat16_t" or values[20:25] != [
        "false",
        "false",
        "false",
        "true",
        "false",
    ]:
        _fail("generated kernel dtype/layout flags differ")
    parsed = {
        "gran_k_a": integer(3, "gran_k_a"),
        "gran_k_b": integer(4, "gran_k_b"),
        "block_m": integer(6, "block_m"),
        "block_n": integer(7, "block_n"),
        "block_k": integer(8, "block_k"),
        "swizzle_a_bytes": integer(9, "swizzle_a"),
        "swizzle_b_bytes": integer(10, "swizzle_b"),
        "swizzle_cd_bytes": integer(11, "swizzle_cd"),
        "num_stages": integer(12, "num_stages"),
        "num_tma_threads": integer(13, "num_tma_threads"),
        "num_math_threads": integer(14, "num_math_threads"),
        "num_sms": integer(15, "num_sms"),
        "store_block_m": integer(25, "store_block_m"),
        "split_k": integer(26, "split_k"),
    }
    if parsed["split_k"] != 1:
        _fail("fixed M=1 projection selected split_k != 1")
    return parsed


def _parse_log(
    log: str, projection: ProjectionSpec = PROJECTIONS["w2"]
) -> tuple[dict[str, int | bool], str]:
    launches = list(_LAUNCH.finditer(log))
    commands = list(_NVCC_COMMAND.finditer(log))
    descriptions = list(_GEMM_DESC.finditer(log))
    if len(launches) != 1 or len(commands) != 1 or len(descriptions) != 1:
        _fail(
            "offline build log must contain exactly one shape, launch, and NVCC command"
        )
    launch = launches[0]
    description = descriptions[0]
    if (
        int(description.group(1)) != projection.logical_n
        or int(description.group(2)) != 1
        or int(description.group(3)) != projection.logical_k
    ):
        _fail("offline build log GEMM shape differs from selected projection")
    geometry: dict[str, int | bool] = {
        "grid_x": int(launch.group(1)),
        "grid_y": int(launch.group(2)),
        "threads": int(launch.group(3)),
        "smem": int(launch.group(4)),
        "cluster": int(launch.group(5)),
        "pdl": bool(int(launch.group(6))),
        "num_sms": int(description.group(4)),
        "tc_util": int(description.group(5)),
    }
    return geometry, commands[0].group(1).strip()


def _validated_nvcc_options(
    command: str, cuda_home: Path, source: Path, cubin: Path
) -> tuple[list[str], Path, Path]:
    invocation = _support.validate_deepgemm_nvcc_command(
        command,
        cuda_home,
        source,
        cubin,
        _support.DeepGemmNvccPolicy(_NVCC_OPTIONS),
    )
    return (
        list(invocation.options),
        invocation.include_root,
        invocation.generator_temporary,
    )


def _canonicalize_local_symbol_names(
    payload: bytes, source_sha256: str
) -> tuple[bytes, dict[str, object]]:
    return _support.canonicalize_deepgemm_local_symbols(
        payload, source_sha256, _support.LocalSymbolPolicy(10, 1)
    )


def _kernel_symbol(cuda_home: Path, cubin: Path) -> str:
    symbols = _support.kernel_entry_symbols(cuda_home, cubin)
    if len(symbols) != 1:
        _fail(f"cubin must expose exactly one kernel entry, observed {len(symbols)}")
    return symbols[0]


def _verify_canonicalizable_symbols_are_local(cuda_home: Path, cubin: Path) -> None:
    _support.verify_canonicalizable_symbols_are_local(
        cuda_home, cubin, _support.LocalSymbolPolicy(10, 1)
    )


def _inspect_cubin(cuda_home: Path, cubin: Path) -> dict[str, object]:
    return _support.inspect_single_elf_no_ptx(cuda_home, cubin)


def _tma(
    name: str,
    dtype: str,
    global_dimensions: list[int],
    global_strides: list[int],
    box_dimensions: list[int],
    swizzle: int,
) -> dict[str, object]:
    return {
        "name": name,
        "dtype": dtype,
        "rank": 2,
        "global_dimensions": global_dimensions,
        "global_strides_bytes": global_strides,
        "box_dimensions": box_dimensions,
        "element_strides": [1, 1],
        "interleave": "none",
        "swizzle": "none" if swizzle == 0 else f"{swizzle}b",
        "l2_promotion": "256b",
        "oob_fill": "none",
    }


def _arguments() -> list[dict[str, str]]:
    names = (
        "gmem_d",
        "gmem_c",
        "gmem_a_ptr",
        "gmem_b_ptr",
        "grouped_layout",
        "tensor_map_buffer",
        "gmem_workspace",
        "shape_m",
        "shape_n",
        "shape_k",
        "stride_cd_m",
        "stride_cd_n",
        "stride_cd_batch",
        "tensor_map_a",
        "tensor_map_b",
        "tensor_map_sfa",
        "tensor_map_sfb",
        "tensor_map_cd",
    )
    types = ("device_pointer",) * 7 + ("u32",) * 6 + ("cu_tensor_map",) * 5
    return [{"name": name, "type": kind} for name, kind in zip(names, types)]


def _nvcc_version(cuda_home: Path) -> str:
    return _support.nvcc_version(cuda_home)


def _artifact(role: str, name: str, root: Path) -> dict[str, object]:
    return _support.artifact_receipt(role, name, root)


def _copy_license(source: Path, destination: Path) -> None:
    _support.copy_regular_file(source, destination)


def _sanitize_log(log: str, replacements: dict[str, str]) -> str:
    return _support.sanitize_text(log, replacements)


def _normalize_reference_log(log: str) -> str:
    return _support.normalize_reference_log(log)


def freeze(args: argparse.Namespace) -> None:
    package_root = Path(args.package_root).resolve(strict=True)
    output = Path(args.output).absolute()
    vllm_root = Path(args.vllm_source_root).resolve(strict=True)
    deepgemm_root = Path(args.deepgemm_source_root).resolve(strict=True)
    cuda_home = Path(args.cuda_home).resolve(strict=True)
    projection = PROJECTIONS.get(args.projection)
    if projection is None:
        _fail("unknown M=1 projection")
    if args.reference_image_id != REFERENCE_IMAGE_ID:
        _fail("reference image ID differs from the pinned offline toolchain")
    if output.exists():
        _fail("output already exists; AOT bundles are immutable")
    _git_revision(vllm_root, VLLM_REVISION, "vLLM")
    _git_revision(deepgemm_root, DEEPGEMM_REVISION, "DeepGEMM")
    _git_revision(
        deepgemm_root / "third-party" / "cutlass", CUTLASS_REVISION, "CUTLASS"
    )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="mirage-deepgemm-aot-") as scratch_raw:
        scratch = Path(scratch_raw)
        cache = scratch / "deepgemm-cache"
        worker_output = scratch / "worker"
        env = os.environ.copy()
        env.update(
            {
                "DG_JIT_CACHE_DIR": str(cache),
                "DG_JIT_USE_NVRTC": "0",
                "DG_JIT_DEBUG": "1",
                "DG_JIT_PRINT_COMPILER_COMMAND": "1",
                "DG_JIT_NVCC_COMPILER": str(cuda_home / "bin" / "nvcc"),
            }
        )
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--worker",
            "--package-root",
            str(package_root),
            "--worker-output",
            str(worker_output),
            "--projection",
            projection.name,
        ]
        completed = subprocess.run(
            command,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        raw_log = completed.stdout
        if completed.returncode != 0:
            raise FreezeError("pinned upstream worker failed:\n" + raw_log[-8000:])
        report = _object(
            json.loads((worker_output / "worker.json").read_bytes()), "worker"
        )
        if report.get("projection") != projection.name:
            _fail("offline worker projection differs")
        source_wrapper = vllm_root / "vllm" / "utils" / "deep_gemm.py"
        source_quantizer = (
            vllm_root
            / "vllm"
            / "model_executor"
            / "layers"
            / "quantization"
            / "utils"
            / "fp8_utils.py"
        )
        if report.get("vllm_wrapper_sha256") != _file_sha256(
            source_wrapper
        ) or report.get("vllm_quantizer_sha256") != _file_sha256(source_quantizer):
            _fail("installed vLLM execution source differs from pinned checkout")
        cache_kernels = sorted((cache / "cache").glob("*/kernel.cu"))
        if len(cache_kernels) != 1:
            _fail(
                "fixed projection gate must generate exactly one kernel; "
                f"observed {len(cache_kernels)} (split-K/reduction is rejected)"
            )
        source = cache_kernels[0]
        generated_cubin = source.with_name("kernel.cubin")
        if not generated_cubin.is_file():
            _fail("DeepGEMM cache lacks kernel.cubin")
        source_text = source.read_text(encoding="utf-8")
        template = _parse_template(source_text)
        geometry, compiler_command = _parse_log(raw_log, projection)
        if (
            template["num_sms"] != report.get("num_sms")
            or geometry["num_sms"] != template["num_sms"]
            or geometry["grid_x"] != template["num_sms"]
            or geometry["grid_y"] != 1
            or geometry["threads"]
            != template["num_tma_threads"] + template["num_math_threads"]
            or geometry["threads"] != 384
            or geometry["cluster"] != 1
            or template["gran_k_a"] != 128
            or template["gran_k_b"] != 128
            or template["swizzle_cd_bytes"] != 0
        ):
            _fail("generated kernel config/launch differs from the fixed contract")
        if "compute_120f,code=sm_120f" not in compiler_command:
            _fail("NVCC command did not target the sm_120f family binary used by GB10")
        capability = report.get("compute_capability")
        if capability != [12, 1]:
            _fail(f"offline builder requires GB10/sm_121, observed {capability}")
        _inspect_cubin(cuda_home, generated_cubin)
        _verify_canonicalizable_symbols_are_local(cuda_home, generated_cubin)
        _, deepgemm_include, generator_temporary = _validated_nvcc_options(
            compiler_command, cuda_home, source, generated_cubin
        )
        source_sha256 = _file_sha256(source)
        cubin_payload, symbol_normalization = _canonicalize_local_symbol_names(
            generated_cubin.read_bytes(), source_sha256
        )
        canonical_cubin = scratch / "canonical-kernel.cubin"
        canonical_cubin.write_bytes(cubin_payload)
        cubin_identity = _inspect_cubin(cuda_home, canonical_cubin)
        _verify_canonicalizable_symbols_are_local(cuda_home, canonical_cubin)

        staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
        try:
            shutil.copyfile(source, staging / "kernel.cu")
            (staging / "kernel.cubin").write_bytes(cubin_payload)
            for name in (
                "input.bf16.raw",
                "input.fp8.raw",
                "input-scale.i32.raw",
                "expected.bf16.raw",
            ):
                shutil.copyfile(worker_output / name, staging / name)
            sanitized_log = _sanitize_log(
                raw_log,
                {
                    str(generator_temporary): "$DG_GENERATOR_TMP",
                    str(scratch): "$SCRATCH",
                    str(package_root): "$EXPERT_PACKAGE",
                    str(vllm_root): "$VLLM_SOURCE",
                    str(deepgemm_root): "$DEEPGEMM_SOURCE",
                    str(cuda_home): "$CUDA_HOME",
                },
            )
            sanitized_log = _normalize_reference_log(sanitized_log)
            compiler_command_sanitized = _sanitize_log(
                compiler_command,
                {
                    str(generator_temporary): "$DG_GENERATOR_TMP",
                    str(scratch): "$SCRATCH",
                    str(deepgemm_include): "$DEEPGEMM_INCLUDE",
                    str(deepgemm_root): "$DEEPGEMM_SOURCE",
                    str(cuda_home): "$CUDA_HOME",
                },
            )
            sanitized_log += (
                "\nELF local-symbol canonicalization: "
                f"internal={symbol_normalization['internal_symbols']} "
                f"anonymous={symbol_normalization['anonymous_symbols']} "
                f"replacement={symbol_normalization['replacement']}\n"
            )
            (staging / "build.log").write_text(sanitized_log, encoding="utf-8")
            _copy_license(deepgemm_root / "LICENSE", staging / "LICENSE.DeepGEMM")
            _copy_license(
                deepgemm_root / "third-party" / "cutlass" / "LICENSE.txt",
                staging / "LICENSE.CUTLASS",
            )
            _copy_license(vllm_root / "LICENSE", staging / "LICENSE.vLLM")

            block_m = template["block_m"]
            block_n = template["block_n"]
            block_k = template["block_k"]
            swizzle_a = template["swizzle_a_bytes"]
            swizzle_b = template["swizzle_b_bytes"]
            swizzle_cd = template["swizzle_cd_bytes"]
            tma = [
                _tma(
                    "a",
                    "UINT8",
                    [projection.logical_k, projection.logical_n],
                    [projection.logical_k],
                    [swizzle_a or block_k, block_m],
                    swizzle_a,
                ),
                _tma(
                    "b",
                    "UINT8",
                    [projection.logical_k, 1],
                    [projection.logical_k],
                    [swizzle_b or block_k, block_n],
                    swizzle_b,
                ),
                _tma(
                    "sfa",
                    "INT32",
                    [projection.logical_n, projection.logical_k // 512],
                    [projection.logical_n * 4],
                    [block_m, 1],
                    0,
                ),
                _tma(
                    "sfb",
                    "INT32",
                    [4, projection.logical_k // 512],
                    [16],
                    [block_n, 1],
                    0,
                ),
                _tma(
                    "cd",
                    "BF16",
                    [projection.logical_n, projection.logical_n],
                    [projection.logical_n * 2],
                    [
                        (swizzle_cd // 2) if swizzle_cd else block_n,
                        template["store_block_m"],
                    ],
                    swizzle_cd,
                ),
            ]
            cuda_text = _string(report.get("cuda_version"), "worker.cuda_version")
            cuda_parts = cuda_text.split(".")
            cuda_version = int(cuda_parts[0]) * 1000 + int(cuda_parts[1]) * 10
            artifact_specs = (
                ("kernel_source", "kernel.cu"),
                ("kernel_cubin", "kernel.cubin"),
                ("input_bf16", "input.bf16.raw"),
                ("input_fp8", "input.fp8.raw"),
                ("input_scale_i32", "input-scale.i32.raw"),
                ("expected_bf16", "expected.bf16.raw"),
                ("build_log", "build.log"),
                ("deepgemm_license", "LICENSE.DeepGEMM"),
                ("cutlass_license", "LICENSE.CUTLASS"),
                ("vllm_license", "LICENSE.vLLM"),
            )
            receipt: dict[str, object] = {
                "schema_version": 1,
                "kind": SCHEMA_KIND,
                "operation": {
                    "id": projection.operation_id,
                    "logical": {
                        "m": 1,
                        "n": projection.logical_n,
                        "k": projection.logical_k,
                    },
                    "effective": {
                        "m": projection.logical_n,
                        "n": 1,
                        "k": projection.logical_k,
                    },
                    "swap_ab": True,
                    "with_accumulation": False,
                    "gran_k_a": 128,
                    "gran_k_b": 128,
                    "split_k": 1,
                    "output_dtype": "BF16",
                },
                "target": {
                    "binary_arch": "sm_120f",
                    "elf_arch": cubin_identity["elf_arch"],
                    "embedded_ptx": cubin_identity["embedded_ptx"],
                    "device_compute_capability": [12, 1],
                    "num_sms": template["num_sms"],
                    "tc_util": geometry["tc_util"],
                },
                "upstream": {
                    "vllm_revision": VLLM_REVISION,
                    "deepgemm_revision": DEEPGEMM_REVISION,
                    "cutlass_revision": CUTLASS_REVISION,
                    "deepgemm_extension_sha256": report["deepgemm_extension_sha256"],
                    "vllm_wrapper_sha256": report["vllm_wrapper_sha256"],
                    "vllm_quantizer_sha256": report["vllm_quantizer_sha256"],
                    "reference_image_id": REFERENCE_IMAGE_ID,
                },
                "toolchain": {
                    "nvcc_version": _nvcc_version(cuda_home),
                    "cuda_toolkit_version": cuda_version,
                    "driver_version_at_build": report["driver_version"],
                    "online_minimum_driver_version": report["driver_version"],
                    "compiler_command_sha256": _sha256(
                        compiler_command_sanitized.encode()
                    ),
                },
                "artifacts": [
                    _artifact(role, name, staging) for role, name in artifact_specs
                ],
                "kernel": {
                    "symbol": _kernel_symbol(cuda_home, staging / "kernel.cubin"),
                    "config": {
                        "block_m": block_m,
                        "block_n": block_n,
                        "block_k": block_k,
                        "load_block_m": block_m,
                        "load_block_n": block_n,
                        "store_block_m": template["store_block_m"],
                        "num_stages": template["num_stages"],
                        "swizzle_a_bytes": swizzle_a,
                        "swizzle_b_bytes": swizzle_b,
                        "swizzle_cd_bytes": swizzle_cd,
                    },
                    "launch": {
                        "grid": [geometry["grid_x"], geometry["grid_y"], 1],
                        "block": [geometry["threads"], 1, 1],
                        "dynamic_smem_bytes": geometry["smem"],
                        "cluster": [geometry["cluster"], 1, 1],
                        "programmatic_stream_serialization": geometry["pdl"],
                    },
                    "arguments": _arguments(),
                },
                "tma_descriptors": tma,
                "expert_block": {
                    "bytes": BLOCK_BYTES,
                    "alignment": 4096,
                    "weight": {
                        "role": projection.weight_role,
                        "offset": projection.weight_offset,
                        "bytes": projection.weight_bytes,
                        "shape": list(projection.weight_shape),
                        "element_strides": [projection.logical_k, 1],
                        "dtype": "F8_E4M3",
                    },
                    "scale": {
                        "role": projection.scale_role,
                        "offset": projection.scale_offset,
                        "bytes": projection.scale_bytes,
                        "shape": list(projection.scale_shape),
                        "element_strides": [1, projection.scale_shape[0]],
                        "dtype": "I32",
                    },
                    "oracle_coordinate": {
                        "model_id": MODEL_ID,
                        "revision": MODEL_REVISION,
                        "layer_id": 3,
                        "expert_id": 0,
                        "block_sha256": report["block_sha256"],
                    },
                },
                "workspace": {"bytes": 0, "preallocated": True},
                "numerical_gate": {"cosine_min": 0.9999, "max_abs_max": 0.01},
                "online_contract": {
                    "python": False,
                    "pytorch": False,
                    "vllm_runtime": False,
                    "jit": False,
                    "weight_repack": False,
                    "launch_time_allocation": False,
                },
            }
            kernel = _object(receipt["kernel"], "kernel")
            kernel["launch_recipe_sha256"] = _launch_recipe_sha256(receipt)
            receipt_bytes = (
                json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            ).encode()
            (staging / "receipt.json").write_bytes(receipt_bytes)
            (staging / "receipt.sha256").write_text(
                _sha256(receipt_bytes) + "\n", encoding="ascii"
            )
            _support.publish_staging_directory(staging, output)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--projection", choices=tuple(PROJECTIONS), default="w2")
    parser.add_argument("--package-root")
    parser.add_argument("--output")
    parser.add_argument("--vllm-source-root")
    parser.add_argument("--deepgemm-source-root")
    parser.add_argument("--cuda-home", default="/usr/local/cuda")
    parser.add_argument("--reference-image-id")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--worker-output", help=argparse.SUPPRESS)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if not args.package_root:
            _fail("--package-root is required")
        if args.worker:
            if not args.worker_output:
                _fail("--worker-output is required in worker mode")
            return _worker(args)
        for name in (
            "output",
            "vllm_source_root",
            "deepgemm_source_root",
            "reference_image_id",
        ):
            if not getattr(args, name):
                _fail(f"--{name.replace('_', '-')} is required")
        freeze(args)
        return 0
    except (
        FreezeError,
        OSError,
        subprocess.SubprocessError,
        json.JSONDecodeError,
    ) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
